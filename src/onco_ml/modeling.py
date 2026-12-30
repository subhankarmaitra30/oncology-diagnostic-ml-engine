"""Leakage-free Repeated Nested Stratified Cross-Validation and probability calibration engine.

Benchmarks five distinct model families inside strictly isolated scikit-learn Pipelines:
  1. Cost-Complexity Pruned Decision Tree
  2. L2-Regularized Logistic Regression (native scikit-learn 1.10+ alpha regularization API)
  3. RBF Kernel Support Vector Machine (raw decision-margin vs. single-pass Platt/Isotonic)
  4. Random Forest
  5. Histogram-Based Gradient Boosting

Evaluates discrimination (ROC-AUC, PR-AUC, Malignant Recall, Specificity, F1) and calibration
fidelity (Brier Score, Log Loss, Expected Calibration Error [ECE]) across Raw, Platt Sigmoid,
and Isotonic post-hoc calibration strictly on untouched outer folds, and selects the clinical
champion by lowest outer-fold Log Loss to penalize catastrophic tail overconfidence.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ModelSpec:
    """Pipeline blueprint and inner-CV hyperparameter grid for a diagnostic model family."""

    name: str
    pipeline: Pipeline
    param_grid: dict[str, list[Any]]


@dataclass(frozen=True)
class NestedCVBundle:
    """Complete leak-free Nested CV summary, fold records, calibration audit, and OOF probabilities."""

    summary_df: pd.DataFrame
    calibration_df: pd.DataFrame
    fold_metrics_df: pd.DataFrame
    oof_probs_mean: dict[str, dict[str, np.ndarray]]
    oof_probs_by_repeat: dict[str, dict[str, np.ndarray]]
    best_params_log: dict[str, list[dict[str, Any]]]
    champion_model: str
    champion_calibration: str


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Guo et al. (2017) Expected Calibration Error (ECE) over uniform [0, 1] bins."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_arr)
    if n == 0:
        raise ValueError("Cannot compute ECE on an empty array.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_arr >= lo) & (p_arr <= hi) if i == 0 else (p_arr > lo) & (p_arr <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_arr[mask]))
            conf = float(np.mean(p_arr[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def build_model_specs(random_state: int = 42) -> list[ModelSpec]:
    """Define five diverse clinical diagnostic pipelines with zero-deprecation 1.10+ APIs."""
    # scikit-learn 1.10 deprecated LogisticRegression(C=...) in favor of alpha = 1 / C
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    lr_grid: dict[str, list[Any]] = (
        {"clf__alpha": [100.0, 20.0, 5.0, 1.0, 0.2, 0.05]}
        if "alpha" in lr_params
        else {"clf__C": [0.01, 0.05, 0.2, 1.0, 5.0, 20.0]}
    )

    return [
        ModelSpec(
            name="Pruned Decision Tree",
            pipeline=Pipeline(
                [
                    ("clf", DecisionTreeClassifier(criterion="gini", random_state=random_state)),
                ]
            ),
            param_grid={
                "clf__max_depth": [3, 5, None],
                "clf__min_samples_leaf": [3, 5, 10],
                "clf__ccp_alpha": [0.0, 0.005, 0.015],
            },
        ),
        ModelSpec(
            name="L2 Logistic Regression",
            pipeline=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            solver="lbfgs",
                            max_iter=2000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            param_grid=lr_grid,
        ),
        ModelSpec(
            name="RBF-SVM",
            pipeline=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            param_grid={
                "clf__C": [0.5, 2.0, 10.0],
                "clf__gamma": ["scale", 0.01, 0.05],
            },
        ),
        ModelSpec(
            name="Random Forest",
            pipeline=Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=150,
                            random_state=random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            param_grid={
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 3, 5],
            },
        ),
        ModelSpec(
            name="HistGradientBoosting",
            pipeline=Pipeline(
                [
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=120,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            param_grid={
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [3, 5],
                "clf__l2_regularization": [0.1, 1.0],
            },
        ),
    ]


def _predict_raw_probability(estimator: Pipeline, X_te: np.ndarray) -> np.ndarray:
    """Extract raw uncalibrated positive-class probability (or logistic-transformed SVM margin)."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X_te)[:, 1], dtype=np.float64)
    return np.asarray(expit(estimator.decision_function(X_te)), dtype=np.float64)


def _evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute discrimination, clinical sensitivity/specificity, and calibration metrics."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y_pred = (p_arr >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "pr_auc": float(average_precision_score(y_arr, p_arr)),
        "malignant_recall": float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "malignant_precision": float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "f1_malignant": float(f1_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr, labels=[0, 1])),
        "ece_10bin": expected_calibration_error(y_arr, p_arr, n_bins=10),
        "fn_count": float(fn),
        "fp_count": float(fp),
    }


def run_nested_cv_benchmark(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    outer_splits: int = 5,
    outer_repeats: int = 3,
    inner_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = 4,
) -> NestedCVBundle:
    """Execute leakage-free Repeated Nested Stratified CV + single-pass calibration benchmark."""
    X_arr = X.to_numpy(dtype=np.float64)
    y_arr = y.to_numpy(dtype=np.int8)
    n_samples = len(y_arr)

    specs = build_model_specs(random_state=random_state)
    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=outer_repeats,
        random_state=random_state,
    )

    cal_methods = ("raw", "sigmoid", "isotonic")
    oof_by_repeat: dict[str, dict[str, np.ndarray]] = {
        spec.name: {
            cal: np.full((outer_repeats, n_samples), np.nan, dtype=np.float64)
            for cal in cal_methods
        }
        for spec in specs
    }
    best_params_log: dict[str, list[dict[str, Any]]] = {spec.name: [] for spec in specs}
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_arr, y_arr)):
        repeat_idx = fold_idx // outer_splits
        split_idx = fold_idx % outer_splits

        X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
        y_tr, y_te = y_arr[train_idx], y_arr[test_idx]

        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state + fold_idx,
        )

        for spec in specs:
            grid = GridSearchCV(
                estimator=clone(spec.pipeline),
                param_grid=spec.param_grid,
                scoring="roc_auc",
                cv=inner_cv,
                n_jobs=n_jobs,
                refit=True,
            )
            grid.fit(X_tr, y_tr)
            best_est = grid.best_estimator_
            best_params_log[spec.name].append(dict(grid.best_params_))

            # 1. Raw (uncalibrated) outer-fold probabilities / expit(margin) for SVC
            prob_raw = _predict_raw_probability(best_est, X_te)

            # 2. Single-pass Platt Sigmoid calibration (ensemble=False fits on all inner OOF scores)
            cal_sig = CalibratedClassifierCV(
                estimator=clone(best_est),
                method="sigmoid",
                cv=inner_cv,
                ensemble=False,
                n_jobs=n_jobs,
            )
            cal_sig.fit(X_tr, y_tr)
            prob_sig = cal_sig.predict_proba(X_te)[:, 1]

            # 3. Single-pass Isotonic calibration
            cal_iso = CalibratedClassifierCV(
                estimator=clone(best_est),
                method="isotonic",
                cv=inner_cv,
                ensemble=False,
                n_jobs=n_jobs,
            )
            cal_iso.fit(X_tr, y_tr)
            prob_iso = cal_iso.predict_proba(X_te)[:, 1]

            probs_map = {"raw": prob_raw, "sigmoid": prob_sig, "isotonic": prob_iso}
            for cal_name, probs in probs_map.items():
                oof_by_repeat[spec.name][cal_name][repeat_idx, test_idx] = probs
                metrics = _evaluate_binary_predictions(y_te, probs, threshold=0.5)
                fold_records.append(
                    {
                        "model": spec.name,
                        "calibration": cal_name,
                        "repeat": repeat_idx,
                        "fold": split_idx,
                        **metrics,
                    }
                )

    oof_mean: dict[str, dict[str, np.ndarray]] = {}
    for model_name, cal_dict in oof_by_repeat.items():
        oof_mean[model_name] = {}
        for cal_name, mat in cal_dict.items():
            if np.isnan(mat).any():
                raise AssertionError(
                    f"Incomplete OOF coverage detected for {model_name} ({cal_name})."
                )
            oof_mean[model_name][cal_name] = np.mean(mat, axis=0)

    fold_metrics_df = pd.DataFrame(fold_records)

    agg_cols = [
        "roc_auc",
        "pr_auc",
        "malignant_recall",
        "specificity",
        "f1_malignant",
        "brier_score",
        "log_loss",
        "ece_10bin",
    ]
    cal_agg = (
        fold_metrics_df.groupby(["model", "calibration"], sort=False)[agg_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    cal_agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in cal_agg.columns.to_flat_index()]

    # Clinical selection gate: lowest Log Loss (penalizes catastrophic 0/1 tail overconfidence)
    calibration_df = cal_agg.sort_values(
        ["log_loss_mean", "brier_score_mean"], ascending=[True, True]
    ).reset_index(drop=True)

    summary_df = (
        calibration_df.sort_values(["log_loss_mean", "brier_score_mean"], ascending=[True, True])
        .groupby("model", as_index=False, sort=False)
        .first()
        .sort_values(["roc_auc_mean", "log_loss_mean"], ascending=[False, True])
        .reset_index(drop=True)
    )

    champion_row = calibration_df.iloc[0]
    champion_model = str(champion_row["model"])
    champion_cal = str(champion_row["calibration"])

    return NestedCVBundle(
        summary_df=summary_df,
        calibration_df=calibration_df,
        fold_metrics_df=fold_metrics_df,
        oof_probs_mean=oof_mean,
        oof_probs_by_repeat=oof_by_repeat,
        best_params_log=best_params_log,
        champion_model=champion_model,
        champion_calibration=champion_cal,
    )


def audit_naive_vs_nested_optimism(
    X: pd.DataFrame,
    y: pd.Series,
    nested_bundle: NestedCVBundle,
    random_state: int = 42,
) -> pd.DataFrame:
    """Quantify empirical optimism from naive full-cohort tuning vs. strict Nested CV."""
    X_arr = X.to_numpy(dtype=np.float64)
    y_arr = y.to_numpy(dtype=np.int8)

    X_leaky_scaled = StandardScaler().fit_transform(X_arr)
    cv_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    rows = []
    for spec in build_model_specs(random_state=random_state):
        est = clone(spec.pipeline)
        grid = GridSearchCV(est, spec.param_grid, scoring="roc_auc", cv=cv_5, n_jobs=4)
        grid.fit(X_leaky_scaled, y_arr)
        leaky_auc = float(grid.best_score_)

        nested_raw = nested_bundle.calibration_df.loc[
            (nested_bundle.calibration_df["model"] == spec.name)
            & (nested_bundle.calibration_df["calibration"] == "raw")
        ].iloc[0]
        nested_auc = float(nested_raw["roc_auc_mean"])
        nested_std = float(nested_raw["roc_auc_std"])

        rows.append(
            {
                "model": spec.name,
                "leaky_single_cv_roc_auc": leaky_auc,
                "nested_cv_roc_auc_mean": nested_auc,
                "nested_cv_roc_auc_std": nested_std,
                "optimism_bias_delta": leaky_auc - nested_auc,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("nested_cv_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
