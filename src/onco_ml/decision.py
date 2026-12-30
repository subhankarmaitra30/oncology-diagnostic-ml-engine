"""Cost-sensitive clinical threshold optimization and Decision Curve Analysis (DCA).

Bridges Stage II calibrated out-of-fold malignancy probabilities to asymmetric clinical oncology
utility:
  1. Evaluates Bayes-optimal decision thresholds tau* = C_FP / (C_FP + C_FN) directly on leak-free
     OOF probabilities alongside nested Leave-One-Fold-Out empirical threshold optimization.
  2. Computes Vickers & Elkin (2006) Net Benefit and Net Reduction in Unnecessary Biopsies per
     100 patients across clinically actionable risk thresholds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold


def bayes_optimal_threshold(fn_cost: float, fp_cost: float = 1.0) -> float:
    """Return theoretical Bayes-optimal probability threshold tau* = C_FP / (C_FP + C_FN)."""
    if fn_cost <= 0.0 or fp_cost <= 0.0:
        raise ValueError("Clinical misclassification costs must be strictly positive.")
    return float(fp_cost / (fp_cost + fn_cost))


def evaluate_threshold_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> dict[str, float]:
    """Compute clinical sensitivity, specificity, FN/FP counts, and expected unit cost."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (p_arr >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    n = len(y_arr)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    expected_cost_per_100 = float(((fn * fn_cost + fp * fp_cost) / n) * 100.0)

    return {
        "threshold": float(threshold),
        "malignant_recall": float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "malignant_precision": float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "npv": npv,
        "f1_malignant": float(f1_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "fn_count": float(fn),
        "fp_count": float(fp),
        "expected_cost_per_100": expected_cost_per_100,
    }


def compute_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate clinical trade-offs continuously across probability cutoffs."""
    grid = (
        np.linspace(0.02, 0.90, 177)
        if thresholds is None
        else np.asarray(thresholds, dtype=np.float64)
    )
    rows = [
        evaluate_threshold_clinical_metrics(
            y_true, y_prob, float(tau), fn_cost=fn_cost, fp_cost=fp_cost
        )
        for tau in grid
    ]
    return pd.DataFrame(rows)


def audit_cost_sensitive_policies(
    y_true: np.ndarray,
    oof_probs_by_repeat: np.ndarray,
    *,
    cost_ratios: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0),
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare Default 0.50, Bayes-Optimal, and Leak-Free Nested-OOF Empirical thresholds.

    For each repeat of OOF probabilities and each FN:FP cost ratio R:
      - Default (0.50): symmetric baseline cutoff.
      - Bayes-Optimal: theoretical tau* = 1 / (1 + R) applied zero-shot to calibrated OOF probs.
      - Nested-OOF Empirical: inside 5 stratified folds, selects empirical cost-minimizing tau
        strictly on 4 folds and evaluates FN/FP/Recall on the untouched 5th fold.
    """
    y_arr = np.asarray(y_true, dtype=np.int8)
    prob_mat = np.asarray(oof_probs_by_repeat, dtype=np.float64)
    if prob_mat.ndim == 1:
        prob_mat = prob_mat[None, :]
    n_repeats, n_samples = prob_mat.shape
    cand_grid = np.linspace(0.02, 0.85, 167)

    rows = []
    for ratio in cost_ratios:
        tau_bayes = bayes_optimal_threshold(fn_cost=ratio, fp_cost=1.0)

        for policy_name, fixed_tau in [
            ("Default (0.50)", 0.50),
            ("Bayes-Optimal (Calibrated)", tau_bayes),
        ]:
            rep_metrics = [
                evaluate_threshold_clinical_metrics(
                    y_arr, prob_mat[r], fixed_tau, fn_cost=ratio, fp_cost=1.0
                )
                for r in range(n_repeats)
            ]
            rep_df = pd.DataFrame(rep_metrics)
            rows.append(
                {
                    "fn_fp_ratio": f"{int(ratio)}:1",
                    "fn_cost": float(ratio),
                    "policy": policy_name,
                    "threshold_mean": float(fixed_tau),
                    "malignant_recall_mean": float(rep_df["malignant_recall"].mean()),
                    "specificity_mean": float(rep_df["specificity"].mean()),
                    "npv_mean": float(rep_df["npv"].mean()),
                    "fn_mean": float(rep_df["fn_count"].mean()),
                    "fp_mean": float(rep_df["fp_count"].mean()),
                    "expected_cost_per_100": float(rep_df["expected_cost_per_100"].mean()),
                }
            )

        # Leak-free Nested-OOF empirical threshold tuning per repeat
        emp_metrics = []
        chosen_taus = []
        for r in range(n_repeats):
            p_rep = prob_mat[r]
            skf = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state + 100 + r
            )
            oof_preds = np.zeros(n_samples, dtype=np.int8)
            for tr_idx, te_idx in skf.split(np.zeros((n_samples, 1)), y_arr):
                y_tr, p_tr = y_arr[tr_idx], p_rep[tr_idx]
                best_tau = tau_bayes
                best_cost = float("inf")
                for tau in cand_grid:
                    preds_tr = p_tr >= tau
                    fn_tr = int(np.sum((y_tr == 1) & (~preds_tr)))
                    fp_tr = int(np.sum((y_tr == 0) & preds_tr))
                    c_val = fn_tr * ratio + fp_tr * 1.0
                    if c_val < best_cost:
                        best_cost = c_val
                        best_tau = float(tau)
                chosen_taus.append(best_tau)
                oof_preds[te_idx] = (p_rep[te_idx] >= best_tau).astype(np.int8)

            tn, fp, fn, tp = confusion_matrix(y_arr, oof_preds, labels=[0, 1]).ravel()
            emp_metrics.append(
                {
                    "malignant_recall": float(tp / (tp + fn)),
                    "specificity": float(tn / (tn + fp)),
                    "npv": float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0,
                    "fn_count": float(fn),
                    "fp_count": float(fp),
                    "expected_cost_per_100": float(((fn * ratio + fp) / n_samples) * 100.0),
                }
            )
        emp_df = pd.DataFrame(emp_metrics)
        rows.append(
            {
                "fn_fp_ratio": f"{int(ratio)}:1",
                "fn_cost": float(ratio),
                "policy": "Nested-OOF Empirical",
                "threshold_mean": float(np.mean(chosen_taus)),
                "malignant_recall_mean": float(emp_df["malignant_recall"].mean()),
                "specificity_mean": float(emp_df["specificity"].mean()),
                "npv_mean": float(emp_df["npv"].mean()),
                "fn_mean": float(emp_df["fn_count"].mean()),
                "fp_mean": float(emp_df["fp_count"].mean()),
                "expected_cost_per_100": float(emp_df["expected_cost_per_100"].mean()),
            }
        )

    return pd.DataFrame(rows)


def compute_decision_curve_analysis(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    *,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute Vickers & Elkin (2006) Net Benefit & Net Unnecessary Biopsies Avoided per 100."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    n = float(len(y_arr))
    prevalence = float(np.mean(y_arr == 1))
    pts = (
        np.linspace(0.02, 0.50, 97)
        if thresholds is None
        else np.asarray(thresholds, dtype=np.float64)
    )

    rows = []
    for pt in pts:
        odds = float(pt / (1.0 - pt))
        nb_all = prevalence - (1.0 - prevalence) * odds
        nb_none = 0.0

        row: dict[str, float] = {
            "threshold_prob": float(pt),
            "nb_treat_all": float(nb_all),
            "nb_treat_none": float(nb_none),
        }
        for name, probs in model_probs.items():
            p_arr = np.asarray(probs, dtype=np.float64)
            pred = p_arr >= pt
            tp = float(np.sum((y_arr == 1) & pred))
            fp = float(np.sum((y_arr == 0) & pred))
            nb_model = (tp / n) - (fp / n) * odds
            # Net unnecessary biopsies avoided per 100 patients relative to Biopsy All
            avoided_per_100 = (nb_model - nb_all) * ((1.0 - pt) / pt) * 100.0
            row[f"nb::{name}"] = float(nb_model)
            row[f"avoided100::{name}"] = float(avoided_per_100)
        rows.append(row)

    return pd.DataFrame(rows)
