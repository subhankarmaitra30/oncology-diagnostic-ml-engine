"""Collinearity-aware explainability audit: Naive Tree MDI vs. OOF Permutation vs. Grouped & SHAP.

Exposes why greedy single-tree Gini Importance (MDI) and even naive single-feature permutation
suppress biologically valid nuclear hallmarks under severe multicollinearity (|rho| > 0.90), then
recovers true biomarker importance via:
  1. Out-of-Fold Single-Feature Permutation Importance (held-out ROC-AUC drop).
  2. Out-of-Fold Hierarchical Cluster-Grouped Permutation Importance across Stage I's 11
     Spearman biological modules (preserving intra-module joint geometry).
  3. Cross-Architecture Exact Out-of-Fold SHAP Attributions:
     - LinearExplainer on L2 Logistic Regression (exact interventional/linear Shapley values)
     - TreeExplainer on HistGradientBoostingClassifier (exact TreeSHAP values)
  4. Patient-level local SHAP forensic audit on the hardest borderline malignant biopsy.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ExplainabilityAuditBundle:
    """Complete global, module-level, cross-architecture, and local patient explainability audit."""

    feature_comparison_df: pd.DataFrame
    module_importance_df: pd.DataFrame
    rank_concordance_df: pd.DataFrame
    oof_shap_linear: np.ndarray
    oof_shap_tree: np.ndarray
    X_scaled_ref: np.ndarray
    borderline_case_df: pd.DataFrame
    borderline_patient_meta: dict[str, float | int]
    zeroed_by_tree_mdi_count: int


def _extract_positive_shap(raw_shap: object) -> np.ndarray:
    """Defensively extract (n_samples, n_features) positive-class SHAP values across SHAP versions."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) == 2 else raw_shap[0], dtype=np.float64)
    elif hasattr(raw_shap, "values"):
        arr = np.asarray(raw_shap.values, dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)

    if arr.ndim == 3:
        return arr[:, :, 1]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")
    return arr


def _normalize_share(values: np.ndarray) -> np.ndarray:
    """Convert non-negative importance vector into percentage share summing to 100%."""
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    total = float(np.sum(clipped))
    if total <= 0.0:
        return np.zeros_like(clipped)
    return (clipped / total) * 100.0


def run_collinearity_explainability_audit(
    X: pd.DataFrame,
    y: pd.Series,
    feature_clusters_df: pd.DataFrame,
    champion_oof_probs: np.ndarray,
    *,
    n_splits: int = 5,
    n_perm_repeats: int = 15,
    random_state: int = 42,
) -> ExplainabilityAuditBundle:
    """Run strictly out-of-fold global, module-grouped, and local SHAP explainability audits."""
    feature_names = X.columns.tolist()
    X_arr = X.to_numpy(dtype=np.float64)
    y_arr = y.to_numpy(dtype=np.int8)
    n_samples, n_features = X_arr.shape

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    tree_mdi_folds = np.zeros((n_splits, n_features), dtype=np.float64)
    svm_perm_folds = np.zeros((n_splits, n_features), dtype=np.float64)
    lr_perm_folds = np.zeros((n_splits, n_features), dtype=np.float64)
    oof_shap_linear = np.zeros((n_samples, n_features), dtype=np.float64)
    oof_shap_tree = np.zeros((n_samples, n_features), dtype=np.float64)

    # Map Stage I hierarchical feature modules -> column indices
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    module_specs: list[tuple[int, str, list[int], list[str]]] = []
    for cid, grp in feature_clusters_df.groupby("cluster_id", sort=True):
        members = grp.sort_values("vif", ascending=False)["feature"].tolist()
        col_indices = [name_to_idx[m] for m in members]
        lead_str = ", ".join(members[:2])
        label = (
            f"M{int(cid):02d}: {lead_str} (+{len(members) - 2})"
            if len(members) > 2
            else f"M{int(cid):02d}: {lead_str}"
        )
        module_specs.append((int(cid), label, col_indices, members))

    n_modules = len(module_specs)
    mod_drop_svm = np.zeros((n_splits, n_modules), dtype=np.float64)
    mod_drop_lr = np.zeros((n_splits, n_modules), dtype=np.float64)

    rng = np.random.default_rng(random_state)

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_arr, y_arr)):
        X_tr, X_te = X_arr[tr_idx], X_arr[te_idx]
        y_tr, y_te = y_arr[tr_idx], y_arr[te_idx]

        # 1. Naive single Decision Tree (Chapter 4 baseline: max_depth=5) -> Gini MDI
        dt = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=random_state)
        dt.fit(X_tr, y_tr)
        tree_mdi_folds[fold_idx] = dt.feature_importances_

        # 2. Regularized RBF-SVM pipeline -> OOF single & module-grouped permutation
        svm_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=2.0,
                        gamma="scale",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        svm_pipe.fit(X_tr, y_tr)
        perm_svm = permutation_importance(
            svm_pipe,
            X_te,
            y_te,
            scoring="roc_auc",
            n_repeats=n_perm_repeats,
            random_state=random_state + fold_idx,
            n_jobs=1,
        )
        svm_perm_folds[fold_idx] = perm_svm.importances_mean

        # 3. L2 Logistic Regression -> OOF single permutation + exact LinearExplainer SHAP
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)
        lr_kwargs: dict[str, object] = {
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": random_state,
        }
        if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
            lr_kwargs["alpha"] = 5.0
        else:
            lr_kwargs["C"] = 0.2
        lr = LogisticRegression(**lr_kwargs)
        lr.fit(X_tr_sc, y_tr)

        lr_pipe = Pipeline([("scaler", scaler), ("clf", lr)])
        perm_lr = permutation_importance(
            lr_pipe,
            X_te,
            y_te,
            scoring="roc_auc",
            n_repeats=n_perm_repeats,
            random_state=random_state + 50 + fold_idx,
            n_jobs=1,
        )
        lr_perm_folds[fold_idx] = perm_lr.importances_mean

        lin_explainer = shap.LinearExplainer(
            lr, shap.maskers.Independent(X_tr_sc, max_samples=len(X_tr_sc))
        )
        oof_shap_linear[te_idx] = _extract_positive_shap(lin_explainer.shap_values(X_te_sc))

        # 4. HistGradientBoosting -> exact TreeExplainer SHAP (cross-architecture concordance)
        hgb = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=3,
            l2_regularization=1.0,
            random_state=random_state,
        )
        hgb.fit(X_tr, y_tr)
        tree_explainer = shap.TreeExplainer(hgb)
        oof_shap_tree[te_idx] = _extract_positive_shap(tree_explainer.shap_values(X_te))

        # 5. Joint Block Cluster-Grouped Permutation (preserves intra-module geometry!)
        base_auc_svm = float(roc_auc_score(y_te, svm_pipe.decision_function(X_te)))
        base_auc_lr = float(roc_auc_score(y_te, lr_pipe.predict_proba(X_te)[:, 1]))

        for m_idx, (_, _, col_indices, _) in enumerate(module_specs):
            drops_s = []
            drops_l = []
            for _ in range(n_perm_repeats):
                perm_rows = rng.permutation(len(X_te))
                X_te_perm = X_te.copy()
                X_te_perm[:, col_indices] = X_te[perm_rows][:, col_indices]
                drops_s.append(
                    base_auc_svm - float(roc_auc_score(y_te, svm_pipe.decision_function(X_te_perm)))
                )
                drops_l.append(
                    base_auc_lr - float(roc_auc_score(y_te, lr_pipe.predict_proba(X_te_perm)[:, 1]))
                )
            mod_drop_svm[fold_idx, m_idx] = float(np.mean(drops_s))
            mod_drop_lr[fold_idx, m_idx] = float(np.mean(drops_l))

    # Aggregate global feature-level attributions
    mdi_mean = tree_mdi_folds.mean(axis=0)
    svm_perm_mean = svm_perm_folds.mean(axis=0)
    lr_perm_mean = lr_perm_folds.mean(axis=0)
    shap_lin_abs = np.mean(np.abs(oof_shap_linear), axis=0)
    shap_tree_abs = np.mean(np.abs(oof_shap_tree), axis=0)

    # Single-tree baseline on full training style to quantify exact zeroed-out count
    zeroed_by_mdi = int(np.sum(mdi_mean < 1e-4))

    feat_comp_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "tree_mdi_raw": mdi_mean,
                "tree_mdi_pct": _normalize_share(mdi_mean),
                "svm_perm_auc_drop": svm_perm_mean,
                "svm_perm_pct": _normalize_share(svm_perm_mean),
                "lr_perm_auc_drop": lr_perm_mean,
                "shap_linear_abs": shap_lin_abs,
                "shap_linear_pct": _normalize_share(shap_lin_abs),
                "shap_tree_abs": shap_tree_abs,
                "shap_tree_pct": _normalize_share(shap_tree_abs),
            }
        )
        .merge(feature_clusters_df[["feature", "cluster_id", "vif"]], on="feature", how="left")
        .sort_values("shap_linear_pct", ascending=False)
        .reset_index(drop=True)
    )

    # Aggregate module-level importance (comparing sum of individual perms vs. joint block perm)
    mod_rows = []
    feat_lookup = feat_comp_df.set_index("feature")
    for m_idx, (cid, label, _, members) in enumerate(module_specs):
        sum_indiv_svm = float(feat_lookup.loc[members, "svm_perm_auc_drop"].sum())
        sum_shap_lin = float(feat_lookup.loc[members, "shap_linear_pct"].sum())
        mod_rows.append(
            {
                "cluster_id": cid,
                "module_label": label,
                "n_features": len(members),
                "members": ", ".join(members),
                "svm_grouped_auc_drop_mean": float(mod_drop_svm[:, m_idx].mean()),
                "svm_grouped_auc_drop_std": float(mod_drop_svm[:, m_idx].std()),
                "lr_grouped_auc_drop_mean": float(mod_drop_lr[:, m_idx].mean()),
                "sum_single_svm_perm_drop": sum_indiv_svm,
                "collinearity_masking_gap": float(mod_drop_svm[:, m_idx].mean()) - sum_indiv_svm,
                "module_shap_linear_pct": sum_shap_lin,
            }
        )
    module_imp_df = (
        pd.DataFrame(mod_rows)
        .sort_values("svm_grouped_auc_drop_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Cross-method Spearman rank concordance matrix across all 30 biomarkers
    method_cols = {
        "Tree Gini MDI": feat_comp_df["tree_mdi_raw"].to_numpy(),
        "OOF SVM Perm": feat_comp_df["svm_perm_auc_drop"].to_numpy(),
        "OOF Linear SHAP": feat_comp_df["shap_linear_abs"].to_numpy(),
        "OOF Tree SHAP": feat_comp_df["shap_tree_abs"].to_numpy(),
    }
    m_names = list(method_cols.keys())
    conc_mat = np.ones((len(m_names), len(m_names)), dtype=np.float64)
    for i, m1 in enumerate(m_names):
        for j, m2 in enumerate(m_names):
            if i != j:
                conc_mat[i, j] = float(spearmanr(method_cols[m1], method_cols[m2]).statistic)
    rank_concordance_df = pd.DataFrame(conc_mat, index=m_names, columns=m_names)

    # Local forensic audit: hardest borderline TRUE MALIGNANT biopsy (closest to/below 0.50 cutoff)
    mal_indices = np.where(y_arr == 1)[0]
    p_mal = np.asarray(champion_oof_probs, dtype=np.float64)[mal_indices]
    # Select malignant biopsy with OOF probability closest to 0.35 (truly borderline, near decision boundary)
    target_idx_pos = int(np.argmin(np.abs(p_mal - 0.35)))
    patient_idx = int(mal_indices[target_idx_pos])

    X_scaled_ref = StandardScaler().fit_transform(X_arr)
    borderline_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "raw_value": X_arr[patient_idx],
                "z_score": X_scaled_ref[patient_idx],
                "shap_linear_logodds": oof_shap_linear[patient_idx],
                "shap_tree_logodds": oof_shap_tree[patient_idx],
            }
        )
        .assign(abs_shap=lambda d: np.abs(d["shap_linear_logodds"]))
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    borderline_meta = {
        "patient_row_index": patient_idx,
        "true_label": int(y_arr[patient_idx]),
        "champion_oof_prob": float(champion_oof_probs[patient_idx]),
        "net_linear_shap_sum": float(oof_shap_linear[patient_idx].sum()),
        "net_tree_shap_sum": float(oof_shap_tree[patient_idx].sum()),
    }

    return ExplainabilityAuditBundle(
        feature_comparison_df=feat_comp_df,
        module_importance_df=module_imp_df,
        rank_concordance_df=rank_concordance_df,
        oof_shap_linear=oof_shap_linear,
        oof_shap_tree=oof_shap_tree,
        X_scaled_ref=X_scaled_ref,
        borderline_case_df=borderline_df,
        borderline_patient_meta=borderline_meta,
        zeroed_by_tree_mdi_count=zeroed_by_mdi,
    )
