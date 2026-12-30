"""Automated unit & invariant verification suite for onco_ml.

Validates all five production stages:
  - Stage I   : Canonical clinical label contract (1=Malignant), exact VIF/condition number,
                asymmetric tumor heterogeneity, PCA/UMAP/densMAP fidelity, Hungarian bijection,
                and 30D clustering geometry invariants.
  - Stage II  : ECE analytical bounds, leakage-free Nested CV OOF completeness, and optimism audit.
  - Stage III : Bayes threshold formulas, invalid-cost guards, cost-sensitive FN reduction,
                and Vickers & Elkin Decision Curve Analysis Net Benefit identities.
  - Stage IV  : SHAP extraction shapes, module-grouped permutation masking audit, and cross-method
                rank concordance invariants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from onco_ml.data import (
    audit_multicollinearity,
    audit_tumor_heterogeneity,
    load_canonical_wdbc,
)
from onco_ml.decision import (
    audit_cost_sensitive_policies,
    bayes_optimal_threshold,
    compute_decision_curve_analysis,
    compute_threshold_sweep,
    evaluate_threshold_clinical_metrics,
)
from onco_ml.explain import (
    _extract_positive_shap,
    _normalize_share,
    run_collinearity_explainability_audit,
)
from onco_ml.manifold import (
    audit_clustering_geometry,
    audit_manifold_geometry,
    audit_pca_spectrum,
    hungarian_align_binary_clusters,
)
from onco_ml.modeling import (
    audit_naive_vs_nested_optimism,
    build_model_specs,
    expected_calibration_error,
    run_nested_cv_benchmark,
)


def _stratified_subset(
    X: pd.DataFrame, y: pd.Series, n_per_class: int = 60
) -> tuple[pd.DataFrame, pd.Series]:
    """Deterministic balanced subset for fast end-to-end CI verification."""
    pos_idx = y.index[y == 1][:n_per_class]
    neg_idx = y.index[y == 0][:n_per_class]
    idx = pos_idx.append(neg_idx)
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


def test_canonical_wdbc_clinical_label_contract_and_integrity() -> None:
    cohort = load_canonical_wdbc()
    assert cohort.n_samples == 569
    assert cohort.n_features == 30
    assert cohort.n_malignant == 212
    assert cohort.n_benign == 357
    assert cohort.n_missing == 0
    assert set(cohort.y.unique().tolist()) == {0, 1}
    assert cohort.malignant_prevalence == pytest.approx(212 / 569, rel=1e-6)

    # Biological sanity invariant: malignant tumors must have larger mean radius than benign
    mal_rad = float(cohort.X.loc[cohort.y == 1, "mean radius"].mean())
    ben_rad = float(cohort.X.loc[cohort.y == 0, "mean radius"].mean())
    assert mal_rad > ben_rad * 1.3


def test_multicollinearity_and_asymmetric_tumor_heterogeneity() -> None:
    cohort = load_canonical_wdbc()
    collin = audit_multicollinearity(cohort.X, cluster_distance_threshold=0.30)
    assert collin.condition_number > 100.0
    assert collin.pairs_spearman_ge_90 >= 20
    assert float(collin.vif_df["vif"].iloc[0]) > 1000.0
    assert len(collin.feature_clusters_df) == 30

    hetero = audit_tumor_heterogeneity(cohort.X, cohort.y)
    assert hetero.variance_trace_ratio > 1.5
    assert hetero.median_radius_ratio > 1.2
    assert hetero.malignant_variance_trace > hetero.benign_variance_trace


def test_pca_spectrum_and_manifold_fidelity_audit() -> None:
    cohort = load_canonical_wdbc()
    pca_audit = audit_pca_spectrum(cohort.X)
    assert pca_audit.explained_variance_ratio[0] == pytest.approx(0.4427, abs=1e-3)
    assert pca_audit.n_components_95 == 10
    assert pca_audit.embedding_2d.shape == (569, 2)

    X_sub, _ = _stratified_subset(cohort.X, cohort.y, n_per_class=55)
    man_df, embeds = audit_manifold_geometry(X_sub, umap_neighbors=(5, 15), random_state=42)
    assert set(man_df["method"]) == {"PCA (2D)", "UMAP (k=5)", "UMAP (k=15)", "densMAP (k=15)"}
    assert (man_df["trustworthiness_k15"].between(0.5, 1.0)).all()
    assert (man_df["global_dist_spearman"].between(0.0, 1.0)).all()
    for emb in embeds.values():
        assert emb.shape == (len(X_sub), 2)
        assert np.isfinite(emb).all()


def test_hungarian_alignment_bijection_and_edge_cases() -> None:
    # Even when cluster 0 and cluster 1 both have majority class 0, Hungarian preserves 1-to-1 map
    y_true = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1], dtype=np.int8)
    clusters = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    aligned, mapping = hungarian_align_binary_clusters(y_true, clusters)
    assert set(mapping.values()) == {0, 1}
    assert set(aligned.tolist()) == {0, 1}

    # Multi-cluster (K=3) + noise (-1 preserved)
    y_multi = np.array([0, 0, 1, 1, 1, 0, 1], dtype=np.int8)
    c_multi = np.array([0, 0, 1, 1, 2, 2, -1], dtype=np.int32)
    aligned_m, map_m = hungarian_align_binary_clusters(y_multi, c_multi)
    assert aligned_m[-1] == -1
    assert map_m[0] == 0 and map_m[1] == 1

    # All-noise edge case
    aligned_empty, map_empty = hungarian_align_binary_clusters(
        np.array([0, 1], dtype=np.int8), np.array([-1, -1], dtype=np.int32)
    )
    assert map_empty == {}
    assert aligned_empty.tolist() == [-1, -1]


def test_clustering_geometry_gmm_outperforms_spherical_kmeans() -> None:
    cohort = load_canonical_wdbc()
    res_df, aligned_map = audit_clustering_geometry(cohort.X, cohort.y, random_state=42)
    assert len(res_df) == 4
    assert set(aligned_map.keys()) == set(res_df["method"])

    km = res_df.loc[res_df["method"].str.startswith("K-means")].iloc[0]
    gmm = res_df.loc[res_df["method"].str.startswith("GMM Full-Cov")].iloc[0]
    assert float(gmm["ari"]) > float(km["ari"])
    assert float(gmm["malignant_recall"]) > float(km["malignant_recall"])
    assert int(gmm["missed_malignancies_fn"]) < int(km["missed_malignancies_fn"])


def test_expected_calibration_error_and_nested_cv_pipeline() -> None:
    assert expected_calibration_error(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(
        np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 0.0, 0.0])
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty array"):
        expected_calibration_error(np.array([]), np.array([]))

    specs = build_model_specs(random_state=42)
    assert len(specs) == 5

    cohort = load_canonical_wdbc()
    X_sub, y_sub = _stratified_subset(cohort.X, cohort.y, n_per_class=60)
    bundle = run_nested_cv_benchmark(
        X_sub,
        y_sub,
        outer_splits=2,
        outer_repeats=1,
        inner_splits=2,
        random_state=42,
        n_jobs=1,
    )
    assert len(bundle.summary_df) == 5
    assert len(bundle.calibration_df) == 15
    assert bundle.champion_model in set(bundle.summary_df["model"])
    assert bundle.champion_calibration in {"raw", "sigmoid", "isotonic"}

    # Every OOF prediction must be finite and strictly within [0, 1]
    for cal_dict in bundle.oof_probs_mean.values():
        for probs in cal_dict.values():
            assert probs.shape == (len(y_sub),)
            assert np.isfinite(probs).all()
            assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0

    opt_df = audit_naive_vs_nested_optimism(X_sub, y_sub, bundle, random_state=42)
    assert len(opt_df) == 5
    assert "optimism_bias_delta" in opt_df.columns


def test_cost_sensitive_thresholds_and_decision_curve_identities() -> None:
    assert bayes_optimal_threshold(10.0, 1.0) == pytest.approx(1.0 / 11.0, rel=1e-9)
    assert bayes_optimal_threshold(1.0, 1.0) == pytest.approx(0.5, rel=1e-9)
    with pytest.raises(ValueError, match="strictly positive"):
        bayes_optimal_threshold(0.0, 1.0)

    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0] * 10, dtype=np.int8)
    probs = np.array([0.95, 0.85, 0.65, 0.30, 0.15, 0.45, 0.20, 0.10, 0.05, 0.02] * 10)

    m_def = evaluate_threshold_clinical_metrics(y, probs, threshold=0.50, fn_cost=10.0)
    m_bay = evaluate_threshold_clinical_metrics(y, probs, threshold=1.0 / 11.0, fn_cost=10.0)
    assert m_bay["fn_count"] < m_def["fn_count"]
    assert m_bay["malignant_recall"] > m_def["malignant_recall"]

    sweep = compute_threshold_sweep(y, probs, fn_cost=10.0)
    assert len(sweep) > 50

    policy_df = audit_cost_sensitive_policies(
        y, probs, cost_ratios=(1.0, 10.0), n_splits=2, random_state=42
    )
    assert len(policy_df) == 6
    fn_1 = float(
        policy_df.loc[
            (policy_df["fn_fp_ratio"] == "1:1")
            & (policy_df["policy"] == "Bayes-Optimal (Calibrated)"),
            "fn_mean",
        ].iloc[0]
    )
    fn_10 = float(
        policy_df.loc[
            (policy_df["fn_fp_ratio"] == "10:1")
            & (policy_df["policy"] == "Bayes-Optimal (Calibrated)"),
            "fn_mean",
        ].iloc[0]
    )
    assert fn_10 <= fn_1

    dca = compute_decision_curve_analysis(y, {"ModelA": probs}, thresholds=np.array([0.10, 0.25]))
    # Exact Vickers & Elkin identity for Biopsy All: prev - (1 - prev) * pt/(1 - pt)
    expected_nb_all_10 = 0.5 - 0.5 * (0.10 / 0.90)
    assert float(dca.loc[0, "nb_treat_all"]) == pytest.approx(expected_nb_all_10, rel=1e-6)
    assert float(dca.loc[0, "nb::ModelA"]) > float(dca.loc[0, "nb_treat_all"])


def test_explainability_helpers_and_collinearity_audit() -> None:
    arr_2d = np.ones((4, 3))
    assert _extract_positive_shap(arr_2d).shape == (4, 3)
    assert _extract_positive_shap([arr_2d * 0, arr_2d * 2]).mean() == pytest.approx(2.0)
    assert _extract_positive_shap(np.stack([arr_2d, arr_2d * 3], axis=-1)).mean() == pytest.approx(
        3.0
    )
    with pytest.raises(ValueError, match="Unexpected SHAP array shape"):
        _extract_positive_shap(np.ones((4,)))

    assert _normalize_share(np.array([0.0, 0.0])).tolist() == [0.0, 0.0]
    assert float(_normalize_share(np.array([1.0, 3.0])).sum()) == pytest.approx(100.0)

    cohort = load_canonical_wdbc()
    X_sub, y_sub = _stratified_subset(cohort.X, cohort.y, n_per_class=60)
    collin = audit_multicollinearity(X_sub, cluster_distance_threshold=0.30)
    fake_oof = np.where(y_sub.to_numpy() == 1, 0.75, 0.20)
    fake_oof[0] = 0.36  # ensure borderline malignant sample exists

    exp = run_collinearity_explainability_audit(
        X_sub,
        y_sub,
        collin.feature_clusters_df,
        champion_oof_probs=fake_oof,
        n_splits=2,
        n_perm_repeats=2,
        random_state=42,
    )
    assert len(exp.feature_comparison_df) == 30
    assert exp.oof_shap_linear.shape == (len(y_sub), 30)
    assert exp.oof_shap_tree.shape == (len(y_sub), 30)
    assert np.allclose(np.diag(exp.rank_concordance_df.to_numpy()), 1.0)
    assert int(exp.borderline_patient_meta["true_label"]) == 1
