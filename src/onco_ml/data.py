"""Canonical clinical dataset ingestion, label-contract enforcement, and multicollinearity auditing.

Remaps scikit-learn's inverted WDBC target encoding (raw 0=malignant, 1=benign) into a strict
clinical oncology contract (1=Malignant [Positive], 0=Benign [Negative]), verifies dataset
integrity, quantifies multicollinearity (Pearson/Spearman correlations, exact VIFs, SVD condition
number), constructs hierarchical feature clusters for Stage IV explainability, and measures
asymmetric tumor phenotypic heterogeneity across classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ClinicalDatasetBundle:
    """Validated WDBC diagnostic cohort with canonical clinical target orientation."""

    X: pd.DataFrame
    y: pd.Series
    feature_names: tuple[str, ...]
    n_samples: int
    n_features: int
    n_malignant: int
    n_benign: int
    malignant_prevalence: float
    n_missing: int
    n_exact_duplicates: int


@dataclass(frozen=True)
class MulticollinearityAudit:
    """Forensic quantification of feature collinearity, conditioning, and hierarchical blocks."""

    corr_pearson: pd.DataFrame
    corr_spearman: pd.DataFrame
    vif_df: pd.DataFrame
    condition_number: float
    pairs_spearman_ge_90: int
    pairs_spearman_ge_80: int
    feature_clusters_df: pd.DataFrame
    linkage_matrix: np.ndarray


@dataclass(frozen=True)
class TumorHeterogeneityAudit:
    """Quantifies asymmetric phenotypic dispersion between malignant and benign biopsies in 30D."""

    malignant_variance_trace: float
    benign_variance_trace: float
    variance_trace_ratio: float
    malignant_median_radius_30d: float
    benign_median_radius_30d: float
    median_radius_ratio: float
    malignant_mean_log_eig: float
    benign_mean_log_eig: float


def load_canonical_wdbc() -> ClinicalDatasetBundle:
    """Load WDBC cohort and enforce canonical clinical encoding (1=Malignant, 0=Benign)."""
    raw = load_breast_cancer(as_frame=True)
    target_names = tuple(str(name).lower() for name in raw.target_names)
    if target_names != ("malignant", "benign"):
        raise ValueError(
            f"Unexpected WDBC target_names order {target_names}; expected ('malignant', 'benign')."
        )

    X = raw.data.astype(np.float64).copy()
    # Explicit clinical inversion: 1 = Malignant (positive clinical event), 0 = Benign
    y = pd.Series(
        (raw.target.to_numpy() == 0).astype(np.int8),
        index=X.index,
        name="is_malignant",
    )

    n_missing = int(X.isna().sum().sum()) + int(y.isna().sum())
    if n_missing > 0:
        raise ValueError(f"WDBC integrity gate failed: detected {n_missing} missing values.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("WDBC integrity gate failed: detected non-finite feature values.")

    n_exact_duplicates = int(X.duplicated().sum())
    n_mal = int(y.sum())
    n_ben = int((y == 0).sum())

    return ClinicalDatasetBundle(
        X=X,
        y=y,
        feature_names=tuple(X.columns.tolist()),
        n_samples=len(X),
        n_features=X.shape[1],
        n_malignant=n_mal,
        n_benign=n_ben,
        malignant_prevalence=float(n_mal / len(y)),
        n_missing=n_missing,
        n_exact_duplicates=n_exact_duplicates,
    )


def audit_multicollinearity(
    X: pd.DataFrame,
    cluster_distance_threshold: float = 0.30,
) -> MulticollinearityAudit:
    """Quantify correlation structure, exact VIFs, SVD condition number, and collinearity clusters.

    Uses average-linkage hierarchical clustering on Spearman correlation distance d = 1 - |rho|
    so features with |rho| >= 1 - threshold are grouped into coherent biological modules.
    """
    corr_pearson = X.corr(method="pearson")
    corr_spearman = X.corr(method="spearman")

    # SVD condition number on standardized design matrix
    X_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    singular_vals = np.linalg.svd(X_scaled, compute_uv=False)
    condition_number = float(singular_vals[0] / singular_vals[-1])

    # Exact VIFs via diagonal of inverse Pearson correlation matrix: VIF_j = (R^-1)_jj
    corr_mat = corr_pearson.to_numpy(dtype=np.float64)
    inv_corr = (
        np.linalg.pinv(corr_mat) if np.linalg.cond(corr_mat) > 1e12 else np.linalg.inv(corr_mat)
    )
    vifs = np.diag(inv_corr)
    vif_df = (
        pd.DataFrame({"feature": X.columns, "vif": vifs})
        .sort_values("vif", ascending=False)
        .reset_index(drop=True)
    )

    # Count strongly collinear unique feature pairs (strict upper triangle)
    abs_sp = np.abs(corr_spearman.to_numpy(dtype=np.float64))
    tri_idx = np.triu_indices_from(abs_sp, k=1)
    upper_vals = abs_sp[tri_idx]
    pairs_ge_90 = int(np.sum(upper_vals >= 0.90))
    pairs_ge_80 = int(np.sum(upper_vals >= 0.80))

    # Hierarchical clustering on symmetric Spearman distance matrix d = 1 - |rho|
    dist_mat = np.clip(1.0 - abs_sp, 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    condensed = squareform(dist_mat, checks=True)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=cluster_distance_threshold, criterion="distance")

    feature_clusters_df = (
        pd.DataFrame({"feature": X.columns, "cluster_id": cluster_ids})
        .merge(vif_df, on="feature", how="left")
        .sort_values(["cluster_id", "vif"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return MulticollinearityAudit(
        corr_pearson=corr_pearson,
        corr_spearman=corr_spearman,
        vif_df=vif_df,
        condition_number=condition_number,
        pairs_spearman_ge_90=pairs_ge_90,
        pairs_spearman_ge_80=pairs_ge_80,
        feature_clusters_df=feature_clusters_df,
        linkage_matrix=Z,
    )


def audit_tumor_heterogeneity(X: pd.DataFrame, y: pd.Series) -> TumorHeterogeneityAudit:
    """Measure asymmetric phenotypic variance between malignant and benign cohorts in 30D."""
    X_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    y_arr = y.to_numpy(dtype=np.int8)

    X_mal = X_scaled[y_arr == 1]
    X_ben = X_scaled[y_arr == 0]

    cov_mal = np.cov(X_mal, rowvar=False)
    cov_ben = np.cov(X_ben, rowvar=False)

    trace_mal = float(np.trace(cov_mal))
    trace_ben = float(np.trace(cov_ben))

    eig_mal = np.clip(np.linalg.eigvalsh(cov_mal), 1e-12, None)
    eig_ben = np.clip(np.linalg.eigvalsh(cov_ben), 1e-12, None)

    rad_mal = float(np.median(np.linalg.norm(X_mal - X_mal.mean(axis=0), axis=1)))
    rad_ben = float(np.median(np.linalg.norm(X_ben - X_ben.mean(axis=0), axis=1)))

    return TumorHeterogeneityAudit(
        malignant_variance_trace=trace_mal,
        benign_variance_trace=trace_ben,
        variance_trace_ratio=trace_mal / trace_ben,
        malignant_median_radius_30d=rad_mal,
        benign_median_radius_30d=rad_ben,
        median_radius_ratio=rad_mal / rad_ben,
        malignant_mean_log_eig=float(np.mean(np.log(eig_mal))),
        benign_mean_log_eig=float(np.mean(np.log(eig_ben))),
    )
