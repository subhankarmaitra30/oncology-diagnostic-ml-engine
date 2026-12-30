"""Unsupervised manifold fidelity (PCA vs. UMAP vs. densMAP) and 30D clustering geometry audits.

Evaluates:
  1. Full 30-PC PCA spectrum, variance thresholds (90/95/99%), and top biological loadings.
  2. Quantitative manifold distortion trade-offs (local Trustworthiness vs. global pairwise
     distance preservation) across PCA, UMAP (k=5,15,30,50), and density-preserving densMAP.
  3. High-dimensional clustering in 30D standardized space (never on 2D UMAP coordinates!):
     K-means vs. Full-Covariance GMM vs. PCA(95%)+GMM vs. HDBSCAN, evaluated via permutation-
     invariant ARI/NMI, label-free Silhouette, exact Hungarian 1-to-1 alignment, clinical
     Malignant Recall, and 10-seed stability auditing.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd
import umap
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PCASpectrumAudit:
    """Full-rank PCA variance decomposition and top biological feature drivers."""

    explained_variance_ratio: np.ndarray
    cumulative_variance: np.ndarray
    n_components_90: int
    n_components_95: int
    n_components_99: int
    pc1_top_loadings: pd.Series
    pc2_top_loadings: pd.Series
    embedding_2d: np.ndarray


def audit_pca_spectrum(X: pd.DataFrame) -> PCASpectrumAudit:
    """Fit full-rank PCA on standardized features and extract variance thresholds & loadings."""
    X_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    pca_full = PCA(random_state=42)
    X_pca = pca_full.fit_transform(X_scaled)

    evr = pca_full.explained_variance_ratio_
    cum = np.cumsum(evr)

    n_90 = int(np.searchsorted(cum, 0.90) + 1)
    n_95 = int(np.searchsorted(cum, 0.95) + 1)
    n_99 = int(np.searchsorted(cum, 0.99) + 1)

    pc1_loadings = (
        pd.Series(np.abs(pca_full.components_[0]), index=X.columns, name="pc1_abs_loading")
        .sort_values(ascending=False)
        .head(6)
    )
    pc2_loadings = (
        pd.Series(np.abs(pca_full.components_[1]), index=X.columns, name="pc2_abs_loading")
        .sort_values(ascending=False)
        .head(6)
    )

    return PCASpectrumAudit(
        explained_variance_ratio=evr,
        cumulative_variance=cum,
        n_components_90=n_90,
        n_components_95=n_95,
        n_components_99=n_99,
        pc1_top_loadings=pc1_loadings,
        pc2_top_loadings=pc2_loadings,
        embedding_2d=X_pca[:, :2],
    )


def audit_manifold_geometry(
    X: pd.DataFrame,
    umap_neighbors: tuple[int, ...] = (5, 15, 30, 50),
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Benchmark PCA 2D, UMAP (neighbor sweep), and densMAP on local vs. global preservation."""
    X_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    high_d_dists = pdist(X_scaled, metric="euclidean")

    embeddings: dict[str, np.ndarray] = {}

    # 1. Linear PCA 2D baseline
    embeddings["PCA (2D)"] = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)

    umap_extra: dict[str, object] = {}
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        umap_extra["compatibility_layout"] = True

    # 2. UMAP neighborhood sensitivity sweep (deterministic n_jobs=1)
    for k in umap_neighbors:
        reducer = umap.UMAP(
            n_neighbors=k,
            min_dist=0.1,
            n_components=2,
            random_state=random_state,
            n_jobs=1,
            **umap_extra,
        )
        embeddings[f"UMAP (k={k})"] = reducer.fit_transform(X_scaled)

    # 3. Density-preserving UMAP (densMAP, Narayan et al. 2021)
    dens_reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        densmap=True,
        random_state=random_state,
        n_jobs=1,
        **umap_extra,
    )
    embeddings["densMAP (k=15)"] = dens_reducer.fit_transform(X_scaled)

    rows = []
    for name, emb in embeddings.items():
        tw_15 = float(trustworthiness(X_scaled, emb, n_neighbors=15))
        tw_50 = float(trustworthiness(X_scaled, emb, n_neighbors=50))
        low_d_dists = pdist(emb, metric="euclidean")
        global_spearman = float(spearmanr(high_d_dists, low_d_dists).statistic)
        rows.append(
            {
                "method": name,
                "trustworthiness_k15": tw_15,
                "trustworthiness_k50": tw_50,
                "global_dist_spearman": global_spearman,
            }
        )

    metrics_df = pd.DataFrame(rows)
    return metrics_df, embeddings


def hungarian_align_binary_clusters(
    y_true: np.ndarray,
    cluster_labels: np.ndarray,
) -> tuple[np.ndarray, dict[int, int]]:
    """Align non-negative cluster IDs to binary clinical labels without majority-vote collapse.

    For K=2 clusters, solves the exact 1-to-1 linear assignment (Hungarian algorithm) guaranteeing
    a true bijection between cluster IDs and {0, 1}. For K != 2 (e.g., density-based HDBSCAN
    subclusters), maps each non-noise cluster to its empirical majority label while keeping noise
    points as -1 so they are never silently absorbed into a clinical class.
    """
    y_arr = np.asarray(y_true, dtype=np.int8)
    c_arr = np.asarray(cluster_labels, dtype=np.int32)
    unique_clusters = sorted(int(c) for c in np.unique(c_arr) if c >= 0)

    aligned = np.full_like(c_arr, fill_value=-1)
    mapping: dict[int, int] = {}

    if len(unique_clusters) == 0:
        return aligned, mapping

    if len(unique_clusters) == 2:
        cost_matrix = np.zeros((2, 2), dtype=np.int64)
        for row_idx, cid in enumerate(unique_clusters):
            mask = c_arr == cid
            cost_matrix[row_idx, 0] = int(np.sum(y_arr[mask] == 0))
            cost_matrix[row_idx, 1] = int(np.sum(y_arr[mask] == 1))
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        for r, col in zip(row_ind, col_ind, strict=True):
            cid = unique_clusters[int(r)]
            mapping[cid] = int(col)
            aligned[c_arr == cid] = int(col)
    else:
        for cid in unique_clusters:
            mask = c_arr == cid
            pos_rate = float(np.mean(y_arr[mask] == 1))
            assigned = 1 if pos_rate >= 0.5 else 0
            mapping[cid] = assigned
            aligned[mask] = assigned

    return aligned, mapping


def _multi_seed_stability(
    fit_fn,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
) -> float:
    """Measure clustering reproducibility as mean pairwise ARI across 10 independent random seeds."""
    labelings = [fit_fn(s) for s in seeds]
    aris = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            aris.append(float(adjusted_rand_score(labelings[i], labelings[j])))
    return float(np.mean(aris))


def audit_clustering_geometry(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compare spherical, elliptical, denoised, and density-based clustering in high dimensions."""
    X_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    y_arr = y.to_numpy(dtype=np.int8)

    # Denoised 95%-variance PCA subspace for GMM comparison
    pca_95 = PCA(n_components=0.95, random_state=random_state)
    X_pca95 = pca_95.fit_transform(X_scaled)
    n_pcs_95 = X_pca95.shape[1]

    cluster_outputs: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # 1. K-means (30D spherical Voronoi partitions)
    km_labels = KMeans(
        n_clusters=2, init="k-means++", n_init=20, random_state=random_state
    ).fit_predict(X_scaled)
    km_stab = _multi_seed_stability(
        lambda s: KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=s).fit_predict(
            X_scaled
        )
    )
    cluster_outputs["K-means (30D, Spherical)"] = (km_labels, X_scaled, km_stab)

    # 2. Full-Covariance GMM (30D elliptical — captures asymmetric tumor heterogeneity)
    gmm_labels = GaussianMixture(
        n_components=2, covariance_type="full", n_init=10, reg_covar=1e-5, random_state=random_state
    ).fit_predict(X_scaled)
    gmm_stab = _multi_seed_stability(
        lambda s: GaussianMixture(
            n_components=2, covariance_type="full", n_init=10, reg_covar=1e-5, random_state=s
        ).fit_predict(X_scaled)
    )
    cluster_outputs["GMM Full-Cov (30D, Elliptical)"] = (gmm_labels, X_scaled, gmm_stab)

    # 3. PCA(95%) + Full-Covariance GMM (collinearity-denoised subspace)
    gmm_pca_labels = GaussianMixture(
        n_components=2, covariance_type="full", n_init=10, reg_covar=1e-5, random_state=random_state
    ).fit_predict(X_pca95)
    gmm_pca_stab = _multi_seed_stability(
        lambda s: GaussianMixture(
            n_components=2, covariance_type="full", n_init=10, reg_covar=1e-5, random_state=s
        ).fit_predict(X_pca95)
    )
    cluster_outputs[f"PCA({n_pcs_95}D, 95%) + GMM Full-Cov"] = (
        gmm_pca_labels,
        X_pca95,
        gmm_pca_stab,
    )

    # 4. Native scikit-learn HDBSCAN (deterministic density-based clustering with noise detection)
    hdb_labels = HDBSCAN(min_cluster_size=15, min_samples=5, metric="euclidean").fit_predict(
        X_scaled
    )
    cluster_outputs["HDBSCAN (30D, Density + Noise)"] = (hdb_labels, X_scaled, 1.0)

    rows = []
    aligned_labels_map: dict[str, np.ndarray] = {}

    for name, (raw_labels, space_mat, stability_ari) in cluster_outputs.items():
        non_noise = raw_labels >= 0
        n_clusters = len({int(c) for c in raw_labels if c >= 0})
        noise_pct = float(np.mean(~non_noise) * 100.0)

        ari_all = float(adjusted_rand_score(y_arr, raw_labels))
        nmi_all = float(normalized_mutual_info_score(y_arr, raw_labels))

        if n_clusters >= 2 and int(non_noise.sum()) > n_clusters:
            sil = float(silhouette_score(space_mat[non_noise], raw_labels[non_noise]))
        else:
            sil = float("nan")

        aligned, _ = hungarian_align_binary_clusters(y_arr, raw_labels)
        aligned_labels_map[name] = aligned

        if int(non_noise.sum()) > 0:
            acc_clustered = float(accuracy_score(y_arr[non_noise], aligned[non_noise]))
            mal_recall_clustered = float(
                recall_score(y_arr[non_noise], aligned[non_noise], pos_label=1, zero_division=0)
            )
            cm = confusion_matrix(y_arr[non_noise], aligned[non_noise], labels=[0, 1])
            fn_malignant = int(cm[1, 0])
        else:
            acc_clustered = float("nan")
            mal_recall_clustered = float("nan")
            fn_malignant = int(np.sum(y_arr == 1))

        rows.append(
            {
                "method": name,
                "clusters_found": n_clusters,
                "noise_pct": noise_pct,
                "ari": ari_all,
                "nmi": nmi_all,
                "silhouette": sil,
                "aligned_accuracy": acc_clustered,
                "malignant_recall": mal_recall_clustered,
                "missed_malignancies_fn": fn_malignant,
                "seed_stability_ari": stability_ari,
            }
        )

    results_df = pd.DataFrame(rows)
    return results_df, aligned_labels_map
