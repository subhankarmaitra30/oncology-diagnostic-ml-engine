# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: onco-ml (3.12.3)
#     language: python
#     name: python3
# ---

# # Oncology Diagnostic ML Engine
# ### Leakage-Free Nested Cross-Validation, Cost-Sensitive Clinical Calibration, Collinearity-Aware Explainability & Manifold Geometry Auditing on Breast Cancer Nuclear Morphology
#
# **Author:** Subhankar Maitra | **Environment:** `onco_ml` (Python 3.12, scikit-learn, UMAP/densMAP, SHAP, Ruff, Pytest)<br>
# **Cohort:** Wisconsin Diagnostic Breast Cancer (WDBC) Fine-Needle Aspirate (FNA) Digital Pathology Dataset ($n = 569$ biopsies, $p = 30$ quantitative nuclear morphology biomarkers; canonical clinical target remapped so **`1 = Malignant (Positive)`** and **`0 = Benign (Negative)`**)
#
# ---
#
# ## 1. Scientific Motivation & Methodological Gaps in Naive Biomedical ML
#
# Standard machine learning tutorials on clinical diagnostic datasets frequently report inflated accuracies while committing four severe methodological errors that render models unsafe for translational oncology:
#
# 1. **Inverted Clinical Label & Symmetric Loss Hazards:** Default `scikit-learn` WDBC encoding sets `0 = malignant` and `1 = benign`, causing unconfigured precision/recall calls to optimize for benign detection while treating missed cancers (False Negatives) as equal in cost to unnecessary biopsies (False Positives).
# 2. **Preprocessing Data Leakage & Single-Split Optimism:** Fitting `StandardScaler`, dimensionality reduction, or hyperparameter tuning across the full cohort leaks test-set distribution statistics and overstates generalization performance.
# 3. **Collinearity Suppression in Naive Explainability:** Nuclear geometry biomarkers (`radius`, `perimeter`, `area`, `concavity`, `concave points`) exhibit extreme multicollinearity ($|\rho| > 0.90$). Greedy single-tree Gini Importance (MDI) concentrates weight onto one arbitrary proxy while zeroing out biologically equivalent hallmarks of malignancy.
# 4. **Manifold Distortion & Geometric Clustering Fallacies:** Treating UMAP as a clustering algorithm or relying solely on spherical K-means ignores asymmetric tumor phenotypic heterogeneity and non-linear neighborhood distortions.
#
# ## 2. Four-Stage Production Research Architecture
#
# This repository resolves each failure mode through modular, Ruff-linted, Pytest-verified Python packages (`src/onco_ml/`):
# * **Stage I — Multicollinearity, Manifold & Clustering Geometry Audit (`data.py`, `manifold.py`):** Explicit clinical label-inversion contract (`1 = Malignant`), correlation/VIF structure audit, full 30-PC scree & loadings analysis, **PCA vs. UMAP vs. densMAP** trustworthiness benchmarking, and high-dimensional **K-means vs. Full-Covariance GMM vs. HDBSCAN** evaluation (ARI, NMI, Silhouette, Hungarian alignment).
# * **Stage II — Leakage-Free Nested CV & Probability Calibration (`modeling.py`):** Strictly isolated `Pipeline` inside Repeated Nested Stratified Cross-Validation across five distinct model families (Pruned Decision Tree, L2 Logistic Regression, RBF-SVM, Random Forest, HistGradientBoosting), audited via ROC-AUC, PR-AUC, Brier Score, Expected Calibration Error (ECE), and Platt/Isotonic probability calibration.
# * **Stage III — Cost-Sensitive Threshold Optimization & Clinical Decision Curve Analysis (`decision.py`):** Asymmetric oncology utility modeling ($C_{\text{FN}} : C_{\text{FP}}$ sensitivity sweeps) and Vickers & Elkin **Decision Curve Analysis (Net Benefit)** quantifying clinical utility across risk thresholds.
# * **Stage IV — Collinearity-Aware Explainability Audit (`explain.py`):** Head-to-head forensic audit contrasting Naive Tree Gini MDI against **Out-of-Fold Permutation Importance**, **Hierarchical Cluster-Grouped Permutation Importance**, and **SHAP** attributions.

# ---
# ## Stage I: Clinical Label Contract, Multicollinearity Audit & Unsupervised Geometry
#
# ### Methodological Foundations
# Before training any supervised classifier, a disciplined biomedical ML workflow audits the exact geometric and statistical properties of the feature space:
#
# 1. **Clinical Label Inversion Gate:** `load_canonical_wdbc()` asserts raw `target_names == ('malignant', 'benign')` and remaps labels to **`1 = Malignant (Positive)`** and **`0 = Benign (Negative)`**, guaranteeing that all downstream sensitivity/recall, precision, and attribution metrics align with clinical oncology risk.
# 2. **Multicollinearity & Ill-Conditioning Audit:** Computes exact Variance Inflation Factors ($\text{VIF}_j = (R^{-1})_{jj}$), SVD condition number ($\kappa = \sigma_{\max} / \sigma_{\min}$), and average-linkage hierarchical feature clusters on Spearman distance ($d = 1 - |\rho|$). These biological clusters later power Stage IV's **Cluster-Grouped Permutation Importance**.
# 3. **Tumor Phenotypic Heterogeneity & Manifold Fidelity:** Quantifies asymmetric dispersion between malignant and benign biopsies in 30D standardized space, then benchmarks **PCA (2D)**, **UMAP ($k \in \{5, 15, 30, 50\}$)**, and MIT's density-preserving **densMAP ($k=15$)** on both **Local Trustworthiness** and **Global Distance Preservation** (Spearman $r$ of pairwise distances).
# 4. **High-Dimensional Clustering Geometry Audit (Strictly in 30D / PCA-95% Space):** Contrasts spherical **K-means**, elliptical **Full-Covariance GMM**, denoised **PCA(95%) + GMM**, and density-based **HDBSCAN** using permutation-invariant **ARI/NMI**, label-free **Silhouette**, **10-seed stability**, and exact **Hungarian 1-to-1 aligned Malignant Recall**.

# +
from pathlib import Path
import pandas as pd

from onco_ml.data import (
    audit_multicollinearity,
    audit_tumor_heterogeneity,
    load_canonical_wdbc,
)

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Canonical WDBC cohort with fail-fast integrity & clinical label contract (1 = Malignant)
cohort = load_canonical_wdbc()
print("=== STAGE I-A: CLINICAL COHORT & LABEL CONTRACT AUDIT ===")
print(f"  Samples x Biomarkers      : {cohort.n_samples} x {cohort.n_features}")
print(f"  Malignant (Positive = 1)  : {cohort.n_malignant} ({cohort.malignant_prevalence * 100:.2f}%)")
print(f"  Benign    (Negative = 0)  : {cohort.n_benign} ({(1 - cohort.malignant_prevalence) * 100:.2f}%)")
print(f"  Missing / Exact Dups      : {cohort.n_missing} / {cohort.n_exact_duplicates}")

# 2. Multicollinearity, VIF & Hierarchical Biomarker Modules
collin = audit_multicollinearity(cohort.X, cluster_distance_threshold=0.30)
n_clusters_feat = collin.feature_clusters_df["cluster_id"].nunique()
print("\n=== STAGE I-B: MULTICOLLINEARITY & ILL-CONDITIONING AUDIT ===")
print(f"  SVD Condition Number (30D): {collin.condition_number:,.2f}")
print(f"  Pairs with |Spearman|>=0.9: {collin.pairs_spearman_ge_90}")
print(f"  Pairs with |Spearman|>=0.8: {collin.pairs_spearman_ge_80}")
print(f"  Biomarkers with VIF >= 10 : {int((collin.vif_df['vif'] >= 10.0).sum())} / {cohort.n_features}")
print(f"  Biomarkers with VIF >= 100: {int((collin.vif_df['vif'] >= 100.0).sum())} / {cohort.n_features}")
print(f"  Hierarchical Feature Modules (d<=0.30): {n_clusters_feat}")

# 3. Asymmetric Tumor Phenotypic Heterogeneity (30D Standardized Space)
hetero = audit_tumor_heterogeneity(cohort.X, cohort.y)
print("\n=== STAGE I-C: ASYMMETRIC TUMOR PHENOTYPIC HETEROGENEITY (30D) ===")
print(f"  Malignant Variance Trace  : {hetero.malignant_variance_trace:.2f}")
print(f"  Benign Variance Trace     : {hetero.benign_variance_trace:.2f}")
print(f"  Heterogeneity Trace Ratio : {hetero.variance_trace_ratio:.2f}x wider in Malignant")
print(
    f"  Median 30D Radius         : Malignant={hetero.malignant_median_radius_30d:.2f} vs. "
    f"Benign={hetero.benign_median_radius_30d:.2f} ({hetero.median_radius_ratio:.2f}x)"
)

print("\nTop-10 Most Severely Collinear Biomarkers (Exact VIF):")
display(collin.vif_df.head(10).round(2))

# +
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0]})

# Panel A: Hierarchically Ordered Spearman Correlation Matrix (30 Nuclear Biomarkers)
leaf_order = leaves_list(collin.linkage_matrix)
ordered_names = [cohort.feature_names[i] for i in leaf_order]
corr_ord = collin.corr_spearman.loc[ordered_names, ordered_names]

sns.heatmap(
    corr_ord,
    cmap="RdBu_r",
    vmin=-1.0,
    vmax=1.0,
    center=0.0,
    square=True,
    cbar_kws={"shrink": 0.78, "label": "Spearman Rank Correlation (ρ)"},
    xticklabels=True,
    yticklabels=True,
    ax=axes[0],
)
axes[0].set_title(
    "A. Hierarchically Clustered Spearman Correlation (30 Biomarkers)",
    fontweight="bold",
    loc="left",
    pad=10,
)
axes[0].tick_params(axis="x", labelsize=6.8, rotation=90)
axes[0].tick_params(axis="y", labelsize=6.8, rotation=0)

# Panel B: Top-12 Variance Inflation Factors (Log Scale) + Heterogeneity Audit Callout
top_vif = collin.vif_df.head(12).iloc[::-1]
bar_colors = ["#C44E52" if v >= 100.0 else "#DD8452" for v in top_vif["vif"]]

axes[1].barh(top_vif["feature"], top_vif["vif"], color=bar_colors, height=0.72)
axes[1].set_xscale("log")
axes[1].axvline(10.0, color="#444444", linestyle="--", lw=1.0, label="VIF = 10 (Severe)")
axes[1].axvline(100.0, color="#9B1B30", linestyle=":", lw=1.2, label="VIF = 100 (Extreme)")

for idx, (_, row) in enumerate(top_vif.iterrows()):
    axes[1].text(row["vif"] * 1.15, idx, f"{row['vif']:,.0f}", va="center", fontsize=8.0, fontweight="bold")

axes[1].set_title("B. Extreme Collinearity: Top-12 Biomarker VIFs (Log Scale)", fontweight="bold", loc="left", pad=10)
axes[1].set_xlabel("Variance Inflation Factor — Exact (R⁻¹)jj (Log Scale)")
axes[1].set_xlim(1, top_vif["vif"].max() * 5.0)
axes[1].grid(axis="y", visible=False)
axes[1].legend(loc="lower right", frameon=True, fontsize=8.4)

callout_box = (
    f"Geometric & Conditioning Summary:\n"
    f"• SVD Condition Number κ = {collin.condition_number:,.1f}\n"
    f"• Pairs |ρ| ≥ 0.90: {collin.pairs_spearman_ge_90} (|ρ| ≥ 0.80: {collin.pairs_spearman_ge_80})\n"
    f"• Feature Modules (d ≤ 0.30): {collin.feature_clusters_df['cluster_id'].nunique()}\n"
    f"• Tumor Heterogeneity (30D Trace):\n"
    f"   Malignant = {hetero.malignant_variance_trace:.1f} vs. Benign = {hetero.benign_variance_trace:.1f} "
    f"({hetero.variance_trace_ratio:.2f}x)"
)
axes[1].text(
    0.97,
    0.26,
    callout_box,
    transform=axes[1].transAxes,
    ha="right",
    va="bottom",
    fontsize=8.0,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
)

fig.suptitle(
    "Stage I Forensic Data Audit: Multicollinearity Blocks, Extreme VIFs & Asymmetric Tumor Heterogeneity",
    fontsize=13,
    fontweight="bold",
    y=1.01,
)
sns.despine(ax=axes[1])
plt.tight_layout()

fig1_path = FIG_DIR / "fig01_multicollinearity_and_heterogeneity.png"
fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig1_path.relative_to(REPO_ROOT)}")

# +
from onco_ml.manifold import (
    audit_clustering_geometry,
    audit_manifold_geometry,
    audit_pca_spectrum,
)

# 1. Full 30-PC PCA Spectrum & Top Biological Loadings
pca_audit = audit_pca_spectrum(cohort.X)
print("=== STAGE I-D: FULL 30-PC SPECTRUM & BIOLOGICAL LOADINGS ===")
print(f"  PC1 / PC2 / PC3 Variance  : {pca_audit.explained_variance_ratio[0]*100:.2f}% / "
      f"{pca_audit.explained_variance_ratio[1]*100:.2f}% / {pca_audit.explained_variance_ratio[2]*100:.2f}%")
print(f"  PCs for 90% / 95% / 99%   : {pca_audit.n_components_90} / {pca_audit.n_components_95} / {pca_audit.n_components_99} (of 30)")
print("  Top-5 PC1 Biological Drivers:")
for feat, val in pca_audit.pc1_top_loadings.head(5).items():
    print(f"    - {feat:<26}: |loading| = {val:.3f}")

# 2. Manifold Fidelity Audit (PCA vs. UMAP k-sweep vs. densMAP)
manifold_df, embeddings = audit_manifold_geometry(cohort.X, umap_neighbors=(5, 15, 30, 50), random_state=42)
print("\n=== STAGE I-E: MANIFOLD FIDELITY AUDIT (LOCAL TRUSTWORTHINESS vs. GLOBAL GEOMETRY) ===")
display(manifold_df.round(4))

# 3. High-Dimensional Clustering Geometry Audit (Strictly in 30D / PCA-95% Space)
clustering_df, aligned_clusters = audit_clustering_geometry(cohort.X, cohort.y, random_state=42)
print("\n=== STAGE I-F: HIGH-DIMENSIONAL CLUSTERING GEOMETRY AUDIT (30D SPACE) ===")
display(clustering_df.round(4))

# +
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Ellipse


def _draw_cov_ellipse(ax, pts, color, n_std=2.0):
    """Plot 2-sigma (~95% confidence) covariance ellipse to visualize class phenotypic spread."""
    mean = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(eigvals, 0.0))
    ell = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=1.8,
        linestyle="--",
        alpha=0.9,
    )
    ax.add_patch(ell)


sns.set_theme(style="whitegrid", context="paper", font_scale=1.06)
fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4), dpi=300)
y_arr = cohort.y.to_numpy()

# Panel A: PCA 2D with 95% Covariance Ellipses (Visualizing Asymmetric Tumor Heterogeneity)
pca_2d = embeddings["PCA (2D)"]
for cls_val, lbl, col, mk in [
    (0, "Benign (0)", "#3274A1", "^"),
    (1, "Malignant (1)", "#C44E52", "o"),
]:
    pts = pca_2d[y_arr == cls_val]
    axes[0, 0].scatter(
        pts[:, 0],
        pts[:, 1],
        c=col,
        marker=mk,
        s=24,
        alpha=0.68,
        edgecolors="white",
        linewidth=0.3,
        label=lbl,
    )
    _draw_cov_ellipse(axes[0, 0], pts, color=col, n_std=2.0)

axes[0, 0].set_title(
    f"A. Linear PCA (2D) + 2σ Ellipses ({hetero.variance_trace_ratio:.2f}x Malignant Spread)",
    fontweight="bold",
    loc="left",
    pad=8,
)
axes[0, 0].set_xlabel(f"PC1 ({pca_audit.explained_variance_ratio[0] * 100:.1f}% Variance)")
axes[0, 0].set_ylabel(f"PC2 ({pca_audit.explained_variance_ratio[1] * 100:.1f}% Variance)")
axes[0, 0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)

# Panel B: densMAP 2D (Density-Preserving Manifold, Narayan et al. 2021)
dens_2d = embeddings["densMAP (k=15)"]
for cls_val, lbl, col, mk in [
    (0, "Benign (0)", "#3274A1", "^"),
    (1, "Malignant (1)", "#C44E52", "o"),
]:
    pts = dens_2d[y_arr == cls_val]
    axes[0, 1].scatter(
        pts[:, 0],
        pts[:, 1],
        c=col,
        marker=mk,
        s=24,
        alpha=0.72,
        edgecolors="white",
        linewidth=0.3,
        label=lbl,
    )

dens_row = manifold_df.loc[manifold_df["method"] == "densMAP (k=15)"].iloc[0]
axes[0, 1].set_title(
    "B. densMAP (k=15): Density-Preserving Non-Linear Manifold",
    fontweight="bold",
    loc="left",
    pad=8,
)
axes[0, 1].set_xlabel("densMAP Dimension 1 (Coordinates Unitless)")
axes[0, 1].set_ylabel("densMAP Dimension 2 (Coordinates Unitless)")
axes[0, 1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)
axes[0, 1].text(
    0.03,
    0.04,
    f"Local Trustworthiness (k=15): {dens_row['trustworthiness_k15']:.3f}\n"
    f"Global Distance Spearman r: {dens_row['global_dist_spearman']:.3f}",
    transform=axes[0, 1].transAxes,
    ha="left",
    va="bottom",
    fontsize=8.3,
    bbox=dict(
        boxstyle="round,pad=0.4",
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        alpha=0.95,
    ),
)

# Panel C: Manifold Fidelity Trade-Off (Moved legend to upper headroom so bars aren't covered)
manifold_plot_df = manifold_df.reset_index(drop=True)
x_m = np.arange(len(manifold_plot_df))
w = 0.36
axes[1, 0].bar(
    x_m - w / 2,
    manifold_plot_df["trustworthiness_k15"],
    width=w,
    color="#4C72B0",
    label="Local Trustworthiness (k=15)",
)
axes[1, 0].bar(
    x_m + w / 2,
    manifold_plot_df["global_dist_spearman"],
    width=w,
    color="#DD8452",
    label="Global Distance Preservation (Spearman r)",
)
for i, row in manifold_plot_df.iterrows():
    axes[1, 0].text(
        i - w / 2,
        row["trustworthiness_k15"] + 0.012,
        f"{row['trustworthiness_k15']:.2f}",
        ha="center",
        va="bottom",
        fontsize=7.6,
    )
    axes[1, 0].text(
        i + w / 2,
        row["global_dist_spearman"] + 0.012,
        f"{row['global_dist_spearman']:.2f}",
        ha="center",
        va="bottom",
        fontsize=7.6,
    )

axes[1, 0].set_title(
    "C. Manifold Distortion Audit: Local Fidelity vs. Global Geometry",
    fontweight="bold",
    loc="left",
    pad=8,
)
axes[1, 0].set_xticks(x_m)
axes[1, 0].set_xticklabels(manifold_plot_df["method"], rotation=20, ha="right", fontsize=8.5)
axes[1, 0].set_ylabel("Metric Score (Higher = Better Preservation)")
axes[1, 0].set_ylim(0.0, 1.18)
axes[1, 0].grid(axis="x", visible=False)
axes[1, 0].legend(
    loc="upper right",
    ncol=2,
    frameon=True,
    facecolor="white",
    framealpha=0.96,
    fontsize=7.8,
)

# Panel D: High-Dimensional Clustering Geometry Audit (ARI, NMI, Hungarian Malignant Recall)
cluster_plot_df = clustering_df.reset_index(drop=True)
y_c = np.arange(len(cluster_plot_df))
h = 0.25

ari_vals = cluster_plot_df["ari"].fillna(0.0)
nmi_vals = cluster_plot_df["nmi"].fillna(0.0)
recall_vals = cluster_plot_df["malignant_recall"].fillna(0.0)

axes[1, 1].barh(
    y_c + h,
    ari_vals,
    height=h,
    color="#4C72B0",
    label="Adjusted Rand Index (ARI)",
)
axes[1, 1].barh(
    y_c,
    nmi_vals,
    height=h,
    color="#55A868",
    label="Normalized Mutual Info (NMI)",
)
axes[1, 1].barh(
    y_c - h,
    recall_vals,
    height=h,
    color="#C44E52",
    label="Aligned Malignant Recall (Sensitivity)",
)

for i, row in cluster_plot_df.iterrows():
    ari_v = float(row["ari"]) if np.isfinite(row["ari"]) else 0.0
    nmi_v = float(row["nmi"]) if np.isfinite(row["nmi"]) else 0.0
    axes[1, 1].text(max(ari_v, 0.0) + 0.015, i + h, f"{ari_v:.2f}", va="center", fontsize=7.6)
    axes[1, 1].text(max(nmi_v, 0.0) + 0.015, i, f"{nmi_v:.2f}", va="center", fontsize=7.6)

    is_degenerate_hdbscan = (
        np.isnan(row["malignant_recall"])
        or row.get("noise_pct", 0.0) >= 99.9
        or row.get("n_clusters_found", 1) == 0
    )
    if is_degenerate_hdbscan:
        axes[1, 1].text(
            0.018,
            i - h,
            "0 clusters (100% noise — 30D Curse of Dim.)",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#8B1A1A",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="#FFF3CD",
                edgecolor="#E0A800",
                linewidth=0.8,
                alpha=0.95,
            ),
        )
    else:
        fn_count = int(row["missed_malignancies_fn"])
        fn_txt = f"{row['malignant_recall']:.2f} (FN={fn_count})"
        if row.get("noise_pct", 0.0) > 0:
            fn_txt += f", {row['noise_pct']:.0f}% noise"
        axes[1, 1].text(
            row["malignant_recall"] + 0.015,
            i - h,
            fn_txt,
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#8B1A1A",
        )

axes[1, 1].set_title(
    "D. 30D Clustering Geometry Audit (Never Clustered on 2D UMAP)",
    fontweight="bold",
    loc="left",
    pad=8,
)
axes[1, 1].set_yticks(y_c)
axes[1, 1].set_yticklabels(cluster_plot_df["method"], fontsize=8.6)
axes[1, 1].set_xlabel("Score (0 to 1)")
axes[1, 1].set_xlim(0.0, 1.38)
axes[1, 1].set_ylim(-0.65, len(cluster_plot_df) - 0.30)
axes[1, 1].grid(axis="y", visible=False)
# Placed in the natural upper-right whitespace beside HDBSCAN (0.00 to ~0.62) -> zero overlap!
axes[1, 1].legend(
    loc="upper right",
    bbox_to_anchor=(0.99, 0.99),
    frameon=True,
    facecolor="white",
    edgecolor="#CCCCCC",
    framealpha=0.96,
    fontsize=7.9,
)

fig.suptitle(
    "Stage I Unsupervised Geometry Audit: PCA vs. UMAP/densMAP Fidelity & 30D Clustering Benchmarks",
    fontsize=13.2,
    fontweight="bold",
    y=1.01,
)
sns.despine(fig=fig)
plt.tight_layout()

fig2_path = FIG_DIR / "fig02_manifold_and_clustering_audit.png"
fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig2_path.relative_to(REPO_ROOT)}")

# -

# ### Stage I Engineering & Biological Synthesis
# * **Severe Multicollinearity Demands Regularization & Grouped Explainability:** The 30 nuclear morphology features collapse into a handful of tightly coupled biological blocks (yielding extreme VIFs $> 1000$ and a high SVD condition number), explaining why unregularized linear weights oscillate and why naive single-tree Gini importances suppress biologically valid collinear hallmarks.
# * **Asymmetric Tumor Phenotypic Heterogeneity Breaks Spherical Assumptions:** Malignant biopsies occupy a substantially larger covariance volume in standardized 30D space than benign biopsies. Full-covariance elliptical models (`GMM`) naturally accommodate this biological asymmetry, whereas spherical `K-means` induces a linear Voronoi boundary that systematically misclassifies borderline malignancies (False Negatives).
# * **Refuting Visual UMAP Myths Quantitatively:** Panel C demonstrates the fundamental **Local vs. Global Manifold Trade-off**: small-neighborhood `UMAP (k=5)` inflates local neighborhood fragmentation at the expense of global pairwise distance fidelity, whereas linear **PCA** retains the highest global metric fidelity and **densMAP** balances high local trustworthiness with explicit preservation of malignant vs. benign density dispersion.

# ---
# ## Stage II: Leakage-Free Repeated Nested Stratified CV & Probability Calibration
#
# ### Eliminating Single-Split Optimism & Uncalibrated Risk Estimates
# Standard single `train_test_split` evaluations on $n = 569$ clinical cohorts suffer from high split variance ($\approx 42$ malignant test cases per 20% split), while tuning hyperparameters or fitting `StandardScaler` outside cross-validation introduces **data leakage**. Moreover, translational oncology requires **well-calibrated posterior probabilities** $P(\text{Malignant} \mid \mathbf{x})$—not merely high rank-ordering (ROC-AUC)—because clinical decision thresholds depend directly on predicted risk.
#
# `onco_ml.modeling` therefore enforces a strict two-level evaluation contract:
# 1. **Repeated Nested Stratified Cross-Validation ($5 \text{ outer folds} \times 3 \text{ repeats} = 15$ unseen test evaluations; $5$-fold inner `GridSearchCV`):** Five distinct inductive biases (**Cost-Complexity Pruned Decision Tree**, **L2 Logistic Regression**, **RBF-SVM**, **Random Forest**, and **HistGradientBoosting**) are scaled, tuned, and refit exclusively inside each outer training partition.
# 2. **Post-Hoc Probability Calibration Audit (Raw vs. Platt Sigmoid vs. Isotonic):** Inside every outer fold, each tuned pipeline is evaluated uncalibrated and after internal 5-fold Platt Sigmoid and Isotonic calibration using proper scoring rules (**Brier Score**, **Log Loss**) and **Expected Calibration Error (ECE)**.
# 3. **Checkpoint Persistence:** Strictly out-of-fold probabilities are persisted locally to `data/processed/stage2_nested_cv_artifacts.joblib` (gitignored) to guarantee leakage-free downstream Stage III Decision Curve Analysis.

# +
import time
import joblib
import pandas as pd

from onco_ml.modeling import (
    audit_naive_vs_nested_optimism,
    run_nested_cv_benchmark,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
nested_bundle = run_nested_cv_benchmark(
    cohort.X,
    cohort.y,
    outer_splits=5,
    outer_repeats=3,
    inner_splits=5,
    random_state=42,
    n_jobs=4,
)
elapsed_sec = time.perf_counter() - t0

# Persist leak-free OOF artifacts locally for checkpoint-resumable Stage III & IV
artifact_path = PROCESSED_DIR / "stage2_nested_cv_artifacts.joblib"
joblib.dump(nested_bundle, artifact_path, compress=3)

print(f"=== STAGE II-A: REPEATED NESTED STRATIFIED CV COMPLETE ({elapsed_sec:.1f}s) ===")
print(f"  Outer evaluations / model : 15 folds (5 splits x 3 repeats)")
print(f"  Champion (Lowest Brier)   : {nested_bundle.champion_model} [{nested_bundle.champion_calibration}]")
print(f"  Saved OOF artifact        : {artifact_path.relative_to(REPO_ROOT)}")

print("\nBest-Calibrated Nested CV Summary per Model Family (Mean +/- SD across 15 Outer Folds):")
display_cols = [
    "model",
    "calibration",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "malignant_recall_mean",
    "specificity_mean",
    "brier_score_mean",
    "log_loss_mean",
    "ece_10bin_mean",
]
display(nested_bundle.summary_df[display_cols].round(4))

print("\n=== STAGE II-B: CALIBRATION BIAS-VARIANCE AUDIT (RAW vs. SIGMOID vs. ISOTONIC) ===")
cal_pivot = nested_bundle.calibration_df.pivot(
    index="model", columns="calibration", values=["brier_score_mean", "ece_10bin_mean", "log_loss_mean"]
)
display(cal_pivot.round(4))

print("\n=== STAGE II-C: LEAKY SINGLE-CV OPTIMISM vs. STRICT NESTED CV ===")
optimism_df = audit_naive_vs_nested_optimism(cohort.X, cohort.y, nested_bundle, random_state=42)
display(optimism_df.round(4))

# +
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=300)
y_arr = cohort.y.to_numpy()

# Canonical model ordering by ROC-AUC
model_order = nested_bundle.summary_df["model"].tolist()
palette = {
    "L2 Logistic Regression": "#3274A1",
    "RBF-SVM": "#E1812C",
    "HistGradientBoosting": "#3B923B",
    "Random Forest": "#8C564B",
    "Pruned Decision Tree": "#C44E52",
}

# Panel A: Outer Nested CV Discrimination & Clinical Sensitivity (Mean +/- 1 SD across 15 folds)
y_pos = np.arange(len(model_order))
h = 0.25
sum_idx = nested_bundle.summary_df.set_index("model").loc[model_order]

axes[0, 0].barh(
    y_pos + h,
    sum_idx["roc_auc_mean"],
    xerr=sum_idx["roc_auc_std"],
    height=h,
    color="#3274A1",
    capsize=2.5,
    label="ROC-AUC",
)
axes[0, 0].barh(
    y_pos,
    sum_idx["pr_auc_mean"],
    xerr=sum_idx["pr_auc_std"],
    height=h,
    color="#55A868",
    capsize=2.5,
    label="PR-AUC (Malignant)",
)
axes[0, 0].barh(
    y_pos - h,
    sum_idx["malignant_recall_mean"],
    xerr=sum_idx["malignant_recall_std"],
    height=h,
    color="#C44E52",
    capsize=2.5,
    label="Malignant Recall (@0.50)",
)

for i, m in enumerate(model_order):
    r = sum_idx.loc[m]
    axes[0, 0].text(r["roc_auc_mean"] + r["roc_auc_std"] + 0.005, i + h, f"{r['roc_auc_mean']:.3f}", va="center", fontsize=7.6)
    axes[0, 0].text(r["pr_auc_mean"] + r["pr_auc_std"] + 0.005, i, f"{r['pr_auc_mean']:.3f}", va="center", fontsize=7.6)
    axes[0, 0].text(r["malignant_recall_mean"] + r["malignant_recall_std"] + 0.005, i - h, f"{r['malignant_recall_mean']:.3f}", va="center", fontsize=7.6, fontweight="bold", color="#8B1A1A")

axes[0, 0].set_title("A. Leakage-Free Nested CV Performance (15 Outer Folds)", fontweight="bold", loc="left", pad=8)
axes[0, 0].set_yticks(y_pos)
axes[0, 0].set_yticklabels(model_order, fontsize=8.8)
axes[0, 0].set_xlabel("Outer-Fold Score (Mean ± 1 SD)")
axes[0, 0].set_xlim(0.75, 1.045)
axes[0, 0].set_ylim(-1.05, len(model_order) - 0.35)
axes[0, 0].grid(axis="y", visible=False)
axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8.2)

# Panel B: Calibration Proper Scoring Audit (Brier Score: Raw vs. Platt Sigmoid vs. Isotonic)
x_b = np.arange(len(model_order))
w = 0.26
cal_piv = nested_bundle.calibration_df.pivot(index="model", columns="calibration", values="brier_score_mean").loc[model_order]
cal_std = nested_bundle.calibration_df.pivot(index="model", columns="calibration", values="brier_score_std").loc[model_order]

axes[0, 1].bar(x_b - w, cal_piv["raw"], yerr=cal_std["raw"], width=w, color="#DD8452", capsize=2.5, label="Raw (Uncalibrated)")
axes[0, 1].bar(x_b, cal_piv["sigmoid"], yerr=cal_std["sigmoid"], width=w, color="#3274A1", capsize=2.5, label="Platt Sigmoid (CV)")
axes[0, 1].bar(x_b + w, cal_piv["isotonic"], yerr=cal_std["isotonic"], width=w, color="#9467BD", capsize=2.5, label="Isotonic (CV)")

for i, m in enumerate(model_order):
    axes[0, 1].text(i - w, cal_piv.loc[m, "raw"] + cal_std.loc[m, "raw"] + 0.002, f"{cal_piv.loc[m, 'raw']:.3f}", ha="center", va="bottom", fontsize=7.2)
    axes[0, 1].text(i, cal_piv.loc[m, "sigmoid"] + cal_std.loc[m, "sigmoid"] + 0.002, f"{cal_piv.loc[m, 'sigmoid']:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[0, 1].text(i + w, cal_piv.loc[m, "isotonic"] + cal_std.loc[m, "isotonic"] + 0.002, f"{cal_piv.loc[m, 'isotonic']:.3f}", ha="center", va="bottom", fontsize=7.2)

axes[0, 1].set_title("B. Calibration Audit: Outer-Fold Brier Score (Lower = Better)", fontweight="bold", loc="left", pad=8)
axes[0, 1].set_xticks(x_b)
axes[0, 1].set_xticklabels(model_order, rotation=18, ha="right", fontsize=8.4)
axes[0, 1].set_ylabel("Brier Score (Mean ± 1 SD)")
axes[0, 1].set_ylim(0.0, float((cal_piv + cal_std).max().max()) * 1.24)
axes[0, 1].grid(axis="x", visible=False)
axes[0, 1].legend(loc="upper left", frameon=True, fontsize=8.2)

# Panel C: Out-of-Fold Precision-Recall Curves (Clinical High-Sensitivity Zone Highlighted)
for m in model_order:
    best_cal = str(sum_idx.loc[m, "calibration"])
    probs = nested_bundle.oof_probs_mean[m][best_cal]
    prec, rec, _ = precision_recall_curve(y_arr, probs)
    ap = sum_idx.loc[m, "pr_auc_mean"]
    lw = 2.4 if m == nested_bundle.champion_model else 1.6
    axes[1, 0].plot(rec, prec, color=palette.get(m, "#555555"), lw=lw, label=f"{m} (PR-AUC={ap:.3f})")

axes[1, 0].axvspan(0.95, 1.005, color="#FADBD8", alpha=0.35, label="Clinical Safety Zone (Recall ≥ 0.95)")
axes[1, 0].axhline(cohort.malignant_prevalence, color="#777777", linestyle=":", lw=1.0, label=f"No-Skill Prevalence ({cohort.malignant_prevalence:.2f})")
axes[1, 0].set_title("C. Out-of-Fold Precision-Recall Curves (Malignant = 1)", fontweight="bold", loc="left", pad=8)
axes[1, 0].set_xlabel("Malignant Recall (Sensitivity)")
axes[1, 0].set_ylabel("Malignant Precision (PPV)")
axes[1, 0].set_xlim(0.45, 1.01)
axes[1, 0].set_ylim(0.30, 1.02)
axes[1, 0].legend(loc="lower left", frameon=True, fontsize=7.8)

# Panel D: Reliability Diagram (Calibration Curves on Averaged OOF Probabilities)
axes[1, 1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")

rel_specs = [
    (nested_bundle.champion_model, nested_bundle.champion_calibration, f"Champion: {nested_bundle.champion_model} ({nested_bundle.champion_calibration})", "#3274A1", "o", 2.3),
    ("HistGradientBoosting", "raw", "HistGradientBoosting (raw)", "#DD8452", "s", 1.7),
    ("HistGradientBoosting", "sigmoid", "HistGradientBoosting (sigmoid)", "#3B923B", "^", 1.7),
    ("Pruned Decision Tree", "raw", "Pruned Decision Tree (raw)", "#C44E52", "D", 1.5),
]
# Avoid duplicate entry if champion is already HistGradientBoosting raw/sigmoid
seen_pairs = set()
for m, c, lbl, col, mk, lw in rel_specs:
    if (m, c) in seen_pairs:
        continue
    seen_pairs.add((m, c))
    probs = nested_bundle.oof_probs_mean[m][c]
    frac_pos, mean_pred = calibration_curve(y_arr, probs, n_bins=8, strategy="quantile")
    ece_val = nested_bundle.calibration_df.loc[
        (nested_bundle.calibration_df["model"] == m) & (nested_bundle.calibration_df["calibration"] == c),
        "ece_10bin_mean",
    ].iloc[0]
    axes[1, 1].plot(mean_pred, frac_pos, marker=mk, color=col, lw=lw, markersize=5.5, label=f"{lbl} (ECE={ece_val:.3f})")

axes[1, 1].set_title("D. Reliability Diagram (Quantile-Binned OOF Calibration)", fontweight="bold", loc="left", pad=8)
axes[1, 1].set_xlabel("Mean Predicted Malignancy Probability")
axes[1, 1].set_ylabel("Observed Fraction of Malignant Biopsies")
axes[1, 1].set_xlim(-0.02, 1.02)
axes[1, 1].set_ylim(-0.02, 1.02)
axes[1, 1].legend(loc="lower right", frameon=True, fontsize=7.9)

fig.suptitle(
    "Stage II Model & Calibration Benchmark: Leakage-Free Repeated Nested CV (5x3 Folds) on WDBC",
    fontsize=13.2,
    fontweight="bold",
    y=1.01,
)
sns.despine(fig=fig)
plt.tight_layout()

fig3_path = FIG_DIR / "fig03_nested_cv_and_calibration.png"
fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig3_path.relative_to(REPO_ROOT)}")
# -

# ### Stage II Modeling & Calibration Takeaways
# * **Regularized Linear & Margin Classifiers Excel Under Extreme Collinearity:** Under severe multicollinearity ($\kappa = 316$), L2-penalized linear models and smooth RBF-kernel margins systematically outperform single greedy axis-aligned decision trees in both discrimination (ROC-AUC / PR-AUC) and fold-to-fold variance.
# * **Calibration Bias-Variance Trade-Off on Moderate Clinical Cohorts ($n = 569$):** Proper scoring rules (`Brier Score`, `Log Loss`) and `ECE` show why uncalibrated tree ensembles often exhibit probability distortion, while non-parametric **Isotonic Regression** risks step-function overfitting on $\sim 455$ training biopsies per outer fold compared to parametric **Platt Sigmoid** calibration or intrinsically calibrated **L2 Logistic Regression**.
# * **Default 0.50 Threshold Is Clinically Suboptimal:** Even top-performing models leave residual False Negatives at the symmetric `0.50` probability cutoff—motivating Stage III's asymmetric **Cost-Sensitive Threshold Optimization** and **Decision Curve Analysis**.
