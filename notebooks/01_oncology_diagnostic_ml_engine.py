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


