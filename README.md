# Oncology Diagnostic ML Engine

[![CI — Oncology Diagnostic ML Engine](https://github.com/subhankarmaitra30/oncology-diagnostic-ml-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/subhankarmaitra30/oncology-diagnostic-ml-engine/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-locked-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/code%20style-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Coverage 99%](https://img.shields.io/badge/coverage-99%25-brightgreen)](tests/test_onco_ml.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Leakage-free Repeated Nested Cross-Validation, post-hoc probability calibration (Platt Sigmoid vs. Isotonic), cost-sensitive clinical decision modeling (Bayes Thresholding & Vickers–Elkin Decision Curve Analysis), collinearity-aware SHAP/module explainability, and 30D manifold/clustering geometry auditing on breast cancer nuclear morphology.**

---

## Executive Scientific Summary

Standard machine learning pipelines on clinical diagnostic datasets routinely report inflated metrics while introducing four translational failure modes: **inverted clinical target labels & symmetric loss** (treating missed cancers as equal to extra biopsies), **preprocessing/tuning data leakage**, **collinearity suppression** (greedy tree importances zeroing out biologically valid correlated hallmarks), and **geometric clustering fallacies** (clustering on 2D UMAP projections or assuming spherical variance across heterogeneous tumors).

`onco_ml` resolves each defect end-to-end on the Wisconsin Diagnostic Breast Cancer (WDBC) Fine-Needle Aspirate (FNA) digital pathology cohort (n = 569 biopsies, p = 30 quantitative nuclear biomarkers; canonically remapped to **`1 = Malignant [Positive]`**, **`0 = Benign [Negative]`**), packaged as a reproducible `uv`-locked, Ruff-enforced, Pytest-verified (≥ 90% coverage) research software engine.

---

## Key Empirical Findings & Verified Benchmarks

| Pipeline Stage | Forensic Audit / Clinical Metric | Verified Empirical Result |
| :--- | :--- | :--- |
| **Stage I: Collinearity Audit** | SVD Condition Number (κ) & Extreme VIFs | κ = 315.96; **23/30** features VIF ≥ 10; max VIF = 3,806.1 (`mean radius`) |
| **Stage I: Tumor Heterogeneity** | 30D Covariance Trace Ratio (Malignant vs. Benign) | **30.02 vs. 16.52** (**1.82x wider** malignant dispersion; median 30D radius **1.37x**) |
| **Stage I: Manifold Fidelity** | Global Distance Spearman r & Trustworthiness (k = 50) | **PCA**: `0.9056` global; **UMAP (k = 5)**: drops to `0.6663`; **densMAP (k = 15)**: **`0.8576`** global & **`0.9153`** TW |
| **Stage I: 30D Clustering** | Elliptical `GMM Full-Cov` vs. Spherical `K-means` | **ARI `0.774` vs. `0.671`**; Malignant Recall **`92.45%` (`FN=16`) vs. `82.55%` (`FN=37`)** (**-56.8% FN**) |
| **Stage II: Nested CV (5x3)** | Champion **`RBF-SVM [sigmoid]`** (15 Unseen Outer Folds) | **ROC-AUC `0.9961 ± 0.0046`**, **PR-AUC `0.9949`**, **Brier `0.0194`**, **Log Loss `0.0755`** |
| **Stage II: Calibration Audit** | Proper Scoring Gain (`Raw` → `Sigmoid` vs. `Isotonic`) | Sigmoid cuts Brier **-54.0%** & ECE **-74.6%** (`0.136 → 0.035`); Isotonic inflates Log Loss to **`0.1981`** |
| **Stage III: Cost-Sensitive** | Zero-Shot Bayes Cutoff vs. Default `0.50` (`10:1` FN:FP) | Missed cancers halved **`8.0 → 4.0`** (**Recall `98.11%`**, **NPV `98.79%`**); beats empirical OOF (`FN=6.0`) |
| **Stage III: Clinical Utility** | Vickers & Elkin Decision Curve Analysis (\(p_t = 0.10\)) | **51.3 unnecessary biopsies avoided per 100 patients** (`NB = 0.3599` vs. `Biopsy All = 0.3029`) |
| **Stage IV: Collinearity Trap** | Joint Module Permutation (`M06`: Nuclear Size Block) | **7.9x masking gap**: joint ΔAUC = 0.0805 vs. sum of single permutations `0.0102` (`+0.0703`) |
| **Stage IV: Cross-Model SHAP** | Attribution Rank Concordance & Local Borderline Audit | Spearman ρ = 0.906 (SVM Perm vs. Linear SHAP); Borderline Biopsy `#263` (P = 0.40) rescued at \(\tau_{10:1} = 0.091\) |

---

## Visual Research Highlights

### Stage I — Forensic Multicollinearity, VIF Conditioning & Tumor Phenotypic Heterogeneity
Exposes extreme collinearity across 11 hierarchical Spearman biomarker modules (κ = 316, `mean radius` VIF = 3,806) and quantifies **1.82x** broader 30D phenotypic dispersion in malignant tumors.

![Stage I Multicollinearity and Heterogeneity Audit](reports/figures/fig01_multicollinearity_and_heterogeneity.png)

### Stage I — Manifold Fidelity (PCA vs. UMAP vs. densMAP) & 30D Clustering Geometry Audit
Refutes visual `UMAP (k=5)` myths via local Trustworthiness vs. global pairwise distance preservation, demonstrates **densMAP**'s superior density/global balance, and proves elliptical **Full-Covariance GMM (30D)** slashes missed malignancies from `37` to `16` relative to spherical K-means (while exposing 30D Curse of Dimensionality collapse in density-based HDBSCAN).

![Stage I Manifold and Clustering Audit](reports/figures/fig02_manifold_and_clustering_audit.png)

### Stage II — Leakage-Free Repeated Nested CV & Probability Calibration (Raw vs. Platt Sigmoid vs. Isotonic)
Benchmarks five diverse model families across 15 untouched outer folds inside isolated `Pipeline`s, proving why parametric **Platt Sigmoid** calibration avoids the catastrophic Log-Loss overconfidence of non-parametric Isotonic step functions on moderate clinical cohorts.

![Stage II Nested CV and Calibration](reports/figures/fig03_nested_cv_and_calibration.png)

### Stage III — Asymmetric Cost-Sensitive Thresholding & Clinical Decision Curve Analysis
Translates calibrated out-of-fold probabilities into actionable clinical triage via analytical Bayes cutoffs (\(\tau = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})\)) and Vickers–Elkin Net Benefit, avoiding **51.3 unnecessary biopsies per 100 patients** at \(p_t = 0.10\).

![Stage III Clinical Decision Analysis](reports/figures/fig04_clinical_decision_analysis.png)

### Stage IV — Collinearity-Aware Explainability (Naive MDI vs. Module Permutation vs. Cross-Architecture SHAP)
Contrasts naive single-tree Gini suppression (`9/30` features zeroed; `46.4%` dumped onto `worst perimeter`) against joint hierarchical module permutation (**7.9x masking gap** on `M06`) and exact out-of-fold Linear/Tree SHAP attributions—including a patient-level forensic audit of borderline malignant biopsy **`#263`** (P = 0.400).

![Stage IV Collinearity Explainability Audit](reports/figures/fig05_collinearity_explainability_audit.png)

---

## Repository Architecture

```text
oncology-diagnostic-ml-engine/
├── .gitattributes                  # Linguist rules (100% Python stats; notebooks kept rendered)
├── CITATION.cff                    # Machine-readable academic citation (GitHub Cite button)
├── docs/MODEL_CARD.md              # Clinical AI Model Card (intended use, metrics & caveats)
├── .github/workflows/ci.yml                     # uv-native GitHub Actions CI (Ruff lint/format + >=90% pytest-cov)
├── notebooks/
│   ├── 01_oncology_diagnostic_ml_engine.ipynb   # End-to-end narrative research workflow
│   └── 01_oncology_diagnostic_ml_engine.py      # Jupytext-paired clean Python mirror for Git diffs
├── reports/figures/                             # 300-DPI publication figures (fig01–fig05)
├── src/onco_ml/
│   ├── data.py                                  # Canonical clinical label contract (1=Malignant), VIF, heterogeneity
│   ├── manifold.py                              # 30-PC scree, PCA/UMAP/densMAP fidelity, 30D clustering & Hungarian map
│   ├── modeling.py                              # Leakage-free 5x3 Nested CV, Platt/Isotonic calibration, ECE & optimism
│   ├── decision.py                              # Bayes vs. Nested-OOF thresholding, Vickers–Elkin DCA Net Benefit
│   └── explain.py                               # Naive MDI vs. OOF/Module-Grouped Permutation, Linear/Tree SHAP, local audit
├── tests/
│   └── test_onco_ml.py                          # Deterministic invariant & unit verification suite (>=90% coverage)
├── pyproject.toml                               # PEP 621 dependencies, Ruff rules, Pytest config
└── uv.lock                                      # Cross-platform SHA-256 locked dependency graph
```

---

## Reproducibility & Quickstart

### 1. Clone & Sync Deterministic `uv` Environment

```bash
git clone https://github.com/subhankarmaitra30/oncology-diagnostic-ml-engine.git
cd oncology-diagnostic-ml-engine
uv sync --frozen --python 3.12
```

### 2. Run Ruff Quality Gates & Pytest Invariant Suite ($\ge 90\%$ Coverage)

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run pytest --cov=onco_ml --cov-report=term-missing --cov-fail-under=90
```

### 3. Reproduce the Full 4-Stage Research Notebook

```bash
uv run python -m ipykernel install --user --name onco_ml --display-name "Python (onco_ml - uv)"
```

Open `notebooks/01_oncology_diagnostic_ml_engine.ipynb`, select **`Python (onco_ml - uv)`**, and run **`Restart -> Run All`**.

---

## Scientific Scope & Translational Boundaries

The WDBC dataset consists of $n = 569$ single-center FNA digital pathology biopsies from the 1990s without multi-center external cohorts, molecular receptor status (ER/PR/HER2), or longitudinal clinical survival endpoints. Accordingly, `onco_ml` is strictly a methodological blueprint for leakage-free, calibrated, cost-sensitive clinical ML engineering—not a clinically validated or cleared medical diagnostic device.

---

## Model Card & Academic Citation

* Full clinical transparency and subgroup/calibration caveats are documented in **[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)**.
* To cite this framework in academic work, use GitHub's **Cite this repository** button (powered by [`CITATION.cff`](CITATION.cff)).

## License

Released under the [MIT License](LICENSE).
