# Model Card: Oncology Diagnostic ML Engine (`onco_ml` v1.0.0)

## 1. Model Details
* **Developer:** Subhankar Maitra
* **Version:** `1.0.0` (December 2026)
* **Champion Architecture:** StandardScaler + RBF Kernel Support Vector Machine (`SVC`) wrapped in 5-fold internal Platt Sigmoid post-hoc calibration (`CalibratedClassifierCV(method="sigmoid")`).
* **Canonical Target Encoding:** Binary classification with explicit clinical polarity — `1 = Malignant (Positive)`, `0 = Benign (Negative)`.
* **License:** MIT

## 2. Intended Use & Out-of-Scope Applications
* **Primary Intended Use:** Reproducible research software and methodological benchmark demonstrating leakage-free nested CV, proper-scoring probability calibration, asymmetric cost-sensitive decision analysis, and collinearity-aware explainability on digital pathology nuclear morphology features.
* **Out-of-Scope / Prohibited Use:** **Not** a cleared medical diagnostic device (SaMD). Must not be used for real-world patient triage, clinical diagnosis, or biopsy deferral without prospective multi-center external validation and regulatory approval.

## 3. Evaluation Cohort & Preprocessing
* **Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC) Fine-Needle Aspirate (FNA) digital pathology dataset ($n = 569$ biopsies: $212$ malignant [$37.26\%$], $357$ benign [$62.74\%$]; $p = 30$ quantitative nuclear features; $0$ missing values).
* **Validation Protocol:** Strictly leakage-free $5 \times 3$ Repeated Nested Stratified Cross-Validation ($15$ untouched outer test folds; $5$-fold inner `GridSearchCV` + internal calibration).

## 4. Quantitative Performance (15 Outer Nested Folds)
| Metric | Champion: `RBF-SVM [sigmoid]` | Runner-Up: `L2 LogReg [sigmoid]` | Baseline: `Pruned Tree [isotonic]` |
| :--- | :---: | :---: | :---: |
| **ROC-AUC (Mean ± SD)** | **0.9961 ± 0.0046** | 0.9952 ± 0.0049 | 0.9571 ± 0.0214 |
| **PR-AUC (Malignant)** | **0.9949** | 0.9940 | 0.9186 |
| **Brier Score** | **0.0194** | 0.0211 | 0.0613 |
| **Log Loss** | **0.0755** | 0.0803 | 0.2265 |
| **ECE (10-bin)** | 0.0346 | **0.0311** | 0.0449 |
| **Recall @ 10:1 Bayes ($\tau=0.091$)** | **98.11%** (Mean FN = 4.0) | — | — |
| **Avoided Biopsies / 100 ($p_t=0.10$)** | **51.3** (vs. Biopsy All) | — | — |

## 5. Known Limitations, Bias & Epistemic Caveats
* **Single-Center Historical Cohort:** Data originates from a single 1990s US clinical institution; imaging pipelines, staining protocols, and population demographics differ from modern whole-slide digital pathology.
* **Missing Clinical Covariates:** Lacks patient age, ancestry, molecular receptor status (ER/PR/HER2), tumor grade, and longitudinal survival outcomes; demographic subgroup fairness cannot be audited on WDBC alone.
* **Severe Feature Multicollinearity:** 23/30 biomarkers have $\text{VIF} \ge 10$ ($\kappa = 316$). Single-feature importance scores (especially tree MDI) are unreliable; biomarker interpretation must rely on hierarchical module permutation and cross-architecture SHAP audits.
* **Calibration Variance on Small $n$:** Non-parametric Isotonic calibration overfits step functions at $n \approx 455$ training biopsies per fold (inflating Log Loss to `0.1981` vs. `0.0755` for Platt Sigmoid).
