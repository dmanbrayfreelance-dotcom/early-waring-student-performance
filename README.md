# Explainable Student Academic Performance Prediction & At-Risk Early-Warning Dashboard

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Tests: 117 Passing](https://img.shields.io/badge/Tests-117%20Passed-brightgreen.svg)](tests/)
[![Abstract Compliance: 23/23](https://img.shields.io/badge/Abstract%20Compliance-23%2F23%20(100%25)-brightgreen.svg)](PROJECT_AUDIT_REPORT.md)
[![React + Flask UI](https://img.shields.io/badge/React%20%2B%20Flask-localhost%3A8000-blue.svg)](backend/app.py)
[![Streamlit UI](https://img.shields.io/badge/Streamlit-localhost%3A8501-FF4B4B.svg)](app.py)

An explainable educational early-warning system predicting student final grades, binary pass/fail outcomes, and three-tier academic risk levels using seven genuine machine learning families, 5-fold cross-validated model selection, out-of-fold stacking ensembles, and verified SHAP explanations—delivered through both a **React + Flask** web application (`http://localhost:8000`) and an interactive **Streamlit** dashboard (`http://localhost:8501`).

Inspired by the IEEE reference publication:
> **"Early Warning of Student Performance With Integration of Subjective and Objective Elements"**  
> *K. Qin, X. Xie, Q. He, and G. Deng, IEEE Access, Vol. 11, pp. 72601–72617, 2023. DOI: `10.1109/ACCESS.2023.3295580`.*

---

## 1. Problem Statement, Motivation & Objectives

Academic advisors often detect struggling students only after mid-term or final examinations, leaving little time for targeted support. This project addresses that gap by providing:

1. **Dual-pathway early warning**:
   - **Early-Warning Mode (`early_warning`)**: Strictly excludes downstream grades (`G2`, `G3`) via runtime assertions in `build_feature_views()` and `train.py`, predicting outcomes from demographics, family background, study habits, attendance, prior failures, and first-period marks (`G1`).
   - **Full-Feature Mode (`full_feature`)**: Retains mid-term grade `G2` (`G3` remains excluded) as an empirical benchmark quantifying the predictive gain once mid-term marks are available.
2. **Three aligned prediction tasks**:
   - **Task A — Continuous Score Regression**: Final mark $G3 \in [0, 20]$ (MAE, RMSE, $R^2$).
   - **Task B — Binary Pass/Fail Classification**: Pass ($G3 \ge 10$) vs. Fail ($G3 < 10$), reporting Accuracy, Pass-Recall, F1, **Fail-Recall**, ROC-AUC, and **PR-AUC (Fail)**.
   - **Task C — Three-Tier Risk Classification**: `High Risk` ($G3 < 10$), `Medium Risk` ($10 \le G3 < 12$ or `failures > 0` or `absences >= 12`), and `Low Risk` (otherwise), reporting Accuracy, Macro-F1, Weighted-F1, **High-Risk Recall**, and one-vs-rest **Multiclass ROC-AUC**.
3. **Model diversity & honest selection**: Trains seven distinct model families plus a 7-family 5-fold out-of-fold stacking ensemble, selecting the deployed model per task via **5-fold cross-validation on the training split** (never on the test set).
4. **Genuine SHAP explainability & actionable advising**: Computes exact/model-consistent global and local SHAP attributions bound by SHA-256 model hashes, paired with rule-based advising protocols and a live What-If intervention simulator.

---

## 2. System Architecture

```mermaid
flowchart TD
    UCI["UCI Student Performance Data<br/>student-mat.csv (395) / student-por.csv (649)"] --> SPLIT["Stratified 80/20 Split<br/>(seed=42, risk-tier stratified)"]
    SPLIT --> GUARD["Feature View & Leakage Guard<br/>early_warning: drops G2, G3 (asserted)<br/>full_feature: keeps G2, drops G3"]
    GUARD --> ENG["Qin-Inspired Feature Engineering<br/>8 interaction & strain ratios"]
    ENG --> PREP["Train-Fitted Preprocessor<br/>CohortRelativeFeatures + StandardScaler + OneHotEncoder"]
    PREP --> MODELS["7 Genuine Model Families + 7-Family Stacking<br/>LR, RF, SVM, XGBoost, LightGBM, CatBoost, TabNet<br/>(+ supplementary PyTorch NN)"]
    MODELS --> CV["5-Fold CV Model Selection<br/>Selects deployed model per config × task"]
    CV --> SHAP["Verified SHAP Engine (src/shap_explain.py)<br/>TreeExplainer / Native XGB TreeSHAP / PermutationExplainer<br/>SHA-256 bound to deployed model"]
    CV & SHAP --> DEPLOY["Shared Deployment Loader (src/deployment.py)"]
    DEPLOY --> FLASK["Flask REST API + React SPA (:8000)"]
    DEPLOY --> ST["Streamlit Dashboard (:8501)"]
```

---

## 3. Datasets, Preprocessing & Feature Engineering

### Datasets (`data/raw/`)
| Dataset | Records × Raw Cols | Train / Test Split (80/20) | Overall Pass Rate ($G3 \ge 10$) | Overall Fail Rate ($G3 < 10$) | $G3 = 0$ Records |
|---|---:|---:|---:|---:|---:|
| **Mathematics (`student-mat.csv`)** | 395 × 33 | 316 / 79 | 67.1 % | 32.9 % | 38 |
| **Portuguese (`student-por.csv`)** | 649 × 33 | 519 / 130 | 84.6 % | 15.4 % | 15 |

*Note:* `data/raw/student_data_sample.csv` is a synthetic schema file used only for upload column normalization and schema tests—not for model training or evaluation.

### Preprocessing & Feature Engineering (`src/data_prep.py`)
1. **Engineered features (`engineer_features_qin_et_al`)**: Computes `study_to_absence_ratio`, `parental_edu_avg`, `alcohol_workday_ratio`, `total_alcohol`, `social_study_ratio`, `academic_strain`, and initializes cohort-relative placeholders.
2. **Train-only preprocessing pipeline**:
   - `CohortRelativeFeatures` fits `G1` and `absences` means/stds strictly on the training split to compute `relative_g1_cohort` and `relative_absence_cohort` without train/test leakage (and reproduces exact cohort z-scores during single-row What-If or CSV upload inference).
   - `ColumnTransformer` applies `StandardScaler` to numeric features and `OneHotEncoder(handle_unknown="ignore")` to categorical features, producing **65** transformed features in `early_warning` mode and **66** in `full_feature` mode.

---

## 4. Seven Genuine Model Families, CV Selection & Stacking

All seven families required by the approved project abstract are genuinely installed, trained without silent sklearn substitutions (`require_model_backends()` aborts if any library is missing), and included in every 5-fold out-of-fold stacking ensemble (`src/models.py`):

| # | Model Family | Regression Class | Classification Class | In 7-Family Stack |
|---|---|---|---|---|
| 1 | Linear / Logistic | `sklearn.linear_model.LinearRegression` | `sklearn.linear_model.LogisticRegression` | Yes |
| 2 | Random Forest | `sklearn.ensemble.RandomForestRegressor` | `sklearn.ensemble.RandomForestClassifier` | Yes |
| 3 | SVM / SVR | `sklearn.svm.SVR` | `sklearn.svm.SVC(probability=True)` | Yes |
| 4 | XGBoost | `xgboost.sklearn.XGBRegressor` | `xgboost.sklearn.XGBClassifier` | Yes |
| 5 | LightGBM | `lightgbm.sklearn.LGBMRegressor` | `lightgbm.sklearn.LGBMClassifier` | Yes |
| 6 | CatBoost | `catboost.core.CatBoostRegressor` | `catboost.core.CatBoostClassifier` | Yes |
| 7 | TabNet | `src.models.TabNetSklearnRegressor` (`pytorch_tabnet`) | `src.models.TabNetSklearnClassifier` (`pytorch_tabnet`) | Yes |
| *Supp.* | PyTorch Tabular NN | — | `src.models.PyTorchTabularEstimator` (Focal Loss) | No (supplementary) |

- **Stacking meta-learner**: `Ridge` (regression) and `LogisticRegression` (`stack_method="predict_proba"`, classification) trained on 5-fold out-of-fold predictions of all 7 base learners.
- **Model selection protocol**: The deployed model for each of the 12 configuration × task pairs is chosen strictly by **5-fold CV on the training split** (`neg_root_mean_squared_error` for regression, `roc_auc` for binary, `f1_macro` for 3-tier risk) and recorded in `artifacts/metrics/*_run_manifest.json`.

---

## 5. Genuine SHAP Explainability (`src/shap_explain.py`)

Both dashboards display verified SHAP attributions generated from the **same CV-selected model** that produces the predictions, verified by SHA-256 hash matching (`scripts/validate_shap.py` passed 12/12):

- **Explainer selection by deployed model type**:
  - `RandomForest` & `CatBoost`: `shap.TreeExplainer` (exact path-dependent TreeSHAP).
  - `XGBoost` (3.x): XGBoost native TreeSHAP (`pred_contribs=True`, exact; avoids `shap 0.49.1` `base_score` parsing bug).
  - `Stacking` (7 families): `shap.PermutationExplainer` using an Independent masker over a fixed 25-row training background (`seed=42`, `max_evals = 2 * n_features + 1`; unbiased Monte-Carlo Shapley estimate).
- **Target class & output-space accuracy**:
  - Binary explanations explicitly target **`Fail`** (for single-output log-odds boosters, both SHAP values and base value are negated so $\sigma(\text{base} + \sum \phi_i) = P(\text{Fail})$).
  - Three-tier risk explanations explicitly target **`High Risk`** (class code `2`).
- **Feature aggregation & descriptive groups**: One-hot encoded columns are summed back to original features. Global importance is decomposed into three descriptive UCI feature groups (*Academic record*, *Study behaviour & lifestyle*, *Demographic & family background*—explicitly labelled as descriptive groupings, not Qin et al.'s `SAL&EC` architecture).
- **Test cache + bounded on-demand path**: Precomputed for all held-out test students (`79` MAT, `130` POR) and computed on demand for uploaded CSV rows using the identical explainer, background, and hash check.

---

## 6. Verified Test-Set Results (Promoted Artifacts)

All metrics below come directly from the saved CSVs and run manifests in `artifacts/metrics/` on the untouched 20% test splits (`MAT n = 79`, `POR n = 130`). Models marked **CV-selected** are the actual models deployed in both dashboards.

### 6.1 Early-Warning Mode (`G2` and `G3` Strictly Excluded)

| Config & Task | CV-Selected (Deployed) Model | CV-Selected Test Metrics | 7-Family Stacking Test Metrics |
|---|---|---|---|
| **EW-MAT Regression** | Random Forest Regressor | MAE `1.666`, RMSE `2.585`, $R^2$ `0.583` | MAE `1.668`, RMSE `2.490`, $R^2$ `0.614` |
| **EW-MAT Pass/Fail** | CatBoost Classifier | Acc `0.785`, F1 `0.835`, **Fail-Rec `0.731`**, AUC `0.912`, PR-AUC(Fail) `0.839` | Acc `0.797`, F1 `0.852`, Fail-Rec `0.654`, AUC `0.915`, PR-AUC(Fail) `0.843` |
| **EW-MAT 3-Tier Risk** | CatBoost Classifier | Acc `0.760`, **Macro-F1 `0.759`**, **HR-Rec `0.731`**, Multi-AUC `0.885` | Acc `0.709`, Macro-F1 `0.710`, HR-Rec `0.769`, Multi-AUC `0.865` |
| **EW-POR Regression** | Stacking Regressor | MAE `1.409`, RMSE `2.118`, $R^2$ `0.664` | *(same as CV-selected)* |
| **EW-POR Pass/Fail** | CatBoost Classifier | Acc `0.923`, F1 `0.954`, **Fail-Rec `0.800`**, AUC `0.938`, PR-AUC(Fail) `0.658` | Acc `0.908`, F1 `0.946`, Fail-Rec `0.600`, AUC `0.948`, PR-AUC(Fail) `0.739` |
| **EW-POR 3-Tier Risk** | CatBoost Classifier | Acc `0.785`, **Macro-F1 `0.759`**, **HR-Rec `0.750`**, Multi-AUC `0.922` | Acc `0.785`, Macro-F1 `0.766`, HR-Rec `0.700`, Multi-AUC `0.925` |

### 6.2 Full-Feature Benchmark Mode (`G2` Included, `G3` Excluded)

| Config & Task | CV-Selected (Deployed) Model | CV-Selected Test Metrics | 7-Family Stacking Test Metrics |
|---|---|---|---|
| **FF-MAT Regression** | Random Forest Regressor | MAE `0.729`, RMSE `1.025`, $R^2$ `0.935` | MAE `0.672`, RMSE `0.951`, $R^2$ `0.944` |
| **FF-MAT Pass/Fail** | Stacking Classifier | Acc `0.911`, F1 `0.935`, **Fail-Rec `0.846`**, AUC `0.980`, PR-AUC(Fail) `0.957` | *(same as CV-selected)* |
| **FF-MAT 3-Tier Risk** | Stacking Classifier | Acc `0.823`, **Macro-F1 `0.826`**, **HR-Rec `0.808`**, Multi-AUC `0.945` | *(same as CV-selected)* |
| **FF-POR Regression** | Stacking Regressor | MAE `0.956`, RMSE `1.710`, $R^2$ `0.781` | *(same as CV-selected)* |
| **FF-POR Pass/Fail** | XGBoost Classifier | Acc `0.931`, F1 `0.960`, **Fail-Rec `0.700`**, AUC `0.958`, PR-AUC(Fail) `0.870` | Acc `0.923`, F1 `0.955`, Fail-Rec `0.700`, AUC `0.966`, PR-AUC(Fail) `0.846` |
| **FF-POR 3-Tier Risk** | CatBoost Classifier | Acc `0.854`, **Macro-F1 `0.839`**, **HR-Rec `0.850`**, Multi-AUC `0.953` | Acc `0.823`, Macro-F1 `0.794`, HR-Rec `0.700`, Multi-AUC `0.951` |

### 6.3 Naive `G1 >= 10` Baseline vs. Early-Warning ML Models

| Dataset ($n_{\text{test}}$) | Simple `G1 >= 10` Rule | CV-Selected ML (CatBoost) | Honest Takeaway |
|---|---|---|---|
| **MAT** (`79`) | Acc `0.785`, F1 (Pass) `0.838`, Fail-Recall `0.692` | Acc `0.785`, F1 (Pass) `0.835`, **Fail-Recall `0.731`**, ROC-AUC `0.912` | Same overall accuracy; ML adds higher Fail-recall (`+3.9 pts`), ranked probabilities, and multi-tier risk separation. |
| **POR** (`130`) | Acc `0.892`, F1 (Pass) `0.933`, **Fail-Recall `0.900`** | **Acc `0.923`**, F1 (Pass) `0.954`, Fail-Recall `0.800`, ROC-AUC `0.938` | ML gains `+3.1 pts` accuracy, but the simple `G1 >= 10` threshold achieves higher Fail-recall on Portuguese (`0.900` vs `0.800`). |

- **Stacking & TabNet findings**: 5-fold CV selected Stacking in 4 of 12 tasks (`EW-POR` regression, `FF-MAT` binary & risk, `FF-POR` regression); CatBoost/XGBoost/RF were selected in the other 8. Stacking is a competitive, stable ensemble rather than universally superior. TabNet is genuinely trained via `pytorch-tabnet` and participates in every stack, though its standalone CV scores are the lowest on these small (<1,000-row) tabular datasets.

---

## 7. Honest IEEE Base Paper Comparison (Qin et al., 2023)

- **Base paper**: Qin et al. (`IEEE Access` 11, 2023, `DOI 10.1109/ACCESS.2023.3295580`) trained a custom dual-branch **SAL&EC** neural network (with SMOTE + Focal Loss) on >1,000,000 proprietary campus records at Guilin University of Electronic Technology (`0–100` scale, warning threshold `65`), reporting 94.09% 3-class accuracy, 0.8221 Macro-F1, and 0.965 binary AUC—with **no explainability** and **no end-user software**.
- **This project**: Evaluates a **seven-family ensemble + stacking pipeline** on the public UCI Student Performance datasets (`0–20` scale, pass threshold `10`).

Because the datasets, scale, feature spaces (no campus Wi-Fi/library logs or COVID flags in UCI), label thresholds, and protocols differ, **no claim of quantitative superiority (including the superseded "+10.15 % recall" claim) is made**. The verified enhancements over Qin et al. (2023) are **functional and methodological**:

| Capability | Qin et al. (2023) | This Project |
|---|---|---|
| **Prediction Pathways** | 3-class warning classification only | Continuous regression (`G3`) + Binary Pass/Fail + 3-tier Risk |
| **Early-Warning Leakage Guard** | Empirical drop in upper years | Explicit `early_warning` vs `full_feature` views with runtime assertions |
| **Ensemble & Selection** | Single SAL&EC architecture + standalone baselines | 7 genuine model families + 5-fold OOF Stacking + 5-fold CV selection |
| **Explainability (XAI)** | None (black box) | Verified global & local SHAP (`TreeExplainer` / native XGB / `PermutationExplainer`) |
| **Advising & What-If** | Offline evaluation only | Rule-based intervention protocols + interactive What-If simulator |
| **Software Interfaces** | None | Flask API + React SPA (`:8000`) & Streamlit dashboard (`:8501`) + CSV batch scoring |

---

## 8. Dashboards & Browser Verification Evidence

Both interfaces consume the shared [src/deployment.py](src/deployment.py) loader so watch-list predictions, student deep-dives, What-If simulations, CSV uploads, and SHAP attributions always come from the exact same CV-selected model per configuration:

- **React + Flask Web App (`http://localhost:8000`)**: Dashboard overview, Student Risk List + local SHAP Diagnostic Inspector, AI Insights (global SHAP + dataset facts), School Comparison & Model Benchmarks, What-If Simulator, Batch CSV Upload, and Interventions Management.
- **Streamlit Dashboard (`http://localhost:8501`)**: Matching 7-view sidebar interface (`Dashboard`, `Upload Data`, `Student Risk List`, `Interventions`, `AI Insights`, `School Comparison`, `What-If Simulator`) with mode and subject selectors.

Browser screenshots captured during Phase 6 verification in real Google Chrome are stored in [`verification/phase6_browser/`](verification/phase6_browser/):
- `01_react_overview_ew_mat.jpg` — React Dashboard Overview (`EW-MAT`: 79 students, 27 High Risk, 108 recommended interventions)
- `02_react_risk_list_detail_shap_ew_mat.jpg` — React Risk List & Diagnostic Inspector (`MAT-0214`, `P(High Risk) = 0.941`, `Fail (P(Fail) = 0.985)`)
- `03_react_shap_insights_ew_mat.jpg` — React AI Insights (global SHAP + descriptive group shares + UCI data facts)
- `04_react_benchmarks_binary_ew_mat.jpg` — React Benchmarks Pass/Fail tab (CV-selected badge, Fail-Recall, PR-AUC Fail, CV ROC-AUC)
- `05_react_what_if_ff_mat.jpg` — React What-If Simulator (`FF-MAT`, `MAT-0161`)
- `06_react_upload_ew_mat.jpg` — React CSV Upload scoring (verified identical to watch-list)
- `07_streamlit_overview_ew_mat.jpg` — Streamlit Dashboard (`EW-MAT`)
- `08_streamlit_risk_list_ew_mat.jpg` — Streamlit Student Risk List (`MAT-0128`, `P(High Risk) = 0.858`)
- `09_streamlit_shap_insights_ew_mat.jpg` — Streamlit AI Insights (`67.9% / 19.2% / 12.8%`)

---

## 9. Installation & Local Execution

### Prerequisites
- Python **3.10** (tested on Python 3.10.0 in `.venv`)
- Node.js 18+ (only required if rebuilding `frontend/dist/`)

### 1. Create Environment & Install Verified Dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-lock.txt
```

*(Note: `requirements-lock.txt` pins `numpy==2.2.6`, `scikit-learn==1.7.2`, `torch==2.14.1+cpu`, `pytorch-tabnet==4.1.0`, `xgboost==3.2.0`, `lightgbm==4.7.0`, `catboost==1.2.10`, `shap==0.49.1`, `Flask==3.1.3`, and `streamlit==1.65.0`—matching the exact environment that serialized and loads all artifacts.)*

### 2. Run the Dashboards (Using Pre-Trained & Validated Artifacts)

**Option A — Unified Flask API + React Production SPA (`http://localhost:8000`):**
```powershell
.venv\Scripts\python.exe -m backend.app
```

**Option B — Streamlit Dashboard (`http://localhost:8501`):**
```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

**Optional — Rebuild React Frontend (`frontend/dist/`):**
```powershell
npm run build
```

### 3. Run Tests & Artifact Validators

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/validate_artifacts.py artifacts
.venv\Scripts\python.exe scripts/validate_shap.py
```

- **Latest verified results**: `117 passed` in 129.46 s (`pytest -q`), `VALIDATION PASSED` (`validate_artifacts.py` across all 4 configs × 28 artifacts), `SHAP VALIDATION PASSED` (`12/12` configuration × task pairs), and `vite build` succeeded cleanly.

### 4. Retraining & SHAP Precomputation (Optional — Artifacts Already Included)

```powershell
.venv\Scripts\python.exe train.py --mode both --dataset both
.venv\Scripts\python.exe scripts/precompute_shap.py
```

---

## 10. Project Directory Structure

```text
early-waring-student-performance/
├── app.py                        # Streamlit 7-view faculty dashboard (:8501)
├── train.py                      # CLI training & 5-fold CV selection pipeline
├── requirements.txt              # High-level dependency ranges
├── requirements-lock.txt         # Exact pinned environment (Python 3.10, CPU PyTorch)
├── render.yaml / Procfile        # Render ASGI deployment configuration
├── gunicorn.conf.py              # Optional legacy Gunicorn configuration
├── vercel.json                   # Vercel SPA build/rewrite config
├── DEPLOYMENT.md                 # Deployment & local run instructions
├── PROJECT_AUDIT_REPORT.md       # Authoritative audit trail (Parts A–F)
│
├── src/
│   ├── config.py                 # Paths, feature lists, risk thresholds, seed=42
│   ├── data.py                   # Synthetic SAL-EC schema generator & validator
│   ├── data_prep.py              # UCI loaders, Qin-inspired features, CohortRelativeFeatures, guards
│   ├── deployment.py             # Shared deployment loader, data facts, recommendation summaries
│   ├── evaluate.py               # Regression, binary (Fail-Recall, PR-AUC), multiclass risk metrics
│   ├── explain.py                # FacultyInterventionEngine, simulate_intervention, legacy wrapper
│   ├── features.py               # Preprocessing helpers & training-only SMOTE utility
│   ├── models.py                 # 7 model factories, TabNetSklearn*, PyTorchTabularEstimator, Stacking
│   ├── shap_explain.py           # Exact/Permutation SHAP explainers + SHA-256 verification
│   └── utils.py                  # Logging, seeding, joblib/json helpers
│
├── backend/
│   ├── app.py                    # Flask REST API + static React SPA proxy (:8000)
│   ├── requirements.txt          # Minimal pinned backend runtime dependencies
│   ├── asgi.py / wsgi.py / Procfile # ASGI/WSGI entrypoints
│
├── frontend/
│   └── src/
│       ├── App.jsx               # React root & view router
│       ├── api/client.js         # API client (same-origin on localhost, configurable Render URL)
│       ├── components/           # ApexChart, ApiConfigModal, Header, Sidebar
│       └── views/                # Dashboard, RiskList, Insights, Benchmarks, WhatIf, Upload, Interventions
│
├── scripts/
│   ├── precompute_shap.py        # Precomputes & hashes 12 SHAP artifacts
│   ├── promote_artifacts.py      # Atomic artifact promotion with rollback log
│   ├── validate_artifacts.py     # Independent reload & metric verification
│   └── validate_shap.py          # Independent SHAP additivity, target, and alignment checks
│
├── artifacts/                    # Promoted models, preprocessors, metrics, SHAP caches, predictions
├── data/raw/                     # UCI student-mat.csv, student-por.csv, student_data_sample.csv
├── tests/                        # 10 test modules (117 passing tests)
├── verification/phase6_browser/  # 9 Chrome verification screenshots
└── audit-reports/                # Historical audit reports (01–09; superseded where noted)
```

---

## 11. Known Limitations & Future Scope

- **Small benchmark sample sizes**: UCI test splits have `n = 79` (Maths) and `n = 130` (Portuguese); differences of 1–3 percentage points between models represent 1–3 students.
- **Simple `G1 >= 10` baseline competitiveness**: Especially on Portuguese, `G1` alone already captures much of the pass/fail signal (`0.900` Fail-recall vs `0.800` for CatBoost).
- **UCI Maths `0`-absence artifact**: All 38 `G3 = 0` records in `student-mat.csv` (likely exam absentees) have `absences = 0`, causing models to associate `0` absences with near-zero scores during What-If simulation; both UIs display a data caveat when `absences == 0` is simulated.
- **Unclipped regression output edge case**: In `FF-POR`, `POR-0564` (`G1=7, G2=0, G3=0`) yields a raw Stacking regression output of `-0.17` because the Ridge meta-learner is unclipped on `[0, 20]` (preserved intentionally so predictions remain consistent with exact SHAP additivity).
- **Monte-Carlo SHAP variance for Stacking**: `PermutationExplainer` on the 7-family stacking models uses `max_evals = 2 * n_features + 1` (131/133 evaluations over 25 background rows) for interactive speed, yielding unbiased estimates rather than exact Shapley values.
- **Interventions delivery not tracked**: Intervention counts summarize rules triggered for the flagged watch-list; institutional delivery/follow-up is not stored in a database.
- **Cloud deployment status**: `backend/requirements.txt` and deployment notes have been updated for the Phase 3–6 runtime stack, but live deployment on Render/Vercel has **not** been re-tested since upgrading to the 7-family artifacts and PyTorch/SHAP runtime (total process RSS reaches ~378 MB when all 4 configurations are cached, close to Render's 512 MB free-tier limit).
- **Future work**: Adding a pre-semester variant excluding `G1`, cross-institutional validation (e.g., OULAD), increasing PermutationExplainer budget, and optional database persistence for faculty intervention tracking.

---

## 12. Audit Trail & Academic References

- **Primary authoritative audit**: [PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md) (Original Audit §1–18, Part B Phases 1–3, Part C Phase 4 SHAP, Part D Phase 5 Dashboards, Part E Phase 6 Browser Verification, Part F Final Documentation & Deployment Readiness).
- **Historical audit reports (`audit-reports/01`–`09`)**: Preserved as historical engineering records from November 29, 2026; superseded claims are explicitly flagged in those files and in `PROJECT_AUDIT_REPORT.md`.

```bibtex
@article{qin2023early,
  author={Qin, Kuangyu and Xie, Xiaoyang and He, Qian and Deng, Guofeng},
  title={Early Warning of Student Performance With Integration of Subjective and Objective Elements},
  journal={IEEE Access},
  volume={11},
  pages={72601--72617},
  year={2023},
  doi={10.1109/ACCESS.2023.3295580}
}

@inproceedings{cortez2008student,
  author={Cortez, Paulo and Silva, Alice},
  title={Using Data Mining to Predict Secondary School Student Performance},
  booktitle={Proceedings of 5th Annual Future Business Technology Conference (FUBUTEC)},
  year={2008},
  publisher={EUROSIS}
}
```
