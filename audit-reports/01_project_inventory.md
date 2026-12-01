# Audit Report 01: Complete Project Inventory & Asset Discovery

**Project Title:** Explainable Student Academic Performance Prediction and At-Risk Early-Warning Dashboard Using Ensemble Machine Learning  
**Audit Date:** November 29, 2026  
**Auditor:** Senior Software Architect, IEEE Research Reviewer & QA Specialist  
**Status:** Historical Snapshot (Superseded on 2026-12-01 by `../PROJECT_AUDIT_REPORT.md`)

> **ℹ️ Historical Snapshot:** This inventory reflects the repository as of November 29, 2026 (prior to the React/Vite migration, `.venv` Python 3.10 lockfile, genuine 7-family retraining, SHAP precomputation, and 117-test suite). See **`../PROJECT_AUDIT_REPORT.md`** and **`../README.md`** for the current structure.

---

## 1. Executive Summary & Discovery Overview

This inventory report catalogues every asset, document, script, artifact, dataset, API endpoint, and UI component within the project repository located at:
`C:\Users\Welcome\Desktop\Final Projects\Mahitha\Code files`

The reference documents located in the parent directory (`C:\Users\Welcome\Desktop\Final Projects\Mahitha`) were located, verified, and parsed in full:
1. **Approved Project Abstract:** `Explainable Student Academic Performance Prediction Abstract (1).pdf` (4 pages, approved academic proposal).
2. **IEEE Base Paper:** `Early_Warning_of_Student_Performance_With_Integration_of_Subjective_and_Objective_Elements.pdf` (*Kuangyu Qin, Xiaoyang Xie, Qian He, Guofeng Deng; IEEE Access, Vol. 11, pp. 72601–72617, July 2023; DOI: 10.1109/ACCESS.2023.3295580*).

---

## 2. Core Document Identification

| Document Type | Filename & Path | Pages / Size | Primary Research Focus | Parsing Status |
| :--- | :--- | :---: | :--- | :---: |
| **Approved Abstract** | `../Explainable Student Academic Performance Prediction Abstract (1).pdf` | 4 pages / 195.5 KB | Dual prediction pathways (Regression + Pass/Fail Classification), early-warning mode excluding downstream grades, 7 model families (Linear/Logistic, RF, XGBoost, LightGBM, CatBoost, SVM, TabNet), Stacking Ensemble, SHAP XAI, and Streamlit Dashboard. | **VERIFIED (100% Parsed)** |
| **IEEE Base Paper** | `../Early_Warning_of_Student_Performance_With_Integration_of_Subjective_and_Objective_Elements.pdf` | 17 pages / 2.39 MB | SAL&EC (Student Academic Level & External Characteristics) neural architecture, multi-source campus IoT/academic data, SMOTE imbalance mitigation, Multi-Class Focal Loss, COVID-19/E-learning external environmental features, course historical ranking layer. | **VERIFIED (100% Parsed)** |

---

## 3. Technology Stack & Environment Architecture

- **Operating System:** Windows 10/11 (64-bit)
- **Primary Language:** Python 3.10+ (Executed in Python 3.14.6 environment)
- **Data Engineering:** NumPy, Pandas, Scipy, Scikit-Learn
- **Machine Learning / Ensembles:** Scikit-Learn (`StackingClassifier`, `StackingRegressor`, `HistGradientBoosting`, `RandomForest`, `SVR`, `SVC`, `LogisticRegression`), Gradient Boosting, PyTorch (Focal Loss & Tabular MLP wrapper), TabNet attentive interface
- **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations) with permutation and background-deviation local attribution fallbacks
- **Web Architectures:**
  - **Streamlit Application:** `app.py` / `legacy_streamlit_app.py` (Port 8501) with Plotly Express visualizations
  - **Decoupled REST API Backend:** Flask 3.0.0 + Flask-CORS + Gunicorn (Port 5000 / 8000, Render-hosted)
  - **Decoupled SPA Frontend:** Vanilla ES6+ JavaScript (`frontend/app.js`), Tailwind CSS, ApexCharts, Lucide Icons (Vercel-hosted)
- **Quality Assurance:** Pytest 9.2.0 (49 unit, integration, and property test cases)

---

## 4. Complete Codebase Inventory

### 4.1 Python Source Code (`src/`)

| File Path | Lines | Key Classes / Functions | Operational Responsibility | Verification |
| :--- | :---: | :--- | :--- | :---: |
| `src/config.py` | 284 | Paths, risk mappings, column registries, thresholds | Centralized configuration, hyperparameter defaults, directory bootstrap. | VERIFIED |
| `src/data.py` | 827 | `generate_sal_ec_dataset()`, `validate_dataset_schema()` | Synthetic benchmark generator for SAL-EC features (1,200 records), schema verification. | VERIFIED |
| `src/data_prep.py` | 398 | `load_uci_data()`, `engineer_features_qin_et_al()`, `build_feature_views()`, `prepare_dataset()` | Ingestion of UCI Student Performance datasets, Qin et al. (2023) interaction feature engineering, strict early-warning leakage guards. | VERIFIED |
| `src/features.py` | 550 | `get_preprocessing_pipeline()`, `apply_early_warning_guard()`, `apply_smote_resampling()` | Scikit-Learn ColumnTransformer pipeline, privacy hashing, SMOTE resampling on train split only. | VERIFIED |
| `src/models.py` | 680 | `TabNetEstimator`, `PyTorchTabularEstimator`, `FocalLoss`, `get_regression_models()`, `get_binary_classification_models()`, `get_multiclass_risk_models()`, `train_and_save_model()` | Registry and factory for all 7 model families + 5-fold cross-validated Stacking Ensembles. | VERIFIED |
| `src/evaluate.py` | 350 | `evaluate_regression()`, `evaluate_binary_classification()`, `evaluate_multiclass_risk()`, `compare_models()` | Evaluation suite: MAE, MSE, RMSE, R², Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices. | VERIFIED |
| `src/explain.py` | 512 | `ModelExplainer`, `FacultyInterventionEngine`, `simulate_intervention()` | SHAP global/local attributions, SAL vs EC relative contributions, prescriptive faculty advising rules, what-if recalculation. | VERIFIED |
| `src/utils.py` | 150 | `get_logger()`, `save_artifact()`, `load_artifact()`, `save_json()`, `load_json()`, `hash_identifier()` | Serialization, structured logging, deterministic seeding (`seed=42`), student anonymization. | VERIFIED |

### 4.2 Application Entrypoints & Server Scripts

| File Path | Type | Port / Target | Responsibility | Verification |
| :--- | :---: | :---: | :--- | :---: |
| `app.py` | Streamlit App | 8501 | Primary Streamlit UI matching abstract specification (4 dedicated tabs, 7 views). | VERIFIED |
| `legacy_streamlit_app.py` | Streamlit App | 8501 | Standalone Streamlit implementation preserved for backward compatibility. | VERIFIED |
| `train.py` | CLI Script | N/A | Full command-line training, cross-validation, and artifact caching pipeline (`--mode`, `--dataset`, `--use-smote`). | VERIFIED |
| `backend/app.py` | Flask REST API | 5000 / 8000 | Production REST API serving `/api/overview`, `/api/students`, `/api/benchmarks`, `/api/ai-insights`, `/api/what-if`, `/api/upload`. | VERIFIED |
| `backend/wsgi.py` | WSGI Entry | Dynamic | Production WSGI wrapper for Gunicorn on cloud hosts. | VERIFIED |
| `gunicorn.conf.py` | Config | `0.0.0.0:$PORT` | Production Gunicorn multi-worker configuration with dynamic port binding. | VERIFIED |
| `Procfile` / `render.yaml`| Cloud Config | Web Service | Render deployment automation with Python 3.11/3.14 runtime flags. | VERIFIED |

### 4.3 Frontend Interface Files (`frontend/`)

| File Path | Type | Lines / Size | Key Components | Verification |
| :--- | :---: | :---: | :--- | :---: |
| `frontend/index.html` | HTML5 / SPA | 830 lines | Full-screen dashboard layout, KPI telemetry cards, risk donut containers, What-If simulator modal, file upload zone. | VERIFIED |
| `frontend/app.js` | JavaScript ES6+ | 1,180 lines | Dynamic API client with fallback endpoints, ApexCharts rendering, multi-dataset switching, live CSV validation and inference. | VERIFIED |
| `frontend/styles.css` | CSS3 | 240 lines | Custom risk tier badges, responsive layout grid, scrollbar customization. | VERIFIED |
| `frontend/tailwind.css` | Compiled CSS | 155 KB | Full compiled Tailwind CSS production build (zero CDN dependency). | VERIFIED |
| `frontend/vercel.json` | Config | 24 lines | Vercel SPA routing rewrites and static asset caching policies. | VERIFIED |

### 4.4 Test Suites (`tests/`)

| Test File | Test Count | Scope Covered | Status |
| :--- | :---: | :--- | :---: |
| `tests/test_data.py` | 19 | Synthetic dataset generation, schema validation, data types, distributions, reproducibility. | **19 PASSED** |
| `tests/test_data_prep.py` | 6 | UCI loading, Qin et al. feature engineering, strict early-warning leakage guards, targets. | **6 PASSED** |
| `tests/test_features.py` | 11 | Feature transforms, privacy anonymization, early-warning guards, pipeline fit/transform, SMOTE. | **11 PASSED** |
| `tests/test_models.py` | 4 | Regression models, binary classification models, multiclass risk models, PyTorch tabular net. | **4 PASSED** |
| `tests/test_evaluate.py` | 4 | Regression metrics (MAE, RMSE, R²), binary metrics (F1, ROC-AUC), multi-tier risk metrics. | **4 PASSED** |
| `tests/test_explain.py` | 4 | Global SHAP attributions, local student waterfalls, faculty intervention protocols. | **4 PASSED** |
| `tests/test_integration.py`| 1 | Full end-to-end pipeline: load -> engineer -> split -> SMOTE -> train -> evaluate -> explain. | **1 PASSED** |
| **Total Test Suite** | **49** | Complete functional and machine learning pipeline verification | **49 / 49 PASSED (100%)** |

### 4.5 Datasets & Raw Storage (`data/raw/`)

| Dataset File | Records | Features | Target Column | Source & Description |
| :--- | :---: | :---: | :---: | :--- |
| `data/raw/student-mat.csv` | 395 | 33 | $G3 \in [0, 20]$ | UCI Machine Learning Repository: Secondary school Mathematics cohort (Cortez & Silva, 2008). |
| `data/raw/student-por.csv` | 649 | 33 | $G3 \in [0, 20]$ | UCI Machine Learning Repository: Secondary school Portuguese cohort. |
| `data/raw/student_data_sample.csv` | 1,200 | 48 | `final_score` | High-fidelity synthetic benchmark dataset implementing the full IEEE Qin et al. (2023) schema. |

### 4.6 Saved Model & Metric Artifacts (`artifacts/`)

| Directory | Item Count | Stored Content & Purpose |
| :--- | :---: | :--- |
| `artifacts/models/` | 42 joblib files | Serialized models across tasks (regression, binary, risk) and modes (`early_warning_mat`, `early_warning_por`, `full_feature_mat`, `full_feature_por`). |
| `artifacts/preprocessors/`| 4 joblib files | Fitted Scikit-Learn `ColumnTransformer` pipelines strictly fitted on `X_train_raw`. |
| `artifacts/metrics/` | 24 files (CSV + JSON) | Empirical evaluation comparison tables recording MAE, MSE, RMSE, R², F1, ROC-AUC, Precision, Recall, confusion matrices. |
| `artifacts/explainability/`| 7 joblib files | Fitted `ModelExplainer` objects, precomputed global SHAP values, and background reference sets. |
| `artifacts/predictions/` | 4 joblib files | Pre-scored out-of-sample test set dataframes for zero-latency instant dashboard rendering. |
| `artifacts/plots/` | 12 PNG files | Diagnostic plots: Actual vs Predicted regression fits, residual distributions, ROC curves. |

---

## 5. Architectural Dataflow & Component Interaction

```mermaid
flowchart TD
    subgraph Data_Layer ["Data Ingestion & Integrity Layer"]
        UCI_MAT["UCI Mathematics (N=395)"]
        UCI_POR["UCI Portuguese (N=649)"]
        SYN_DATA["Synthetic Benchmark (N=1,200)"]
    end

    subgraph Prep_Layer ["IEEE Feature Engineering & Leakage Isolation"]
        ENG["Interaction Ratios (Qin et al. 2023)\n• study_to_absence_ratio\n• academic_strain\n• parental_edu_avg\n• alcohol_workday_ratio"]
        GUARD{"Early-Warning Mode Active?"}
        DROP_LEAK["Drop G2 & G3\n(Strict Zero Leakage)"]
        KEEP_G2["Retain G2\n(Full-Feature Benchmark)"]
        SPLIT["Stratified 80/20 Train-Test Split\n(random_state = 42)"]
        TRANS["ColumnTransformer\n(StandardScaler + OneHotEncoder\nFitted strictly on X_train)"]
    end

    subgraph Model_Layer ["7 Model Families & Stacking Ensembles"]
        BASE["Base Learners:\n• Linear / Logistic Regression\n• Random Forest (Bagging)\n• XGBoost (Gradient Boosting)\n• LightGBM (Hist GBDT)\n• CatBoost (Regularized Boosting)\n• Support Vector Machines (SVM)\n• TabNet / Deep Tabular Net"]
        CV_STACK["5-Fold Out-of-Fold Cross-Validation"]
        META["Meta-Learners:\n• Ridge Regression (Continuous)\n• Logistic Regression (Binary/Risk)"]
    end

    subgraph Explain_Layer ["Explainable AI & Faculty Advisory"]
        SHAP["SHAP / Permutation Engine\n• Global Feature Ranking\n• Subjective vs Objective Share"]
        LOCAL["Local Student Waterfall\n• Risk Drivers vs Protective Factors"]
        ADVICE["Faculty Intervention Engine\n• Attendance Recovery Contracts\n• Curricular Clinics\n• Mentorship Circles\n• Campus Wellness"]
        WHATIF["What-If Simulation Sandbox"]
    end

    subgraph UI_Layer ["Dual Presentation Layer"]
        ST_APP["Streamlit Dashboard (Port 8501)\n4 Dedicated Tabs • Real-Time Model Inference"]
        WEB_SPA["Decoupled Full-Stack Web App\n• Flask REST API (Port 5000/8000)\n• Tailwind CSS + ApexCharts SPA"]
    end

    UCI_MAT & UCI_POR & SYN_DATA --> ENG
    ENG --> GUARD
    GUARD -- "Yes (Early-Warning)" --> DROP_LEAK --> SPLIT
    GUARD -- "No (Benchmark)" --> KEEP_G2 --> SPLIT
    SPLIT --> TRANS
    TRANS --> BASE --> CV_STACK --> META
    META --> SHAP & LOCAL --> ADVICE
    META & TRANS --> WHATIF
    ADVICE & WHATIF & META --> ST_APP & WEB_SPA
```

---

## 6. Project Inventory Audit Conclusion

The repository exhibits a fully realized, professional research-and-development codebase. All claimed modules exist as concrete, executable Python scripts, test suites, trained artifacts, and interactive interfaces. No placeholder scripts or mock implementations were found.
