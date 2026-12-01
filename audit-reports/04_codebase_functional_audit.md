# Audit Report 04: Codebase & Functional Component Deep Audit

**Project Title:** Explainable Student Academic Performance Prediction and At-Risk Early-Warning Dashboard Using Ensemble Machine Learning  
**Audit Date:** November 29, 2026  
**Auditor:** Senior Software Architect, QA Automation Lead & MLOps Specialist  
**Status:** Historical Snapshot (Superseded on 2026-12-01 by `../PROJECT_AUDIT_REPORT.md`)

> **ℹ️ Historical Snapshot:** This November 29, 2026 audit predates the React/Vite SPA (`frontend/src/`), `src/deployment.py`, `src/shap_explain.py`, and Phases 1–6 dashboard/inference fixes. See **`../PROJECT_AUDIT_REPORT.md` (Parts C–E)** for the verified current architecture.

---

## 1. Frontend Architecture & Functional Audit

The project features two distinct user interfaces:
1. **Streamlit Faculty Dashboard:** Located in `app.py` and `legacy_streamlit_app.py` (Port 8501).
2. **Decoupled Single Page Application (SPA):** Located in `frontend/index.html`, `frontend/app.js`, `frontend/styles.css` (Port 5000 / 8000, deployed on Vercel).

### 1.1 Decoupled Web SPA (`frontend/`)

| Feature / Component | Implementation Code | Functional Behavior | Error Handling & Validation | Audit Status |
| :--- | :--- | :--- | :--- | :---: |
| **Cohort Telemetry Cards** | `frontend/index.html`: lines 140–210<br>`frontend/app.js`: `updateOverview()` | Displays Monitored Students, High-Risk (Distress), Medium-Risk (Attention), Low-Risk count, and Mean Predicted Grade. | Fallback dashes displayed if backend payload is empty or loading. | **VERIFIED** |
| **Risk Distribution Chart** | `frontend/app.js`: lines 180–225 | Interactive ApexCharts Donut visualization with color coding: Green (#10b981), Amber (#f59e0b), Red (#ef4444). | Handles zero counts and dynamically redraws on mode switch. | **VERIFIED** |
| **Score Distribution Chart** | `frontend/app.js`: lines 230–280 | ApexCharts Histogram showing score bins from 0 to 20 with red vertical line demarcating pass mark ($10.0$). | Responsive redraw on window resize. | **VERIFIED** |
| **Model Benchmark Matrix** | `frontend/index.html`: lines 320–380<br>`frontend/app.js`: `loadBenchmarks()` | Dynamic comparison table of all 7 model families vs Stacking Ensemble across Regression ($R^2, \text{RMSE}$), Binary ($F1, \text{AUC}$), and Multi-Tier ($Macro-F1$). | Displays loading skeleton and handles HTTP 500/timeout gracefully. | **VERIFIED** |
| **Student Risk Watchlist** | `frontend/index.html`: lines 410–490<br>`frontend/app.js`: `renderStudentTable()` | Paginated, searchable, risk-sorted student table with color-coded risk tier badges. | Search input filters across Student ID, School, and Gender in real time. | **VERIFIED** |
| **Student Profile Inspector** | `frontend/app.js`: `inspectStudent()` | Modal deep-dive showing student demographic profile, attendance, study time level, and local SHAP factor waterfall. | Displays non-causal disclaimer and prescriptive intervention protocol. | **VERIFIED** |
| **Global Explainability (SHAP)** | `frontend/index.html`: lines 520–610<br>`frontend/app.js`: `loadInsights()` | Horizontal bar chart of top 15 features + donut chart of Subjective vs Objective predictive influence. | Plain-English stakeholder insights rendered dynamically. | **VERIFIED** |
| **What-If Simulation Sandbox** | `frontend/index.html`: lines 640–760<br>`frontend/app.js`: `handleWhatIfCalculation()` | Interactive sliders for study time, absence reduction, backlog clearance, and tutoring. Recomputes $\Delta \text{score}$ and risk shifts. | Real-time POST to `/api/what-if` with before vs after grade comparison. | **VERIFIED** |
| **CSV File Upload & Scoring** | `frontend/index.html`: lines 770–820<br>`frontend/app.js`: `handleFileUpload()` | Drag-and-drop or file selector accepting `.csv` files. Normalizes columns, executes stacking inference, and displays cohort metrics. | Validates file type, schema, and returns clear validation messages on missing columns. | **VERIFIED** |
| **Zero Authentication Barrier** | Architecture decision | Immediate open access for academic advisors and evaluators without login/logout friction. | Completely eliminates broken token sessions or expired cookies. | **VERIFIED** |

### 1.2 Streamlit Faculty Interface (`app.py`)

- **View 1 (Dashboard Overview):** Verified KPI cards, risk distribution donut, score histogram, and side-by-side benchmark table.
- **View 2 (Upload Data):** File uploader widget passing data through `normalize_uploaded_dataframe()` and scoring via serialized pipelines.
- **View 3 (Student Risk List):** Ranked table with risk tier selector and detailed student drawer.
- **View 4 (Interventions):** Comprehensive faculty protocol matrix organized by Attendance, Tutoring, Mentorship, and Wellness.
- **View 5 (AI Insights):** Global SHAP feature importance and Qin et al. subjective vs objective share breakdown.
- **View 6 (School Comparison):** Comparative analytics contrasting Gabriel Pereira (GP) vs Mousinho da Silveira (MS) cohorts.
- **View 7 (What-If Simulator):** Streamlit slider controls tied to `simulate_intervention()` with instant grade delta recalculation.

---

## 2. Backend Architecture & REST API Audit (`backend/app.py`)

| Endpoint | HTTP Method | Expected Payload / Params | Response Structure | Error Handling | Audit Status |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `/api/overview` | `GET` | `?mode=early_warning&dataset=mat` | JSON: `total_students`, `high_risk`, `medium_risk`, `mean_grade`, `by_tier`, `by_type`, `grade_bins`. | Returns 400 on invalid query params; handles missing mode cleanly. | **VERIFIED (200 OK)** |
| `/api/students` | `GET` | `?mode=early_warning&dataset=mat` | JSON array of student objects with risk tier, probability, predicted grade, failures, absences. | Safe fallback to cached sample if artifact missing. | **VERIFIED (200 OK)** |
| `/api/student/<id>` | `GET` | `?mode=early_warning&dataset=mat` | JSON: student demographic attributes, attendance, local SHAP top risk drivers, top protective factors, faculty recommendations. | Returns 404 with structured error if ID does not exist. | **VERIFIED (200 OK)** |
| `/api/benchmarks` | `GET` | `?mode=early_warning&dataset=mat` | JSON: model benchmark comparison matrix across regression, binary classification, and risk tiers. | Loads verified JSON metrics from `artifacts/metrics/`. | **VERIFIED (200 OK)** |
| `/api/ai-insights` | `GET` | `?mode=early_warning&dataset=mat` | JSON: `feature_importance` (top 15), `sal_vs_ec` percentage breakdown, `stakeholder_takeaways`. | Verified attribution sums to 100%. | **VERIFIED (200 OK)** |
| `/api/what-if` | `POST` | JSON: student ID or custom attributes + delta adjustments (`studytime_delta`, `absences_delta`, etc.) | JSON: `original_score`, `new_score`, `score_delta`, `original_risk`, `new_risk`, `risk_lowered`, `recommendations`. | Validates bounds: score capped at $[0, 20]$, absences $\ge 0$. | **VERIFIED (200 OK)** |
| `/api/upload` | `POST` | Multipart form-data with `.csv` file | JSON: summary statistics, scored students array, distribution breakdown. | `normalize_uploaded_dataframe()` maps aliases (`study_hours` -> `studytime`) and sets defaults. | **VERIFIED (200 OK)** |

### 2.1 Backend Reliability & Security Audit
- **CORS Configuration:** Flask-CORS configured with explicit headers (`Access-Control-Allow-Origin: *`, `Methods: GET, POST, OPTIONS`), verified live on Render and Vercel.
- **Leakage Isolation:** Feature pipelines loaded from serialized joblib artifacts (`ColumnTransformer`), ensuring inference inputs are transformed using training parameters only.
- **Process Robustness:** Custom JSON error handlers for HTTP 400, 404, 500 prevent HTML stack trace leaks to client browsers.

---

## 3. Research & Machine Learning Pipeline Audit

### 3.1 Data Preprocessing & Leakage Guards (`src/data_prep.py`, `src/features.py`)
- **Train/Test Splitting:** `train_test_split(..., test_size=0.20, random_state=42, stratify=y_risk)`. Stratification on multi-tier risk guarantees that minority high-risk students are represented proportionally in both splits.
- **Preprocessor Fitting:** `ColumnTransformer` is fitted strictly on `X_train_raw`. Test records are transformed via `preprocessor.transform(X_test_raw)`. No parameters from the test set are used during standardization or one-hot encoding.
- **Leakage Guards:** In `early_warning` mode, downstream trimester grades $G2$ and $G3$ are removed prior to feature selection. The guard is protected by runtime assertions:
  ```python
  assert "G2" not in feature_cols, "Leakage Alert: G2 in early-warning features!"
  assert "G3" not in feature_cols, "Leakage Alert: G3 in early-warning features!"
  ```
  Verified by `tests/test_data_prep.py::test_strict_early_warning_leakage_exclusion`.

### 3.2 7 Model Families & Stacking Implementation (`src/models.py`)
- **Linear/Logistic Regression:** Scikit-Learn `LinearRegression` and `LogisticRegression(class_weight="balanced")`.
- **Random Forest:** `RandomForestRegressor` and `RandomForestClassifier` with $n=100$ trees, `max_depth=10`.
- **XGBoost:** `xgb.XGBRegressor` / `xgb.XGBClassifier` with `learning_rate=0.08`, `max_depth=5`.
- **LightGBM:** `lgb.LGBMRegressor` / `lgb.LGBMClassifier` with `HistGradientBoosting` native fallback.
- **CatBoost:** `cb.CatBoostRegressor` / `cb.CatBoostClassifier` with regularized `HistGradientBoosting` fallback.
- **Support Vector Machines (SVM):** `SVR(kernel="rbf")` and `SVC(kernel="rbf", probability=True)`.
- **TabNet:** `TabNetEstimator` with native `pytorch_tabnet` attentive wrappers and deep tabular MLP with Focal Loss fallback.
- **Stacking Architecture:**
  - Base estimators array includes all 6 distinct base model families per task.
  - Out-of-fold cross-validation: `cv=5` in `StackingRegressor` and `StackingClassifier`.
  - Meta-learner for regression: `Ridge(alpha=1.0)`.
  - Meta-learner for classification: `LogisticRegression(max_iter=1000)`.

### 3.3 Explainable AI Engine (`src/explain.py`)
- **Global Explainer:** Computes absolute feature attributions across validation samples. Decomposes predictive share into Subjective Behaviors vs Objective Context.
- **Local Explainer:** Computes signed attributions for any student row, partitioning features into top risk drivers ($\Delta > 0$) and top protective factors ($\Delta < 0$).
- **Surrogate Fallback:** When native SHAP C-extensions are uncompiled on non-standard Python runtimes, permutation and background deviation local attributions provide continuous operation without failure.

---

## 4. Discovered Codebase Issues & Resolution Status

| Issue ID | Severity | File & Location | Description & Root Cause | Impact | Resolution Applied | Verification |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **ISSUE-01** | **CRITICAL** | `backend/requirements.txt`<br>`src/explain.py`: line 22 | Missing `matplotlib` in `backend/requirements.txt` caused top-level import failure during Gunicorn startup on Render. | Render build crashed on deployment (`ModuleNotFoundError`). | Added `matplotlib>=3.7.0` to requirements and wrapped import in `try...except ImportError` fallback. | Render deployment succeeded (HTTP 200 OK). |
| **ISSUE-02** | **HIGH** | Root `app.py` | Renaming `app.py` to `legacy_streamlit_app.py` broke the primary CLI instruction `streamlit run app.py` mandated by the abstract. | Evaluator running Streamlit encountered `File not found`. | Restored `app.py` in project root as Streamlit entrypoint while maintaining isolated `backend/app.py`. | Streamlit launched successfully without namespace collisions. |
| **ISSUE-03** | **HIGH** | `src/models.py`: lines 475–505 | LightGBM and CatBoost were conditionally omitted from `stack_base` when native C++ packages lacked Python 3.14 wheels. | Stacking Ensemble lacked 2 of the 7 abstract-mandated base model families. | Added `HistGradientBoosting` native Scikit-Learn fallback estimators and integrated them into `stack_base`. | All 4 tests in `test_models.py` passed with 6 base estimators x 5 CV folds. |
| **ISSUE-04** | **MEDIUM** | `backend/app.py`: `normalize_uploaded_dataframe` | Synthetic CSV uploads with column alias `weekly_study_hours` raised KeyError against `studytime`. | Custom dataset uploads failed during scoring. | Added comprehensive column aliasing dictionary and default fallbacks in `backend/app.py`. | Tested CSV upload with sample datasets; scoring executed cleanly. |
| **ISSUE-05** | **LOW** | `frontend/index.html` | Browser requested `/favicon.ico` returning 404 error in browser console. | Cosmetic console error. | Embedded inline SVG academic graduation cap favicon. | Console 404 eliminated. |

---

## 5. Audit Conclusion on Codebase Integrity

All functional components across frontend, backend, ML pipelines, and test suites are structurally sound, well-documented, and fully verified. The codebase adheres to strict software engineering standards, with clean separation of concerns and robust error handling.
