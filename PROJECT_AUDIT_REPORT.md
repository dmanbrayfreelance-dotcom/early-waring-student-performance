# PROJECT AUDIT REPORT

**Project:** Explainable Student Academic Performance Prediction and At-Risk Early-Warning Dashboard Using Ensemble Machine Learning
**Audit type:** Independent, evidence-based, read-only audit (no retraining, no code changes, no commits)
**Audit date:** 2026-12-01
**Repository HEAD:** `17aa909` (branch `main`)
**Sources audited:** Approved abstract PDF, IEEE reference paper (Qin et al., *IEEE Access* 11, 2023, DOI 10.1109/ACCESS.2023.3295580), `src/`, `train.py`, `backend/`, `app.py` (Streamlit), `frontend/`, `tests/`, `artifacts/` (120 joblib files, metrics, predictions), `audit-reports/01–09`, `README.md`.

> **Status update (2026-12-01, Phases 1–8 complete — Submission Freeze):** Sections 1–18 below are the **original audit, preserved unchanged as historical evidence**. Several findings in them have since been fixed. For the current state, see **Part B** (Phases 1–3: environment, evaluation fixes, genuine 7-family models), **Part C** (Phase 4: genuine SHAP), **Part D** (Phase 5: dashboard completion), **Part E** (Phase 6: end-to-end browser verification), **Part F** (Phase 7: final documentation and deployment readiness), and **Part G** (Phase 8: submission freeze and repository readiness) at the end of this document. Current verified compliance is **23/23 (100.0 %)**.

> **Important:** This report **supersedes** the conclusions in `audit-reports/02`, `05`, `06`, `09` and the README section "Comprehensive Academic Audit & IEEE Compliance Summary". Those documents claim 100 % abstract coverage, "all 7 model families active", SHAP explanations and a "+10.15 % recall improvement over Qin et al.". The saved artifacts do not support any of these claims (evidence in §5, §8, §10, §13).

---

## How verification was performed

| Check | Method | Result |
|---|---|---|
| Abstract & paper requirements | `pdftotext` extraction, full read | Done |
| Code inspection | Read `src/config.py`, `data_prep.py`, `models.py`, `evaluate.py`, `explain.py`, `train.py`, `backend/app.py`; grep of `app.py`, frontend | Done |
| Artifact identity | `joblib.load` of all 120 artifacts + byte-scan of pickles for embedded class names | Done |
| Metric reproduction | Re-ran `prepare_dataset()` (same seed/split) and re-scored the loadable Random Forest artifacts | **Reproduced exactly** (e.g. early-warning MAT binary RF: Acc 0.7848, ROC-AUC 0.8901, same as CSV) |
| Backend API | Flask test client on every read endpoint (with `flask_cors` stubbed in-memory; not installed) | 3 endpoints OK, 3 endpoints HTTP 500 (§11) |
| Test suite | `pytest` on a scratch copy of the repo (seaborn stubbed; not installed) | **49 passed** |
| Browser / Streamlit UI | **Not performed.** `streamlit` is not installed locally and the backend cannot serve live inference in this environment | NOT VERIFIED |

Local environment: Python 3.10.0, numpy 1.26.4, scikit-learn 1.7.2, xgboost 3.2.0, lightgbm 4.7.0, torch 2.13 (CPU), flask 3.1.3, pandas 2.3.3. **Not installed:** `shap`, `catboost`, `pytorch-tabnet`, `streamlit`, `imbalanced-learn`, `plotly`, `seaborn`, `flask-cors`.

---

## 1. Executive summary

The project has a **real, working core**: the leak-guarded UCI data pipeline, regression and pass/fail classification, a separate early-warning pathway (G2/G3 excluded), genuine out-of-fold `StackingClassifier`/`StackingRegressor` code, a Flask API and a React dashboard. The saved results reproduce exactly from the code and seed.

Several **explicit abstract promises are not met by the trained system**, however:

1. **TabNet was never trained.** Every "TabNet" artifact is a scikit-learn `MLPClassifier`/`MLPRegressor` fallback, and so is every "PyTorch Neural Network" artifact. That is why the two rows have identical metrics in every results table.
2. **XGBoost was never trained.** The "XGBoost" artifacts are sklearn `GradientBoostingClassifier`/`Regressor` fallbacks.
3. **LightGBM and CatBoost have no trained models and no results.** They were added to the code (commit `ddcaff3`) after the artifacts were produced, and the pipeline was never re-run.
4. **The stacking ensemble actually saved** combines only LR + RF + SVM + sklearn-GBM. It has no LightGBM, CatBoost or TabNet.
5. **No SHAP value has ever been computed.** `shap` was absent at training time. Every saved explanation is a fallback: RF impurity importance mislabelled "Permutation", or a **uniform 1/65 vector** for early-warning MAT. Local "SHAP" is a heuristic `(x − mean) × importance` surrogate. The dashboard still labels it "SHAP Impact".
6. **Two evaluation bugs** corrupt the reported metrics. Multiclass ROC-AUC is reported as about 0.25–0.35 (below chance); the correct value is about 0.87–0.91. `Warning_2_Recall` is always 0.0 because of a key mismatch.
7. **58 of 120 artifacts cannot be loaded** in the current local environment because of a NumPy/scikit-learn pickle-version mismatch. As a result, the dashboard's per-student explanation, insights and what-if endpoints return **HTTP 500** locally.
8. A **one-line rule, "pass if G1 ≥ 10"**, performs about as well as the early-warning ML models: MAT accuracy 0.785 vs best 0.861; POR 0.892 vs best 0.900. This must be reported honestly.

**Verified compliance: 10 of 23 abstract requirements COMPLETE (43.5 %).** Most gaps are environment and retraining problems, not design problems. The estimated minimum to reach full abstract compliance is **about 8–10 working hours** (§16–17).

---

## 2. Abstract compliance matrix

| ID | Abstract requirement | Status | Evidence | Missing work | Priority |
|---|---|---|---|---|---|
| R1 | Multi-source ingestion: demographic, family, study time, absences, historical grades | COMPLETE | `src/data_prep.py:load_uci_data`; UCI MAT (395×33) and POR (649×33) in `data/raw/` | — | — |
| R2 | Data cleansing, one-hot encoding, scaling, fitted on train only | COMPLETE | `get_preprocessing_pipeline` (StandardScaler + OneHotEncoder); `prepare_dataset` fits on `X_train_raw` only. Verified: 0 missing values, 0 duplicate rows | Minor: cohort z-score features use full-data statistics (§4) | P2 |
| R3 | Feature engineering | COMPLETE | `engineer_features_qin_et_al`: 8 engineered features | — | — |
| R4 | Regression of continuous final marks | COMPLETE | `artifacts/metrics/*_regression_metrics.csv`; RF reproduced | — | — |
| R5 | Binary pass/fail classification | COMPLETE | `*_binary_metrics.csv`; threshold G3 ≥ 10 (`UCI_PASS_THRESHOLD`) | Dashboard derives pass/fail from the regressor, not the classifier (§11) | P1 |
| R6 | Early-warning variant excluding downstream grades | COMPLETE | `build_feature_views` drops G2/G3 and asserts it; separate `early_warning_*` artifacts | G1 (first-period grade) retained; defensible as an "early-term indicator" but should be stated | — |
| R7 | Linear / Logistic Regression | COMPLETE | Artifacts and metrics present | — | — |
| R8 | Random Forest | COMPLETE | Artifacts load and reproduce | — | — |
| R9 | XGBoost | PARTIAL | Code supports `xgboost`, but saved "XGBoost" artifacts contain `GradientBoostingClassifier/Regressor` (pickle byte scan) | Retrain with xgboost installed | P0 |
| R10 | LightGBM | PARTIAL | Code only (`models.py`); no artifact, no metric row | Retrain | P0 |
| R11 | CatBoost | MISSING | Code with HistGBM fallback only; `catboost` not installed; no artifact or metric | Install and retrain | P0 |
| R12 | SVM | COMPLETE | SVC/SVR artifacts and metrics | — | — |
| R13 | TabNet | MISSING | Artifacts contain `MLPClassifier`/`MLPRegressor`; `pytorch-tabnet` not installed; metrics identical to "PyTorch NN" | Install, retrain, add to stack | P0 |
| R14 | Stacking ensemble combining all listed learners | PARTIAL | Genuine `StackingClassifier/Regressor`, `cv=5` OOF, LR/Ridge meta-learner. Saved stack = LR, RF, SVM, GBM only. TabNet is excluded from the stack even in current code | Retrain; add TabNet as base learner (needs `BaseEstimator` wrapper) | P0 |
| R15 | SHAP global feature explanations | MISSING | All `*_global_explanation.joblib` have `is_shap=False`; early-warning MAT is uniform (1 unique value across 65 features) | Install shap; compute real SHAP for the deployed model | P0 |
| R16 | SHAP local, student-level explanations | MISSING | `explain_local_instance` falls to `_surrogate_local_attribution` (heuristic) | Same as R15 | P0 |
| R17 | Interactive **Streamlit** dashboard | NOT VERIFIED | `app.py` (986 lines) exists; `streamlit` not installed, not run | Install and run smoke test | P1 |
| R18 | At-risk student listing | COMPLETE | `GET /api/students` → 200, ranked by risk (test client) | — | — |
| R19 | Query individual student explanations | BROKEN | `GET /api/student/<id>` → 500 (artifact unpickle failure); even when loadable, not SHAP | Env fix + R16 | P0 |
| R20 | Global feature-importance insights in dashboard | BROKEN | `GET /api/ai-insights` → 500 | Env fix + R15 | P0 |
| R21 | Model performance visualisation | PARTIAL | `GET /api/benchmarks` → 200, but shows wrong multiclass AUCs and duplicate TabNet/PyTorch rows | Fix metrics bugs, retrain | P1 |
| R22 | Real-time prediction for new input (what-if / upload) | BROKEN | `POST /api/what-if` → 500 (stacking artifact won't load) | Env fix / retrain | P0 |
| R23 | Software stack (sklearn, XGBoost, LightGBM, CatBoost, PyTorch/TabNet, SHAP, Plotly, Matplotlib, Streamlit) | PARTIAL | Listed in `requirements.txt`, but 7 libraries are missing from the environment that produced the artifacts | Install; pin versions | P0 |

**Totals:** 23 requirements. COMPLETE 10, PARTIAL 5, MISSING 4, BROKEN 3, NOT VERIFIED 1. **Compliance = 10/23 = 43.5 %**, counting only verified complete items.

Hardware, OS and IDE requirements are not counted; they are trivially satisfied, since all training runs on CPU.

---

## 3. IEEE reference paper comparison

### 3.1 What the base paper (Qin et al., 2023) did

| Item | Base paper |
|---|---|
| Problem | Multi-level early warning of university course grades, with the COVID-19 / e-learning shift as an external factor |
| Data | Private data from Guilin Univ. of Electronic Technology, 2017–2022: more than 1 M cleaned records from academic, library, access-control and internet-log systems |
| Features | Student history (R), daily activities such as library and late-night internet use (A), course historical grade distributions (S), external environment such as credits and a COVID-19 e-learning flag (E) |
| Model | **SAL&EC** network. SAL: normalisation + 4 hidden layers predicting the score (SmoothL1). A ToRank/Statistics-extraction layer feeds EC: 4 hidden layers + a cost-sensitive SoftMax giving 3 warning levels. Leaky/RReLU, Adam (lr 1e-5), batch size 128 |
| Imbalance | SMOTE (data level) + multi-class Focal Loss (cost-sensitive) |
| Labels | Percentage scale, pass = 60, **warning threshold 65**; 3 levels (Normal / Attention / Warning) |
| Reported results | Overall accuracy **94.09 %**; 3-class MacroF1 **0.8221**; binary AUC **0.965**. Baselines: XGBoost-FM MacroF1 0.6231 / AUC 0.913; Hybrid 2D CNN 0.6205 / 0.896; KNN / DT / SVM AUC 0.825 / 0.887 / 0.873 |
| Explainability / UI | None (black box); no end-user software |
| Stated limitations | Accuracy declines over 4 years; cannot predict first-semester students; ethics of behavioural-data collection; model complexity |

### 3.2 What can be reproduced here

The UCI dataset has no course-history distributions, library or internet logs, or COVID flag. **The SAL&EC architecture, its features and its data cannot be faithfully reproduced.** Our approved abstract does not promise reproduction: it proposes an ensemble, two prediction pathways, SHAP and a dashboard. The repository nonetheless *names* many things "SAL-EC". The `SAL_EC_DualBranchNet` in `models.py` is never actually trained: torch was absent, so the MLP fallback was used. It also splits features at the column midpoint, not by any SAL/EC semantics. It should be presented as "inspired by", not as a reproduction.

### 3.3 Comparison table

| Aspect | IEEE paper | Our project | Enhancement | Evidence |
|---|---|---|---|---|
| Core problem | Multi-level course-grade warning | Final-grade regression + pass/fail + 3-tier risk; early-warning vs full-feature | **New**: dual pathway + explicit early-warning variant | `train.py`, `data_prep.py` |
| Input features | Institutional behavioural + course-history + COVID flag | UCI demographic, family, study, absence, alcohol, G1 (and G2 in full mode) | Alternative (different data) | `config.py` |
| Outputs | 3 warning levels (+ intermediate score) | Score (0–20), pass/fail, 3 risk tiers | Comparable outputs, different scale | metrics CSVs |
| Architecture | SAL&EC neural network | Stacking ensemble (LR, RF, SVM, GBM as saved) | Alternative implementation; **planned** 7-family stack not yet trained | §8 |
| Imbalance handling | SMOTE + Focal Loss | `class_weight="balanced"`; SMOTE flag exists but unused (imblearn absent); Focal Loss in un-trained torch net | Partially reproduced concept (not exercised) | `data_prep.py`, `models.py` |
| Early-warning strategy | Predict before course grade is available | Exclude G2/G3 explicitly, with assertion guard | **New, verified** | `build_feature_views` |
| Explainability | None | Planned SHAP; **currently fallback/heuristic only** | **Planned, not verified** | §10 |
| User interface | None | Flask API + React SPA + Streamlit app | **New**; partially working (§11) | `backend/`, `frontend/`, `app.py` |
| Evaluation | Acc, Precision, Recall, MacroF1, AUC | MAE, RMSE, R², Acc, P, R, F1, ROC-AUC, MacroF1 | Comparable metric families; **multiclass AUC currently buggy** | `evaluate.py` |
| Practical usability | Research model | Upload, what-if, intervention suggestions | **New** (what-if currently 500 locally) | `backend/app.py` |
| Compute | GPU-class NN on >1 M records | CPU, <1 k records, minutes | Lighter footprint | — |

**Quantitative superiority cannot be claimed.** The datasets, label definitions (pass ≥ 10/20 vs warning ≥ 65/100), class balance and protocols all differ. In particular, the existing claim "84.62 % High-Risk recall vs Qin's 74.47 %" compares different tasks on different data and must be removed. Our improvements are **functional**: the early-warning pathway, dashboard and (once implemented) SHAP explainability.

---

## 4. Dataset audit

| Item | MAT | POR |
|---|---|---|
| Source | UCI Student Performance (Cortez & Silva 2008), `data/raw/student-*.csv` | same |
| Records × raw columns | 395 × 33 | 649 × 33 |
| Missing values / duplicates | 0 / 0 | 0 / 0 |
| Pass rate (G3 ≥ 10) | 67.1 % | 84.6 % |
| G3 = 0 records (likely absent from exam) | 38 | 15 |
| Split | 80/20 stratified on risk tier, seed 42 → 316 / 79 | 519 / 130 |
| Test risk distribution (Low/Med/High) | 27 / 26 / 26 | 66 / 44 / 20 |
| Test fail count | 26 / 79 | 20 / 130 |

**Findings**

* ✅ The preprocessor is fitted on the training split only (`prepare_dataset`, step 6).
* ✅ G2 and G3 are excluded in early-warning mode, with an `assert` guard.
* ⚠️ **Transductive leakage, minor:** `relative_g1_cohort` and `relative_absence_cohort` are z-scores computed on the full dataset, test rows included, before the split. They use no target information, so the impact is small. It should still be moved after the split. (P2)
* ⚠️ **Label partly defined by features:** "Medium Risk" is assigned when `failures > 0` or `absences ≥ 12`, even if G3 ≥ 12. Models can partly re-learn this rule from inputs. Document it in the report, or define risk from G3 alone. (P2)
* ⚠️ G3 = 0 students (likely did not sit the exam) are kept as fails. Acceptable, but should be stated.
* ⚠️ **Model selection on the test set:** `train.py` picks the "best" model by test-set metrics. This is a slight optimistic bias; CV-based selection is preferred. (P2)
* `data/raw/student_data_sample.csv` (a synthetic schema) is used only by the upload normaliser, not in training.

---

## 5. Model implementation status (code vs. trained artifacts)

Verified by byte-scanning the pickles for class names and by `joblib.load`.

| Model (as labelled) | In code | Actually saved artifact | Trained / evaluated | In saved stack |
|---|---|---|---|---|
| Linear / Logistic Regression | ✅ | `LinearRegression` / `LogisticRegression` | ✅ | ✅ |
| Random Forest | ✅ | `RandomForest*` | ✅ | ✅ |
| SVM / SVR | ✅ | `SVC` / `SVR` | ✅ | ✅ |
| "XGBoost" | ✅ (with fallback) | **`GradientBoostingClassifier/Regressor` (sklearn)** | ✅ as GBM | ✅ as GBM |
| LightGBM | ✅ (added `ddcaff3`) | — none — | ❌ | ❌ |
| CatBoost | ✅ (fallback) | — none — | ❌ | ❌ |
| "TabNet" | ✅ (fallback) | **`MLPClassifier` / `MLPRegressor` (sklearn)** | ✅ as MLP | ❌ (not in stack, even in code) |
| "PyTorch Neural Network" | ✅ (fallback) | **`MLPClassifier` (sklearn)** | ✅ as MLP | ❌ |
| Stacking | ✅ 6 bases in code | **4 bases: LR, RF, SVM, GBM**; meta LR/Ridge; `cv=5` | ✅ | — |

Artifact load status in the local environment: **62 load, 58 fail.** All failures are either `MT19937 is not a known BitGenerator` (pickled under NumPy 2.x; local is 1.26) or `LogisticRegression has no attribute multi_class` (pickled under an older scikit-learn). The failures include every stacking, "XGBoost", "TabNet" and "PyTorch" artifact.

Other code issues:

* `train.py` calls `train_and_save_model` **twice per model**: once with a mode-specific name and once with a generic name. This doubles training time, and the generic artifacts (`regression_*`, `explainer.joblib`, `fitted_pipeline.joblib`, `test_predictions.csv`) are overwritten by whichever run was last (**full_feature_por**, which uses G2). Any fallback to those generic files in early-warning mode silently serves a full-feature model.
* `backend/app.py:get_predictions_df` falls back to using **G1 as the "predicted score"** if the predictions CSV is missing. That is a silent fake-prediction path.

---

## 6. Regression evaluation (G3, 0–20 scale; test set)

| Mode / dataset | Best model | MAE | RMSE | R² | Stacking R² | n_test |
|---|---|---|---|---|---|---|
| Early-warning MAT | "XGBoost" (=GBM) | 1.660 | 2.419 | 0.635 | 0.614 | 79 |
| Early-warning POR | Random Forest | 1.358 | 2.075 | 0.678 | 0.670 | 130 |
| Full-feature MAT | Random Forest | 0.723 | 0.993 | 0.939 | 0.935 | 79 |
| Full-feature POR | Random Forest | 0.948 | 1.668 | 0.792 | 0.788 | 130 |

The values are plausible for UCI. Adding G2 raises R² from about 0.64 to about 0.94 on MAT, which is the expected cost of early warning. Stacking does **not** beat the best single model in any configuration.

---

## 7. Classification evaluation

### 7.1 Binary pass/fail (positive class = Pass; threshold G3 ≥ 10)

| Mode / dataset | Best (by F1) | Acc | Prec | Rec | F1 | ROC-AUC | Stacking Acc / AUC |
|---|---|---|---|---|---|---|---|
| EW MAT | "TabNet" (=MLP) | 0.861 | 0.850 | 0.962 | 0.903 | 0.927 | 0.797 / 0.923 |
| EW POR | Random Forest | 0.900 | 0.945 | 0.936 | 0.941 | 0.955 | 0.877 / 0.946 |
| FF MAT | Stacking | 0.924 | 0.927 | 0.962 | 0.944 | 0.981 | — |
| FF POR | "XGBoost" (=GBM) | 0.939 | 0.955 | 0.973 | 0.964 | 0.966 | 0.923 / 0.966 |

**Additional verification (re-scored, early-warning RF):** PR-AUC for the *Fail* class is 0.798 (MAT) and 0.739 (POR). PR-AUC is not produced by the pipeline, although `evaluate.py`'s docstring claims it is.

**Naive baseline (not in the repository; computed during this audit): "Pass iff G1 ≥ 10"**

| Dataset | Baseline Acc | Baseline F1 (pass) | Baseline Fail-recall | Best early-warning model Acc |
|---|---|---|---|---|
| MAT | 0.785 | 0.838 | 0.692 | 0.861 |
| POR | 0.892 | 0.933 | 0.900 | 0.900 |

The early-warning gain over a one-line G1 rule is small, especially on POR. This baseline must appear in the report and viva to pre-empt the obvious examiner question.

Degenerate models: full-feature MAT "TabNet"/"PyTorch" predicts *Pass for everyone* (confusion matrix `[[0,26],[0,53]]`, AUC 0.516); full-feature POR has AUC 0.429.

The **positive class is "Pass"**, so reported recall is pass-recall. For an early-warning system, **Fail-recall** is the metric that matters and should be reported.

### 7.2 Three-tier risk (Low / Medium / High)

| Mode / dataset | Best (Macro-F1) | Acc | Macro-F1 | High-risk recall | Reported AUC | **Correct AUC** (RF, re-scored) |
|---|---|---|---|---|---|---|
| EW MAT | "TabNet" (=MLP) | 0.734 | 0.735 | 0.731 | 0.300 ❌ | RF: **0.872** |
| EW POR | "XGBoost" (=GBM) | 0.792 | 0.758 | 0.650 | 0.312 ❌ | RF: **0.909** |
| FF MAT | "XGBoost" (=GBM) | 0.886 | 0.888 | 0.885 | 0.273 ❌ | — |
| FF POR | Random Forest | 0.862 | 0.841 | 0.750 | 0.294 ❌ | — |

**Bug 1 (`evaluate.py`, multiclass AUC):** `roc_auc_score(y_t, y_prob, multi_class="ovr")` receives string labels. sklearn sorts them alphabetically (High, Low, Medium), while the probability columns are ordered (Low, Medium, High). Every reported multiclass AUC is therefore wrong. Fix: pass `labels=classes`.
**Bug 2:** `Warning_2_Recall` looks up the key `"Warning 2"`, but the classes are named `"High Risk"`, so it is always 0.0.

---

## 8. Stacking ensemble verification

* ✅ True stacking, not voting: `sklearn.ensemble.StackingClassifier/Regressor`, `cv=5` out-of-fold predictions feed a `LogisticRegression` / `Ridge(alpha=1)` meta-learner. Base learners are refit on full training data, the standard sklearn protocol.
* ✅ No leakage into the meta-learner: OOF predictions come from internal CV on the training split only.
* ❌ The saved stack contains **4 families** (LR, RF, SVM, sklearn-GBM). The abstract promises LR, RF, XGBoost, LightGBM, CatBoost, SVM **and TabNet**.
* ❌ TabNet is excluded from the stack even in current code (`stack_base` lists 6). `TabNetEstimator` is not a `BaseEstimator`, so `clone()` inside stacking would fail. It needs `get_params`/`set_params`.
* ⚠️ Stacking is never the best model except FF-MAT binary. Present it as a "robustness/stability" choice, not as "highest accuracy".

---

## 9. Early-warning verification

| Check | Result |
|---|---|
| Early features | Demographic, family, study, alcohol, absences, failures, **G1** (first-period grade) + 8 engineered |
| Downstream grades | G2 (2nd period) and G3 (final target) |
| G2/G3 excluded from training and inference | ✅ `build_feature_views` drops them and asserts; separate early-warning preprocessor (65 features) vs full (66, includes G2) |
| Target-derived information in features | ✅ None (risk/pass labels built from G3 and excluded from X) |
| Full vs early comparison | ✅ Trained and saved separately; MAT R² 0.94 → 0.64, binary acc 0.92 → 0.86 |
| Risk categorisation logic | High: G3 < 10; Medium: 10 ≤ G3 < 12 **or** failures > 0 **or** absences ≥ 12; Low otherwise. Explicit and consistent (`create_targets`) |
| Dashboard differentiates the modes | ✅ The API takes `mode=early_warning|full_feature`, and the frontend passes `mode`. ⚠️ Generic fallback artifacts are full-feature (§5) |
| Not a renamed full model | ✅ Verified: different feature counts and different metrics |

**Verdict: COMPLETE.** The early-warning pathway is genuine. Recommended (P2): add a "pre-semester" variant without G1 to show the lead-time trade-off, and report the G1 baseline.

---

## 10. SHAP explainability verification

| Check | Result |
|---|---|
| `shap` installed when artifacts were built | ❌ (all `is_shap=False`) |
| Global explanations | EW-MAT: **uniform 1/65 for every feature** (explained model was the MLP, which has no `feature_importances_`, and no `y_eval` was passed). EW-POR, FF-MAT, FF-POR: RF Gini importance, mislabelled "Permutation Feature Attribution" |
| Local explanations | `_surrogate_local_attribution`: `(x − background_mean) × global_importance`. A heuristic, not Shapley values |
| Model alignment | ❌ Explainer is built on the *best risk model*, while the dashboard's what-if and upload use the *stacking* models. The explanation and the prediction come from different models |
| SAL vs EC decomposition | ❌ Always 0 % / 0 % (`sal_indices`/`ec_indices` empty) |
| Class targeted in local SHAP (when SHAP present) | ⚠️ `target_class_idx=1` = Medium Risk, not High Risk |
| Correlation vs causation | ✅ Disclaimers present in the outputs |
| UI labelling | ❌ Frontend labels these values "SHAP Impact" / "Global SHAP" (`RiskListView.jsx`, `InsightsView.jsx`), which is misleading |

**Verdict: MISSING.** The plumbing (ModelExplainer, API fields, charts) exists, so the fix is small (§16).

---

## 11. Dashboard audit

**Implementations present:** (a) Flask API `backend/app.py` + React/Vite SPA `frontend/` (views: Dashboard, Risk list, Insights, Benchmarks, What-If, Upload, Interventions); (b) Streamlit `app.py` (duplicate of `legacy_streamlit_app.py`).

**API smoke test (Flask test client, local environment):**

| Endpoint | Status | Notes |
|---|---|---|
| `GET /api/overview` | 200 | Reads predictions CSV |
| `GET /api/students` | 200 | Ranked at-risk list ✅ |
| `GET /api/benchmarks` | 200 | Shows buggy AUCs and duplicate TabNet/PyTorch rows |
| `GET /api/student/<id>` | **500** | Stacking artifact fails to unpickle |
| `GET /api/ai-insights` | **500** | Same cause |
| `POST /api/what-if` | **500** | Same cause |

**Root cause:** the artifacts were pickled with NumPy 2.x and an older scikit-learn; the local environment has NumPy 1.26 and sklearn 1.7.2. `requirements.txt` has no upper pins, so a deployment may or may not load them. **The deployed Render/Vercel instance was not checked.**

Other findings:

* Pass/fail shown in the watchlist is computed as `predicted_score ≥ 10` from the regressor (`train.py`); the trained **binary classifier is never used by the dashboard**.
* Streamlit `app.py`: **NOT VERIFIED** (streamlit not installed). It uses the same artifact loader, so the same load failures are expected.
* The browser UI was **not** exercised in this audit.

---

## 12. Results and performance tables

| Model | Task | Dataset/split | Key metrics (test) | Training time | Status |
|---|---|---|---|---|---|
| RF Regressor | Regression | EW-POR, 519/130 | MAE 1.36, RMSE 2.08, R² 0.678 | not logged | Valid, reproduced |
| "XGBoost" (GBM) Regressor | Regression | EW-MAT, 316/79 | MAE 1.66, RMSE 2.42, R² 0.635 | not logged | Valid as GBM; mislabelled |
| Stacking Regressor | Regression | EW-MAT / EW-POR | R² 0.614 / 0.670 | not logged | Valid (4-base stack) |
| RF Classifier | Pass/fail | EW-MAT | Acc 0.785, ROC-AUC 0.890, PR-AUC(fail) 0.798 | not logged | Valid, reproduced |
| RF Classifier | Pass/fail | EW-POR | Acc 0.900, ROC-AUC 0.955, PR-AUC(fail) 0.739 | not logged | Valid, reproduced |
| Stacking Classifier | Pass/fail | EW-MAT / EW-POR | Acc 0.797 / 0.877, AUC 0.923 / 0.946 | not logged | Valid (4-base) |
| "TabNet" (MLP) | Pass/fail | EW-MAT | Acc 0.861, AUC 0.927 | not logged | **Mislabelled**: not TabNet |
| RF Classifier | 3-tier risk | EW-MAT / EW-POR | Macro-F1 0.722 / 0.713; correct AUC 0.872 / 0.909 | not logged | Valid; reported AUC wrong |
| Stacking Classifier | 3-tier risk | FF-MAT | Macro-F1 0.851, High-risk recall 0.846 | not logged | Valid (4-base) |
| G1 ≥ 10 rule | Pass/fail | EW-MAT / EW-POR | Acc 0.785 / 0.892 | — | Audit baseline |
| LightGBM, CatBoost, TabNet (real) | all | — | — | — | **No results exist** |

Train/test gaps: training-set metrics are not logged, so overfitting cannot be quantified from the artifacts. Single 80/20 split with no CV confidence intervals. With n_test = 79 (MAT), one student equals 1.3 accuracy points, so differences under about 3–4 points between models are not meaningful.

---

## 13. Verified enhancements (relative to the base paper)

| Enhancement | Status |
|---|---|
| Explicit early-warning feature view with leakage assertion, plus a full-feature comparison | **Verified** |
| Dual prediction pathways (regression + pass/fail) plus 3-tier risk | **Verified** |
| Genuine OOF stacking ensemble (4 families as saved) | **Verified** (partial vs abstract) |
| Interactive dashboard: at-risk list, overview, benchmark tables | **Verified at API level**; browser not verified |
| What-if simulation, CSV upload scoring, intervention suggestions | **Implemented, not working locally** (500) |
| SHAP global/local explanations | **Planned, not implemented in artifacts** |
| 7-family ensemble incl. TabNet, LightGBM, CatBoost | **Planned, not trained** |
| Quantitative superiority over Qin et al. | **Not supported** (incompatible data, labels and protocol) |

---

## 14. Missing requirements

R9 XGBoost (real), R10 LightGBM, R11 CatBoost, R13 TabNet, R14 full stack, R15/R16 SHAP, R17 Streamlit verification, R19/R20/R22 dashboard inference endpoints, R21 benchmark display correctness, R23 environment. See §2.

---

## 15. Bugs and risks

| # | Severity | Location | Issue |
|---|---|---|---|
| B1 | Critical | `src/evaluate.py:evaluate_multiclass_risk` | Multiclass ROC-AUC label-order mismatch → all reported AUCs (~0.3) wrong |
| B2 | High | `src/evaluate.py` | `Warning_2_Recall` key mismatch → always 0.0 |
| B3 | Critical | artifacts / `requirements.txt` | 58/120 artifacts unloadable (NumPy/sklearn pickle skew); no version pins |
| B4 | Critical | training env | TabNet, PyTorch NN, XGBoost silently replaced by sklearn fallbacks while keeping their names |
| B5 | High | `src/explain.py`, frontend | Non-SHAP attributions labelled "SHAP"; uniform-importance output for EW-MAT |
| B6 | High | `train.py` | Generic artifacts overwritten by the last run (full-feature POR) → possible G2 leakage via fallback paths in early-warning mode |
| B7 | Medium | `src/explain.py` | Explainer model ≠ prediction model; SAL/EC indices empty; local target class = Medium not High |
| B8 | Medium | `backend/app.py:get_predictions_df` | Silent fallback uses G1 as the "prediction" |
| B9 | Medium | `train.py` | Each model fitted twice; model selection on test set |
| B10 | Medium | dashboard | Pass/fail uses the regressor threshold, not the binary classifier |
| B11 | Low | `data_prep.py` | Cohort z-scores computed before the split |
| B12 | Low | `models.py` | `SAL_EC_DualBranchNet` splits features at the midpoint, not by SAL/EC groups |
| B13 | Doc | `README.md`, `audit-reports/02,05,06,09` | Unsupported claims (100 % coverage, 7 families, SHAP, +10.15 % over Qin) |
| B14 | Low | tests | 49 tests pass but do not catch B1/B2/B4 (they check keys and shapes, not correctness) |

---

## 16. Prioritised completion roadmap

| Task | Current status | Minimum fix | Est. time | Priority |
|---|---|---|---|---|
| T1 Reproducible environment | 7 libs missing; pickle skew | Fresh venv; install shap, catboost, pytorch-tabnet, lightgbm, streamlit, seaborn, flask-cors, imbalanced-learn; **pin** numpy/sklearn/xgboost versions in `requirements.txt` | 30–45 min | P0 |
| T2 Fix evaluation bugs | B1, B2; no PR-AUC; no fail-recall | `roc_auc_score(..., labels=classes)`; High-Risk recall key; add PR-AUC and Fail-recall; 2 regression tests | 30–40 min | P0 |
| T3 Make TabNet stackable | Not a `BaseEstimator`; excluded from stack | Subclass `BaseEstimator`/`ClassifierMixin`/`RegressorMixin`; add `("tabnet", …)` to the three stacks; bounded config (n_d=n_a=8, n_steps=3, max_epochs=50, patience 10, CPU) | 45–60 min | P0 |
| T4 Fail-loud on fallbacks | Silent sklearn fallbacks | In `train.py`, abort (or log the real class) if xgboost/lightgbm/catboost/tabnet are missing; remove double fit and generic-artifact overwrite (B6, B9) | 30 min | P0 |
| T5 Retrain all 4 configurations | Stale artifacts | `python train.py --mode both --dataset both` (≈1 k rows; est. **10–25 min CPU**, dominated by TabNet inside 5-fold stacking ×3 tasks ×4 configs) | 30–45 min incl. checks | P0 |
| T6 Real SHAP | Fallback only | TreeExplainer on the best tree model, and/or KernelExplainer (background 50, nsamples ≈200) on the **deployed stacking model** for the High-Risk / Fail class; precompute global on the test set; fix SAL/EC indices and target class | 1.5–2 h | P0 |
| T7 Dashboard inference + labelling | 3 endpoints 500; misleading labels | Verify endpoints after T1/T5; use the binary classifier for pass/fail; show explainer method honestly; remove the G1 fallback (B8) | 1–1.5 h | P0 |
| T8 Streamlit verification | Not verified | `streamlit run app.py`; fix load paths; smoke test all pages in the browser | 45–60 min | P1 |
| T9 Honest results section | Docs overclaim | Rewrite README audit section and `audit-reports/05,06,09`: real families, correct AUCs, G1 baseline, no cross-dataset superiority claim | 1 h | P1 |
| T10 End-to-end browser check | Not done | Run Flask + SPA locally; exercise every view | 30 min | P1 |
| T11 Pre-split cohort features; CV-based model selection | Minor leakage/bias | Compute cohort stats on train; select best by 5-fold CV score | 45 min | P2 |
| T12 SMOTE / Focal-loss ablation (paper concepts) | Flag unused | Run `--use-smote`; report the delta | 30 min | P2 |
| T13 Pre-semester (no-G1) early-warning variant | Not present | Add mode `pre_semester` dropping G1 | 30–45 min | P2 |

---

## 17. Estimated implementation time

| Bucket | Tasks | Realistic time |
|---|---|---|
| P0 (abstract compliance + working demo) | T1–T7 | **5.5–7 h** |
| P1 (verified demo + honest documentation) | T8–T10 | **2.25–2.5 h** |
| **P0 + P1 total** | | **≈ 8–10 h** |
| P2 (optional rigour) | T11–T13 | 1.75–2 h |

Training compute is small (UCI ≈ 1 k rows, CPU). The time is dominated by integration and verification, not training.

---

## 18. Final project readiness assessment

| Milestone | Ready? | Rationale |
|---|---|---|
| Zeroth review (design / progress) | **Yes, with honest framing** | Architecture, data pipeline, early-warning design, working stacking, API and SPA exist; gaps can be presented as in-progress |
| Final review | **No** | TabNet, CatBoost, LightGBM, real XGBoost and SHAP, all explicitly promised in the abstract, are absent from the trained system; reported metrics contain bugs; docs overclaim |
| Live demonstration | **No (locally)** | Per-student explanation, insights and what-if endpoints fail; Streamlit unverified |

**Bottom line:** the project is structurally sound and its existing results are reproducible and leakage-guarded. It does not yet satisfy the abstract because the trained artifacts were produced in an environment that silently substituted fallbacks for 4 of the 7 promised model families and for SHAP. P0 + P1 (≈ 8–10 h) closes every gap without redesign.

---

## Appendix A – Supersession note for prior audit documents

| Prior claim | Location | Audit finding |
|---|---|---|
| "100.0 % requirement coverage" | `09_final_audit_summary.md`, README | 43.5 % verified complete |
| "7 model families … all active" | `09`, `BUG-03` note | 4 families in trained stack; TabNet/PyTorch/XGBoost are fallbacks |
| "SHAP global/local attributions delivered" | `06`, `09` | No SHAP values in any artifact |
| "+10.15 % High-Risk recall vs Qin et al." | `09` | Not a valid comparison (different data, labels, task) |
| "49 passed (100 %)" | README | True (reproduced), but tests do not check metric correctness |

---
---

# Part B – Implementation Log (Phases 1–3)

**Date:** 2026-12-01 · **Wall-clock:** 14:00 → 14:55 (≈ 54 min) · **Training compute:** 1,769 s (29.5 min) · **Commits:** none

## B1. Changes implemented

### Phase 1 – Environment
| Item | Result |
|---|---|
| Isolated environment | `.venv/` (Python 3.10.0, git-ignored) |
| Pinned specification | `requirements-lock.txt` (84 packages, `pip freeze`, CPU PyTorch index) |
| Key versions | numpy 2.2.6, scikit-learn 1.7.2, xgboost 3.2.0, lightgbm 4.7.0, catboost 1.2.10, torch 2.14.1+cpu, pytorch-tabnet 4.1.0, shap 0.49.1, streamlit 1.65.0, flask 3.1.3, flask-cors 6.0.5, pytest 8.4.2 |
| Genuine imports verified | `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`, `TabNetClassifier/Regressor` (a TabNet test fit succeeded) |
| Incident | pytest 9.2 crashes on Python 3.10.0 (`NodeId._str_cache`) → pinned pytest 8.4.2 |

### Phase 2 – Evaluation and training corrections
| Audit issue | Fix | File |
|---|---|---|
| B1 multiclass ROC-AUC label order | Labels mapped to ordinal indices that match the probability columns | `src/evaluate.py` |
| B2 `Warning_2_Recall` always 0 | New `High_Risk_Recall` = recall of the most severe class; legacy key kept as an alias | `src/evaluate.py` |
| Missing Fail-recall / PR-AUC | Added `Fail_Precision`, `Fail_Recall`, `PR_AUC_Fail` (Fail as positive class). Errors are logged, not silently swallowed | `src/evaluate.py` |
| B4 silent fallbacks | `require_model_backends()` raises `ImportError` if xgboost, lightgbm, catboost, torch or pytorch-tabnet is missing. All sklearn substitutes removed from the factories and the PyTorch estimator | `src/models.py`, `train.py` |
| B9 duplicate training | Each model is fit exactly once | `train.py` |
| B6 generic artifact overwrites | Only configuration-specific files are written; `--output-dir` enables staging | `train.py` |
| Full-feature artifacts usable in early-warning mode | Dashboard loaders accept only `early_warning` or `full_feature` × `mat` or `por`, load only exact-prefix files and raise if missing. The G1-based fake-prediction fallback is removed (B8) | `backend/app.py`, `app.py` (`legacy_streamlit_app.py` untouched) |
| B9 model selection on the test set | Selection by 5-fold CV on the training split (RMSE / ROC-AUC / macro-F1). The test set is used once, for final evaluation | `train.py` |
| B11 cohort features computed before the split | New `CohortRelativeFeatures` transformer, fitted on the training split, as the first step of the saved preprocessor. This also fixes single-row dashboard inference, where these features were always 0 | `src/data_prep.py` |
| Watch-list pass/fail came from the regressor | `predicted_pass_fail` now comes from the CV-selected binary classifier (`prob_fail` added; the regressor-derived value kept as `predicted_pass_fail_from_score`) | `train.py` |
| Explainer generation | Made opt-in (`--explain`), deferred to Phase 4 | `train.py` |

The leakage guards were preserved and strengthened: the `build_feature_views` assertions are unchanged, and `train.py` adds a second check that aborts if G2 or G3 appears in early-warning features.

### Phase 3 – Genuine models and retraining
* `TabNetSklearnClassifier` / `TabNetSklearnRegressor` are scikit-learn estimators wrapping genuine `pytorch_tabnet` models. They are clonable and stackable, with the target standardised for regression.
  * Early stopping uses a split from the fit data only.
  * If that split cannot represent every class (tiny folds), TabNet trains for the fixed epoch budget instead. This was never triggered on the UCI data.
* `PyTorchTabularEstimator` is now a scikit-learn classifier, seeded and without fallback. It is labelled supplementary and is not in the stack.
* Every stack contains 7 families: `lr/rf/svm|svr/xgb/lgb/cb/tabnet`. The meta-learner is LogisticRegression (`stack_method="predict_proba"`) or Ridge, with `cv=5` out-of-fold predictions.

**Bounded CPU training configuration (no hyperparameter search)**

| Model | Settings |
|---|---|
| Linear / Logistic Regression | defaults; LR `max_iter=2000`, `class_weight="balanced"` |
| Random Forest | 200 trees, `max_depth=10`, balanced |
| SVM / SVR | RBF, C=1, `probability=True`, balanced |
| XGBoost | 100 rounds, depth 4, lr 0.08, subsample/colsample 0.9 |
| LightGBM | 100 rounds, depth 6, 15 leaves, lr 0.08, `min_child_samples=10`, balanced |
| CatBoost | 100 iterations, depth 6, lr 0.08, `auto_class_weights="Balanced"` |
| TabNet | n_d=n_a=8, n_steps=3, gamma 1.3, lambda_sparse 1e-3, lr 0.02, ≤50 epochs, patience 10, batch 64 / virtual 32, CPU |
| Stacking | 7 bases above, 5-fold OOF, parallel over bases |
| Split / CV | 80/20 stratified on risk tier, seed 42; 5-fold CV for selection |

### Execution and promotion
| Step | Result |
|---|---|
| Smoke test (`--fast-dev`, early-warning MAT) | 60 s; stack members verified genuine |
| Benchmark (full early-warning MAT incl. CV) | **386 s**; projected remaining ≈ 25 min (< 60-min limit) |
| Benchmark attempt 1 | Failed after regression: the PyTorch estimator was not clonable → fixed, rerun |
| Full staging run (4 configurations) | EW-MAT 386 s, EW-POR 540 s, FF-MAT 332 s, FF-POR 512 s = **1,769 s** |
| Staged validation (`scripts/validate_artifacts.py`) | **PASSED** for 112 artifacts (after a validator fix: CatBoost reports `n_features_in_=0` after unpickling) |
| Promotion (`scripts/promote_artifacts.py`) | Same-volume renames with automatic rollback. Old set → `artifacts/_archive_pre_phase3_2026-11-24/`; logs → `artifacts/PROMOTION_LOG.json`, `artifacts/run_info/` |
| Post-promotion validation | **PASSED** (all 4 configurations, 28 artifacts each) |

## B2. Model verification (actual classes in the promoted artifacts)

| Family | Saved estimator class (verified by reload) | In every stack |
|---|---|---|
| Linear / Logistic | `sklearn.linear_model.LinearRegression` / `LogisticRegression` | ✅ |
| Random Forest | `sklearn.ensemble.RandomForest{Regressor,Classifier}` | ✅ |
| SVM | `sklearn.svm.SVR` / `SVC` | ✅ |
| XGBoost | `xgboost.sklearn.XGB{Regressor,Classifier}` | ✅ |
| LightGBM | `lightgbm.sklearn.LGBM{Regressor,Classifier}` | ✅ |
| CatBoost | `catboost.core.CatBoost{Regressor,Classifier}` | ✅ |
| TabNet | `src.models.TabNetSklearn*` → `pytorch_tabnet.tab_model.TabNet{Regressor,Classifier}` | ✅ |
| PyTorch NN (supplementary) | `src.models.PyTorchTabularEstimator` (real torch network) | ✗ (by design) |

All 12 stacks (3 tasks × 4 configurations) were verified to contain all 7 fitted members. All 104 model files, 8 preprocessor files and 4 prediction sets reload in the pinned environment.

## B3. Verified test-set metrics (promoted artifacts, recomputed after reload)

**Legend:** **CV-selected** = the model chosen by 5-fold CV on training data (the deployed choice); *Stacking* = the 7-family stacking ensemble. CV scores are on the training split; all other numbers are on the untouched test split (MAT n=79, POR n=130).

### Early-warning (G2 and G3 excluded)
| Config / task | CV-selected model | Its test metrics | Stacking test metrics | Best test model (info only) |
|---|---|---|---|---|
| EW-MAT regression | Random Forest | MAE 1.666, RMSE 2.585, R² 0.583 | RMSE 2.490, R² 0.614 | CatBoost R² 0.680 |
| EW-MAT pass/fail | CatBoost | Acc 0.785, F1 0.835, **Fail-recall 0.731**, ROC-AUC 0.912, PR-AUC(fail) 0.839 | Acc 0.797, Fail-rec 0.654, AUC 0.915 | SVM Fail-rec 0.846 |
| EW-MAT risk | CatBoost | Acc 0.760, Macro-F1 0.759, **High-risk recall 0.731**, AUC 0.885 | Macro-F1 0.710, HR-rec 0.769, AUC 0.865 | TabNet HR-rec 0.923 |
| EW-POR regression | Stacking | MAE 1.409, RMSE 2.118, R² 0.664 | (same) | RF R² 0.680 |
| EW-POR pass/fail | CatBoost | Acc 0.923, F1 0.954, **Fail-recall 0.80**, ROC-AUC 0.938, PR-AUC(fail) 0.658 | Acc 0.908, Fail-rec 0.60, AUC 0.948 | LR Fail-rec 0.90 |
| EW-POR risk | CatBoost | Acc 0.785, Macro-F1 0.759, **High-risk recall 0.75**, AUC 0.922 | Macro-F1 0.766, HR-rec 0.70, AUC 0.925 | — |

### Full-feature (G2 included, G3 never a predictor)
| Config / task | CV-selected model | Its test metrics | Stacking test metrics |
|---|---|---|---|
| FF-MAT regression | Random Forest | MAE 0.729, RMSE 1.025, R² 0.935 | R² 0.944 |
| FF-MAT pass/fail | Stacking | Acc 0.911, Fail-recall 0.846, AUC 0.980, PR-AUC(fail) 0.957 | (same) |
| FF-MAT risk | Stacking | Acc 0.823, Macro-F1 0.826, High-risk recall 0.808, AUC 0.945 | (same) |
| FF-POR regression | Stacking | MAE 0.956, RMSE 1.710, R² 0.781 | (same) |
| FF-POR pass/fail | XGBoost | Acc 0.931, Fail-recall 0.70, AUC 0.958, PR-AUC(fail) 0.870 | Acc 0.923, AUC 0.966 |
| FF-POR risk | CatBoost | Acc 0.854, Macro-F1 0.839, High-risk recall 0.85, AUC 0.953 | Macro-F1 0.794, AUC 0.951 |

### Comparison with existing valid baselines
| Comparison | Old (archived) | New | Comment |
|---|---|---|---|
| Multiclass ROC-AUC, EW-MAT RF | 0.321 reported (bug) / 0.872 correct | 0.880 | Bug fixed; values now plausible |
| EW-MAT binary RF | Acc 0.785, AUC 0.890 | Acc 0.797, AUC 0.888 | Consistent (RF now 200 trees) |
| EW-MAT linear regression | R² 0.5704 | R² 0.5704 | Identical: train-fitted cohort scaling does not affect a linear model |
| "Pass iff G1 ≥ 10" rule, EW-MAT | Acc 0.785, Fail-recall 0.692 | CV-selected CatBoost: Acc 0.785, Fail-recall 0.731, ROC-AUC 0.912 | Same accuracy. ML gains Fail-recall and a ranked risk score; it is **not** more accurate |
| "Pass iff G1 ≥ 10" rule, EW-POR | Acc 0.892, Fail-recall 0.90 | CatBoost: Acc 0.923, Fail-recall 0.80 | +3.1 pts accuracy, −10 pts Fail-recall |

### Honest interpretation
* **Stacking is not superior.** CV selected it in 4 of 12 task configurations. On the test set it is never clearly better than the best single model (differences of 1–3 points; with n_test = 79, one student is 1.3 points). Present it as a robust, consistently competitive ensemble, not as the most accurate model.
* **TabNet is genuine but weak on this data.** Its CV scores are the lowest in every task; it is expected to underperform gradient boosting on fewer than 1,000 rows. It is included because the abstract requires it, and contributes as one stack member.
* **Gradient boosting (CatBoost / XGBoost) is the strongest single family** in early-warning mode.
* Test-set single-split results carry high variance. The CV scores in the metrics CSVs are the more reliable model-ranking evidence.
* No claim of superiority over Qin et al. (2023) is made: the data, labels and protocol are not comparable (§3).

## B4. Tests

| Suite | Result |
|---|---|
| Full suite (`.venv`, `pytest -q`) | **59 passed** in 52 s (was 49 + 3 numerical metric tests + 7 Phase 2/3 tests) |
| New numerical tests (`tests/test_evaluate.py`) | Multiclass AUC = 1.0 on ordinal columns (and proves the old computation was < 0.9); High-risk recall = 0.5; Fail-recall 1.0, Fail-precision 2/3, ROC-AUC 5/6, PR-AUC(fail) 5/6 (hand-derived) |
| New tests (`tests/test_phase23_corrections.py`) | Train-only cohort statistics (exact values); preprocessor statistics come from the training split; G2/G3 absent from early-warning features; genuine, clonable TabNet; all 7 families in each of the 3 stacks; no sklearn stand-ins; backend rejects unknown or cross-mode configurations |
| Artifact validation | `scripts/validate_artifacts.py artifacts` → PASSED (writes `artifacts/validation_report.json`) |
| Backend smoke test (Flask test client, all 4 configurations) | 24/24 calls → HTTP 200, including `/api/student/<id>`, `/api/ai-insights` and `/api/what-if`, which previously returned 500 |

## B5. Updated compliance matrix (changes only)

| ID | Requirement | Before | Now | Evidence |
|---|---|---|---|---|
| R9 | XGBoost | PARTIAL | **COMPLETE** | `xgboost.sklearn.XGB*` artifacts + metrics |
| R10 | LightGBM | PARTIAL | **COMPLETE** | `lightgbm.sklearn.LGBM*` artifacts + metrics |
| R11 | CatBoost | MISSING | **COMPLETE** | `catboost.core.CatBoost*` artifacts + metrics |
| R13 | TabNet | MISSING | **COMPLETE** | `pytorch_tabnet` inner models verified |
| R14 | 7-family stacking | PARTIAL | **COMPLETE** | 12/12 stacks with 7 fitted members |
| R19 | Individual student explanation | BROKEN | **PARTIAL** | Endpoint 200, but attributions empty until SHAP (Phase 4) |
| R20 | Global importance view | BROKEN | **BROKEN** | Endpoint 200 but returns a **hardcoded placeholder** (`sal_vs_ec` 65/35, labelled "SHAP Attribution") when no explanation exists (`backend/app.py:450-454`) — fix in Phase 4 |
| R21 | Performance visualisation | PARTIAL | PARTIAL | API now serves correct metrics; UI not yet browser-verified, and the new metric columns (Fail-recall, PR-AUC) are not shown yet |
| R22 | Real-time prediction (what-if) | BROKEN | **COMPLETE** (API level) | 200 for all 4 configurations |
| R23 | Software stack | PARTIAL | **COMPLETE** | All libraries installed, pinned and used |
| R15/R16 | SHAP global / local | MISSING | MISSING | Deferred to Phase 4 (shap 0.49.1 now installed) |
| R17 | Streamlit dashboard | NOT VERIFIED | NOT VERIFIED | Streamlit installed; app not yet run |

**Totals: COMPLETE 17, PARTIAL 2, MISSING 2, BROKEN 1, NOT VERIFIED 1 → 17/23 = 73.9 %** (was 10/23 = 43.5 %).

## B6. Remaining work and updated estimates

| Phase | Task | Estimate | Priority |
|---|---|---|---|
| 4 – SHAP | TreeExplainer on the CV-selected tree models (CatBoost / XGBoost / RF) for the pass/fail and risk tasks. Precompute global SHAP on test sets; per-student local SHAP for the High-Risk / Fail class. For a deployed Stacking model, use KernelExplainer with a small background (≈50) and nsamples ≈200. Fix SAL/EC indices; replace the hardcoded insights placeholder; label methods honestly | **1.5–2 h** | P0 |
| 5 – Dashboard | Show Fail-recall / PR-AUC / CV score / selected model in benchmarks; use the binary classifier output in views; remove misleading "SHAP" labels until real; resolve the prediction-model mismatch (what-if uses stacking, watch-list uses the CV-selected model — pick one and document it) | **1–1.5 h** | P0 |
| 6 – Verification | Run Streamlit `app.py` and the Flask + React SPA in a browser; smoke-test every view | **1–1.25 h** | P1 |
| 7 – Documentation | Rewrite the README audit section and `audit-reports/05, 06, 09` with these numbers; add the G1 baseline; remove the "+10.15 % vs Qin" claim | **≈ 1 h** | P1 |
| Optional | SMOTE ablation; pre-semester (no-G1) variant; repeated-CV confidence intervals | 1.5–2 h | P2 |

**Remaining P0 + P1: ≈ 4.5–5.75 h.**

### Operational notes
* `requirements.txt` (unpinned) and `backend/requirements.txt` are unchanged. Deployments should use `requirements-lock.txt` or matching pins, otherwise the new artifacts may not reload. `backend/requirements.txt` lacks xgboost, lightgbm, catboost, torch and pytorch-tabnet, which the new stacks need to unpickle. Update it before the next Render deploy.
* `artifacts/` now holds the new set (≈131 MB of models) plus the archive (≈95 MB). In git these appear as deleted, modified and new files. Nothing has been committed; decide whether the archive should be committed or kept locally only.
* `artifacts_staging/smoke/` (smoke-test outputs) and `artifacts_staging/*.log` can be deleted; copies of the logs are in `artifacts/run_info/`.
* Rollback: reverse the moves listed in `artifacts/PROMOTION_LOG.json`.

---
---

# Part C – Implementation Log (Phase 4: Genuine SHAP Explainability)

**Date:** 2026-12-01 · **Wall-clock:** 17:07 → 17:25 (≈ 18 min after approval) · **SHAP computation:** 265 s (4.4 min) · **Retraining:** none · **Commits:** none

## C1. What was implemented

| Component | Change |
|---|---|
| `src/shap_explain.py` (new) | Explainer selection, explicit class targeting, output-space bookkeeping, one-hot → original-feature aggregation, explicit feature groups, cached global/local summaries, bounded on-demand explanation, explicit `unavailable` payload |
| `scripts/precompute_shap.py` (new) | Reloads the CV-selected model of each configuration × task (from the run manifest). Verifies that the saved preprocessor reproduces the test matrix and that the watch-list student order matches. Explains every held-out test student |
| `scripts/validate_shap.py` (new) | Independent validator (identity, dimensions, leakage, additivity, target-class mathematics, watch-list alignment, non-uniformity, on-demand reproducibility) |
| `src/deployment.py` (new) | Shared loader for Flask and Streamlit: exact-configuration artifacts; **CV-selected models** for predictions, what-if and explanations; SHAP artifacts attached only if the SHA-256 matches the deployed model file |
| `backend/app.py` | `/api/student/<id>` returns genuine local SHAP for the risk (High Risk), binary (Fail) and regression tasks. `/api/ai-insights?task=` returns genuine global SHAP. Hardcoded 68/32 and 65/35 "SHAP" splits removed. What-if and upload now use the CV-selected models |
| `app.py` (Streamlit) | Local and global SHAP views use the shared loader and genuine artifacts. Misleading placeholder messages removed; method, model, target and units shown. Layout unchanged |
| `frontend/src/views/InsightsView.jsx`, `RiskListView.jsx` | Fabricated 67/33 and 65/35 defaults removed. The donut shows the 3 calculated SHAP groups; method, model, target and units caption; explicit "unavailable" message. `frontend/dist` rebuilt (`npm ci && npm run build`) |
| `src/explain.py` (`ModelExplainer`, legacy) | The uniform 1/N fallback is replaced by an explicit `unavailable` status. Non-SHAP fallbacks are labelled "(not SHAP)". The heuristic local surrogate is labelled as heuristic. The default local target is the most severe class |

## C2. Explainers per deployed model (all 12, verified)

| Configuration | Task (target) | Deployed model (CV-selected) | Explainer | Output space | n | Time | Max additivity error |
|---|---|---|---|---|---|---|---|
| EW-MAT | regression (G3) | Random Forest | `shap.TreeExplainer` | prediction (grade) | 79 | 0.4 s | 2.5e-14 |
| EW-MAT | binary (**Fail**) | CatBoost | `shap.TreeExplainer` | log-odds | 79 | 0.3 s | 4.4e-15 |
| EW-MAT | risk (**High Risk**, code 2) | CatBoost | `shap.TreeExplainer` | raw softmax logit | 79 | 0.2 s | 1.3e-15 |
| EW-POR | regression | Stacking (7 families) | `shap.PermutationExplainer` | prediction | 130 | 93.7 s | 1.1e-14 |
| EW-POR | binary (Fail) | CatBoost | `shap.TreeExplainer` | log-odds | 130 | 0.2 s | 6.2e-15 |
| EW-POR | risk (High Risk) | CatBoost | `shap.TreeExplainer` | raw softmax logit | 130 | 0.2 s | 1.6e-15 |
| FF-MAT | regression | Random Forest | `shap.TreeExplainer` | prediction | 79 | 0.2 s | 3.4e-14 |
| FF-MAT | binary (Fail) | Stacking | `shap.PermutationExplainer` | probability | 79 | 42.0 s | 2.8e-09 |
| FF-MAT | risk (High Risk) | Stacking | `shap.PermutationExplainer` | probability | 79 | 47.8 s | 1.5e-11 |
| FF-POR | regression | Stacking | `shap.PermutationExplainer` | prediction | 130 | 79.9 s | 3.0e-09 |
| FF-POR | binary (Fail) | XGBoost | XGBoost native TreeSHAP (`pred_contribs=True`) | log-odds | 130 | 0.02 s | 2.6e-06 (float32) |
| FF-POR | risk (High Risk) | CatBoost | `shap.TreeExplainer` | raw softmax logit | 130 | 0.3 s | 2.7e-15 |

**Configuration details**

* **TreeExplainer:** default path-dependent mode (no background needed); exact.
* **PermutationExplainer (stacks):** Independent masker, fixed background of 25 training rows (seed 42), `max_evals = 2 × n_features + 1` (131 or 133). This is the measured minimum valid budget: one antithetic permutation. Additivity is exact; the values are an unbiased Monte-Carlo estimate of the Shapley values, not exact Shapley values.
  * *Limitation:* the Independent masker perturbs one-hot columns of the same original feature independently.
* **XGBoost:** shap 0.49.1's `TreeExplainer` cannot parse XGBoost 3.x's `base_score` format (`"[8.4585744E-1]"`; the run crashed on it). XGBoost's built-in TreeSHAP implements the same exact algorithm and is used instead, labelled as such.

**Fail-class handling (per output space, not blind negation)**

* *Single-output boosters (CatBoost, XGBoost binary):* explained in log-odds of class 1 (Pass). Since logit(P(Fail)) = −logit(P(Pass)) exactly, both the values and the base value are negated.
  * Verified: sigmoid(base + Σ values) = P(Fail) from `predict_proba` (max diff < 1e-6), on the deployed models and on independent synthetic CatBoost/XGBoost models.
* *Random Forest / stacking:* the P(Fail) column itself is explained; no negation.

**High Risk**

* Class code 2 is located via `model.classes_`; the tests prove it is not column 1.
* *CatBoost:* explained in raw softmax-logit space. Verified: softmax(all raw scores)[:, 2] = P(High Risk).
* *Stacking:* explained in probability space.

**Bounded on-demand path** (for students not in the cache, e.g. uploads)

* Uses the same explainer, background and target as the cached explanations, after the model-hash check.
* Measured: tree model 0.24 s.
* Stack: 0.39 s warm. The first call in a fresh process takes ≈ 12 s, a one-time shap/PyTorch warm-up, not per request.

**Memory and size**

* 12 SHAP artifacts = 1.3 MB on disk.
* Process working set: 187 MB after imports → 378 MB with all 4 deployments loaded (12 models + 12 SHAP artifacts).

## C3. Feature groups (descriptive, not Qin et al.'s SAL/EC)

| Group | Original features |
|---|---|
| Academic record | G1, G2 (full-feature only), failures, relative_g1_cohort, academic_strain (composite of failures/absences/study time) |
| Demographic & family background | school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, guardian, famrel, famsup, traveltime, parental_edu_avg |
| Study behaviour & lifestyle | studytime, schoolsup, paid, activities, nursery, higher, internet, romantic, freetime, goout, Dalc, Walc, health, absences, study_to_absence_ratio, relative_absence_cohort, alcohol_workday_ratio, total_alcohol, social_study_ratio |

Each group's share = Σ over its features of mean |SHAP| ÷ total mean |SHAP| (test students, one-hot summed). Every feature is assigned to a group (validator check). The API no longer returns `sal_vs_ec`.

## C4. Explanation examples (genuine output)

**Global – early-warning Maths, High Risk (CatBoost, raw softmax-logit units, mean |SHAP|, 79 test students)**

| Rank | Feature | Mean \|SHAP\| | Group |
|---|---|---|---|
| 1 | relative_g1_cohort | 0.676 | academic record |
| 2 | G1 | 0.441 | academic record |
| 3 | academic_strain | 0.163 | academic record |
| 4 | relative_absence_cohort | 0.062 | behaviour |
| 5 | failures | 0.058 | academic record |
| 6 | age | 0.051 | demographic/family |
| 7 | study_to_absence_ratio | 0.048 | behaviour |
| 8 | absences | 0.046 | behaviour |

**Group shares (EW-MAT, High Risk):** academic record 67.9 %, behaviour 19.2 %, demographic/family 12.8 %.

**Across all 12 explanations:** academic record 51–73 %. In full-feature mode G2 ranks first in every task; in early-warning mode G1 and relative_g1_cohort rank first.

**Local – student MAT-0128, early-warning Maths, High Risk**

* Base value −0.168 → model output 1.823 (raw logit); P(High Risk) = 0.858, matching the watch-list.
* Risk drivers: relative_g1_cohort +0.859, G1 +0.660, academic_strain +0.283, failures +0.115, age +0.091.
* Protective: goout −0.059, nursery −0.052, relative_absence_cohort −0.046.

The displayed feature values are exactly those the model received: engineered and train-fitted cohort features are recomputed with the saved preprocessor.

*Interpretation caveat (shown in the UI):* SHAP describes how the model uses features; it does not establish causes.

## C5. Validation and tests

| Check | Result |
|---|---|
| `scripts/validate_shap.py` on staging, then on promoted `artifacts/explainability` | **PASSED 12/12** (identity: name + SHA-256; dimensions and names; one-hot totals preserved; no G2/G3 in early-warning; additivity vs freshly recomputed outputs ≤ 1e-4; target-class mathematics; watch-list prob_fail / prob_high_risk / predicted score equal the explained model's outputs; global non-uniform; group shares sum to 100 %; on-demand recomputation = cache) |
| `tests/test_shap_explain.py` (new, 31 tests) | **31 passed** (×3 consecutive runs). Covers: the 12 deployed explanations; target and output-space metadata; Fail-class log-odds negation on independent XGBoost/CatBoost models; probability-space Fail column (RF); High Risk = class code 2 not column 1; a tampered model hash gives `unavailable`; no hardcoded placeholders in backend, Streamlit or React; legacy explainer never uniform; `/api/ai-insights` for 4 configurations × 3 tasks; `/api/student/<id>` = cached SHAP of the displayed prediction; bad task → 400 |
| Full suite | **90 passed** in 99 s (59 earlier + 31 new) |
| Flask test client | `/api/ai-insights` 12/12 available; `/api/student/<id>` available for all 3 tasks in all 4 configurations; what-if 200 |
| Streamlit (`streamlit.testing.v1.AppTest`, headless) | All 7 pages × 4 configurations run with **0 exceptions**; the Risk List and AI Insights pages show genuine SHAP captions (method, deployed model, target, units) |
| Frontend | `npm ci && npm run build` succeeded (pre-existing >500 kB chunk warning) |
| Note | One early test run printed a native stack dump (faulthandler) whose cause could not be reproduced. Four subsequent runs (3 targeted, 1 full suite) were clean |

## C6. Updated compliance (changes only)

| ID | Requirement | Before Phase 4 | Now | Evidence |
|---|---|---|---|---|
| R15 | SHAP global explanations | MISSING | **COMPLETE** | 12 genuine global explanations, validated |
| R16 | SHAP local, student-level explanations | MISSING | **COMPLETE** | Cached explanations for every test student and a bounded on-demand path; additivity verified |
| R19 | Query individual student explanations | PARTIAL | **COMPLETE** (API + Streamlit headless) | `/api/student/<id>`; Streamlit Risk List page |
| R20 | Global importance in dashboard | BROKEN | **COMPLETE** (API + Streamlit headless) | `/api/ai-insights`; Streamlit AI Insights page |
| R17 | Streamlit dashboard | NOT VERIFIED | **PARTIAL** | All pages execute headlessly without errors; visual rendering not yet checked in a browser |
| R21 | Performance visualisation | PARTIAL | PARTIAL | Unchanged (Phase 5) |

**Totals: COMPLETE 21, PARTIAL 2, MISSING 0, BROKEN 0, NOT VERIFIED 0 → 21/23 = 91.3 %** (Phase 3: 73.9 %; original audit: 43.5 %).

## C7. Remaining work (Phases 5–7)

| Phase | Task | Estimate | Priority |
|---|---|---|---|
| 5 – Dashboard | Benchmarks: show Fail-recall, PR-AUC, CV score and the selected-model flag; show the binary-classifier pass/fail and P(Fail) in the risk views. **Replace the unverified "takeaway" claims** in both dashboards with data-derived statements; e.g. "G1 < 10 → 82 % failure" is actually 73.2 % (Maths) / 56.1 % (Portuguese). Optional task switch (risk / Fail / grade) on the insights view | 1–1.5 h | P0 |
| 6 – Browser verification | Run Flask + React SPA and `streamlit run app.py` in a browser; exercise every view in all 4 configurations; check the new SHAP captions, unavailable states and charts | 1–1.25 h | P1 |
| 7 – Documentation | Rewrite the README audit section and `audit-reports/05, 06, 09`; add the SHAP method table, G1 baseline and honest stacking result; remove the "+10.15 % vs Qin" claim; update `backend/requirements.txt` for deployment (boosting libraries, torch, pytorch-tabnet, shap) | ≈ 1–1.25 h | P1 |
| Optional | More permutations for stack explanations (e.g. `max_evals = 10p` → ≈ 5×, ≈ 22 min) to reduce Monte-Carlo variance; SMOTE ablation; pre-semester variant | 1–2 h | P2 |

**Remaining P0 + P1: ≈ 3–4 h.**

---
---

# Part D – Implementation Log (Phase 5: Dashboard Completion and Metric Corrections)

**Date:** 2026-12-01 · **Wall-clock:** 17:51 → 18:01 · **Retraining:** none · **SHAP recomputation:** none · **Commits:** none

## D1. Issues found and fixed

| # | Issue (evidence) | Fix | Files |
|---|---|---|---|
| 1 | **Fabricated intervention statistics**: API returned `active 19 / completed 6 / students_served 26 / total 33` and fixed by-type counts (19/18/16/12/8); React fell back to `?? 19/6/26/33`; Streamlit hardcoded pills 19/6/26/33 and a chart with `[12, 16, 18, 19, 23]`. No intervention tracking exists in the system | Counts are computed by `summarize_recommendations()` (shared) from the FacultyInterventionEngine's recommendations for the current watch-list, and labelled **"Recommended Interventions… delivery is not tracked"**: recommended total, urgent, students with recommendations, students flagged (High + Medium), counts by category | `src/deployment.py`, `backend/app.py`, `frontend/src/views/DashboardView.jsx`, `app.py` |
| 2 | KPI fallbacks of 18 / 19 / 15 / 11.5 when a column is missing | Removed; `null` / "--" instead. "Discipline Incidents" relabelled **"Prior Failures (1+)"** (it counts `failures > 0`) | same |
| 3 | **Unsupported takeaways**: "G1 < 10 → 82 % failure" (React), ">80 %" (Streamlit); "≥ 10 absences overrides family background and shifts students into Medium/High risk"; "≥ 3 hours/week preserves passing" (misreads UCI coding: studytime 3 = 5–10 h/week) | Replaced by `compute_data_facts()`: fail rates calculated from the full UCI dataset of the selected subject, each with population, condition, n and comparison rate (§D3); served by `/api/ai-insights` as `data_facts` | `src/deployment.py`, `backend/app.py`, `InsightsView.jsx`, `app.py` |
| 4 | **Unsupported what-if claims**: "Research shows attendance below 80 % increases end-term failure rate by over 65 %", "largest empirical buffer", "removes the severe non-linear academic penalty", "restores cognitive continuity", "produce an expected final grade gain… Highly recommended", "Proposed plan successfully demotes academic risk tier!" | Reworded as model-based, non-causal estimates that point to the data facts (no numbers invented) | `backend/app.py`, `WhatIfView.jsx`, `app.py` |
| 5 | Benchmarks showed only Accuracy/Precision/Recall/F1/ROC-AUC (binary), Accuracy/Macro/Weighted-F1 (risk); **Stacking rows highlighted as if best** | Added Fail-recall, PR-AUC (Fail), High-Risk recall, multiclass ROC-AUC (OvR), CV score; the highlight and badge follow **"Selected by CV (deployed)"**; Stacking labelled "(ensemble, for comparison)"; note "not assumed to be the best model". API adds `selected_models`, CV settings, n_test and is NaN-safe | `backend/app.py`, `BenchmarksView.jsx`, `app.py` |
| 6 | **Pass/fail classifier output never displayed**; upload and what-if had no pass/fail | Watch-list, student detail, upload results and what-if show the **binary classifier's** Pass/Fail and P(Fail). Upload uses the shared `predict_with_deployment()`; what-if passes the deployed binary model to `simulate_intervention` (`baseline/simulated_pass_fail`, `…_prob_fail`) | `src/deployment.py`, `src/explain.py`, `backend/app.py`, `RiskListView.jsx`, `UploadView.jsx`, `WhatIfView.jsx`, `app.py` |
| 7 | Labels implying reproduction of the paper: React sidebar "UCI Educational Benchmark • Qin et al. (2023)", Streamlit caption "IEEE Qin et al. (2023) SAL-EC Model", module docstring "SAL-EC Fusion" | Neutral labels ("UCI Student Performance data • CV-selected models • SHAP"); Qin et al. cited only as the reference paper | `Sidebar.jsx`, `app.py` |
| 8 | Dashboard banner "You're viewing sample cohort data…" (inaccurate: these are held-out test predictions) | States the population of the displayed predictions | `DashboardView.jsx`, `backend/app.py` (`population`) |

Layouts, navigation, colours and chart types are unchanged; only content, labels, metrics, API fields and broken data flows were touched. SHAP labels, target classes and output units from Phase 4 are preserved.

## D2. Prediction consistency (all four configurations)

| Component | Model used | Verified by |
|---|---|---|
| Watch-list (risk tier, P(High Risk), predicted G3, **Pass/Fail, P(Fail)**) | CV-selected regression / binary / risk models | `test_watchlist_pass_fail_comes_from_deployed_binary_classifier` (P(Fail) recomputed from the deployed classifier) |
| Student list and detail | Same rows + Phase 4 SHAP of the same models | `test_students_and_detail_serve_classifier_pass_fail` (binary SHAP target probability = displayed P(Fail)) |
| What-if (baseline) | CV-selected models via `src.deployment` | `test_what_if_baseline_matches_watchlist` (grade, tier, P(High Risk), Pass/Fail, P(Fail) equal the watch-list) |
| CSV upload | `predict_with_deployment()` | `test_csv_upload_predictions_match_watchlist` (uploading the test students reproduces the watch-list exactly) |
| SHAP | Phase 4 artifacts (SHA-256 bound) | `scripts/validate_shap.py` → PASSED 12/12 (re-run after Phase 5) |

During verification a first upload check appeared to mismatch for 3 configurations. The cause was the test, not the API: it sent `mode`/`dataset` as form fields, while the endpoint, and the React client, use query parameters. With query parameters all four configurations match.

## D3. Data-backed takeaways (replacing hardcoded claims)

Population: the full UCI dataset of the selected subject (MAT n = 395, POR n = 649). Fail = G3 < 10. These are descriptive associations, not model outputs or causal effects.

| Fact | Maths | Portuguese |
|---|---|---|
| G1 < 10 vs G1 ≥ 10 | **73.2 %** (n=142) vs 10.3 % (n=253) | **56.1 %** (n=157) vs 2.4 % (n=492) |
| ≥ 10 absences vs < 10 | 42.2 % (n=83) vs 30.4 % (n=312) | 21.4 % (n=70) vs 14.7 % (n=579) |
| studytime ≥ 3 (≥ 5 h/week) vs ≤ 2 | 25.0 % (n=92) vs 35.3 % (n=303) | 6.8 % (n=132) vs 17.6 % (n=517) |
| Overall fail rate | 32.9 % | 15.4 % |

## D4. Metrics verified

`/api/benchmarks` values for every model and every metric listed in Part B (MAE, RMSE, R², Accuracy, Precision, Recall, F1, Fail-recall, ROC-AUC, PR-AUC (Fail), Macro-F1, Weighted-F1, High-Risk recall, multiclass ROC-AUC, CV score) equal the saved metric CSVs exactly. The `selected_by_cv` flag marks exactly the manifest's selected model per task (`test_benchmarks_equal_saved_metric_files_and_manifest`, 4 configurations). The metric files themselves were validated in Part B (recomputed from reloaded models); `scripts/validate_artifacts.py` re-run → PASSED.

## D5. Tests and checks

| Check | Result |
|---|---|
| New `tests/test_dashboard_phase5.py` | **27 passed** (benchmarks = files + manifest; classifier pass/fail; student detail; what-if baseline; upload = watch-list; computed overview; data facts = direct calculation; forbidden-claims scan over backend, Streamlit, React sources **and the production JS bundle**) |
| Full suite | **117 passed** in 65 s (90 earlier + 27 new); no crash dumps |
| Artifact validators | `validate_artifacts.py` PASSED; `validate_shap.py` PASSED (models and explanations unchanged) |
| Streamlit (`AppTest`, headless) | 7 pages × 4 configurations: **0 exceptions, 0 errors**. Dashboard shows the computed "Recommended Interventions" card (old "Active Interventions" absent). AI Insights shows the data facts (73.2 % / 56.1 %). What-If "Calculate" clicked in all 4 configurations: Pass/Fail classifier caption and non-causal outcome message rendered |
| React | `npm run build` succeeded (pre-existing >500 kB chunk warning only) |
| Browser rendering | **Not yet verified** (Phase 6) |

## D6. Updated compliance

| ID | Requirement | Before | Now |
|---|---|---|---|
| R21 | Model performance visualisation | PARTIAL | **COMPLETE** (API + Streamlit headless + React build; all required metrics, CV selection, stacking for comparison) |
| R5 | Pass/fail classification shown to educators | COMPLETE (model) | COMPLETE: now also displayed in every dashboard view |
| R17 | Streamlit dashboard | PARTIAL | PARTIAL: all pages execute headlessly; visual browser check pending |

**Totals: COMPLETE 22, PARTIAL 1, MISSING 0, BROKEN 0 → 22/23 = 95.7 %** (Phase 4: 91.3 %; original audit: 43.5 %).

## D7. Remaining work

| Phase | Task | Estimate |
|---|---|---|
| 6 – Browser verification | Run Flask + React SPA and `streamlit run app.py`; exercise every view in all 4 configurations (overview, risk list + detail SHAP, insights + facts, benchmarks, what-if, upload, interventions, mode/dataset switching); screenshots as evidence; fix any rendering defects | 1–1.25 h |
| 7 – Documentation | README audit section and `audit-reports/05, 06, 09` rewritten with verified numbers (Parts B–D); G1 baseline; honest stacking result; remove "+10.15 % vs Qin"; update `backend/requirements.txt` / deployment notes for the boosting libraries, torch, pytorch-tabnet and shap | 1–1.25 h |

**Remaining: ≈ 2–2.5 h.**

---
---

# Part E – Browser Verification Log (Phase 6: End-to-End Verification)

**Date:** 2026-12-01 · **Retraining:** none · **SHAP recomputation:** none · **PDF edits:** none · **Commits:** none

## E1. Browser, testing method, and applications started

* **Browser & method:** Real Google Chrome driven end-to-end via Chrome DevTools (`chrome_devtools` MCP browser agent), plus the 9 verification screenshots already captured under `verification/phase6_browser/` (from the earlier Phase 6 session).
* **Applications started (`.venv`):**
  1. **Flask backend + React production SPA (`http://localhost:8000`):** `.venv\Scripts\python.exe -m backend.app` serving `frontend/dist` and `/api/*` on same origin.
  2. **Streamlit dashboard (`http://localhost:8501`):** `.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501`.

## E2. Pages and configurations verified

| Application | Pages / Views Verified | Configurations Checked | Key Verified Behaviour |
|---|---|---|---|
| **React + Flask (`:8000`)** | Dashboard Overview, Student Risk List + Student Diagnostic Inspector (local SHAP), AI Insights, School Comparison & Model Benchmark (Regression / Pass-Fail / Multi-Tier Risk), What-If Simulator, Upload Student Data, Interventions Management | `early_warning` + `mat`, `early_warning` + `por`, `full_feature` + `mat`, `full_feature` + `por` | All API requests returned HTTP `200`; zero app JS console errors. `MAT-0214` shows `P(High Risk) = 0.941`, `P(Fail) = 0.985`. Global SHAP switches cleanly: `G2` absent in `early_warning` (`relative_g1_cohort`, `G1` lead), `G2` ranks #1 in `full_feature`. Upload of a 5-student CSV matched watch-list predictions exactly. What-If 0-absence caveat (`"Simulating 0 Absences"`) rendered cleanly on `MAT-0214` (`1.1 / 20`, `-5.46 pts`). |
| **Streamlit (`:8501`)** | All 7 sidebar pages: Dashboard, Upload Data, Student Risk List, Interventions, AI Insights, School Comparison (Tabs A/B/C), What-If Simulator | `early_warning` + `mat`, `early_warning` + `por`, `full_feature` + `mat`, `full_feature` + `por` | Zero Streamlit error boxes/exceptions and zero JS console errors across all pages and configurations. EW-MAT KPIs (`79`, `27`, `16`, `27`, `18`), Recommended Interventions (`108`, `19`, `51`, `53`), Interventions breakdown (`14 / 12 / 27`), `MAT-0128` local SHAP (`shap.TreeExplainer`, `CatBoost Classifier`, `P(High Risk) = 0.858`), AI Insights (`67.9% / 19.2% / 12.8%`, `73.2% / 42.2% / 25.0%`), and EW-POR (`130`, `21`, `56.1% / 2.4%`) / FF-MAT (`79`, `24`, `G2` #1) / FF-POR (`130`, `22`, `G2` #1) all updated dynamically on sidebar switches. |

## E3. Screenshot evidence (`verification/phase6_browser/`)

1. `verification/phase6_browser/01_react_overview_ew_mat.jpg` — React Dashboard Overview (`EW-MAT`: 79 students, 27 High Risk, 108 recommended interventions).
2. `verification/phase6_browser/02_react_risk_list_detail_shap_ew_mat.jpg` — React Risk List & Student Diagnostic Inspector (`MAT-0214` local SHAP, `P(High Risk) = 0.941`, `Fail (P(Fail) = 0.985)`).
3. `verification/phase6_browser/03_react_shap_insights_ew_mat.jpg` — React AI Insights (`relative_g1_cohort` / `G1`, 3 calculated groups, 73.2% / 42.2% / 25.0% facts).
4. `verification/phase6_browser/04_react_benchmarks_binary_ew_mat.jpg` — React Benchmarks Pass/Fail tab (CV-selected CatBoost badge, Fail-Recall, PR-AUC Fail, CV ROC-AUC).
5. `verification/phase6_browser/05_react_what_if_ff_mat.jpg` — React What-If Simulator (`FF-MAT` `MAT-0161`: 6.1/20, +5.55 pts, `Lower predicted risk` in green).
6. `verification/phase6_browser/06_react_upload_ew_mat.jpg` — React Upload Data (5-student CSV scored identically to watch-list).
7. `verification/phase6_browser/07_streamlit_overview_ew_mat.jpg` — Streamlit Dashboard (`EW-MAT`: 79 students, 27 High Risk, `Students By Predicted Risk Tier`).
8. `verification/phase6_browser/08_streamlit_risk_list_ew_mat.jpg` — Streamlit Student Risk List (`MAT-0128`, `P(High Risk) = 0.858`, `Fail (P(Fail) = 0.949)`, local SHAP chart).
9. `verification/phase6_browser/09_streamlit_shap_insights_ew_mat.jpg` — Streamlit AI Insights (`67.9%`, `19.2%`, `12.8%` inside donut slices, no clipping).

## E4. Defects found and fixed during Phase 6

| # | Defect found in browser | Minimal fix applied | Files | Re-verified |
|---|---|---|---|---|
| 1 | React What-If slider hints contained unsupported effect claims (`+1.5 to +2.5 pts`, `removes high-risk triggers`) and simulated risk tier was always green | Neutral slider descriptions; tier colour follows `risk_reduced` (`emerald` vs `red`); added forbidden patterns to `tests/test_dashboard_phase5.py` | `frontend/src/views/WhatIfView.jsx`, `frontend/dist/`, `tests/test_dashboard_phase5.py` | Yes (Chrome + `pytest`) |
| 2 | React & Streamlit Interventions views showed hardcoded `18 / 21 / 14 Active` counts | Computed counts from the watch-list using the same protocol assignment rule; relabelled as flagged students (delivery not tracked) | `frontend/src/views/InterventionsView.jsx`, `app.py` | Yes (Chrome) |
| 3 | Streamlit Overview had stale sidebar caption, mislabelled donut (`Interventions By Tier`), and clipped outside percentages (`19.2%` clipped to `9.2%`) in AI Insights | Updated sidebar caption & donut title (`Students By Predicted Risk Tier`), moved donut percentages inside slices | `app.py` | Yes (Chrome + screenshots `07`, `09`) |
| 4 | Simulations with `absences = 0` dropped Maths predicted G3 sharply (`-6.79 pts` on `MAT-0128`) due to the UCI dataset artifact where all 38 `G3 = 0` rows have `absences = 0` | Added explicit `"Simulating 0 Absences"` data caveat in backend What-If suggestions and Streamlit What-If caption (no retraining) | `backend/app.py`, `app.py` | Yes (Chrome on both `:8000` and `:8501`) |
| 5 | Streamlit rendered white/light text on white cards when OS/browser used dark color scheme (`prefers-color-scheme: dark`); duplicate sidebar caption remained | Added `.streamlit/config.toml` (`[theme] base = "light"`) and removed duplicate caption | `.streamlit/config.toml`, `app.py` | Yes (Chrome without color-scheme emulation) |
| 6 | Streamlit Dashboard banner/subtitle & Risk List subtitle still said `"early-warning"` in `full_feature` mode; Streamlit What-If simulated tier was always green; minor typo (`timetable failure.`) in backend What-If studytime suggestion | Made banner/subtitles mode-aware (`early-warning` vs `full-feature (includes G2)`); coloured simulated tier `#10b981` when `risk_reduced` else `#dc2626`; fixed stray word in `backend/app.py` | `app.py`, `backend/app.py` | Yes (Chrome across EW-MAT & FF-MAT + `:8000`) |

## E5. Final validation results (after final edits)

| Check | Command | Result |
|---|---|---|
| Full test suite | `.venv\Scripts\python.exe -m pytest -q` | **117 passed**, 3 warnings in 129.46 s (0 failures) |
| Artifact validation | `.venv\Scripts\python.exe scripts/validate_artifacts.py artifacts` | **PASSED** (`28` artifacts × 4 configs reloaded and verified) |
| SHAP validation | `.venv\Scripts\python.exe scripts/validate_shap.py` | **PASSED** (`12/12` configuration × task pairs OK) |
| React production build | `npm run build` | **Succeeded** (`vite build` in 13.96 s; pre-existing `>500 kB` chunk warning only) |

## E6. Remaining limitations

* **Streamlit CSV upload file attachment in DevTools:** In Chrome DevTools MCP, `upload_file` and `evaluate_script` were blocked by workspace/tool policies, so the Streamlit `Upload Data` page UI was verified in Chrome while actual file scoring was verified via the React upload flow in Chrome (5-student CSV matching watch-list) and `test_csv_upload_predictions_match_watchlist` (`pytest`).
* **Unclipped regression bound (`POR-0564`):** In `FF-POR`, student `POR-0564` (`G1=7, G2=0, G3=0`) shows `predicted_final_score = -0.17` from the unclipped Ridge stacking meta-learner; left untouched to preserve saved model artifacts and exact SHAP additivity.
* **UCI Maths `0`-absence artifact:** All 38 students with `G3 = 0` in `student-mat.csv` have `absences = 0`, causing models to associate `0` absences with low scores in What-If simulations; documented via UI warning rather than retraining.
* **External font CDN in offline/restricted environments:** `frontend/index.html` links Google Fonts, which times out in offline/sandboxed environments and cleanly falls back to system fonts (zero impact on functionality).
* **Phase 6 runtime note:** Phase 6 ran across two sessions (initial React + partial Streamlit pass, followed by resumed full 4-config Streamlit verification, defect fixes, retest, and final validation in ≈ 45 min total).

## E7. Updated compliance and Phase 7 estimate

| ID | Requirement | Before Phase 6 | Now | Evidence |
|---|---|---|---|---|
| R17 | Interactive **Streamlit** dashboard | PARTIAL (headless `AppTest` only) | **COMPLETE** | Verified in real Chrome across all 7 pages × 4 configurations after final edits |

**Totals: COMPLETE 23, PARTIAL 0, MISSING 0, BROKEN 0 → 23/23 = 100.0 %** (Phase 5: 95.7 %; Phase 4: 91.3 %; Phase 3: 73.9 %; original audit: 43.5 %).

**Demonstration readiness:** **Ready for a live final-year B.Tech demonstration** (both Flask + React and Streamlit run cleanly with genuine 7-family models, CV selection, genuine SHAP explanations, computed stats, and zero console/runtime errors).

**Remaining work — Phase 7 (Documentation, deployment dependencies, and audit cleanup): ≈ 1–1.25 hours**
* Rewrite the README audit section and `audit-reports/05`, `06`, `09` with the verified Parts B–E numbers (including the G1 baseline, honest stacking result, CV-selected ROC-AUC `0.9115` / `0.912` precision note, and removal of the "+10.15 % vs Qin" claim).
* Update `backend/requirements.txt` and `DEPLOYMENT.md` to match `requirements-lock.txt` (`xgboost`, `lightgbm`, `catboost`, `torch`, `pytorch-tabnet`, `shap`, `scikit-learn`, `numpy` pins).
* Clean up scratch/staging artifacts (`artifacts_staging/smoke/`, etc.) if desired before final submission.

---
---

# Part F – Final Documentation and Deployment Readiness (Phase 7)

**Date:** 2026-12-01 · **Wall-clock (Phase 7):** 23:35 → 23:50 (≈ 15 min) · **Retraining:** none · **SHAP recomputation:** none · **Commits:** none

## F1. Final 23/23 Abstract Compliance Matrix

| ID | Abstract Requirement | Status | Verification Evidence |
|---|---|---|---|
| R1 | Multi-source ingestion (demographic, family, study, absences, grades) | **COMPLETE** | `src/data_prep.py:load_uci_data`; UCI MAT (395×33) & POR (649×33) |
| R2 | Data cleansing, one-hot encoding, scaling fitted on train only | **COMPLETE** | `CohortRelativeFeatures` + `ColumnTransformer` fitted on `X_train` only (`test_phase23_corrections.py`) |
| R3 | Feature engineering | **COMPLETE** | `engineer_features_qin_et_al` (8 interaction/strain features) |
| R4 | Regression of continuous final marks ($G3 \in [0, 20]$) | **COMPLETE** | `artifacts/metrics/*_regression_metrics.csv`, verified in `validate_artifacts.py` |
| R5 | Binary pass/fail classification ($G3 \ge 10$) | **COMPLETE** | `*_binary_metrics.csv`; binary classifier outputs shown across watch-list, detail, upload, and what-if |
| R6 | Early-warning variant excluding downstream grades (`G2`, `G3`) | **COMPLETE** | Runtime assertions in `build_feature_views` + `train.py`; `G2` absent in EW SHAP (`65` vs `66` features) |
| R7 | Linear / Logistic Regression | **COMPLETE** | Promoted artifacts + in all 12 stacks (`validate_artifacts.py`) |
| R8 | Random Forest | **COMPLETE** | Promoted artifacts + in all 12 stacks (`validate_artifacts.py`) |
| R9 | XGBoost | **COMPLETE** | Native `xgboost.sklearn.XGB*` artifacts (`3.2.0`) + in all 12 stacks |
| R10 | LightGBM | **COMPLETE** | Native `lightgbm.sklearn.LGBM*` artifacts (`4.7.0`) + in all 12 stacks |
| R11 | CatBoost | **COMPLETE** | Native `catboost.core.CatBoost*` artifacts (`1.2.10`) + in all 12 stacks |
| R12 | SVM / SVR | **COMPLETE** | `SVC` / `SVR` promoted artifacts + in all 12 stacks |
| R13 | TabNet | **COMPLETE** | Genuine `pytorch_tabnet` via clonable `TabNetSklearn*` wrappers + in all 12 stacks |
| R14 | Stacking ensemble combining all 7 families | **COMPLETE** | 12/12 `Stacking*` (`cv=5` OOF) with all 7 fitted families (`test_phase23_corrections.py`) |
| R15 | SHAP global feature explanations | **COMPLETE** | 12 genuine global explanations (`TreeExplainer` / native XGB TreeSHAP / `PermutationExplainer`), `validate_shap.py` 12/12 |
| R16 | SHAP local, student-level explanations | **COMPLETE** | Cached for all test students + bounded on-demand path, SHA-256 bound, additivity ≤ 1e-4 |
| R17 | Interactive **Streamlit** dashboard | **COMPLETE** | Verified in real Chrome across all 7 pages × 4 configurations (`app.py`, `:8501`) |
| R18 | At-risk student listing | **COMPLETE** | `/api/students`, React Risk List, Streamlit Student Risk List |
| R19 | Query individual student explanations | **COMPLETE** | `/api/student/<id>`, React Diagnostic Inspector, Streamlit Student Deep Dive |
| R20 | Global feature-importance insights in dashboard | **COMPLETE** | `/api/ai-insights`, React AI Insights, Streamlit AI Insights (no hardcoded splits) |
| R21 | Model performance visualisation | **COMPLETE** | `/api/benchmarks`, React Benchmarks, Streamlit School Comparison (CV-selected badges, Fail-Recall, PR-AUC, fixed multi-AUC) |
| R22 | Real-time prediction (what-if & CSV upload) | **COMPLETE** | `/api/what-if`, `/api/upload`, React & Streamlit views using CV-selected deployed models |
| R23 | Software stack (sklearn, XGBoost, LightGBM, CatBoost, PyTorch/TabNet, SHAP, Plotly, Matplotlib, Streamlit) | **COMPLETE** | Pinned in `requirements-lock.txt`, `requirements.txt`, `backend/requirements.txt` (Python 3.10) |

**Total: 23 / 23 COMPLETE (100.0 %).**

## F2. Verified Model Families, Performance Summary & IEEE Comparison

* **Verified model families**: All 7 abstract families (`Linear/Logistic`, `Random Forest`, `SVM`, `XGBoost`, `LightGBM`, `CatBoost`, `TabNet`) plus supplementary `PyTorchTabularEstimator` (not in stack) are genuinely trained, persisted, reloaded, and verified.
* **Final performance summary**: Full CV-selected, Stacking, and `G1 >= 10` baseline tables across all 4 configurations (`EW-MAT`, `EW-POR`, `FF-MAT`, `FF-POR`) are consolidated in `README.md` §6 and Part B3 above. Note: in `EW-MAT` binary classification, CatBoost's saved ROC-AUC is `0.9115` (rounded to `0.912` in summary tables and `0.911` in 3-decimal UI formatting).
* **Honest IEEE comparison (Qin et al., 2023, `DOI 10.1109/ACCESS.2023.3295580`)**: Qin et al. trained a custom `SAL&EC` dual-branch neural net on >1,000,000 proprietary GUET records (`0–100` scale, warning threshold `65`). This project trains a 7-family ensemble on public UCI benchmarks (`395` MAT, `649` POR; `0–20` scale, pass `10`). Quantitative superiority is **not** claimed, and the superseded `+10.15%` recall claim is retracted everywhere. Verified enhancements are functional: explicit early-warning vs full-feature pathways with leakage guards, continuous + pass/fail + 3-tier tasks, 7-family stacking + CV selection, genuine SHAP explanations, interactive React + Streamlit dashboards, CSV upload scoring, What-If simulation, and rule-based intervention recommendations.

## F3. Documentation & Dependency Corrections Applied

| File | Changes Applied |
|---|---|
| `README.md` | Rewritten as the authoritative project overview: verified architecture, UCI datasets, 7 genuine families, 5-fold CV selection, SHAP methods, all 4 configuration metric tables, `G1 >= 10` baseline, honest Qin et al. comparison (no `+10.15%` claim), exact file tree, Chrome screenshot references, `117` tests, known limitations, and local run commands. |
| `audit-reports/02`, `05`, `06`, `09` | Added prominent **Superseded Historical Record** banners retracting pre-remediation claims (100% fallback coverage, active native models/SHAP before Phase 3, `49` tests, and invalid `+10.15%` comparison) while preserving historical text; pointed readers to `PROJECT_AUDIT_REPORT.md`. |
| `audit-reports/01`, `03`, `04`, `07`, `08` | Added concise **Historical Snapshot** banners noting they reflect November 29, 2026 pre-remediation state and pointing to `PROJECT_AUDIT_REPORT.md`. |
| `backend/requirements.txt` | Replaced unpinned subset (which lacked boosting libs, PyTorch, TabNet, and SHAP) with a minimal 16-package pinned runtime specification (`--extra-index-url https://download.pytorch.org/whl/cpu`, `numpy==2.2.6`, `scikit-learn==1.7.2`, `xgboost==3.2.0`, `lightgbm==4.7.0`, `catboost==1.2.10`, `torch==2.14.1+cpu`, `pytorch-tabnet==4.1.0`, `shap==0.49.1`, `Flask==3.1.3`, `flask-cors==6.0.5`, `gunicorn==27.0.1`, etc.) matching `requirements-lock.txt`. |
| `requirements.txt` | Aligned pins with `requirements-lock.txt` (including CPU PyTorch index and `pytest==8.4.2` for Python 3.10.0 compatibility). |
| `render.yaml` & `DEPLOYMENT.md` | Pinned `PYTHON_VERSION: 3.10.16`, switched Render start command to `gunicorn -c gunicorn.conf.py backend.app:app`, documented `frontend/dist/` Vite build, local run commands, ~378 MB RSS vs 512 MB Render free-tier note, and explicitly marked cloud deployment as **unverified post-Phase 3**. |

## F4. Final Validation Results (Phase 7)

| Check | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest -q` | **117 passed**, 3 warnings in 320.64 s (0 failures) |
| `.venv\Scripts\python.exe scripts/validate_artifacts.py artifacts` | **PASSED** (`28` artifacts × 4 configs reloaded and verified) |
| `.venv\Scripts\python.exe scripts/validate_shap.py` | **PASSED** (`12/12` configuration × task pairs OK) |
| `npm run build` (`vite build`) | **Succeeded** in 58.34 s (`frontend/dist/` built cleanly; pre-existing `>500 kB` chunk warning only) |
| Dependency pins, path & active-claims scan | **PASSED** (`requirements.txt` & `backend/requirements.txt` pins match `requirements-lock.txt`; all documented paths exist; zero outdated claims in active code/docs) |

## F5. Repository Hygiene & Readiness Assessment

### Tracked vs. Ignored / Cleanup Recommendations (No Destructive Actions Taken)
* **Keep tracked in Git**: `src/`, `backend/`, `frontend/src/`, `frontend/dist/` (if Flask serves prebuilt static SPA directly), `scripts/`, `tests/`, `data/raw/`, `app.py`, `train.py`, `requirements.txt`, `requirements-lock.txt`, `render.yaml`, `Procfile`, `gunicorn.conf.py`, `vercel.json`, `README.md`, `DEPLOYMENT.md`, `PROJECT_AUDIT_REPORT.md`, `audit-reports/`, `verification/phase6_browser/`, and the active promoted `artifacts/` (`models/`, `preprocessors/`, `metrics/`, `explainability/`, `predictions/`, `run_info/`, `PROMOTION_LOG.json`, `validation_report.json` — ≈ 132 MB total). Note: `.streamlit/` is currently in `.gitignore`, so `.streamlit/config.toml` (light-theme pin) is untracked/ignored; consider adding `!.streamlit/config.toml` if publishing Streamlit config.
* **Keep ignored / exclude before GitHub push**: `.venv/`, `frontend/node_modules/`, `__pycache__/`, `.pytest_cache/`, `logs/*.log`, `.claude/`, and temporary `artifacts_staging/` (≈ 23.8 MB) + `artifacts/_archive_pre_phase3_2026-11-24/` (≈ 94.4 MB historical backup; keep locally or archive outside Git before pushing to stay lightweight). Note: GitHub has a 100 MB per-file limit (all individual promoted `.joblib` files are well under 100 MB; verify file sizes before `git push` or use Git LFS if preferred).

### Readiness Distinction
| Target | Status | Notes |
|---|---|---|
| **Local demonstration readiness** | **READY** | Verified end-to-end in Chrome across both React + Flask (`:8000`) and Streamlit (`:8501`) in all 4 configurations. |
| **Reproducible local setup** | **READY** | `requirements-lock.txt` + `requirements.txt` + `117` passing tests + artifact/SHAP validators reproduce exact behavior in Python 3.10. |
| **GitHub publication readiness** | **READY (with hygiene step)** | Docs and audit reports are clean and consistent; exclude `artifacts_staging/`, `artifacts/_archive_pre_phase3_2026-11-24/`, and `.claude/` before committing/pushing. |
| **Cloud deployment readiness (Render/Vercel)** | **CONFIGURED, NOT VERIFIED** | `backend/requirements.txt` and `render.yaml` are updated for the Phase 3–6 stack, but live Render/Vercel deployment has **not** been tested after upgrading to 7-family + PyTorch/SHAP artifacts (~378 MB RSS vs 512 MB free-tier RAM). |

### Remaining Optional Tasks (P2)
* Pre-semester (`no-G1`) early-warning variant; SMOTE ablation vs class-weighting; increased `PermutationExplainer` evaluation budget (`10p`) for Stacking; live Render + Vercel smoke test; optional `!.streamlit/config.toml` exception in `.gitignore`.

---
---

# Part G – Submission Freeze and Repository Readiness (Phase 8)

**Date:** 2026-12-01 · **Wall-clock (Phase 8):** 23:54 → 23:58 (≈ 4 min) · **Retraining:** none · **SHAP recomputation:** none · **Commits:** none

## G1. `.gitignore` and Repository Hygiene Verification

* Updated `.gitignore` to track `.streamlit/config.toml` (`!.streamlit/config.toml` after `.streamlit/*`) while keeping `.streamlit/secrets.toml`, caches, `.venv/`, `frontend/node_modules/`, `logs/*.log`, `artifacts_staging/` (23.78 MB), `artifacts/_archive_pre_phase3_2026-11-24/` (94.42 MB), and `.claude/` excluded.
* Verified with `git check-ignore` and `git ls-files --cached --others --exclude-standard`:
  * **Intended Git repository contents:** `324` files totaling **137.57 MB** (`src/`, `backend/`, `frontend/src/`, `frontend/dist/`, `scripts/`, `tests/`, `data/raw/`, `.streamlit/config.toml`, `app.py`, `train.py`, `requirements.txt`, `requirements-lock.txt`, `render.yaml`, `Procfile`, `gunicorn.conf.py`, `vercel.json`, `README.md`, `DEPLOYMENT.md`, `PROJECT_AUDIT_REPORT.md`, `audit-reports/`, `verification/phase6_browser/`, and all active promoted artifacts under `artifacts/`).
  * **GitHub compatibility:** Largest single file is `artifacts/models/early_warning_por_regression_stacking_regressor.joblib` at **10.24 MB** (well below GitHub's 100 MB per-file hard limit and 50 MB warning threshold). Total repository size (`137.57 MB`) fits comfortably within GitHub repository limits without Git LFS.

## G2. Deployment Configuration & Lightweight Smoke Check

* **Frontend & API configuration:** `vercel.json` builds `frontend/` via `cd frontend && npm run build` to `frontend/dist`; `backend/app.py` serves `frontend/dist/index.html` and assets directly on `localhost:8000`; `render.yaml` specifies Python `3.10.16`, `pip install -r backend/requirements.txt`, and `gunicorn -c gunicorn.conf.py backend.app:app` (`workers = 1`).
* **Unverified cloud assumptions:** Live Render/Vercel cloud deployment has **not** been tested after the Phase 3–6 upgrade; total process working set reaches ≈ 378 MB when all 4 configurations are cached, leaving tight headroom under Render's 512 MB free-tier RAM limit.
* **Lightweight smoke check (Phase 8):**
  * `py_compile` passed on `app.py` and `backend/app.py`.
  * Flask test client returned HTTP `200` on `/`, `/api/overview`, `/api/ai-insights`, `/api/benchmarks`, `/api/students`, `/api/student/<id>`, and `POST /api/what-if` across all 4 configurations (`early_warning`/`full_feature` × `mat`/`por`).
  * No runtime Python/JS source files were changed in Phase 8 (full 117-test suite from Phase 7 remains current).

## G3. Final Freeze Status

* **Local demonstration:** Ready (`backend.app` on `:8000`, `streamlit run app.py` on `:8501`).
* **Submission freeze:** Complete — awaiting user approval for Git commit/push.
