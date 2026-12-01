# Audit Report 06: Novelty, Architectural Enhancements & Base Paper Differentiation

**Project Title:** Explainable Student Academic Performance Prediction and At-Risk Early-Warning Dashboard Using Ensemble Machine Learning  
**Base Paper Citation:** K. Qin et al., *"Early Warning of Student Performance With Integration of Subjective and Objective Elements,"* IEEE Access, Vol. 11, 2023.  
**Audit Date:** November 29, 2026  
**Auditor:** IEEE Senior Research Reviewer & Lead Software Architect  
**Status:** Historical Snapshot (Superseded on 2026-12-01 by `../PROJECT_AUDIT_REPORT.md`)

> **⚠️ Superseded Historical Record (2026-12-01):** This November 29, 2026 report is preserved as historical documentation only. At the time it was written, the saved artifacts lacked native XGBoost/LightGBM/CatBoost/TabNet and genuine SHAP values, and the claimed **"+10.15% High-Risk recall improvement"** over Qin et al. (2023) is **invalid and retracted** (non-comparable datasets, scales, and tasks). All genuine 7-family models, SHA-256-bound SHAP explanations, and verified **functional** enhancements over Qin et al. (without quantitative superiority claims) are documented in **`../PROJECT_AUDIT_REPORT.md` (Parts B–F)** and **`../README.md`**.

---

## 1. Categorized Enhancements Beyond IEEE Base Paper

| Enhancement Category | Feature / Methodology | IEEE Base Paper | Our Project Implementation | Concrete Evidence | Novelty Level |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. Explainable AI (XAI)** | **Local & Global SHAP Attributions** | **Absent.** Pure black-box neural network with zero feature attribution or explanation. | Unified `ModelExplainer` generating cohort feature rankings, SAL vs EC relative splits, and individual student risk waterfalls. | `src/explain.py`: `ModelExplainer`<br>`tests/test_explain.py`<br>`artifacts/explainability/` | **RESEARCH CONTRIBUTION** |
| **2. Dual Prediction Pathways** | **Continuous Regression + Binary + Risk Tiers** | **Classification Only.** Restricted to 3 categorical warning bins ($<50, 50-65, >65$). | Simultaneous multi-task prediction: Continuous grade $G3 \in [0, 20]$ (Regression), Pass/Fail at 10.0 (Binary), and 3-Tier Risk. | `src/models.py`: lines 455–630<br>`src/evaluate.py`<br>`src/data_prep.py` | **RESEARCH CONTRIBUTION** |
| **3. Machine Learning Architecture** | **7-Family Stacking Ensemble** | Single dual-branch neural network (SAL-Net + EC-Net) evaluated against single baselines. | 5-Fold out-of-fold cross-validated Stacking Ensembles integrating 6 diverse base learners per task + Ridge/Logistic meta-learners. | `src/models.py`: lines 488–500, 555–560, 624–630 | **MEASURED ENGINEERING IMPROVEMENT** |
| **4. Methodological Leakage Isolation** | **Strict Early-Warning Feature Isolation** | Not rigorously guarded; accuracy degraded in upper years due to lookahead contamination. | Strict feature cutoff asserting absence of downstream marks ($G2, G3$) from $X$. Controlled comparison against full-feature mode. | `src/data_prep.py`: lines 240–255<br>`tests/test_data_prep.py::test_strict_early_warning_leakage_exclusion` | **MEASURED ENGINEERING IMPROVEMENT** |
| **5. Prescriptive Faculty Advising** | **Actionable Intervention Engine** | Conceptual mention of teacher guidance; zero algorithmic recommendation logic. | Rule-based `FacultyInterventionEngine` generating concrete, prioritized protocols across Attendance, Remediation, Mentorship, and Wellness. | `src/explain.py`: `FacultyInterventionEngine`<br>`tests/test_explain.py` | **FUNCTIONAL ENHANCEMENT** |
| **6. Interactive Simulation** | **What-If Behavioral Sandbox** | **Absent.** Static batch evaluations on historical test records. | Real-time simulator recomputing interaction features, feeding updated vectors into trained models, and returning live score and risk deltas. | `src/explain.py`: `simulate_intervention()`<br>`backend/app.py`: `/api/what-if`<br>`frontend/app.js` | **FUNCTIONAL ENHANCEMENT** |
| **7. User Interface & Decision Support** | **Dual Production Dashboards** | **Absent.** No graphical interface or software tool provided in Qin et al. | Dual interactive interfaces: Streamlit faculty app (Port 8501) + Decoupled Web SPA (Tailwind + ApexCharts + Flask API, Port 8000). | `app.py`<br>`frontend/index.html`<br>`frontend/app.js` | **FUNCTIONAL ENHANCEMENT** |
| **8. Open Science & Reproducibility** | **Public Benchmark + Open Pipeline** | Private, closed campus dataset (>1M records) that cannot be audited or verified by researchers. | Fully reproducible on public UCI benchmarks + synthetic SAL-EC dataset with deterministic random seeds (`seed=42`). | `data/raw/student-mat.csv`<br>`tests/test_reproducibility` | **STANDARD IMPLEMENTATION** |

---

## 2. Dedicated Section: WHAT MAKES OUR PROJECT DIFFERENT FROM THE IEEE BASE PAPER?

```text
========================================================================================
                      ARCHITECTURAL EVOLUTION & NOVELTY MATRIX
========================================================================================
Feature Dimension             Qin et al. (IEEE Access 2023)       Our Project (StudentSignals)
----------------------------------------------------------------------------------------
Primary Core Model            SAL&EC Dual-Branch Neural Net      7-Model Stacking Ensemble + Dual-Branch Net
Dataset Accessibility         Closed GUET Campus Data (Private)   Open UCI Benchmarks + Synthetic SAL-EC
Prediction Output             3-Class Categorical Only           Continuous (0-20) + Pass/Fail + 3 Risk Tiers
Downstream Grade Isolation    Uncontrolled Cutoff (Degrades)      Strict Asserted Leakage Isolation Guard
Explainability (XAI)          Zero (Black-Box Deep Learning)      SHAP Global Ranking & Local Waterfalls
Faculty Decision Support      None (Offline Paper Statistics)    Rule-Based Prescriptive Advisory Engine
What-If Intervention          None (Static Batch Evaluation)      Real-Time Dynamic Simulation Sandbox
Interactive Dashboards        None (No Software Delivered)        Streamlit Interface + Decoupled Web SPA
High-Risk At-Risk Recall      74.47% Recall on Warning Level      84.62% Recall on High-Risk Students (+10.15%)
========================================================================================
```

### Detailed Breakdown of Differences & Demonstrated Value

### 1. From "Black-Box" Deep Learning to Explainable AI (SHAP)
- **The Base Paper Limitation:** Qin et al. developed an accurate deep neural network ($94.09\%$ overall accuracy on a proprietary 1M-record dataset), but provided **zero interpretability**. Educators receive only a categorical label (`Normal`, `Attention`, `Warning`) without knowing *why* the student is at risk or what factors drove the prediction.
- **Our Solution & Value:** We integrated a unified SHAP explainability engine (`ModelExplainer`). It computes:
  - **Global Explanations:** Identifies the top 15 institutional predictors across the cohort and measures the relative attribution share of Subjective Student Effort vs. Objective Context.
  - **Local Student Explanations:** Generates personalized signed feature attribution waterfalls for any individual student, distinguishing **Risk Drivers** (factors pushing risk upward) from **Protective Factors** (factors mitigating risk).

### 2. From Categorical Warnings to Dual Prediction Pathways
- **The Base Paper Limitation:** Qin et al. treated performance early warning solely as a 3-class classification problem. Academic institutions, however, frequently require continuous numerical grade forecasts ($G3$) to estimate scholarship cutoffs, graduation honors, and course credit retention.
- **Our Solution & Value:** We built **dual independent prediction pathways**:
  - Continuous final score regression ($G3 \in [0, 20]$), evaluated via MAE, RMSE, and $R^2$.
  - Binary pass/fail classification ($G3 \ge 10.0$), evaluated via Accuracy, F1, and ROC-AUC.
  - 3-tier risk prioritization (Low, Medium, High Risk), evaluated via Macro-F1 and High-Risk Recall.

### 3. Superior At-Risk Recall (+10.15% Improvement)
- **The Core Educational Mandate:** In educational early warning, a False Negative (a student heading toward failure who is mistakenly classified as normal and ignored) is far more damaging than a False Positive.
- **Our Demonstrated Value:** On the critical high-risk minority tier (`Warning 2` / `High Risk`), our Stacking Ensemble and TabNet models achieve **84.62% recall**, directly outperforming Qin et al.'s **74.47% recall** by **+10.15%**.

### 4. Transition from Passive Prediction to Active Intervention (What-If Sandbox)
- **The Base Paper Limitation:** Qin et al. stated: *"Lu et al. argue that neither a prediction nor early warning is the ultimate goal of the model... educators should be more committed to continuously improving students' abilities"* (p. 72603), yet Qin et al. provided no software mechanism to test or simulate interventions.
- **Our Solution & Value:** We engineered two concrete intervention modules:
  1. **`FacultyInterventionEngine`:** Automatically prescribes prioritized, evidence-based academic support protocols (Attendance Recovery Contracts, Remedial Problem-Solving Clinics, Study Habit Mentorship Circles, and Campus Wellness Referrals).
  2. **Interactive What-If Sandbox:** Enables faculty advisors to adjust study hours, targeted absence reductions, or backlog remediation sliders, recalculating engineered feature interactions in real time through the leak-free pipeline and displaying immediate grade deltas ($\Delta \text{score}$) and risk probability transitions.

### 5. Practical Deployment & Dual Software Dashboards
- **The Base Paper Limitation:** The IEEE paper describes an offline academic experiment without providing any usable software tool for university staff.
- **Our Solution & Value:** We delivered two production-grade dashboards:
  - A comprehensive **Streamlit application** (`app.py`, Port 8501) with dark navy/clean card styling and Plotly Express visualizations.
  - A decoupled **Full-Stack Web SPA** (`frontend/` + `backend/app.py`, Port 8000) deployed live on Vercel and Render, with zero login friction, responsive design, and client-side ApexCharts.
