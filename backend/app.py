"""
Module: backend.app
Description: Flask REST API backend for StudentSignals early-warning system.
             Connects to trained ML stacking ensembles, leak-free feature pipelines,
             SHAP explainability engine, and prescriptive faculty advisory protocols.
             Serves the decoupled modern frontend located in frontend/.
"""

from __future__ import annotations

import io
import os
import sys
import traceback
from pathlib import Path

# Ensure project root is in sys.path so src.* and artifacts are accessible on Render
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    EXPLAIN_DIR,
    INVERSE_UCI_RISK_MAPPING,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PREPROCESSORS_DIR,
    UCI_RISK_MAPPING,
    UCI_RISK_TIERS,
)
from src.data_prep import build_feature_views, engineer_features_qin_et_al, load_uci_data
from src.explain import FacultyInterventionEngine, simulate_intervention
from src import shap_explain
import json
from functools import lru_cache
from src.utils import get_logger, load_artifact, load_json

logger = get_logger("BACKEND_API")

FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
FRONTEND_DIR = FRONTEND_DIST_DIR if FRONTEND_DIST_DIR.exists() else (BASE_DIR / "frontend")

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(
    app,
    resources={r"/*": {"origins": "*"}},
    supports_credentials=False,
    allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
    methods=["GET", "POST", "OPTIONS"],
)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With"
    return response


# ==============================================================================
# HELPER FUNCTIONS FOR ARTIFACTS
# ==============================================================================

from src.deployment import (  # shared with the Streamlit app
    TASKS,
    VALID_MODES,
    VALID_SUBJECTS,
    explain_student,
    get_predictions_df,
    load_deployment,
    validate_config as _validate_config,
    FACTS_NOTE,
    compute_data_facts,
    predict_with_deployment,
    summarize_recommendations,
)


@lru_cache(maxsize=8)
def get_artifacts(mode: str = "early_warning", subject: str = "mat") -> Dict[str, Any]:
    """Cached per-process deployment bundle (see src.deployment.load_deployment)."""
    return load_deployment(mode=mode, subject=subject)

# ==============================================================================
# CSV NORMALIZATION & SMART INGESTION
# ==============================================================================

DEFAULT_UCI_VALUES = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "no",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 3,
    "absences": 4,
    "G1": 11.0,
    "G2": 11.0,
    "G3": 11.0,
    "subject": "mat",
}


def normalize_uploaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Intelligently maps arbitrary or synthetic student schemas (e.g. student_data_sample.csv,
    SIS exports) to the UCI feature space with robust defaults to prevent missing-column failures.
    """
    df_norm = df.copy()
    col_lookup = {str(c).lower().strip().replace(" ", "_"): c for c in df_norm.columns}

    # 1. Map studytime
    if "studytime" not in df_norm.columns:
        if "weekly_study_hours" in col_lookup:
            hrs = pd.to_numeric(df_norm[col_lookup["weekly_study_hours"]], errors="coerce").fillna(5.0)
            df_norm["studytime"] = np.where(hrs < 2, 1, np.where(hrs <= 5, 2, np.where(hrs <= 10, 3, 4)))
        elif "daily_study_hours" in col_lookup:
            hrs = pd.to_numeric(df_norm[col_lookup["daily_study_hours"]], errors="coerce").fillna(1.0) * 5.0
            df_norm["studytime"] = np.where(hrs < 2, 1, np.where(hrs <= 5, 2, np.where(hrs <= 10, 3, 4)))
        elif "study_time" in col_lookup:
            df_norm["studytime"] = pd.to_numeric(df_norm[col_lookup["study_time"]], errors="coerce").fillna(2)
        elif "study_hours" in col_lookup:
            hrs = pd.to_numeric(df_norm[col_lookup["study_hours"]], errors="coerce").fillna(4.0)
            df_norm["studytime"] = np.where(hrs < 2, 1, np.where(hrs <= 5, 2, np.where(hrs <= 10, 3, 4)))
        else:
            df_norm["studytime"] = 2

    # 2. Map absences
    if "absences" not in df_norm.columns:
        if "absence_count" in col_lookup:
            df_norm["absences"] = pd.to_numeric(df_norm[col_lookup["absence_count"]], errors="coerce").fillna(4)
        elif "absence_days" in col_lookup:
            df_norm["absences"] = pd.to_numeric(df_norm[col_lookup["absence_days"]], errors="coerce").fillna(4)
        elif "absent" in col_lookup:
            df_norm["absences"] = pd.to_numeric(df_norm[col_lookup["absent"]], errors="coerce").fillna(4)
        elif "attendance_percentage" in col_lookup:
            att = pd.to_numeric(df_norm[col_lookup["attendance_percentage"]], errors="coerce").fillna(85.0)
            df_norm["absences"] = np.clip(np.round((100.0 - att) / 3.0), 0, 50).astype(int)
        elif "prev_sem_attendance" in col_lookup:
            att = pd.to_numeric(df_norm[col_lookup["prev_sem_attendance"]], errors="coerce").fillna(85.0)
            df_norm["absences"] = np.clip(np.round((100.0 - att) / 3.0), 0, 50).astype(int)
        else:
            df_norm["absences"] = 4

    # 3. Map failures
    if "failures" not in df_norm.columns:
        if "num_backlogs" in col_lookup:
            f = pd.to_numeric(df_norm[col_lookup["num_backlogs"]], errors="coerce").fillna(0)
            df_norm["failures"] = np.clip(f, 0, 3).astype(int)
        elif "previous_backlog_count" in col_lookup:
            f = pd.to_numeric(df_norm[col_lookup["previous_backlog_count"]], errors="coerce").fillna(0)
            df_norm["failures"] = np.clip(f, 0, 3).astype(int)
        elif "previous_warning_count" in col_lookup:
            f = pd.to_numeric(df_norm[col_lookup["previous_warning_count"]], errors="coerce").fillna(0)
            df_norm["failures"] = np.clip(f, 0, 3).astype(int)
        elif "backlogs" in col_lookup:
            f = pd.to_numeric(df_norm[col_lookup["backlogs"]], errors="coerce").fillna(0)
            df_norm["failures"] = np.clip(f, 0, 3).astype(int)
        else:
            df_norm["failures"] = 0

    # 4. Map G1 (prior / baseline grade on 0-20 scale)
    if "G1" not in df_norm.columns:
        score_src = None
        for cand in [
            "previous_gpa",
            "mean_hist_score",
            "historical_mean_score",
            "prev_sub_score_1",
            "gpa",
            "score",
            "internal_marks",
        ]:
            if cand in col_lookup:
                score_src = pd.to_numeric(df_norm[col_lookup[cand]], errors="coerce")
                break

        if score_src is not None:
            max_val = score_src.max()
            if max_val <= 4.2:
                df_norm["G1"] = np.clip(score_src * 5.0, 0, 20)
            elif max_val <= 10.5:
                df_norm["G1"] = np.clip(score_src * 2.0, 0, 20)
            elif max_val <= 100.0:
                df_norm["G1"] = np.clip(score_src / 5.0, 0, 20)
            else:
                df_norm["G1"] = np.clip(score_src, 0, 20)
        else:
            df_norm["G1"] = 11.0

    # 5. Populate any remaining expected columns with safe defaults
    for col, default_val in DEFAULT_UCI_VALUES.items():
        if col not in df_norm.columns:
            df_norm[col] = default_val

    # Ensure correct basic data types
    df_norm["studytime"] = df_norm["studytime"].astype(int)
    df_norm["absences"] = df_norm["absences"].astype(int)
    df_norm["failures"] = df_norm["failures"].astype(int)
    df_norm["G1"] = df_norm["G1"].astype(float)
    df_norm["G2"] = df_norm["G2"].astype(float)
    df_norm["G3"] = df_norm["G3"].astype(float)

    return df_norm


# ==============================================================================
# REST API ENDPOINTS
# ==============================================================================

@app.route("/api/overview", methods=["GET"])
def get_overview():
    """
    Returns high-level KPI cards and chart data matching the StudentSignals dashboard view.
    """
    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")
    df = get_predictions_df(mode=mode, subject=dataset)

    total_students = len(df)
    high_risk = int((df["predicted_risk_tier"] == "High Risk").sum())
    med_risk = int((df["predicted_risk_tier"] == "Medium Risk").sum())
    low_risk = int((df["predicted_risk_tier"] == "Low Risk").sum())

    def count(col, fn):
        return int(fn(df[col]).sum()) if col in df else None

    att_warnings = count("absences", lambda c: c >= 10)
    grade_warnings = count("G1", lambda c: c < 10)
    discipline_distress = count("failures", lambda c: c > 0)
    mean_score = round(float(df["predicted_final_score"].mean()), 2)
    predicted_fail = count("predicted_pass_fail", lambda c: c == "Fail")

    # Interventions are not tracked: show the engine's recommendations for this watch-list.
    rec_summary = summarize_recommendations(df)
    interventions_overview = rec_summary["summary"]
    by_type = rec_summary["by_type"]

    # Interventions By Tier (Donut Chart)
    by_tier = [
        {"tier": "Tier 1: Low Risk", "count": low_risk, "color": "#10b981"},
        {"tier": "Tier 2: Medium Risk", "count": med_risk, "color": "#f59e0b"},
        {"tier": "Tier 3: High Risk", "count": high_risk, "color": "#ef4444"},
    ]

    return jsonify({
        "mode": mode,
        "dataset": dataset,
        "kpis": {
            "total_students": total_students,
            "high_risk": high_risk,
            "attendance_warnings": att_warnings,
            "grade_warnings": grade_warnings,
            "discipline_incidents": discipline_distress,
            "mean_score": mean_score,
            "predicted_fail": predicted_fail,
        },
        "population": f"{total_students} held-out test students ({mode}, {dataset})",
        "intervention_summary": interventions_overview,
        "by_type": by_type,
        "by_tier": by_tier,
    })


@app.route("/api/students", methods=["GET"])
def get_students():
    """
    Returns prioritized student watchlist matching filter criteria.
    """
    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")
    tier = request.args.get("tier")
    search = request.args.get("search")
    min_risk = float(request.args.get("min_risk", 0.0))

    df = get_predictions_df(mode=mode, subject=dataset)

    if tier and tier != "All":
        df = df[df["predicted_risk_tier"] == tier]
    if search:
        df = df[df["student_id"].str.contains(search, case=False, na=False)]
    if min_risk > 0:
        df = df[df["risk_score"] >= min_risk]

    cols = [
        "student_id",
        "predicted_risk_tier",
        "risk_score",
        "predicted_final_score",
        "predicted_pass_fail",
        "prob_fail",
        "G1",
        "studytime",
        "failures",
        "absences",
        "schoolsup",
        "Dalc",
        "Walc",
    ]
    present_cols = [c for c in cols if c in df.columns]
    res_df = df[present_cols].sort_values(by="risk_score", ascending=False).reset_index(drop=True)
    return jsonify(res_df.to_dict(orient="records"))


@app.route("/api/student/<student_id>", methods=["GET"])
def get_student_detail(student_id: str):
    """
    Returns student profile, local SHAP attribution waterfall, and actionable faculty interventions.
    """
    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")
    df = get_predictions_df(mode=mode, subject=dataset)
    matches = df[df["student_id"] == student_id]
    if matches.empty:
        return jsonify({"error": f"Student ID '{student_id}' not found."}), 404

    student_row = matches.iloc[0].to_dict()
    artifacts = get_artifacts(mode=mode, subject=dataset)
    # Genuine SHAP explanations of the exact models behind the displayed predictions
    explanations: Dict[str, Any] = {}
    for task in TASKS:
        try:
            explanations[task] = explain_student(artifacts, task, student_row, mode)
        except Exception as e:  # explicit failure status, never fabricated values
            logger.warning("SHAP explanation failed for %s/%s: %s", student_id, task, e)
            explanations[task] = shap_explain.unavailable(f"Explanation failed: {e}", task=task)
    for res in explanations.values():
        res.pop("all_attributions", None)
    risk_exp = explanations["risk"]
    local_drivers = risk_exp.get("risk_drivers", [])

    # Faculty Actionable Recommendations
    engine = FacultyInterventionEngine()
    recs = engine.generate_recommendations(
        student_profile=student_row,
        predicted_risk=student_row.get("predicted_risk_tier", "Normal"),
        predicted_score=student_row.get("predicted_final_score", 10.0),
        top_risk_drivers=local_drivers,
    )

    return jsonify({
        "profile": student_row,
        # Backward-compatible key: High-Risk class explanation of the deployed risk model
        "local_attribution": risk_exp,
        "explanations": explanations,
        "recommendations": recs,
    })


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    """
    Returns empirical benchmarks across all 7 model families and Stacking Ensembles.
    """
    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")
    results: Dict[str, Any] = {}
    for task in ["regression", "binary", "risk"]:
        csv_path = METRICS_DIR / f"{mode}_{dataset}_{task}_metrics.csv"
        if csv_path.exists():
            df_task = pd.read_csv(csv_path)
            df_task = df_task.astype(object).where(pd.notna(df_task), None)
            results[task] = df_task.to_dict(orient="records")
        else:
            results[task] = []
    manifest_path = METRICS_DIR / f"{mode}_{dataset}_run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        results["selected_models"] = manifest["selected_models"]
        results["cv"] = manifest["cv_selection"]
        results["n_test"] = manifest["n_test"]
    results["notes"] = ("Test-split metrics from the saved evaluation files. The deployed model per task is "
                        "selected by 5-fold CV on the training split; Stacking is shown for comparison and is "
                        "not assumed to be the best model.")
    return jsonify(results)

@app.route("/api/ai-insights", methods=["GET"])
def get_ai_insights():
    """
    Returns genuine global SHAP importance (mean |SHAP| over held-out test students) for the
    deployed model of the requested task (?task=risk|binary|regression, default risk), plus the
    share of attribution per explicitly defined feature group. Explicit "unavailable" status otherwise.
    """
    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")
    artifacts = get_artifacts(mode=mode, subject=dataset)
    task = request.args.get("task", "risk")
    if task not in TASKS:
        return jsonify({"error": f"Unknown task '{task}'. Expected one of {list(TASKS)}."}), 400
    art = artifacts["shap"].get(task)
    if art is None:
        payload = shap_explain.unavailable(artifacts["shap_status"].get(task, "No explanation artifact."),
                                           task=task, model_name=artifacts["selected_models"][task])
    else:
        payload = shap_explain.global_explanation(art, top_k=15)
    # Data-backed descriptive statistics for the "takeaways" cards (never hardcoded)
    payload["data_facts"] = compute_data_facts(dataset)
    payload["data_facts_note"] = FACTS_NOTE
    return jsonify(payload)


@app.route("/api/what-if", methods=["POST"])
def post_what_if():
    """
    Simulates customized student advising interventions in real-time.
    Supports both existing cohort student selection and manual custom student entry.
    Generates actionable, prescriptive advising suggestions based on simulated outcomes.
    """
    data = request.get_json(force=True) or {}
    student_id = data.get("student_id")
    mode = data.get("mode", "early_warning")
    dataset = data.get("dataset", "mat")
    modifications = data.get("modifications", {})
    custom_profile = data.get("custom_profile")

    if custom_profile:
        # User manually entered the student profile
        df_custom = pd.DataFrame([custom_profile])
        df_norm = normalize_uploaded_dataframe(df_custom)
        student_row = df_norm.iloc[0].to_dict()
        if "student_id" not in student_row or not student_row["student_id"]:
            student_row["student_id"] = "MANUAL-INPUT"
    else:
        df = get_predictions_df(mode=mode, subject=dataset)
        matches = df[df["student_id"] == student_id]
        if matches.empty:
            return jsonify({"error": f"Student ID '{student_id}' not found."}), 404
        student_row = matches.iloc[0].to_dict()

    artifacts = get_artifacts(mode=mode, subject=dataset)
    reg_model = artifacts.get("regression_model")
    risk_model = artifacts.get("risk_model")
    preprocessor = artifacts.get("preprocessor")


    sim_res = simulate_intervention(
        base_student=student_row,
        modifications=modifications,
        preprocessor=preprocessor,
        regression_model=reg_model,
        risk_model=risk_model,
        mode=mode,
        binary_model=artifacts["binary_model"],
    )
    sim_res["models"] = artifacts["selected_models"]

    # ==============================================================================
    # GENERATE ACTIONABLE ADVISING SUGGESTIONS
    # ==============================================================================
    suggestions = []

    # 1. Study time impact
    new_study = int(modifications.get("studytime", student_row.get("studytime", 2)))
    old_study = int(student_row.get("studytime", 2))
    if new_study > old_study:
        study_hours_map = {1: "< 2 hrs/wk", 2: "2–5 hrs/wk", 3: "5–10 hrs/wk", 4: "> 10 hrs/wk"}
        suggestions.append({
            "category": "Study Habit Boost",
            "type": "positive",
            "icon": "book-open",
            "title": f"Increasing Study Time to {study_hours_map.get(new_study, 'Higher Level')}",
            "text": f"Study time raised from {study_hours_map.get(old_study, 'current')} in the simulation; see the model's predicted change below (an association, not a guaranteed effect)."
        })
    elif new_study < 3:
        suggestions.append({
            "category": "Study Time Advisory",
            "type": "warning",
            "icon": "alert-circle",
            "title": "Low Study Time Vulnerability",
            "text": "Current study time is below 5 hours/week. In this dataset, students reporting 5 or more hours/week have a lower observed fail rate (see AI Insights); consider a structured 5–10 hours/week timetable."
        })

    # 2. Absence recovery impact
    new_abs = int(modifications.get("absences", student_row.get("absences", 4)))
    old_abs = int(student_row.get("absences", 4))
    if new_abs < old_abs:
        abs_saved = old_abs - new_abs
        suggestions.append({
            "category": "Attendance Recovery",
            "type": "positive",
            "icon": "check-circle",
            "title": f"Recouping {abs_saved} Missed Sessions",
            "text": "Attendance improved in the simulation; the model's predicted change is shown below (an association, not a guaranteed effect)."
        })
    if new_abs == 0:
        suggestions.append({
            "category": "Data Caveat",
            "type": "warning",
            "icon": "alert-circle",
            "title": "Simulating 0 Absences",
            "text": "In the UCI data every student with a final grade of 0 (most likely absent from the final exam) has 0 recorded absences, so the models associate 0 absences with a very low grade. Treat simulations with 0 absences with caution (dataset artifact, not a real effect)."
        })
    if new_abs >= 10:
        suggestions.append({
            "category": "Attendance Danger Zone",
            "type": "critical",
            "icon": "alert-triangle",
            "title": "Double-Digit Absences (>= 10)",
            "text": "Absences remain at 10 or more. In this dataset, students with 10+ absences have a higher observed fail rate than those with fewer (see AI Insights for the exact figures). Consider an Attendance Recovery Contract."
        })

    # 3. Institutional tutoring impact
    new_sup = modifications.get("schoolsup", student_row.get("schoolsup", "no"))
    old_sup = student_row.get("schoolsup", "no")
    if new_sup == "yes" and old_sup != "yes":
        suggestions.append({
            "category": "Institutional Tutoring",
            "type": "positive",
            "icon": "award",
            "title": "Active Remedial Tutoring Enabled",
            "text": "Assigning guided faculty tutoring workshops and weekly problem-solving clinics bolsters foundational competence for complex topics."
        })

    # 4. Prerequisite backlog remediation
    new_fail = int(modifications.get("failures", student_row.get("failures", 0)))
    old_fail = int(student_row.get("failures", 0))
    if new_fail < old_fail:
        suggestions.append({
            "category": "Prerequisite Mastery",
            "type": "positive",
            "icon": "shield-check",
            "title": f"Cleared {old_fail - new_fail} Prior Subject Deficit(s)",
            "text": "Prior failures reduced in the simulation; the model's predicted change is shown below (an association, not a guaranteed effect)."
        })
    elif old_fail > 0 and new_fail > 0:
        suggestions.append({
            "category": "Prerequisite Warning",
            "type": "warning",
            "icon": "alert-triangle",
            "title": "Unresolved Prior Course Deficit",
            "text": f"Student carries {new_fail} previous backlog(s). Pair this student with a peer-study circle to review foundational syllabus topics."
        })

    # 5. Overall Trajectory Summary
    if sim_res["risk_reduced"]:
        suggestions.append({
            "category": "Trajectory Milestone",
            "type": "success",
            "icon": "trending-up",
            "title": f"Successful Risk Demotion: {sim_res['baseline_risk']} ➔ {sim_res['simulated_risk']}",
            "text": f"With these changes the deployed model's predicted grade changes by {sim_res['score_delta']:+0.2f} points (to {sim_res['simulated_score']:.1f}/20). This is a model-based what-if estimate, not a guaranteed outcome; review with the student's advisor."
        })
    else:
        suggestions.append({
            "category": "Advising Next Steps",
            "type": "info",
            "icon": "compass",
            "title": "Intensive Plan Needed",
            "text": "Current simulated adjustments show marginal score movement. Combine increased study hours (>= 5 hrs/wk) with mandatory tutoring to secure risk tier demotion."
        })

    sim_res["suggestions"] = suggestions
    return jsonify(sim_res)


@app.route("/api/upload", methods=["POST"])
def post_upload():
    """
    Uploads a custom CSV, runs ML inference, and returns scored predictions.
    Supports both UCI datasets and synthetic/custom educational spreadsheets.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded in form data."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename provided."}), 400

    mode = request.args.get("mode", "early_warning")
    dataset = request.args.get("dataset", "mat")

    try:
        contents = file.read()
        if not contents:
            return jsonify({"error": "Uploaded file is empty."}), 400

        # Sniff delimiter (; or , or tab)
        sample_str = contents[:500].decode("utf-8", errors="ignore")
        if ";" in sample_str and "," not in sample_str.split("\n")[0]:
            sep = ";"
        elif "\t" in sample_str:
            sep = "\t"
        else:
            sep = ","

        df_upload = pd.read_csv(io.BytesIO(contents), sep=sep)
        if df_upload.empty:
            return jsonify({"error": "CSV contains no data rows."}), 400

        # Intelligently normalize custom / synthetic schema to UCI feature space
        df_norm = normalize_uploaded_dataframe(df_upload)

        artifacts = get_artifacts(mode=mode, subject=dataset)
        preprocessor = artifacts["preprocessor"]

        # Engineer Qin et al. (2023) features
        df_eng = engineer_features_qin_et_al(df_norm)
        X_view, _, _ = build_feature_views(df_eng, mode=mode)
        X_trans = preprocessor.transform(X_view)

        preds = predict_with_deployment(artifacts, X_trans)

        # Format output
        df_scored = df_upload.copy()
        if "student_id" not in df_scored.columns:
            df_scored.insert(0, "student_id", [f"UPL-{i+1:04d}" for i in range(len(df_scored))])

        for col in ("predicted_final_score", "predicted_pass_fail", "prob_fail", "predicted_risk_tier", "risk_score"):
            df_scored[col] = preds[col]
        df_scored["studytime"] = df_norm["studytime"]
        df_scored["absences"] = df_norm["absences"]
        df_scored["failures"] = df_norm["failures"]

        # Cache uploaded dataset into global state so other tabs can optionally inspect it
        return jsonify({
            "filename": file.filename,
            "total_records": len(df_scored),
            "scored_records": df_scored.head(50).astype(object).where(pd.notna(df_scored.head(50)), None).to_dict(orient="records"),
            "models": artifacts["selected_models"],
        })

    except Exception as e:
        logger.error("Upload scoring failed: %s", traceback.format_exc())
        return jsonify({"error": f"Failed to score uploaded file: {str(e)}"}), 500


@app.errorhandler(500)
def handle_500(err):
    return jsonify({"error": f"Internal Server Error: {str(err)}"}), 500


@app.errorhandler(400)
def handle_400(err):
    return jsonify({"error": f"Bad Request: {str(err)}"}), 400


# ==============================================================================
# STATIC FRONTEND ROUTES (SERVES REACT + TAILWIND SPA AT /)
# ==============================================================================

def _active_frontend_dir() -> Path:
    dist_dir = BASE_DIR / "frontend" / "dist"
    return dist_dir if dist_dir.exists() else (BASE_DIR / "frontend")


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(_active_frontend_dir(), "index.html")


@app.route("/<path:path>", methods=["GET"])
def static_proxy(path: str):
    frontend_dir = _active_frontend_dir()
    file_path = frontend_dir / path
    if file_path.exists() and file_path.is_file():
        return send_from_directory(frontend_dir, path)
    return send_from_directory(frontend_dir, "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info("Starting StudentSignals Full-Stack Server on port %d...", port)
    app.run(host="0.0.0.0", port=port, debug=False)
