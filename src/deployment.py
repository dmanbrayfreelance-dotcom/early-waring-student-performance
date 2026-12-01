"""
Module: src.deployment
Description: Single source of truth for loading the deployed models and their SHAP
             explanations, shared by the Flask API (backend/app.py) and the Streamlit app.

* Only artifacts of the exact requested configuration are loaded (no cross-mode fallback).
* Prediction models are the CV-selected models from the run manifest -- the same models that
  produced the watch-list predictions -- so predictions, what-if results and explanations
  always come from one model per task.
* SHAP artifacts are attached only if their recorded SHA-256 matches the deployed model file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src import shap_explain
from src.config import EXPLAIN_DIR, METRICS_DIR, MODELS_DIR, PREDICTIONS_DIR, PREPROCESSORS_DIR
from src.data_prep import build_feature_views, engineer_features_qin_et_al
from src.utils import load_artifact

VALID_MODES = ("early_warning", "full_feature")
VALID_SUBJECTS = ("mat", "por")


def validate_config(mode: str, subject: str) -> None:
    """Rejects unknown configurations so early-warning requests can never resolve to other artifacts."""
    if mode not in VALID_MODES or subject not in VALID_SUBJECTS:
        raise ValueError(f"Unknown configuration mode='{mode}', dataset='{subject}'.")


def get_predictions_df(mode: str = "early_warning", subject: str = "mat") -> pd.DataFrame:
    """Loads the configuration-specific test-set predictions. No generic or synthetic fallback:
    a missing file is an error rather than silently showing another model's (or G1-based) output."""
    validate_config(mode, subject)
    path = PREDICTIONS_DIR / f"{mode}_{subject}_test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Predictions for '{mode}_{subject}' not found at {path}. Run train.py.")
    return pd.read_csv(path)


TASKS = ("regression", "binary", "risk")


def _model_file(prefix: str, task: str, model_name: str) -> Path:
    return MODELS_DIR / f"{prefix}_{task}_{model_name.lower().replace(' ', '_')}.joblib"


def load_deployment(mode: str = "early_warning", subject: str = "mat") -> Dict[str, Any]:
    """Loads ONLY the artifacts trained for this exact mode/dataset (no cross-mode fallback).

    Prediction models are the CV-selected models recorded in the run manifest -- the same
    models that produced the watch-list predictions -- so every explanation, what-if result
    and displayed prediction comes from one model per task. SHAP artifacts are attached only
    if they were built from the identical model file (SHA-256 check); otherwise the task's
    explanation is reported as unavailable with the reason.
    """
    validate_config(mode, subject)
    prefix = f"{mode}_{subject}"

    def required(path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Required artifact missing: {path}. Run train.py for '{prefix}'.")
        return load_artifact(path)

    manifest_path = METRICS_DIR / f"{prefix}_run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest missing: {manifest_path}. Run train.py for '{prefix}'.")
    selected = json.loads(manifest_path.read_text())["selected_models"]

    models: Dict[str, Any] = {}
    model_paths: Dict[str, Path] = {}
    shap_artifacts: Dict[str, Any] = {}
    shap_status: Dict[str, str] = {}
    for task in TASKS:
        path = _model_file(prefix, task, selected[task])
        models[task] = required(path)
        model_paths[task] = path
        shap_path = EXPLAIN_DIR / f"{prefix}_{task}_shap.joblib"
        if not shap_path.exists():
            shap_status[task] = f"SHAP artifact not found ({shap_path.name}); run scripts/precompute_shap.py."
            continue
        art = load_artifact(shap_path)
        if art.get("model_sha256") != shap_explain.file_sha256(path):
            shap_status[task] = "SHAP artifact was built for a different model file; recompute explanations."
            continue
        shap_artifacts[task] = art
        shap_status[task] = "available"

    return {
        "preprocessor": required(PREPROCESSORS_DIR / f"{prefix}_preprocessor.joblib"),
        "selected_models": selected,
        "regression_model": models["regression"],
        "binary_model": models["binary"],
        "risk_model": models["risk"],
        "model_paths": model_paths,
        "shap": shap_artifacts,
        "shap_status": shap_status,
    }


def explain_student(artifacts: Dict[str, Any], task: str, student_row: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Genuine SHAP for one student and task: cached for test students, bounded on-demand otherwise."""
    art = artifacts["shap"].get(task)
    if art is None:
        return shap_explain.unavailable(artifacts["shap_status"].get(task, "No explanation artifact."),
                                        task=task, model_name=artifacts["selected_models"][task])
    # Feature values exactly as the model saw them (engineered + train-fitted cohort features)
    df_single = engineer_features_qin_et_al(pd.DataFrame([student_row]))
    X_single, _, _ = build_feature_views(df_single, mode=mode)
    model_view = artifacts["preprocessor"].named_steps["cohort"].transform(X_single)
    raw_values = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in model_view.iloc[0].to_dict().items()}

    cached = shap_explain.local_explanation(art, str(student_row.get("student_id")), raw_values=raw_values)
    if cached is not None:
        return cached
    x_row = artifacts["preprocessor"].transform(X_single)[0]
    return shap_explain.explain_new_instance(art, artifacts[f"{task}_model"], artifacts["model_paths"][task],
                                             x_row, raw_values=raw_values)


# ============================================================================
# Data-backed descriptive statistics (replace hardcoded dashboard "takeaways")
# ============================================================================

SUBJECT_NAMES = {"mat": "Mathematics", "por": "Portuguese"}


def compute_data_facts(subject: str) -> list:
    """Descriptive fail rates (G3 < 10) computed from the full UCI dataset of the subject.

    These are observed associations in the data (not model outputs, not causal effects).
    Every fact states its population, condition, group size and comparison rate.
    """
    from src.config import UCI_PASS_THRESHOLD
    from src.data_prep import load_uci_data

    df = load_uci_data(subject=subject)
    fail = df["G3"] < UCI_PASS_THRESHOLD
    population = f"all {len(df)} students in the UCI Student Performance {SUBJECT_NAMES[subject]} dataset"
    overall = float(fail.mean())

    def fact(fid, title, cond, cond_text, comp, comp_text):
        n, n_comp = int(cond.sum()), int(comp.sum())
        rate, rate_comp = float(fail[cond].mean()), float(fail[comp].mean())
        return {
            "id": fid,
            "title": title,
            "condition": cond_text,
            "comparison": comp_text,
            "n": n,
            "fail_rate": round(rate, 4),
            "n_comparison": n_comp,
            "fail_rate_comparison": round(rate_comp, 4),
            "overall_fail_rate": round(overall, 4),
            "population": population,
            "statement": (f"{rate:.1%} of students with {cond_text} (n={n}) failed (G3 < 10), "
                          f"vs {rate_comp:.1%} of students with {comp_text} (n={n_comp}); "
                          f"overall fail rate {overall:.1%}."),
        }

    return [
        fact("g1_below_10", "Early grade (G1)", df["G1"] < 10, "first-period grade G1 < 10",
             df["G1"] >= 10, "G1 >= 10"),
        fact("absences_10_plus", "Absences", df["absences"] >= 10, "10 or more absences",
             df["absences"] < 10, "fewer than 10 absences"),
        fact("studytime_5h_plus", "Weekly study time", df["studytime"] >= 3,
             "studytime level >= 3 (5 or more hours/week)", df["studytime"] <= 2,
             "studytime level <= 2 (under 5 hours/week)"),
    ]


FACTS_NOTE = ("Observed fail rates in the dataset (descriptive associations, not model predictions "
              "and not causal effects).")


# ============================================================================
# One prediction path for every consumer (watch-list parity, upload, what-if)
# ============================================================================

def predict_with_deployment(artifacts: Dict[str, Any], X_trans) -> Dict[str, Any]:
    """Predictions of the CV-selected deployed models for preprocessed rows.

    Pass/fail comes from the binary classifier (class 0 = Fail, 1 = Pass), never from the
    regression score. Mirrors the columns written to the watch-list by train.py.
    """
    import numpy as np
    from src.config import INVERSE_UCI_RISK_MAPPING

    reg, binm, risk = artifacts["regression_model"], artifacts["binary_model"], artifacts["risk_model"]
    scores = np.asarray(reg.predict(X_trans), dtype=float).ravel()
    bin_classes = list(np.asarray(binm.classes_).ravel())
    p_fail = np.asarray(binm.predict_proba(X_trans), dtype=float)[:, bin_classes.index(0)]
    bin_pred = np.asarray(binm.predict(X_trans)).ravel().astype(int)
    risk_classes = list(np.asarray(risk.classes_).ravel())
    risk_proba = np.asarray(risk.predict_proba(X_trans), dtype=float)
    risk_codes = np.asarray(risk.predict(X_trans)).ravel().astype(int)
    return {
        "predicted_final_score": np.round(scores, 2),
        "predicted_pass_fail": np.where(bin_pred == 1, "Pass", "Fail"),
        "prob_fail": np.round(p_fail, 3),
        "predicted_risk_tier": np.array([INVERSE_UCI_RISK_MAPPING[int(c)] for c in risk_codes]),
        "risk_probabilities": risk_proba,
        "risk_score": np.round(risk_proba[:, risk_classes.index(2)] * 100.0, 1),
    }


def summarize_recommendations(df: pd.DataFrame) -> Dict[str, Any]:
    """Counts the FacultyInterventionEngine recommendations for a watch-list.

    Interventions are not tracked by this system, so the dashboards show what the engine
    RECOMMENDS for the current predictions (no 'active'/'completed' figures exist).
    """
    from src.explain import FacultyInterventionEngine

    engine = FacultyInterventionEngine()
    by_category: Dict[str, int] = {}
    urgent = total = students_with = 0
    for _, row in df.iterrows():
        recs = [r for r in engine.generate_recommendations(
            student_profile=row.to_dict(), predicted_risk=row["predicted_risk_tier"],
            predicted_score=row["predicted_final_score"]) if r["category"] != "Academic Commendation"]
        students_with += bool(recs)
        for r in recs:
            total += 1
            urgent += r["priority"] == "Urgent"
            by_category[r["category"]] = by_category.get(r["category"], 0) + 1
    flagged = int(df["predicted_risk_tier"].isin(["High Risk", "Medium Risk"]).sum())
    return {
        "summary": {"source": "recommended_by_engine", "tracked": False, "recommended_total": total,
                    "urgent": urgent, "students_with_recommendations": students_with,
                    "students_flagged": flagged},
        "by_type": [{"type": k, "count": v} for k, v in sorted(by_category.items(), key=lambda kv: -kv[1])],
    }
