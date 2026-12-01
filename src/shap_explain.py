"""
Module: src.shap_explain
Description: Genuine SHAP explanations for the CV-selected deployed models (Phase 4).

Design
------
* Tree models (CatBoost, XGBoost, LightGBM, scikit-learn Random Forest):
  ``shap.TreeExplainer`` (exact, path-dependent, no background needed).
* Any other deployed estimator (the 7-family stacking ensembles):
  ``shap.PermutationExplainer`` over an Independent masker with a fixed background
  sample of training rows and the minimum valid budget ``max_evals = 2 * n_features + 1``
  (one antithetic permutation). Additivity holds exactly; attributions are an
  unbiased Monte-Carlo estimate of the Shapley values.

Targets and output spaces (recorded in every artifact)
-----------------------------------------------------
* regression -> predicted final grade G3 (0-20), space ``prediction``.
* binary     -> the **Fail** class (code 0).
    - TreeExplainer on single-output boosters (CatBoost / XGBoost / LightGBM) explains the
      raw margin = log-odds of class 1 (Pass). Since logit(P(Fail)) = -logit(P(Pass)), the
      Fail explanation is the exact negation of values AND base value, space ``log_odds``.
    - Random Forest / stacking: the Fail-class probability column is explained directly,
      space ``probability`` (no negation).
* risk       -> the **High Risk** class (code 2).
    - CatBoost / XGBoost multiclass: raw softmax score (logit) of class 2, space ``raw_logit``.
    - Random Forest / stacking: P(High Risk), space ``probability``.

Every artifact stores ``model_output`` (the model's own output in that space) and the
additivity error ``max |base + sum(values) - model_output|``.

One-hot columns are summed back to their original feature (exact, because SHAP values are
additive), and original features are assigned to three explicitly defined groups:
academic record / demographic & family background / behaviour & lifestyle.
These groups are a descriptive grouping of UCI attributes; they are NOT the SAL&EC
network architecture of Qin et al. (2023).
"""

from __future__ import annotations

import hashlib
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import shap
    HAS_SHAP = True
except ImportError:  # pragma: no cover - environment guard
    shap = None
    HAS_SHAP = False

SCHEMA_VERSION = 1
BACKGROUND_SIZE = 25
RANDOM_STATE = 42

TASK_TARGET: Dict[str, Optional[int]] = {"regression": None, "binary": 0, "risk": 2}
TASK_TARGET_LABEL: Dict[str, str] = {
    "regression": "Predicted final grade (G3, 0-20)",
    "binary": "Fail",
    "risk": "High Risk",
}
# Sign convention: for classification a positive SHAP value pushes TOWARDS the at-risk
# class (Fail / High Risk). For regression a positive value RAISES the predicted grade,
# so the at-risk direction is negative.
TASK_RISK_SIGN: Dict[str, int] = {"regression": -1, "binary": 1, "risk": 1}

OUTPUT_SPACE_LABEL = {
    "prediction": "predicted grade (0-20 scale)",
    "probability": "class probability",
    "log_odds": "log-odds (logit) of the target class",
    "raw_logit": "raw multiclass score (softmax logit) of the target class",
}

# ----------------------------------------------------------------------------
# Explicit, documented feature groups (descriptive; not Qin et al.'s SAL/EC networks)
# ----------------------------------------------------------------------------
FEATURE_GROUPS: Dict[str, List[str]] = {
    "academic_record": [
        "G1", "G2", "failures", "relative_g1_cohort", "academic_strain",
    ],
    "demographic_family": [
        "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
        "Mjob", "Fjob", "reason", "guardian", "famrel", "famsup", "traveltime",
        "parental_edu_avg",
    ],
    "behavioural": [
        "studytime", "schoolsup", "paid", "activities", "nursery", "higher", "internet",
        "romantic", "freetime", "goout", "Dalc", "Walc", "health", "absences",
        "study_to_absence_ratio", "relative_absence_cohort", "alcohol_workday_ratio",
        "total_alcohol", "social_study_ratio",
    ],
}
GROUP_LABELS: Dict[str, str] = {
    "academic_record": "Academic record (prior grades, past failures)",
    "demographic_family": "Demographic & family background",
    "behavioural": "Study behaviour & lifestyle",
}
GROUP_NOTES = (
    "Descriptive grouping of the UCI attributes. 'academic_strain' is a composite of failures, "
    "absences and study time and is placed in the academic record group. These groups are not "
    "the SAL&EC network architecture of Qin et al. (2023)."
)
FEATURE_TO_GROUP: Dict[str, str] = {f: g for g, feats in FEATURE_GROUPS.items() for f in feats}


# ============================================================================
# Helpers
# ============================================================================

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encoded_to_raw_features(preprocessor: Any) -> List[str]:
    """Maps every encoded (post-ColumnTransformer) column to its original UCI feature."""
    ct = preprocessor.named_steps["columns"] if hasattr(preprocessor, "named_steps") else preprocessor
    raw: List[str] = []
    for name, transformer, cols in ct.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        if hasattr(transformer, "categories_"):
            for col, cats in zip(cols, transformer.categories_):
                raw.extend([col] * len(cats))
        else:
            raw.extend(list(cols))
    return raw


def aggregation_matrix(encoded_raw: Sequence[str]) -> tuple[np.ndarray, List[str]]:
    raw_names = list(dict.fromkeys(encoded_raw))  # order-preserving unique
    idx = {n: i for i, n in enumerate(raw_names)}
    M = np.zeros((len(encoded_raw), len(raw_names)))
    for j, r in enumerate(encoded_raw):
        M[j, idx[r]] = 1.0
    return M, raw_names


def _module(model: Any) -> str:
    return type(model).__module__


def is_tree_model(model: Any) -> bool:
    mod, name = _module(model), type(model).__name__
    return (
        mod.startswith(("xgboost", "catboost", "lightgbm"))
        or name in ("RandomForestClassifier", "RandomForestRegressor")
    )


def _class_index(model: Any, task: str) -> Optional[int]:
    if task == "regression":
        return None
    classes = list(np.asarray(model.classes_).ravel())
    target = TASK_TARGET[task]
    if target not in classes:
        raise ValueError(f"Target class {target} not in model classes {classes}")
    return classes.index(target)


def _raw_margin(model: Any, X: np.ndarray) -> np.ndarray:
    """The booster's untransformed output (log-odds for binary, softmax logits for multiclass)."""
    mod = _module(model)
    if mod.startswith("catboost"):
        return np.asarray(model.predict(X, prediction_type="RawFormulaVal"))
    if mod.startswith("xgboost"):
        return np.asarray(model.predict(X, output_margin=True))
    if mod.startswith("lightgbm"):
        return np.asarray(model.predict(X, raw_score=True))
    raise TypeError(f"No raw-margin accessor for {type(model).__name__}")


def model_output(model: Any, X: np.ndarray, task: str, output_space: str) -> np.ndarray:
    """The model's own output for the explained target, in the explainer's output space."""
    k = _class_index(model, task)
    if output_space == "prediction":
        return np.asarray(model.predict(X), dtype=float).ravel()
    if output_space == "probability":
        return np.asarray(model.predict_proba(X), dtype=float)[:, k]
    raw = _raw_margin(model, X)
    if output_space == "log_odds":  # single-output binary booster: margin = logit P(class index 1)
        raw = raw.ravel()
        return raw if k == 1 else -raw
    if output_space == "raw_logit":
        return raw[:, k]
    raise ValueError(f"Unknown output space {output_space}")


def target_probability(model: Any, X: np.ndarray, task: str) -> Optional[np.ndarray]:
    if task == "regression":
        return None
    return np.asarray(model.predict_proba(X), dtype=float)[:, _class_index(model, task)]


def make_background(X_train: np.ndarray, size: int = BACKGROUND_SIZE) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_train), size=min(size, len(X_train)), replace=False)
    return np.asarray(X_train)[np.sort(idx)]


# ============================================================================
# Core SHAP computation
# ============================================================================

def compute_shap(model: Any, X: np.ndarray, task: str, background: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Returns values (n, p), base_values (n,), output_space and explainer type for the task target."""
    if not HAS_SHAP:
        raise ImportError("shap is required for explanations (pip install -r requirements-lock.txt).")
    X = np.asarray(X, dtype=float)
    k = _class_index(model, task)

    if is_tree_model(model):
        if _module(model).startswith("xgboost"):
            # shap 0.49's TreeExplainer cannot parse XGBoost >= 3 'base_score' ("[8.45E-1]").
            # XGBoost ships the same exact TreeSHAP algorithm natively (pred_contribs=True):
            # last column = bias (expected margin), output in margin space.
            import xgboost as xgb
            contribs = np.asarray(model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True))
            values, base = contribs[..., :-1], contribs[..., -1]
            if values.ndim == 3:  # multiclass: (n, classes, features) -> (n, features, classes)
                values, base = np.transpose(values, (0, 2, 1)), base
            explainer_type, params = "xgboost.Booster.predict(pred_contribs=True) [native TreeSHAP]", {
                "reason": "shap.TreeExplainer incompatible with XGBoost>=3 base_score format"}
        else:
            explainer = shap.TreeExplainer(model)
            exp = explainer(X)
            values, base = np.asarray(exp.values), np.asarray(exp.base_values)
            explainer_type = "shap.TreeExplainer"
            params = {"feature_perturbation": getattr(explainer, "feature_perturbation", "tree_path_dependent")}
        if task == "regression":
            space = "prediction"
        elif values.ndim == 3:  # one output per class
            values, base = values[:, :, k], base[:, k]
            space = "probability" if _module(model).startswith("sklearn") else "raw_logit"
        else:  # single-output binary booster: log-odds of classes_[1]
            space = "log_odds"
            if k == 0:  # exact: logit(P(Fail)) = -logit(P(Pass))
                values, base = -values, -base
    else:
        if background is None:
            raise ValueError("A background sample is required for non-tree models.")
        if task == "regression":
            space = "prediction"
            def f(Z: np.ndarray) -> np.ndarray:
                return np.asarray(model.predict(Z), dtype=float).ravel()
        else:
            space = "probability"
            def f(Z: np.ndarray) -> np.ndarray:
                return np.asarray(model.predict_proba(Z), dtype=float)[:, k]
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.PermutationExplainer(f, masker, seed=RANDOM_STATE)
        max_evals = 2 * X.shape[1] + 1
        exp = explainer(X, max_evals=max_evals, silent=True)
        values, base = np.asarray(exp.values), np.asarray(exp.base_values)
        explainer_type = "shap.PermutationExplainer"
        params = {"max_evals": max_evals, "background_rows": int(len(background)),
                  "masker": "Independent", "seed": RANDOM_STATE}

    base = np.asarray(base, dtype=float).reshape(-1)
    if base.size == 1:
        base = np.full(len(X), float(base[0]))
    if base.shape != (len(X),) or values.shape != X.shape:
        raise ValueError(f"Unexpected SHAP output shapes: values {values.shape}, base {base.shape}")
    return {"values": np.asarray(values, dtype=float), "base_values": base, "output_space": space,
            "explainer_type": explainer_type, "explainer_params": params}


# ============================================================================
# Artifact construction & summaries
# ============================================================================

def _global_summary(values_raw: np.ndarray, raw_names: List[str]) -> Dict[str, Any]:
    mean_abs = np.abs(values_raw).mean(axis=0)
    mean_signed = values_raw.mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    order = np.argsort(-mean_abs)
    features = [{
        "feature": raw_names[i],
        "group": FEATURE_TO_GROUP.get(raw_names[i], "unassigned"),
        "importance": round(float(mean_abs[i]), 6),
        "mean_shap": round(float(mean_signed[i]), 6),
        "relative_percentage": round(float(mean_abs[i]) / total * 100.0, 3),
    } for i in order]
    groups = []
    for g, label in GROUP_LABELS.items():
        members = [i for i, n in enumerate(raw_names) if FEATURE_TO_GROUP.get(n) == g]
        share = float(mean_abs[members].sum()) / total * 100.0 if members else 0.0
        groups.append({"group": g, "label": label, "percentage": round(share, 2),
                       "features": [raw_names[i] for i in members]})
    unassigned = [n for n in raw_names if n not in FEATURE_TO_GROUP]
    return {"feature_importance": features, "feature_groups": groups,
            "unassigned_features": unassigned, "group_notes": GROUP_NOTES,
            "importance_definition": "mean |SHAP| over the held-out test students, one-hot columns summed per original feature"}


def build_artifact(
    *, configuration: str, task: str, model_name: str, model_path: Path, model: Any,
    preprocessor: Any, encoded_names: List[str], X_explain: np.ndarray, student_ids: Sequence[str],
    background: np.ndarray,
) -> Dict[str, Any]:
    t0 = time.time()
    res = compute_shap(model, X_explain, task, background=background)
    seconds = time.time() - t0

    encoded_raw = encoded_to_raw_features(preprocessor)
    if len(encoded_raw) != len(encoded_names) or res["values"].shape[1] != len(encoded_names):
        raise ValueError("Feature dimension mismatch between preprocessor, names and SHAP values.")
    M, raw_names = aggregation_matrix(encoded_raw)
    values_raw = res["values"] @ M

    out = model_output(model, X_explain, task, res["output_space"])
    recon = res["base_values"] + res["values"].sum(axis=1)
    prob = target_probability(model, X_explain, task)

    return {
        "schema_version": SCHEMA_VERSION,
        "configuration": configuration,
        "task": task,
        "target_class_code": TASK_TARGET[task],
        "target_class": TASK_TARGET_LABEL[task],
        "risk_sign": TASK_RISK_SIGN[task],
        "model_name": model_name,
        "model_file": model_path.name,
        "model_sha256": file_sha256(model_path),
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "explainer_type": res["explainer_type"],
        "explainer_params": res["explainer_params"],
        "output_space": res["output_space"],
        "output_space_label": OUTPUT_SPACE_LABEL[res["output_space"]],
        "shap_version": metadata.version("shap"),
        "encoded_feature_names": list(encoded_names),
        "encoded_to_raw": encoded_raw,
        "raw_feature_names": raw_names,
        "student_ids": list(student_ids),
        "values_encoded": res["values"].astype(np.float64),
        "values_raw": values_raw.astype(np.float64),
        "base_values": res["base_values"].astype(np.float64),
        "model_output": out.astype(np.float64),
        "target_probability": None if prob is None else prob.astype(np.float64),
        "additivity_max_abs_error": float(np.max(np.abs(recon - out))),
        "background": np.asarray(background, dtype=np.float64),
        "global": _global_summary(values_raw, raw_names),
        "compute_seconds": round(seconds, 2),
        "n_explained": int(len(X_explain)),
    }


def _contributions(art: Dict[str, Any], values_raw_row: np.ndarray,
                   raw_values: Optional[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    sign = art["risk_sign"]
    recs = []
    for name, v in zip(art["raw_feature_names"], values_raw_row):
        val = raw_values.get(name) if raw_values else None
        if isinstance(val, (np.generic,)):
            val = val.item()
        recs.append({
            "feature": name,
            "group": FEATURE_TO_GROUP.get(name, "unassigned"),
            "value": val,
            "attribution": round(float(v), 6),
            "is_risk_driver": bool(float(v) * sign > 0),
        })
    drivers = sorted([r for r in recs if r["is_risk_driver"]], key=lambda r: -abs(r["attribution"]))[:top_k]
    protective = sorted([r for r in recs if not r["is_risk_driver"] and r["attribution"] != 0],
                        key=lambda r: -abs(r["attribution"]))[:top_k]
    return {"risk_drivers": drivers, "protective_factors": protective, "all_attributions": recs}


def _metadata(art: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": "available",
        "is_shap": True,
        "method": art["explainer_type"],
        "explainer_params": art["explainer_params"],
        "model_name": art["model_name"],
        "model_file": art["model_file"],
        "task": art["task"],
        "target_class": art["target_class"],
        "output_space": art["output_space"],
        "output_space_label": art["output_space_label"],
        "sign_convention": ("positive attribution raises the predicted grade" if art["task"] == "regression"
                            else f"positive attribution pushes towards '{art['target_class']}'"),
        "disclaimer": "SHAP attributions describe how this model uses the features; they are associations, not causes.",
    }


def local_explanation(art: Dict[str, Any], student_id: str,
                      raw_values: Optional[Dict[str, Any]] = None, top_k: int = 5) -> Optional[Dict[str, Any]]:
    """Cached explanation for a held-out test student (None if the student is not cached)."""
    try:
        i = art["student_ids"].index(student_id)
    except ValueError:
        return None
    res = _metadata(art)
    res.update({
        "source": "precomputed",
        "base_value": round(float(art["base_values"][i]), 6),
        "model_output": round(float(art["model_output"][i]), 6),
        "target_probability": None if art["target_probability"] is None else round(float(art["target_probability"][i]), 6),
        "additivity_error": round(float(abs(art["base_values"][i] + art["values_encoded"][i].sum() - art["model_output"][i])), 10),
    })
    res.update(_contributions(art, art["values_raw"][i], raw_values, top_k))
    return res


def explain_new_instance(art: Dict[str, Any], model: Any, model_path: Path, x_row: np.ndarray,
                         raw_values: Optional[Dict[str, Any]] = None, top_k: int = 5) -> Dict[str, Any]:
    """Bounded on-demand SHAP for a student not in the cache (same explainer, background and target)."""
    if file_sha256(model_path) != art["model_sha256"]:
        raise ValueError("Model file does not match the model the explanation artifact was built for.")
    X = np.asarray(x_row, dtype=float).reshape(1, -1)
    t0 = time.time()
    res_shap = compute_shap(model, X, art["task"], background=art["background"])
    M, _ = aggregation_matrix(art["encoded_to_raw"])
    values_raw = (res_shap["values"] @ M)[0]
    out = model_output(model, X, art["task"], res_shap["output_space"])[0]
    prob = target_probability(model, X, art["task"])
    res = _metadata(art)
    res.update({
        "source": "computed_on_demand",
        "compute_seconds": round(time.time() - t0, 3),
        "base_value": round(float(res_shap["base_values"][0]), 6),
        "model_output": round(float(out), 6),
        "target_probability": None if prob is None else round(float(prob[0]), 6),
        "additivity_error": round(float(abs(res_shap["base_values"][0] + res_shap["values"][0].sum() - out)), 10),
    })
    res.update(_contributions(art, values_raw, raw_values, top_k))
    return res


def global_explanation(art: Dict[str, Any], top_k: Optional[int] = 15) -> Dict[str, Any]:
    res = _metadata(art)
    g = art["global"]
    res.update({
        "n_students": art["n_explained"],
        "importance_definition": g["importance_definition"],
        "feature_importance": g["feature_importance"][:top_k] if top_k else g["feature_importance"],
        "feature_groups": g["feature_groups"],
        "group_notes": g["group_notes"],
    })
    return res


def unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    """Explicit 'no explanation' payload -- never fabricated values."""
    return {"status": "unavailable", "is_shap": False, "reason": reason,
            "risk_drivers": [], "protective_factors": [], "feature_importance": [],
            "feature_groups": [], **extra}
