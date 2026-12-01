"""
Validates SHAP explanation artifacts against the deployed (CV-selected) models.

For each configuration x task:
  1. Artifact exists; explainer is genuine SHAP (shap.* or XGBoost native TreeSHAP).
  2. Model identity: name == manifest selection, SHA-256 == deployed model file.
  3. Dimensions / names: values (n_test, n_encoded_features) match the saved feature names;
     one-hot aggregation preserves totals; every raw feature belongs to an explicit group.
  4. Leakage: early-warning explanations contain no G2/G3; full-feature never G3.
  5. Additivity: base + sum(values) reproduces the FRESHLY recomputed model output
     in the recorded output space.
  6. Target class (mathematical check against predict_proba):
       log_odds    -> sigmoid(output) == P(target)
       raw_logit   -> softmax(all raw class scores)[:, target] == P(target)
       probability -> output == P(target)
       prediction  -> output == model.predict
  7. Alignment with the dashboard: watch-list prob_fail / prob_high_risk /
     predicted_final_score equal the explained model's outputs.
  8. Global importance is non-uniform; on-demand recomputation reproduces cached values.

Usage: python scripts/validate_shap.py [explainability_dir] [artifacts_root]
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_prep import prepare_dataset  # noqa: E402
from src import shap_explain as se  # noqa: E402

warnings.filterwarnings("ignore")
CONFIGS = [f"{m}_{s}" for m in ("early_warning", "full_feature") for s in ("mat", "por")]
TASKS = ["regression", "binary", "risk"]
ADD_TOL = 1e-4      # XGBoost computes contributions in float32 (~1e-6)
PROB_TOL = 1e-6


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def check_one(prefix: str, task: str, exp_dir: Path, art_root: Path, data: dict) -> list:
    errs = []
    e = lambda msg: errs.append(f"{prefix}/{task}: {msg}")  # noqa: E731
    path = exp_dir / f"{prefix}_{task}_shap.joblib"
    if not path.exists():
        return [f"{prefix}/{task}: artifact missing"]
    art = joblib.load(path)
    manifest = json.loads((art_root / "metrics" / f"{prefix}_run_manifest.json").read_text())
    name = manifest["selected_models"][task]
    model_path = art_root / "models" / f"{prefix}_{task}_{name.lower().replace(' ', '_')}.joblib"
    model = joblib.load(model_path)
    names = list(joblib.load(art_root / "preprocessors" / f"{prefix}_feature_names.joblib"))
    X = data["X_test"]

    # 1-2 genuineness and identity
    if not (art["explainer_type"].startswith("shap.") or "pred_contribs" in art["explainer_type"]):
        e(f"non-SHAP explainer {art['explainer_type']}")
    if art["model_name"] != name:
        e(f"explains {art['model_name']} but deployed model is {name}")
    if art["model_sha256"] != se.file_sha256(model_path):
        e("model SHA-256 mismatch")
    # 3 dimensions and names
    V, R = art["values_encoded"], art["values_raw"]
    if V.shape != (len(X), len(names)) or art["encoded_feature_names"] != names:
        e(f"shape/name mismatch {V.shape} vs ({len(X)}, {len(names)})")
    if not np.allclose(V.sum(1), R.sum(1), atol=1e-9):
        e("one-hot aggregation changed totals")
    if art["global"]["unassigned_features"]:
        e(f"features without group: {art['global']['unassigned_features']}")
    # 4 leakage
    raw = set(art["raw_feature_names"])
    if prefix.startswith("early_warning") and raw & {"G2", "G3"}:
        e("downstream grade in early-warning explanation")
    if "G3" in raw:
        e("target G3 used as a feature")
    # 5 additivity against fresh model output
    fresh = se.model_output(model, X, task, art["output_space"])
    recon = art["base_values"] + V.sum(1)
    if np.max(np.abs(recon - fresh)) > ADD_TOL:
        e(f"additivity error {np.max(np.abs(recon - fresh)):.2e}")
    if not np.allclose(art["model_output"], fresh, atol=1e-9):
        e("stored model_output differs from fresh model output")
    # 6 target class mathematics
    if task != "regression":
        classes = list(np.asarray(model.classes_).ravel())
        k = classes.index(se.TASK_TARGET[task])
        p_target = model.predict_proba(X)[:, k]
        space = art["output_space"]
        if space == "log_odds":
            implied = 1 / (1 + np.exp(-fresh))
        elif space == "raw_logit":
            implied = _softmax(se._raw_margin(model, X))[:, k]
        elif space == "probability":
            implied = fresh
        else:
            implied = None
            e(f"unexpected space {space} for classification")
        if implied is not None and np.max(np.abs(implied - p_target)) > PROB_TOL:
            e(f"target-class check failed ({space}): max diff {np.max(np.abs(implied - p_target)):.2e}")
        if not np.allclose(art["target_probability"], p_target, atol=1e-9):
            e("stored target probability mismatch")
    elif not np.allclose(fresh, np.asarray(model.predict(X)).ravel()):
        e("regression output mismatch")
    # 7 alignment with the dashboard watch-list
    watch = pd.read_csv(art_root / "predictions" / f"{prefix}_test_predictions.csv")
    if list(watch["student_id"]) != art["student_ids"]:
        e("student order differs from watch-list")
    col, ref, tol = {"regression": ("predicted_final_score", fresh, 0.006),
                     "binary": ("prob_fail", art["target_probability"], 6e-4),
                     "risk": ("prob_high_risk", art["target_probability"], 6e-4)}[task]
    if np.max(np.abs(watch[col].values - ref)) > tol:
        e(f"watch-list {col} does not come from the explained model")
    # 8 global non-uniformity and on-demand reproducibility
    imp = np.array([f["importance"] for f in art["global"]["feature_importance"]])
    if len(np.unique(np.round(imp, 9))) < 2 or imp.std() == 0:
        e("global importance is uniform")
    if abs(sum(g["percentage"] for g in art["global"]["feature_groups"]) - 100) > 0.05:
        e("group shares do not sum to 100%")
    od = se.explain_new_instance(art, model, model_path, X[0])
    cached = dict(zip(art["raw_feature_names"], R[0]))
    worst = max(abs(r["attribution"] - cached[r["feature"]]) for r in od["all_attributions"])
    if worst > 1e-5:
        e(f"on-demand recomputation differs from cache by {worst:.2e}")
    return errs


def validate(exp_dir: Path, art_root: Path) -> dict:
    report = {"explainability_dir": str(exp_dir), "results": {}, "errors": []}
    for prefix in CONFIGS:
        mode, subj = prefix.rsplit("_", 1)
        data = prepare_dataset(subject=subj, mode=mode)
        for task in TASKS:
            errs = check_one(prefix, task, exp_dir, art_root, data)
            report["results"][f"{prefix}/{task}"] = "OK" if not errs else errs
            report["errors"] += errs
    report["passed"] = not report["errors"]
    return report


if __name__ == "__main__":
    exp_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "explainability"
    art_root = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "artifacts"
    rep = validate(exp_dir, art_root)
    for k, v in rep["results"].items():
        print(f"{k:32s} {'OK' if v == 'OK' else 'FAIL'}")
    for err in rep["errors"]:
        print("  -", err)
    print("SHAP VALIDATION", "PASSED" if rep["passed"] else "FAILED")
    (exp_dir / "shap_validation_report.json").write_text(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)
