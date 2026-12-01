"""
Validates a complete artifact set before it is promoted (or after promotion).

Checks, per configuration (early_warning/full_feature x mat/por):
  1. Every expected artifact exists and reloads in the current environment.
  2. Estimators are the genuine library classes (no sklearn stand-ins).
  3. Every stacking ensemble contains the seven abstract families (fitted members).
  4. Feature views: early-warning has no G2/G3; full-feature has G2 but never G3.
  5. Reloaded preprocessor reproduces the training-time test matrix exactly.
  6. Test metrics recomputed from the RELOADED models match the saved metric CSVs.
  7. Prediction CSV has one row per test student.

Usage:
  python scripts/validate_artifacts.py artifacts_staging/run_2026-12-01
Exit code 0 = all checks passed.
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

from src.config import INVERSE_UCI_RISK_MAPPING, UCI_RISK_TIERS  # noqa: E402
from src.data_prep import prepare_dataset  # noqa: E402
from src.evaluate import (  # noqa: E402
    evaluate_binary_classification,
    evaluate_multiclass_risk,
    evaluate_regression,
)

warnings.filterwarnings("ignore")

CONFIGS = [(m, s) for m in ("early_warning", "full_feature") for s in ("mat", "por")]
REG_MODELS = ["linear_regression", "random_forest_regressor", "support_vector_regressor", "xgboost_regressor",
              "lightgbm_regressor", "catboost_regressor", "tabnet_regressor", "stacking_regressor"]
CLF_MODELS = ["logistic_regression", "random_forest_classifier", "support_vector_machine", "xgboost_classifier",
              "lightgbm_classifier", "catboost_classifier", "tabnet_classifier", "pytorch_neural_network",
              "stacking_classifier"]
EXPECTED_MODULE = {
    "xgboost": "xgboost.", "lightgbm": "lightgbm.", "catboost": "catboost.",
    "random_forest": "sklearn.ensemble._forest", "support_vector": "sklearn.svm",
    "linear_regression": "sklearn.linear_model", "logistic_regression": "sklearn.linear_model",
    "stacking": "sklearn.ensemble._stacking", "tabnet": "src.models", "pytorch": "src.models",
}
STACK_FAMILIES = {"lr": "sklearn.linear_model", "rf": "sklearn.ensemble._forest", "svm": "sklearn.svm",
                  "svr": "sklearn.svm", "xgb": "xgboost.", "lgb": "lightgbm.", "cb": "catboost.",
                  "tabnet": "src.models"}
TOL = 1e-3


def module_of(obj) -> str:
    return f"{type(obj).__module__}.{type(obj).__name__}"


def check_class(file_stem: str, model, errors: list) -> None:
    for key, prefix in EXPECTED_MODULE.items():
        if key in file_stem:
            if not module_of(model).startswith(prefix):
                errors.append(f"{file_stem}: expected {prefix}*, got {module_of(model)}")
            break
    if "tabnet" in file_stem and not module_of(model.model_).startswith("pytorch_tabnet."):
        errors.append(f"{file_stem}: TabNet inner model is {module_of(model.model_)}")
    if "stacking" in file_stem:
        members = getattr(model, "named_estimators_", {})
        if len(members) != 7:
            errors.append(f"{file_stem}: stack has {len(members)} fitted members (expected 7)")
        for name, est in members.items():
            if not module_of(est).startswith(STACK_FAMILIES[name]):
                errors.append(f"{file_stem}: stack member {name} is {module_of(est)}")
            if name == "tabnet" and not module_of(est.model_).startswith("pytorch_tabnet."):
                errors.append(f"{file_stem}: stack TabNet inner model is {module_of(est.model_)}")


def recompute(task: str, model, X_test, y_test, name: str) -> dict:
    if task == "regression":
        return evaluate_regression(y_test, np.asarray(model.predict(X_test)).ravel(), model_name=name, generate_plots=False)
    preds = np.asarray(model.predict(X_test)).ravel().astype(int)
    probs = model.predict_proba(X_test)
    if task == "binary":
        return evaluate_binary_classification(np.where(y_test == 1, "Pass", "Fail"), np.where(preds == 1, "Pass", "Fail"),
                                              y_prob=probs, model_name=name, generate_plots=False)
    return evaluate_multiclass_risk([INVERSE_UCI_RISK_MAPPING[int(v)] for v in y_test],
                                    [INVERSE_UCI_RISK_MAPPING[int(v)] for v in preds], y_prob=probs,
                                    model_name=name, class_names=UCI_RISK_TIERS, generate_plots=False)


KEY_METRICS = {
    "regression": ["MAE", "RMSE", "R2"],
    "binary": ["Accuracy", "F1", "Fail_Recall", "ROC_AUC", "PR_AUC_Fail"],
    "risk": ["Accuracy", "Macro_F1", "High_Risk_Recall", "Multiclass_ROC_AUC"],
}


def validate(root: Path) -> dict:
    report = {"root": str(root), "configurations": {}, "errors": []}
    for mode, subj in CONFIGS:
        prefix = f"{mode}_{subj}"
        errors: list = []
        loaded = 0
        data = prepare_dataset(subject=subj, mode=mode)

        prep_path = root / "preprocessors" / f"{prefix}_preprocessor.joblib"
        names_path = root / "preprocessors" / f"{prefix}_feature_names.joblib"
        if not prep_path.exists() or not names_path.exists():
            errors.append(f"{prefix}: preprocessor/feature_names missing")
            report["configurations"][prefix] = {"errors": errors}
            report["errors"] += errors
            continue
        prep = joblib.load(prep_path)
        names = joblib.load(names_path)
        loaded += 2

        if mode == "early_warning" and ({"G2", "G3"} & set(names)):
            errors.append(f"{prefix}: downstream grade in early-warning features")
        if mode == "full_feature" and ("G2" not in names or "G3" in names):
            errors.append(f"{prefix}: full-feature view must contain G2 and never G3")

        X_test = prep.transform(data["X_test_raw"])
        if not np.allclose(X_test, data["X_test"]):
            errors.append(f"{prefix}: reloaded preprocessor does not reproduce the test matrix")

        for task, stems in [("regression", REG_MODELS), ("binary", CLF_MODELS), ("risk", CLF_MODELS)]:
            y_test = data["y_test"]["score" if task == "regression" else task]
            csv_path = root / "metrics" / f"{prefix}_{task}_metrics.csv"
            if not csv_path.exists():
                errors.append(f"{prefix}: missing {csv_path.name}")
                continue
            saved = pd.read_csv(csv_path).set_index("model_name")
            for stem in stems:
                path = root / "models" / f"{prefix}_{task}_{stem}.joblib"
                if not path.exists():
                    errors.append(f"{prefix}: missing {path.name}")
                    continue
                try:
                    model = joblib.load(path)
                    loaded += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{path.name}: reload failed ({exc})")
                    continue
                check_class(path.stem, model, errors)
                # CatBoost reports n_features_in_ = 0 after unpickling; its feature_names_ is authoritative.
                n_in = len(model.feature_names_) if "catboost" in module_of(model) else getattr(
                    model, "n_features_in_", X_test.shape[1])
                if n_in != X_test.shape[1]:
                    errors.append(f"{path.name}: feature count mismatch")
                label = next((n for n in saved.index if n.lower().replace(" ", "_") == stem), None)
                if label is None:
                    errors.append(f"{prefix}/{task}: no metric row for {stem}")
                    continue
                fresh = recompute(task, model, X_test, y_test, label)
                for k in KEY_METRICS[task]:
                    a, b = fresh.get(k), saved.loc[label, k]
                    if a is None or pd.isna(b) or abs(float(a) - float(b)) > TOL:
                        errors.append(f"{prefix}/{task}/{label}: {k} saved={b} recomputed={a}")

        pred_path = root / "predictions" / f"{prefix}_test_predictions.csv"
        if not pred_path.exists() or len(pd.read_csv(pred_path)) != len(data["X_test"]):
            errors.append(f"{prefix}: prediction CSV missing or wrong length")
        if not (root / "metrics" / f"{prefix}_run_manifest.json").exists():
            errors.append(f"{prefix}: run manifest missing")

        report["configurations"][prefix] = {"artifacts_reloaded": loaded, "n_features": len(names), "errors": errors}
        report["errors"] += errors
    report["passed"] = not report["errors"]
    return report


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts"
    result = validate(target)
    for cfg, info in result["configurations"].items():
        status = "OK" if not info["errors"] else f"{len(info['errors'])} ERRORS"
        print(f"{cfg:22s} reloaded={info.get('artifacts_reloaded', 0):3d} features={info.get('n_features', '-')}  {status}")
    for e in result["errors"]:
        print("  -", e)
    print("VALIDATION", "PASSED" if result["passed"] else "FAILED")
    (target / "validation_report.json").write_text(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
