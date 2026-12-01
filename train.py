"""
Script: train.py
Description: CLI training and benchmarking pipeline for Explainable Student Academic
             Performance Prediction and At-Risk Early-Warning Dashboard.

Guarantees (Phase 2/3 corrections, see PROJECT_AUDIT_REPORT.md):
  * Genuine model families only (Linear/Logistic, RF, XGBoost, LightGBM, CatBoost, SVM,
    TabNet) -- missing libraries raise an ImportError instead of silent substitution.
  * Each model is trained exactly once per configuration.
  * Artifacts are written ONLY to configuration-specific paths
    (e.g. models/early_warning_mat_binary_stacking_classifier.joblib); no shared
    "generic" artifacts that a later run could overwrite.
  * Model selection uses 5-fold cross-validation on the TRAINING split only; the test
    split is used once, for final evaluation.
  * Early-warning feature views exclude G2/G3 (enforced in src.data_prep).

Usage:
  python train.py --mode both --dataset both --output-dir artifacts_staging/run1
  python train.py --mode early_warning --dataset mat --fast-dev --output-dir artifacts_staging/smoke
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    INVERSE_UCI_RISK_MAPPING,
    RANDOM_SEED,
    UCI_PASS_THRESHOLD,
    UCI_RISK_TIERS,
)
from src.data_prep import prepare_dataset
from src.evaluate import (
    evaluate_binary_classification,
    evaluate_multiclass_risk,
    evaluate_regression,
)
from src.models import (
    get_binary_classification_models,
    get_multiclass_risk_models,
    get_regression_models,
    require_model_backends,
    train_and_save_model,
)
from src.utils import get_logger, save_artifact, save_json

logger = get_logger("TRAIN_PIPELINE")

FAST_DEV_MODELS = {
    "regression": ["Linear Regression", "Random Forest Regressor", "Stacking Regressor"],
    "classification": ["Logistic Regression", "Random Forest Classifier", "Stacking Classifier"],
}

# CV selection criteria (computed on the training split only)
CV_SCORING = {
    "regression": "neg_root_mean_squared_error",  # higher is better
    "binary": "roc_auc",
    "risk": "f1_macro",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explainable Student Performance Prediction & Early-Warning Training Pipeline."
    )
    parser.add_argument("--mode", choices=["early_warning", "full_feature", "both"], default="early_warning",
                        help="'early_warning' excludes G2/G3; 'full_feature' adds G2; 'both' runs both.")
    parser.add_argument("--dataset", choices=["mat", "por", "both"], default="mat",
                        help="UCI dataset: 'mat', 'por' or 'both'.")
    parser.add_argument("--output-dir", type=str, default=str(ARTIFACTS_DIR),
                        help="Root directory for artifacts (use a staging directory, then promote).")
    parser.add_argument("--use-smote", action="store_true", default=False,
                        help="Apply SMOTE to the training split for the risk task.")
    parser.add_argument("--fast-dev", action="store_true", default=False,
                        help="Smoke test: LR, RF and the full 7-family stacking ensemble only.")
    parser.add_argument("--no-cv-select", action="store_true", default=False,
                        help="Skip CV-based model selection (Stacking is then used as the deployed model).")
    parser.add_argument("--explain", action="store_true", default=False,
                        help="Also build explainer artifacts (SHAP integration is completed in Phase 4).")
    return parser.parse_args()


def _output_dirs(root: Path) -> Dict[str, Path]:
    dirs = {name: root / name for name in ["models", "preprocessors", "metrics", "predictions", "explainability"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def describe_estimator(model: Any) -> Dict[str, Any]:
    """Records the actual (not labelled) estimator classes, including stack members and TabNet internals."""
    def cls(obj: Any) -> str:
        return f"{type(obj).__module__}.{type(obj).__name__}"

    info: Dict[str, Any] = {"class": cls(model)}
    inner = getattr(model, "model_", None)
    if inner is not None:
        info["inner_class"] = cls(inner)
    if hasattr(model, "named_estimators_"):
        info["stack_base_estimators"] = {
            name: (cls(est) + (f" -> {cls(est.model_)}" if hasattr(est, "model_") else ""))
            for name, est in model.named_estimators_.items()
        }
        info["stack_final_estimator"] = cls(model.final_estimator_)
        info["stack_cv"] = model.cv
    return info


def _cv_score(model: Any, X: np.ndarray, y: np.ndarray, task: str) -> Optional[float]:
    if task == "regression":
        splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    else:
        splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    # Stacking already parallelises internally; avoid nested process pools.
    outer_jobs = 1 if "Stacking" in type(model).__name__ else -1
    scores = cross_val_score(clone(model), X, y, cv=splitter, scoring=CV_SCORING[task], n_jobs=outer_jobs)
    return float(np.mean(scores))


def _run_task(
    task: str,
    models: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    prefix: str,
    dirs: Dict[str, Path],
    cv_select: bool,
    X_fit: Optional[np.ndarray] = None,
    y_fit: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Trains, cross-validates, saves and test-evaluates every model of one task."""
    X_fit = X_train if X_fit is None else X_fit
    y_fit = y_train if y_fit is None else y_fit
    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Any] = {}
    manifest: Dict[str, Any] = {}

    for name, model in models.items():
        cv_seconds, cv_score = 0.0, None
        if cv_select:
            t0 = time.time()
            cv_score = _cv_score(model, X_train, y_train, task)
            cv_seconds = time.time() - t0

        t0 = time.time()
        train_and_save_model(model=model, model_name=name, task=f"{prefix}_{task}",
                             X_train=X_fit, y_train=y_fit, save=True, save_dir=dirs["models"])
        fit_seconds = time.time() - t0
        fitted[name] = model

        if task == "regression":
            preds = np.asarray(model.predict(X_test)).ravel()
            metrics = evaluate_regression(y_test, preds, model_name=name, generate_plots=False)
        elif task == "binary":
            preds = np.asarray(model.predict(X_test)).ravel().astype(int)
            probs = model.predict_proba(X_test)
            metrics = evaluate_binary_classification(
                y_true=np.where(y_test == 1, "Pass", "Fail"),
                y_pred=np.where(preds == 1, "Pass", "Fail"),
                y_prob=probs, model_name=name, pos_label="Pass", generate_plots=False,
            )
        else:
            preds = np.asarray(model.predict(X_test)).ravel().astype(int)
            probs = model.predict_proba(X_test)
            metrics = evaluate_multiclass_risk(
                y_true=[INVERSE_UCI_RISK_MAPPING[int(v)] for v in y_test],
                y_pred=[INVERSE_UCI_RISK_MAPPING[int(v)] for v in preds],
                y_prob=probs, model_name=name, class_names=UCI_RISK_TIERS, generate_plots=False,
            )

        metrics["cv_metric"] = CV_SCORING[task]
        metrics["cv_score"] = round(cv_score, 4) if cv_score is not None else None
        metrics["fit_seconds"] = round(fit_seconds, 2)
        metrics["cv_seconds"] = round(cv_seconds, 2)
        metrics["estimator_class"] = describe_estimator(model)["class"]
        results.append(metrics)
        manifest[name] = describe_estimator(model)
        manifest[name].update({"fit_seconds": round(fit_seconds, 2), "cv_seconds": round(cv_seconds, 2)})
        logger.info("[%s/%s] %s: fit %.1fs, cv %.1fs, cv_score=%s", prefix, task, name, fit_seconds, cv_seconds,
                    None if cv_score is None else round(cv_score, 4))

    df = pd.DataFrame(results)
    if cv_select:
        best_name = df.sort_values("cv_score", ascending=False).iloc[0]["model_name"]
    else:
        best_name = next(n for n in fitted if "Stacking" in n)
    df["selected_by_cv"] = df["model_name"] == best_name

    df.to_csv(dirs["metrics"] / f"{prefix}_{task}_metrics.csv", index=False)
    save_json(results, dirs["metrics"] / f"{prefix}_{task}_metrics.json")
    return {"df": df, "fitted": fitted, "best_name": best_name, "manifest": manifest}


def run_training_experiment(
    mode: str,
    subject: str,
    out_root: Path,
    use_smote: bool = False,
    fast_dev: bool = False,
    cv_select: bool = True,
    explain: bool = False,
) -> Dict[str, Any]:
    start_time = time.time()
    prefix = f"{mode}_{subject}"
    dirs = _output_dirs(out_root)
    logger.info("=" * 80)
    logger.info("EXPERIMENT %s | SMOTE=%s FastDev=%s CV-select=%s -> %s", prefix, use_smote, fast_dev, cv_select, out_root)

    data = prepare_dataset(subject=subject, mode=mode, use_smote=use_smote, random_state=RANDOM_SEED)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    feature_names = data["feature_names"]

    # Leakage guard (defence in depth): downstream grades never appear in early-warning features.
    if mode == "early_warning":
        leaked = [f for f in feature_names if f in ("G2", "G3")]
        if leaked:
            raise RuntimeError(f"Downstream grade leakage detected in early-warning features: {leaked}")

    save_artifact(data["preprocessor"], dirs["preprocessors"] / f"{prefix}_preprocessor.joblib")
    save_artifact(feature_names, dirs["preprocessors"] / f"{prefix}_feature_names.joblib")

    def pick(models: Dict[str, Any], kind: str) -> Dict[str, Any]:
        return {k: v for k, v in models.items() if k in FAST_DEV_MODELS[kind]} if fast_dev else models

    timings: Dict[str, float] = {}

    t0 = time.time()
    reg = _run_task("regression", pick(get_regression_models(RANDOM_SEED), "regression"),
                    X_train, y_train["score"], X_test, y_test["score"], prefix, dirs, cv_select)
    timings["regression_seconds"] = round(time.time() - t0, 1)

    t0 = time.time()
    binr = _run_task("binary", pick(get_binary_classification_models(RANDOM_SEED), "classification"),
                     X_train, y_train["binary"], X_test, y_test["binary"], prefix, dirs, cv_select)
    timings["binary_seconds"] = round(time.time() - t0, 1)

    t0 = time.time()
    risk = _run_task("risk", pick(get_multiclass_risk_models(RANDOM_SEED), "classification"),
                     X_train, y_train["risk"], X_test, y_test["risk"], prefix, dirs, cv_select,
                     X_fit=y_train.get("X_train_smote_risk"), y_fit=y_train.get("risk_smote"))
    timings["risk_seconds"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------
    # Watch-list predictions on the held-out test students (CV-selected models)
    # ------------------------------------------------------------------
    reg_model = reg["fitted"][reg["best_name"]]
    bin_model = binr["fitted"][binr["best_name"]]
    risk_model = risk["fitted"][risk["best_name"]]

    pred_scores = np.asarray(reg_model.predict(X_test)).ravel()
    bin_probs = bin_model.predict_proba(X_test)
    bin_pred = np.asarray(bin_model.predict(X_test)).ravel().astype(int)
    risk_codes = np.asarray(risk_model.predict(X_test)).ravel().astype(int)
    risk_probs = risk_model.predict_proba(X_test)

    pred_df = data["test_student_df"].copy()
    pred_df["actual_final_score"] = y_test["score"]
    pred_df["predicted_final_score"] = np.round(pred_scores, 2)
    pred_df["actual_pass_fail"] = np.where(y_test["binary"] == 1, "Pass", "Fail")
    pred_df["predicted_pass_fail"] = np.where(bin_pred == 1, "Pass", "Fail")  # from the binary classifier
    pred_df["prob_fail"] = np.round(bin_probs[:, 0], 3)
    pred_df["predicted_pass_fail_from_score"] = np.where(pred_scores >= UCI_PASS_THRESHOLD, "Pass", "Fail")
    pred_df["actual_risk_tier"] = [INVERSE_UCI_RISK_MAPPING[int(c)] for c in y_test["risk"]]
    pred_df["predicted_risk_tier"] = [INVERSE_UCI_RISK_MAPPING[int(c)] for c in risk_codes]
    pred_df["prob_low_risk"] = np.round(risk_probs[:, 0], 3)
    pred_df["prob_medium_risk"] = np.round(risk_probs[:, 1], 3)
    pred_df["prob_high_risk"] = np.round(risk_probs[:, 2], 3)
    pred_df["risk_score"] = np.round(risk_probs[:, 2] * 100.0, 1)
    pred_df["regression_model"] = reg["best_name"]
    pred_df["binary_model"] = binr["best_name"]
    pred_df["risk_model"] = risk["best_name"]
    pred_df.to_csv(dirs["predictions"] / f"{prefix}_test_predictions.csv", index=False)

    if explain:
        from src.explain import ModelExplainer
        explainer = ModelExplainer(model=risk_model, feature_names=feature_names, task="multiclass_risk")
        explainer.fit(X_train)
        save_artifact(explainer, dirs["explainability"] / f"{prefix}_explainer.joblib")
        save_artifact(explainer.explain_global(X_test), dirs["explainability"] / f"{prefix}_global_explanation.joblib")

    elapsed = round(time.time() - start_time, 1)
    manifest = {
        "configuration": prefix,
        "mode": mode,
        "dataset": subject,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(len(feature_names)),
        "downstream_grades_in_features": [f for f in feature_names if f in ("G2", "G3")],
        "use_smote": use_smote,
        "fast_dev": fast_dev,
        "cv_selection": {"enabled": cv_select, "folds": CV_FOLDS, "scoring": CV_SCORING},
        "selected_models": {"regression": reg["best_name"], "binary": binr["best_name"], "risk": risk["best_name"]},
        "models": {"regression": reg["manifest"], "binary": binr["manifest"], "risk": risk["manifest"]},
        "timings": {**timings, "total_seconds": elapsed},
    }
    save_json(manifest, out_root / "metrics" / f"{prefix}_run_manifest.json")

    print("\n" + "=" * 90)
    print(f"SUMMARY {prefix.upper()} | {elapsed:.1f}s | selected: {manifest['selected_models']}")
    print(reg["df"][["model_name", "RMSE", "MAE", "R2", "cv_score", "fit_seconds"]].to_string(index=False))
    print(binr["df"][["model_name", "Accuracy", "F1", "Fail_Recall", "ROC_AUC", "PR_AUC_Fail", "cv_score", "fit_seconds"]].to_string(index=False))
    print(risk["df"][["model_name", "Accuracy", "Macro_F1", "High_Risk_Recall", "Multiclass_ROC_AUC", "cv_score", "fit_seconds"]].to_string(index=False))
    print("=" * 90 + "\n")
    return manifest


def main() -> None:
    args = parse_arguments()
    require_model_backends()  # fail fast before any training

    out_root = Path(args.output_dir)
    modes = ["early_warning", "full_feature"] if args.mode == "both" else [args.mode]
    subjects = ["mat", "por"] if args.dataset == "both" else [args.dataset]

    run_start = time.time()
    manifests = [
        run_training_experiment(m, s, out_root, use_smote=args.use_smote, fast_dev=args.fast_dev,
                                cv_select=not args.no_cv_select, explain=args.explain)
        for m in modes for s in subjects
    ]

    from importlib import metadata
    versions = {}
    for dist in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "torch", "pytorch-tabnet"]:
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = "missing"
    save_json({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": versions,
        "command": " ".join(sys.argv),
        "configurations": [m["configuration"] for m in manifests],
        "total_seconds": round(time.time() - run_start, 1),
    }, out_root / f"run_summary_{'+'.join(m['configuration'] for m in manifests)}.json")
    logger.info("All training experiments completed in %.1fs.", time.time() - run_start)


if __name__ == "__main__":
    main()
