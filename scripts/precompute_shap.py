"""
Precomputes genuine SHAP explanation artifacts for the CV-selected deployed models.

For every configuration (early_warning/full_feature x mat/por) and task (regression,
binary, risk) the script:
  * reads the CV-selected model name from <artifacts>/metrics/<cfg>_run_manifest.json,
  * reloads that exact model file (no retraining) and the saved preprocessor,
  * regenerates the identical split with prepare_dataset() and verifies the saved
    preprocessor reproduces the test matrix and the watch-list student order,
  * explains every held-out test student (TreeExplainer or bounded PermutationExplainer),
  * writes <output>/explainability/<cfg>_<task>_shap.joblib plus a timing summary.

Usage:
  python scripts/precompute_shap.py --output-dir artifacts_staging/shap_2026-12-01
  python scripts/precompute_shap.py --output-dir X --configs full_feature_mat --tasks risk --limit 5   # benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_prep import prepare_dataset  # noqa: E402
from src.shap_explain import build_artifact, make_background  # noqa: E402

warnings.filterwarnings("ignore")
CONFIGS = [f"{m}_{s}" for m in ("early_warning", "full_feature") for s in ("mat", "por")]
TASKS = ["regression", "binary", "risk"]


def model_file(prefix: str, task: str, model_name: str) -> str:
    return f"{prefix}_{task}_{model_name.lower().replace(' ', '_')}.joblib"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--limit", type=int, default=None, help="Explain only the first N test students (benchmarking).")
    args = ap.parse_args()

    art_root, out_root = Path(args.artifacts), Path(args.output_dir)
    (out_root / "explainability").mkdir(parents=True, exist_ok=True)
    summary = []
    t_all = time.time()

    for prefix in args.configs:
        mode, subject = prefix.rsplit("_", 1)
        manifest = json.loads((art_root / "metrics" / f"{prefix}_run_manifest.json").read_text())
        preprocessor = joblib.load(art_root / "preprocessors" / f"{prefix}_preprocessor.joblib")
        names = joblib.load(art_root / "preprocessors" / f"{prefix}_feature_names.joblib")
        data = prepare_dataset(subject=subject, mode=mode)

        # Alignment checks: identical preprocessing and identical watch-list students.
        X_test = preprocessor.transform(data["X_test_raw"])
        if not np.allclose(X_test, data["X_test"]):
            raise RuntimeError(f"{prefix}: saved preprocessor does not reproduce the test matrix")
        ids = list(data["test_student_df"]["student_id"])
        watch = pd.read_csv(art_root / "predictions" / f"{prefix}_test_predictions.csv")
        if list(watch["student_id"]) != ids:
            raise RuntimeError(f"{prefix}: watch-list students do not match the regenerated test split")
        if mode == "early_warning" and {"G2", "G3"} & set(names):
            raise RuntimeError(f"{prefix}: downstream grade in early-warning features")

        background = make_background(data["X_train"])
        if args.limit:
            X_test, ids = X_test[: args.limit], ids[: args.limit]

        for task in args.tasks:
            name = manifest["selected_models"][task]
            path = art_root / "models" / model_file(prefix, task, name)
            model = joblib.load(path)
            art = build_artifact(configuration=prefix, task=task, model_name=name, model_path=path,
                                 model=model, preprocessor=preprocessor, encoded_names=list(names),
                                 X_explain=X_test, student_ids=ids, background=background)
            joblib.dump(art, out_root / "explainability" / f"{prefix}_{task}_shap.joblib")
            row = {"configuration": prefix, "task": task, "model": name, "explainer": art["explainer_type"],
                   "output_space": art["output_space"], "n": art["n_explained"],
                   "seconds": art["compute_seconds"],
                   "sec_per_student": round(art["compute_seconds"] / max(art["n_explained"], 1), 3),
                   "additivity_max_abs_error": art["additivity_max_abs_error"]}
            summary.append(row)
            print(json.dumps(row), flush=True)

    total = round(time.time() - t_all, 1)
    (out_root / f"shap_summary{'_benchmark' if args.limit else ''}.json").write_text(
        json.dumps({"total_seconds": total, "rows": summary}, indent=2))
    print(f"TOTAL {total}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
