"""
Phase 4 tests: genuine SHAP explanations for the CV-selected deployed models.

Covers: genuine SHAP computation, non-uniform global importance, feature names and
dimensions, additivity against freshly recomputed model outputs (in the recorded output
space), Fail / High-Risk class targeting, all 4 configurations x 3 tasks, downstream-grade
leakage, explicit 'unavailable' status, Flask endpoints, and absence of fabricated values.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src import shap_explain as se
from src.data_prep import prepare_dataset

ROOT = Path(__file__).resolve().parent.parent
EXPLAIN_DIR = ROOT / "artifacts" / "explainability"
CONFIGS = [f"{m}_{s}" for m in ("early_warning", "full_feature") for s in ("mat", "por")]
TASKS = ["regression", "binary", "risk"]

_spec = importlib.util.spec_from_file_location("validate_shap", ROOT / "scripts" / "validate_shap.py")
validate_shap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_shap)

pytestmark = pytest.mark.skipif(
    not (EXPLAIN_DIR / "early_warning_mat_risk_shap.joblib").exists(),
    reason="SHAP artifacts not built (run scripts/precompute_shap.py)",
)

_DATA = {}


def _data(prefix):
    if prefix not in _DATA:
        mode, subj = prefix.rsplit("_", 1)
        _DATA[prefix] = prepare_dataset(subject=subj, mode=mode)
    return _DATA[prefix]


# ---------------------------------------------------------------------------
# 1-7: every deployed model, every configuration (full validator per artifact)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prefix", CONFIGS)
@pytest.mark.parametrize("task", TASKS)
def test_deployed_explanation_is_genuine_aligned_and_additive(prefix, task):
    errors = validate_shap.check_one(prefix, task, EXPLAIN_DIR, ROOT / "artifacts", _data(prefix))
    assert errors == []


@pytest.mark.parametrize("prefix", CONFIGS)
def test_target_classes_and_output_spaces_are_recorded(prefix):
    import joblib
    for task, code, label in [("binary", 0, "Fail"), ("risk", 2, "High Risk"), ("regression", None, se.TASK_TARGET_LABEL["regression"])]:
        art = joblib.load(EXPLAIN_DIR / f"{prefix}_{task}_shap.joblib")
        assert art["target_class_code"] == code and art["target_class"] == label
        assert art["output_space"] in se.OUTPUT_SPACE_LABEL
        if task == "regression":
            assert art["output_space"] == "prediction"


# ---------------------------------------------------------------------------
# Fail-class mathematics on independent synthetic models (both output spaces)
# ---------------------------------------------------------------------------
def _toy_binary():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] - 0.7 * X[:, 1] + 0.3 * rng.normal(size=300) > 0).astype(int)  # 0 = Fail, 1 = Pass
    return X, y


def test_fail_class_log_odds_negation_is_exact_for_boosters():
    import xgboost as xgb
    from catboost import CatBoostClassifier
    X, y = _toy_binary()
    for model in (xgb.XGBClassifier(n_estimators=30, max_depth=3, n_jobs=1).fit(X, y),
                  CatBoostClassifier(iterations=30, depth=3, verbose=False, allow_writing_files=False).fit(X, y)):
        res = se.compute_shap(model, X[:40], "binary")
        assert res["output_space"] == "log_odds"
        logit_fail = res["base_values"] + res["values"].sum(1)
        p_fail = model.predict_proba(X[:40])[:, 0]
        np.testing.assert_allclose(1 / (1 + np.exp(-logit_fail)), p_fail, atol=1e-5)


def test_fail_class_probability_space_uses_fail_column_directly():
    from sklearn.ensemble import RandomForestClassifier
    X, y = _toy_binary()
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    res = se.compute_shap(rf, X[:40], "binary")
    assert res["output_space"] == "probability"
    np.testing.assert_allclose(res["base_values"] + res["values"].sum(1), rf.predict_proba(X[:40])[:, 0], atol=1e-8)


def test_high_risk_class_is_class_code_two_not_column_one():
    import joblib
    art = joblib.load(EXPLAIN_DIR / "early_warning_mat_risk_shap.joblib")
    model = joblib.load(ROOT / "artifacts" / "models" / art["model_file"])
    X = _data("early_warning_mat")["X_test"]
    p = model.predict_proba(X)
    np.testing.assert_allclose(art["target_probability"], p[:, list(model.classes_).index(2)], atol=1e-9)
    assert not np.allclose(art["target_probability"], p[:, 1])


# ---------------------------------------------------------------------------
# Explicit unavailable status / no fabricated values
# ---------------------------------------------------------------------------
def test_mismatched_model_hash_yields_unavailable(monkeypatch):
    import joblib
    from src import deployment
    real_load = deployment.load_artifact

    def tampered(path):
        obj = real_load(path)
        if str(path).endswith("_risk_shap.joblib"):
            obj = dict(obj, model_sha256="0" * 64)
        return obj

    monkeypatch.setattr(deployment, "load_artifact", tampered)
    bundle = deployment.load_deployment(mode="early_warning", subject="mat")
    assert "risk" not in bundle["shap"]
    row = deployment.get_predictions_df("early_warning", "mat").iloc[0].to_dict()
    res = deployment.explain_student(bundle, "risk", row, "early_warning")
    assert res["status"] == "unavailable" and res["is_shap"] is False
    assert res["risk_drivers"] == [] and "different model" in res["reason"]


def test_no_hardcoded_attribution_placeholders_remain():
    for rel in ["backend/app.py", "app.py", "src/deployment.py", "frontend/src/views/InsightsView.jsx"]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for needle in ['"sal_percentage": 65', '"sal_percentage": 68', "sal_percentage: 67",
                       "sal_percentage || 65", "ec_percentage || 35", "Explainer ready."]:
            assert needle not in text, f"{needle!r} still present in {rel}"


def test_legacy_explainer_never_returns_uniform_importance():
    from src.explain import ModelExplainer

    class Opaque:
        def predict(self, X):
            return np.zeros(len(X))

    exp = ModelExplainer(model=Opaque(), feature_names=["a", "b", "c"], task="regression")
    exp.explainer_type = "Permutation Feature Attribution (Fallback)"
    exp.background_data_ = np.zeros((5, 3))
    out = exp.explain_global(np.zeros((5, 3)))
    assert out["status"] == "unavailable" and out["feature_importance"] == []


# ---------------------------------------------------------------------------
# Flask endpoints
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    from backend.app import app
    return app.test_client()


@pytest.mark.parametrize("prefix", CONFIGS)
def test_ai_insights_endpoint_serves_genuine_global_shap(client, prefix):
    mode, ds = prefix.rsplit("_", 1)
    manifest = json.loads((ROOT / "artifacts" / "metrics" / f"{prefix}_run_manifest.json").read_text())
    for task in TASKS:
        d = client.get(f"/api/ai-insights?mode={mode}&dataset={ds}&task={task}").get_json()
        assert d["status"] == "available" and d["is_shap"] is True
        assert d["model_name"] == manifest["selected_models"][task]
        imp = [f["importance"] for f in d["feature_importance"]]
        assert len(set(imp)) > 1 and imp == sorted(imp, reverse=True)
        assert abs(sum(g["percentage"] for g in d["feature_groups"]) - 100) < 0.05
        assert "sal_vs_ec" not in d
        if mode == "early_warning":
            assert not {"G2", "G3"} & {f["feature"] for f in d["feature_importance"]}


@pytest.mark.parametrize("prefix", CONFIGS)
def test_student_endpoint_returns_cached_local_shap_for_displayed_prediction(client, prefix):
    import joblib
    mode, ds = prefix.rsplit("_", 1)
    sid = client.get(f"/api/students?mode={mode}&dataset={ds}").get_json()[0]["student_id"]
    d = client.get(f"/api/student/{sid}?mode={mode}&dataset={ds}").get_json()
    art = joblib.load(EXPLAIN_DIR / f"{prefix}_risk_shap.joblib")
    i = art["student_ids"].index(sid)
    la = d["local_attribution"]
    assert la["status"] == "available" and la["source"] == "precomputed" and la["target_class"] == "High Risk"
    cached = dict(zip(art["raw_feature_names"], art["values_raw"][i]))
    for r in la["risk_drivers"] + la["protective_factors"]:
        assert r["attribution"] == pytest.approx(cached[r["feature"]], abs=1e-6)
    assert all(r["attribution"] > 0 for r in la["risk_drivers"])
    assert set(d["explanations"]) == set(TASKS)
    assert all(v["status"] == "available" for v in d["explanations"].values())
    # Displayed High-Risk probability (watch-list) == explained model's probability
    assert la["target_probability"] == pytest.approx(d["profile"]["prob_high_risk"], abs=6e-4)


def test_insights_endpoint_rejects_unknown_task(client):
    assert client.get("/api/ai-insights?mode=early_warning&dataset=mat&task=bogus").status_code == 400
