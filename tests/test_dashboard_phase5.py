"""
Phase 5 tests: dashboard metrics, prediction consistency and removal of unsupported claims.

* Benchmarks served by the API equal the saved, validated metric files; the CV-selected
  model flags match the run manifest (all four configurations).
* Watch-list, student detail, what-if and CSV upload all use the CV-selected deployed
  models; pass/fail comes from the binary classifier.
* Overview figures are computed (no fabricated intervention statistics).
* Insights "takeaways" are data-backed facts that match a direct calculation.
* No known fabricated statistic or misleading label remains in backend, Streamlit or React
  (including the production build).
"""

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
CONFIGS = [(m, s) for m in ("early_warning", "full_feature") for s in ("mat", "por")]

pytestmark = pytest.mark.skipif(not (ART / "metrics" / "early_warning_mat_run_manifest.json").exists(),
                                reason="trained artifacts not present")


@pytest.fixture(scope="module")
def client():
    from backend.app import app
    return app.test_client()


def _watch(mode, ds):
    return pd.read_csv(ART / "predictions" / f"{mode}_{ds}_test_predictions.csv")


def _manifest(mode, ds):
    return json.loads((ART / "metrics" / f"{mode}_{ds}_run_manifest.json").read_text())


# ---------------------------------------------------------------------------
# TASK 1 - performance dashboard reads the saved metrics
# ---------------------------------------------------------------------------
METRIC_COLS = {
    "regression": ["MAE", "RMSE", "R2", "cv_score"],
    "binary": ["Accuracy", "Precision", "Recall", "F1", "Fail_Recall", "ROC_AUC", "PR_AUC_Fail", "cv_score"],
    "risk": ["Accuracy", "Macro_F1", "Weighted_F1", "High_Risk_Recall", "Multiclass_ROC_AUC", "cv_score"],
}


@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_benchmarks_equal_saved_metric_files_and_manifest(client, mode, ds):
    b = client.get(f"/api/benchmarks?mode={mode}&dataset={ds}").get_json()
    manifest = _manifest(mode, ds)
    assert b["selected_models"] == manifest["selected_models"]
    for task, cols in METRIC_COLS.items():
        saved = pd.read_csv(ART / "metrics" / f"{mode}_{ds}_{task}_metrics.csv").set_index("model_name")
        served = {r["model_name"]: r for r in b[task]}
        assert set(served) == set(saved.index)
        for name, row in served.items():
            for c in cols:
                assert row[c] == pytest.approx(float(saved.loc[name, c]), abs=1e-9), (task, name, c)
        flagged = [n for n, r in served.items() if r["selected_by_cv"]]
        assert flagged == [manifest["selected_models"][task]]
    assert "not assumed to be the best" in b["notes"]


# ---------------------------------------------------------------------------
# TASK 2 - prediction consistency with the deployed models
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_watchlist_pass_fail_comes_from_deployed_binary_classifier(mode, ds):
    import joblib
    from src.data_prep import prepare_dataset
    manifest = _manifest(mode, ds)
    name = manifest["selected_models"]["binary"].lower().replace(" ", "_")
    model = joblib.load(ART / "models" / f"{mode}_{ds}_binary_{name}.joblib")
    X = prepare_dataset(subject=ds, mode=mode)["X_test"]
    w = _watch(mode, ds)
    p_fail = model.predict_proba(X)[:, list(model.classes_).index(0)]
    pred = np.where(np.asarray(model.predict(X)).ravel().astype(int) == 1, "Pass", "Fail")
    np.testing.assert_allclose(w["prob_fail"], p_fail, atol=6e-4)
    assert (w["predicted_pass_fail"].values == pred).all()


@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_students_and_detail_serve_classifier_pass_fail(client, mode, ds):
    w = _watch(mode, ds).set_index("student_id")
    students = client.get(f"/api/students?mode={mode}&dataset={ds}").get_json()
    for s in students[:20]:
        assert s["predicted_pass_fail"] == w.loc[s["student_id"], "predicted_pass_fail"]
        assert s["prob_fail"] == pytest.approx(w.loc[s["student_id"], "prob_fail"])
    d = client.get(f"/api/student/{students[0]['student_id']}?mode={mode}&dataset={ds}").get_json()
    assert d["profile"]["predicted_pass_fail"] in ("Pass", "Fail")
    assert d["explanations"]["binary"]["model_name"] == _manifest(mode, ds)["selected_models"]["binary"]
    assert d["explanations"]["binary"]["target_probability"] == pytest.approx(d["profile"]["prob_fail"], abs=6e-4)


@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_what_if_baseline_matches_watchlist(client, mode, ds):
    w = _watch(mode, ds)
    for _, row in w.head(3).iterrows():
        r = client.post("/api/what-if", json={"student_id": row["student_id"], "mode": mode, "dataset": ds,
                                               "modifications": {"absences": 0}}).get_json()
        assert r["models"] == _manifest(mode, ds)["selected_models"]
        assert r["baseline_score"] == pytest.approx(row["predicted_final_score"], abs=0.011)
        assert r["baseline_risk"] == row["predicted_risk_tier"]
        assert r["baseline_prob_fail"] == pytest.approx(row["prob_fail"], abs=1e-3)
        assert r["baseline_pass_fail"] == row["predicted_pass_fail"]
        assert r["baseline_probabilities"][2] == pytest.approx(row["prob_high_risk"], abs=1e-3)


@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_csv_upload_predictions_match_watchlist(client, mode, ds):
    from src.data_prep import load_uci_data
    w = _watch(mode, ds)
    raw = load_uci_data(ds)
    up = raw[raw.student_id.isin(w.student_id)].drop(columns=["subject"]).head(30)
    res = client.post(f"/api/upload?mode={mode}&dataset={ds}",
                      data={"file": (io.BytesIO(up.to_csv(index=False, sep=";").encode()), "t.csv")},
                      content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert body["models"] == _manifest(mode, ds)["selected_models"]
    m = pd.DataFrame(body["scored_records"]).merge(w, on="student_id", suffixes=("_up", "_wl"))
    assert len(m) == len(up)
    assert (m.predicted_pass_fail_up == m.predicted_pass_fail_wl).all()
    assert (m.predicted_risk_tier_up == m.predicted_risk_tier_wl).all()
    np.testing.assert_allclose(m.prob_fail_up, m.prob_fail_wl, atol=1e-3)
    np.testing.assert_allclose(m.predicted_final_score_up, m.predicted_final_score_wl, atol=0.011)
    np.testing.assert_allclose(m.risk_score_up, m.risk_score_wl, atol=0.051)


# ---------------------------------------------------------------------------
# Computed overview and data-backed facts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode,ds", CONFIGS)
def test_overview_is_computed_not_fabricated(client, mode, ds):
    from src.deployment import summarize_recommendations
    o = client.get(f"/api/overview?mode={mode}&dataset={ds}").get_json()
    w = _watch(mode, ds)
    k = o["kpis"]
    assert k["total_students"] == len(w)
    assert k["high_risk"] == int((w.predicted_risk_tier == "High Risk").sum())
    assert k["attendance_warnings"] == int((w.absences >= 10).sum())
    assert k["grade_warnings"] == int((w.G1 < 10).sum())
    assert k["predicted_fail"] == int((w.predicted_pass_fail == "Fail").sum())
    expected = summarize_recommendations(w)
    assert o["intervention_summary"] == expected["summary"]
    assert o["by_type"] == expected["by_type"]
    assert o["intervention_summary"]["tracked"] is False
    assert not {"active", "completed", "students_served"} & set(o["intervention_summary"])


@pytest.mark.parametrize("ds", ["mat", "por"])
def test_insight_facts_match_direct_calculation(client, ds):
    from src.data_prep import load_uci_data
    df = load_uci_data(ds)
    fail = df.G3 < 10
    facts = {f["id"]: f for f in client.get(f"/api/ai-insights?mode=early_warning&dataset={ds}").get_json()["data_facts"]}
    g1 = facts["g1_below_10"]
    assert g1["n"] == int((df.G1 < 10).sum())
    assert g1["fail_rate"] == pytest.approx(fail[df.G1 < 10].mean(), abs=1e-4)
    assert g1["overall_fail_rate"] == pytest.approx(fail.mean(), abs=1e-4)
    ab = facts["absences_10_plus"]
    assert ab["fail_rate"] == pytest.approx(fail[df.absences >= 10].mean(), abs=1e-4)
    stt = facts["studytime_5h_plus"]
    assert stt["fail_rate"] == pytest.approx(fail[df.studytime >= 3].mean(), abs=1e-4)
    for f in facts.values():
        assert str(len(df)) in f["population"] and f["n"] > 0
    expected = {"mat": 0.7324, "por": 0.5605}[ds]  # verified in the Phase 4 audit
    assert g1["fail_rate"] == pytest.approx(expected, abs=5e-4)


# ---------------------------------------------------------------------------
# TASK 3 - no fabricated statistics or misleading labels remain
# ---------------------------------------------------------------------------
FORBIDDEN = [
    r"82% empirical", r"\$>80", r"\?\? 19\b", r"\?\? 6\b", r"\?\? 26\b", r"\?\? 33\b",
    r'"active": 19', r"\[12, 16, 18, 19, 23\]", r"SAL-EC Model", r"Research shows",
    r"over 65%", r"successfully demotes", r"Highly recommended for faculty",
    r"outperform", r"superior to", r'else 18\b', r'else 19\b', r'else 15\b',
    r"sal_percentage: 67", r"Qin et al\. \(2023\)\s*</p>",
    # found during Phase 6 browser verification
    r"\d+ Active Students", r"Assigned Students:</b> \d+ active", r"raises projected grade by",
    r"removes high-risk triggers", r"removes cognitive deficit",
]


def test_no_fabricated_statistics_in_dashboard_sources():
    files = [ROOT / "backend" / "app.py", ROOT / "app.py", ROOT / "src" / "deployment.py"]
    files += sorted((ROOT / "frontend" / "src").rglob("*.jsx"))
    files += sorted((ROOT / "frontend" / "dist" / "assets").glob("*.js"))
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN:
            assert not re.search(pat, text), f"{pat!r} found in {f.relative_to(ROOT)}"
