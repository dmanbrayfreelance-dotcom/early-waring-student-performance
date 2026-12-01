"""
Focused tests for the Phase 2/3 corrections recorded in PROJECT_AUDIT_REPORT.md:
  * train-only cohort statistics (no test-set leakage; correct single-row inference)
  * genuine, clonable TabNet estimators
  * all seven abstract model families inside every stacking ensemble
  * no silent fallbacks / no cross-mode artifact resolution
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.data_prep import CohortRelativeFeatures, engineer_features_qin_et_al, load_uci_data, prepare_dataset
from src.models import (
    TabNetSklearnClassifier,
    TabNetSklearnRegressor,
    get_binary_classification_models,
    get_multiclass_risk_models,
    get_regression_models,
)

SEVEN_FAMILIES = {
    "linear": ("sklearn.linear_model",),
    "rf": ("sklearn.ensemble._forest",),
    "svm": ("sklearn.svm",),
    "xgb": ("xgboost",),
    "lgb": ("lightgbm",),
    "cb": ("catboost",),
    "tabnet": ("src.models",),
}


def test_cohort_features_use_training_statistics_only():
    df = engineer_features_qin_et_al(load_uci_data("mat"))
    train, test = df.iloc[:300], df.iloc[300:]
    tr = CohortRelativeFeatures().fit(train)

    row = test.iloc[[0]]
    out = tr.transform(row)
    school_g1 = train[train["school"] == row["school"].iloc[0]]["G1"]
    expected = (row["G1"].iloc[0] - school_g1.mean()) / (school_g1.std() + 1e-5)
    assert out["relative_g1_cohort"].iloc[0] == pytest.approx(expected, rel=1e-6)

    expected_abs = (row["absences"].iloc[0] - train["absences"].mean()) / (train["absences"].std() + 1e-5)
    assert out["relative_absence_cohort"].iloc[0] == pytest.approx(expected_abs, rel=1e-6)

    # Single-row inference previously collapsed to 0.0 (row compared with itself)
    single = engineer_features_qin_et_al(test.iloc[[0]].drop(columns=["relative_g1_cohort", "relative_absence_cohort"]))
    assert single["relative_g1_cohort"].iloc[0] == 0.0
    if expected != 0:
        assert tr.transform(single)["relative_g1_cohort"].iloc[0] != 0.0


def test_preprocessor_statistics_come_from_training_split():
    bundle = prepare_dataset(subject="mat", mode="early_warning")
    cohort = bundle["preprocessor"].named_steps["cohort"]
    assert cohort.abs_mean_ == pytest.approx(bundle["X_train_raw"]["absences"].mean())
    assert "G2" not in bundle["feature_names"] and "G3" not in bundle["feature_names"]


def test_tabnet_estimators_are_genuine_and_clonable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 6)).astype(np.float32)
    y_cls = np.where(X[:, 0] + 0.3 * rng.normal(size=160) > 0, "Pass", "Fail")
    y_reg = 10 + 3 * X[:, 0] + rng.normal(size=160)

    clf = clone(TabNetSklearnClassifier(max_epochs=5, patience=3))
    assert clf.get_params()["n_d"] == 8
    clf.fit(X, y_cls)
    assert type(clf.model_).__module__.startswith("pytorch_tabnet")
    proba = clf.predict_proba(X)
    assert proba.shape == (160, 2) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert set(clf.predict(X)) <= {"Pass", "Fail"}

    reg = clone(TabNetSklearnRegressor(max_epochs=5, patience=3)).fit(X, y_reg)
    assert type(reg.model_).__module__.startswith("pytorch_tabnet")
    assert reg.predict(X).shape == (160,)


@pytest.mark.parametrize("factory", [get_regression_models, get_binary_classification_models, get_multiclass_risk_models])
def test_every_stack_contains_all_seven_genuine_families(factory):
    models = factory(random_state=42)
    stack = next(v for k, v in models.items() if "Stacking" in k)
    modules = [type(est).__module__ for _, est in stack.estimators]
    assert len(stack.estimators) == 7
    for family, prefixes in SEVEN_FAMILIES.items():
        assert any(m.startswith(prefixes) for m in modules), f"{family} missing from stack: {modules}"
    # No sklearn stand-ins labelled as boosting libraries
    for name, model in models.items():
        cls = type(model).__name__
        assert not ("XGBoost" in name and "GradientBoosting" in cls)
        assert not ("LightGBM" in name and "HistGradientBoosting" in cls)
        assert not ("CatBoost" in name and "HistGradientBoosting" in cls)
        assert not ("TabNet" in name and "MLP" in cls)


def test_backend_refuses_unknown_or_cross_mode_configuration():
    from backend.app import get_artifacts, get_predictions_df
    with pytest.raises(ValueError):
        get_artifacts(mode="early_warning_or_whatever", subject="mat")
    with pytest.raises(ValueError):
        get_predictions_df(mode="full_feature", subject="generic")
