"""
Unit Tests for src.evaluate: Metrics Calculation, Model Comparison, and Diagnostics.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    compare_models,
    evaluate_binary_classification,
    evaluate_multiclass_risk,
    evaluate_regression,
)


class TestEvaluationMetrics:
    """Tests metric calculations across regression, binary, and multi-class objectives."""

    def test_evaluate_regression(self):
        y_true = np.array([60.0, 75.0, 80.0, 45.0, 90.0])
        y_pred = np.array([58.0, 73.0, 82.0, 48.0, 88.0])

        metrics = evaluate_regression(y_true, y_pred, model_name="TestRegressor", generate_plots=False)

        assert "MAE" in metrics
        assert "RMSE" in metrics
        assert "R2" in metrics
        assert metrics["MAE"] == pytest.approx(2.2, rel=1e-2)
        assert metrics["R2"] > 0.90

    def test_evaluate_binary_classification(self):
        y_true = np.array(["Pass", "Pass", "Fail", "Pass", "Fail"])
        y_pred = np.array(["Pass", "Pass", "Fail", "Fail", "Fail"])

        metrics = evaluate_binary_classification(
            y_true, y_pred, model_name="TestBinary", generate_plots=False
        )

        assert metrics["Accuracy"] == 0.80
        assert metrics["F1"] > 0.0
        assert "confusion_matrix" in metrics
        assert len(metrics["confusion_matrix"]) == 2

    def test_evaluate_multiclass_risk(self):
        y_true = np.array(["Normal", "Warning 1", "Warning 2", "Normal", "Warning 2"])
        y_pred = np.array(["Normal", "Warning 1", "Warning 2", "Warning 1", "Warning 2"])

        metrics = evaluate_multiclass_risk(
            y_true, y_pred, model_name="TestRisk", generate_plots=False
        )

        assert "Accuracy" in metrics
        assert "Macro_F1" in metrics
        assert "Warning_2_Recall" in metrics
        # Both Warning 2 cases were predicted correctly -> Warning 2 Recall = 1.0
        assert metrics["Warning_2_Recall"] == 1.0
        assert "per_class" in metrics
        assert "Warning 2" in metrics["per_class"]

    def test_compare_models_ranking(self):
        results = [
            {"model_name": "Model A", "Warning_2_Recall": 0.75, "Macro_F1": 0.80},
            {"model_name": "Model B", "Warning_2_Recall": 0.90, "Macro_F1": 0.85},
            {"model_name": "Model C", "Warning_2_Recall": 0.60, "Macro_F1": 0.70},
        ]

        df_comp = compare_models(results, task="multiclass_risk")

        assert len(df_comp) == 3
        # Model B has highest Warning 2 Recall and should be at index 0
        assert df_comp.iloc[0]["Model"] == "Model B"


class TestCorrectedMetricsNumerically:
    """Regression tests for audit bugs B1/B2 and the added Fail-recall / PR-AUC metrics.
    Expected values are computed by hand in the comments."""

    UCI_CLASSES = ["Low Risk", "Medium Risk", "High Risk"]

    def test_multiclass_auc_respects_ordinal_column_order(self):
        # Probability columns are ordered (Low, Medium, High) -- NOT alphabetical.
        y_true = np.array(["Low Risk", "Low Risk", "Medium Risk", "Medium Risk", "High Risk", "High Risk"])
        y_prob = np.array([
            [0.8, 0.1, 0.1], [0.6, 0.3, 0.1],
            [0.2, 0.7, 0.1], [0.3, 0.4, 0.3],
            [0.1, 0.2, 0.7], [0.4, 0.2, 0.4],
        ])
        y_pred = np.array(["Low Risk", "Medium Risk", "Medium Risk", "Medium Risk", "High Risk", "Medium Risk"])
        m = evaluate_multiclass_risk(y_true, y_pred, y_prob=y_prob, class_names=self.UCI_CLASSES,
                                     model_name="T", generate_plots=False)
        # Every class's positives outrank all its negatives in its own column -> OvR AUC = 1.0
        assert m["Multiclass_ROC_AUC"] == pytest.approx(1.0)
        # Old bug (alphabetical labels vs ordinal columns) would have produced a far lower value
        from sklearn.metrics import roc_auc_score
        buggy = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        assert buggy < 0.9

    def test_high_risk_recall_uses_uci_tier_names(self):
        y_true = np.array(["Low Risk", "Medium Risk", "High Risk", "High Risk"])
        y_pred = np.array(["Low Risk", "Medium Risk", "High Risk", "Medium Risk"])
        m = evaluate_multiclass_risk(y_true, y_pred, class_names=self.UCI_CLASSES,
                                     model_name="T", generate_plots=False)
        # 1 of 2 High Risk students caught -> 0.5 (previously always reported 0.0)
        assert m["High_Risk_Recall"] == pytest.approx(0.5)
        assert m["Warning_2_Recall"] == pytest.approx(0.5)

    def test_binary_fail_recall_roc_and_pr_auc(self):
        y_true = np.array(["Pass", "Pass", "Fail", "Pass", "Fail"])
        y_pred = np.array(["Pass", "Pass", "Fail", "Fail", "Fail"])
        p_pass = np.array([0.9, 0.8, 0.3, 0.4, 0.6])
        y_prob = np.column_stack([1 - p_pass, p_pass])  # columns: [P(Fail), P(Pass)]
        m = evaluate_binary_classification(y_true, y_pred, y_prob=y_prob, model_name="T", generate_plots=False)
        # Fail recall: both fails predicted Fail -> 2/2; Fail precision: 2 of 3 Fail predictions correct
        assert m["Fail_Recall"] == pytest.approx(1.0)
        assert m["Fail_Precision"] == pytest.approx(2 / 3, abs=1e-4)
        # ROC-AUC (Pass positive): 5 of 6 (pos, neg) pairs ordered correctly
        assert m["ROC_AUC"] == pytest.approx(5 / 6, abs=1e-4)
        # PR-AUC (Fail positive): fail scores ranked .7(F) .6(P) .4(F) -> AP = (1 + 2/3) / 2
        assert m["PR_AUC_Fail"] == pytest.approx(5 / 6, abs=1e-4)
