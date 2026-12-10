"""Unit tests for Bayesian expected-cost thresholding and alert-budget policies."""
from __future__ import annotations

import numpy as np
import pytest

from src.decision.cost_matrix import (
    FraudCostParameters,
    bayes_optimal_threshold,
    evaluate_alert_budgets,
    evaluate_cost_policy,
)


def test_bayes_threshold_closed_form_and_monotonicity() -> None:
    params = FraudCostParameters(c_review=5.0, c_chargeback=15.0, fraud_multiplier=1.0, churn_rate=0.02)
    tau = bayes_optimal_threshold(np.array([0.0, 100.0, 1000.0]), params=params)

    # At Amount=0: 5 / (15 + 5) = 0.25
    assert tau[0] == pytest.approx(0.25, rel=1e-9)
    # At Amount=100: (5 + 2) / (115 + 7) = 7 / 122
    assert tau[1] == pytest.approx(7.0 / 122.0, rel=1e-9)
    # Strictly decreasing with ticket amount when c_review > c_chargeback * churn_rate
    assert tau[0] > tau[1] > tau[2]


def test_evaluate_cost_policy_accounting_identity() -> None:
    params = FraudCostParameters(c_review=5.0, c_chargeback=15.0, fraud_multiplier=1.0, churn_rate=0.02)
    y = np.array([1, 1, 0, 0], dtype=np.int32)
    amt = np.array([200.0, 50.0, 100.0, 40.0], dtype=np.float64)

    # Flag idx 0 (TP, EUR 200) and idx 2 (FP, EUR 100); miss idx 1 (FN, EUR 50)
    flagged = np.array([True, False, True, False])
    res = evaluate_cost_policy(y, amt, flagged, params=params)

    # Baseline zero-defense loss: (200+15) + (50+15) = 280
    # Policy loss: TP review (5) + FP review+churn (5 + 2 = 7) + FN missed (50+15 = 65) = 77
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 1
    assert res["baseline_loss_eur"] == pytest.approx(280.0)
    assert res["policy_loss_eur"] == pytest.approx(77.0)
    assert res["net_savings_eur"] == pytest.approx(203.0)
    assert res["fraud_eur_captured"] == pytest.approx(200.0)
    assert res["value_capture_pct"] == pytest.approx(80.0)


def test_alert_budget_ordering() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    amt = np.full(10, 100.0)
    p = np.array([0.95, 0.85, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.01, 0.001])
    rows = evaluate_alert_budgets(y, amt, p, budgets_pct=(10.0, 20.0, 50.0))
    assert [r["alerts"] for r in rows] == [1, 2, 5]
    assert rows[1]["recall"] == pytest.approx(1.0)
