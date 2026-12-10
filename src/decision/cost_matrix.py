"""Bayesian expected-cost fraud decision theory and operational alert-budget policies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FraudCostParameters:
    """European card-issuing cost structure in EUR."""

    c_review: float = 5.0
    c_chargeback: float = 15.0
    fraud_multiplier: float = 1.0
    churn_rate: float = 0.02


def bayes_optimal_threshold(
    amount: np.ndarray | float,
    params: FraudCostParameters | None = None,
) -> np.ndarray:
    """Compute transaction-specific Bayes threshold tau*(A_i) = c_FP(A_i) / (c_FN(A_i) + c_FP(A_i)).

    False-positive cost: c_FP(A_i) = c_review + churn_rate * A_i
    False-negative cost: c_FN(A_i) = fraud_multiplier * A_i + c_chargeback
    Under calibrated posterior P(Y=1|x_i), alerting iff p_i >= tau*(A_i) minimizes expected loss.
    """
    cfg = params or FraudCostParameters()
    amt = np.maximum(np.asarray(amount, dtype=np.float64), 0.0)
    c_fp = cfg.c_review + cfg.churn_rate * amt
    c_fn = cfg.fraud_multiplier * amt + cfg.c_chargeback
    denom = np.maximum(c_fn + c_fp, 1e-12)
    return np.clip(c_fp / denom, 0.0, 1.0)


def evaluate_cost_policy(
    y_true: np.ndarray,
    amount: np.ndarray,
    flagged: np.ndarray,
    params: FraudCostParameters | None = None,
) -> dict[str, Any]:
    """Evaluate exact confusion counts, EUR captured, and Net Savings over zero defense."""
    cfg = params or FraudCostParameters()
    y = np.asarray(y_true, dtype=np.int32)
    amt = np.maximum(np.asarray(amount, dtype=np.float64), 0.0)
    flg = np.asarray(flagged, dtype=bool)

    tp_m = (y == 1) & flg
    fp_m = (y == 0) & flg
    fn_m = (y == 1) & (~flg)
    tn_m = (y == 0) & (~flg)

    baseline_loss = float(np.sum((cfg.fraud_multiplier * amt + cfg.c_chargeback)[y == 1]))
    loss_tp = float(int(tp_m.sum()) * cfg.c_review)
    loss_fp = float(np.sum(cfg.c_review + cfg.churn_rate * amt[fp_m]))
    loss_fn = float(np.sum(cfg.fraud_multiplier * amt[fn_m] + cfg.c_chargeback))
    total_loss = loss_tp + loss_fp + loss_fn
    net_savings = baseline_loss - total_loss

    fraud_total = float(amt[y == 1].sum())
    fraud_captured = float(amt[tp_m].sum())
    n_tp, n_fp, n_fn, n_tn = int(tp_m.sum()), int(fp_m.sum()), int(fn_m.sum()), int(tn_m.sum())

    return {
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_fn,
        "tn": n_tn,
        "alerts": n_tp + n_fp,
        "alert_rate_pct": float(100.0 * (n_tp + n_fp) / max(len(y), 1)),
        "precision": float(n_tp / max(n_tp + n_fp, 1)),
        "recall": float(n_tp / max(n_tp + n_fn, 1)),
        "f1": float(2 * n_tp / max(2 * n_tp + n_fp + n_fn, 1)),
        "fraud_eur_total": round(fraud_total, 2),
        "fraud_eur_captured": round(fraud_captured, 2),
        "value_capture_pct": round(100.0 * fraud_captured / max(fraud_total, 1e-9), 2),
        "baseline_loss_eur": round(baseline_loss, 2),
        "policy_loss_eur": round(total_loss, 2),
        "net_savings_eur": round(net_savings, 2),
        "roi_over_zero_defense_pct": round(100.0 * net_savings / max(baseline_loss, 1e-9), 2),
    }


def evaluate_alert_budgets(
    y_true: np.ndarray,
    amount: np.ndarray,
    y_prob: np.ndarray,
    budgets_pct: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0),
    params: FraudCostParameters | None = None,
) -> list[dict[str, Any]]:
    """Evaluate operational Top-K% review capacity constraints."""
    probs = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-probs)
    rows: list[dict[str, Any]] = []
    for pct in budgets_pct:
        k = max(1, int(round(len(probs) * pct / 100.0)))
        mask = np.zeros(len(probs), dtype=bool)
        mask[order[:k]] = True
        res = evaluate_cost_policy(y_true, amount, mask, params=params)
        res["budget_pct"] = float(pct)
        rows.append(res)
    return rows
