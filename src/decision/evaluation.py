"""Proper scoring rules, DeLong paired ROC test, McNemar test, and stratified bootstrap CIs."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.calibration import expected_calibration_error


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute discrimination, calibration, and thresholded classification metrics."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (yp >= threshold).astype(np.int32)
    return {
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        "ece": expected_calibration_error(yt, yp, n_bins=15),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
    }


def delong_paired_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired DeLong two-sided z-test comparing correlated ROC-AUC scores."""
    yt = np.asarray(y_true, dtype=np.int32)
    pos_mask = yt == 1
    neg_mask = yt == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least 2 positive and 2 negative samples.")

    def _placements(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        pos = p[pos_mask]
        neg = p[neg_mask]
        neg_s = np.sort(neg)
        pos_s = np.sort(pos)
        v10 = (np.searchsorted(neg_s, pos, side="left") + np.searchsorted(neg_s, pos, side="right")) / (2.0 * n)
        v01 = 1.0 - (np.searchsorted(pos_s, neg, side="left") + np.searchsorted(pos_s, neg, side="right")) / (2.0 * m)
        return v10, v01, float(v10.mean())

    v10_a, v01_a, auc_a = _placements(np.asarray(pred_a, dtype=np.float64))
    v10_b, v01_b, auc_b = _placements(np.asarray(pred_b, dtype=np.float64))
    s10 = np.cov(v10_a, v10_b, ddof=1)
    s01 = np.cov(v01_a, v01_b, ddof=1)
    cov = s10 / m + s01 / n
    var_diff = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-16)
    z_stat = (auc_a - auc_b) / math.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": auc_a - auc_b,
        "z_stat": float(z_stat),
        "p_value": p_val,
    }


def mcnemar_test(
    y_true: np.ndarray,
    pred_a_bin: np.ndarray,
    pred_b_bin: np.ndarray,
) -> dict[str, float | int]:
    """Continuity-corrected McNemar chi-square test for paired binary decisions."""
    yt = np.asarray(y_true, dtype=np.int32)
    c_a = np.asarray(pred_a_bin, dtype=np.int32) == yt
    c_b = np.asarray(pred_b_bin, dtype=np.int32) == yt
    b = int(np.sum(c_a & (~c_b)))
    c = int(np.sum((~c_a) & c_b))
    if b + c == 0:
        return {"b_only_a_correct": b, "c_only_b_correct": c, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {"b_only_a_correct": b, "c_only_b_correct": c, "chi2": float(chi2), "p_value": p_val}


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified paired bootstrap 95% confidence intervals for PR-AUC and ROC-AUC."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64) if pred_b is not None else None
    pos_idx = np.flatnonzero(yt == 1)
    neg_idx = np.flatnonzero(yt == 0)

    pr_a, roc_a, diff_pr, diff_roc = [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb = yt[idx]
        pab = pa[idx]
        pra = float(average_precision_score(yb, pab))
        roca = float(roc_auc_score(yb, pab))
        pr_a.append(pra)
        roc_a.append(roca)
        if pb is not None:
            pbb = pb[idx]
            diff_pr.append(pra - float(average_precision_score(yb, pbb)))
            diff_roc.append(roca - float(roc_auc_score(yb, pbb)))

    res: dict[str, Any] = {
        "pr_auc_ci95": [float(np.percentile(pr_a, 2.5)), float(np.percentile(pr_a, 97.5))],
        "roc_auc_ci95": [float(np.percentile(roc_a, 2.5)), float(np.percentile(roc_a, 97.5))],
    }
    if pb is not None:
        arr_pr = np.asarray(diff_pr)
        arr_roc = np.asarray(diff_roc)
        p_two = float(2.0 * min(np.mean(arr_pr <= 0), np.mean(arr_pr >= 0)))
        res["diff_pr_auc_ci95"] = [float(np.percentile(arr_pr, 2.5)), float(np.percentile(arr_pr, 97.5))]
        res["diff_roc_auc_ci95"] = [float(np.percentile(arr_roc, 2.5)), float(np.percentile(arr_roc, 97.5))]
        res["diff_pr_auc_p"] = min(1.0, p_two)
    return res
