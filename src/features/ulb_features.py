"""Strictly causal, zero-lookahead feature engineering for the ULB dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.ulb_loader import PCA_COLS, RAW_FEATURE_COLS

TOP_FRAUD_PCS: list[str] = ["V14", "V17", "V12", "V10", "V16", "V3", "V7", "V11", "V4", "V2"]


def build_causal_ulb_features(
    df: pd.DataFrame,
    *,
    drop_raw_time: bool = True,
    windows_sec: tuple[int, ...] = (60, 600, 3600),
) -> pd.DataFrame:
    """Compute strictly backward-looking temporal, amount, and PCA-norm features.

    All rolling windows at index i restrict strictly to past/present observations
    in [t_i - w, t_i] and assume `df` is sorted monotonically non-decreasing by `Time`.
    """
    out = df[RAW_FEATURE_COLS].copy()
    time_s = out["Time"].to_numpy(dtype=np.float64)
    if len(time_s) > 1 and np.any(np.diff(time_s) < 0):
        raise ValueError("Input DataFrame must be monotonically sorted by `Time` for causal windows.")

    amt = np.maximum(out["Amount"].to_numpy(dtype=np.float64), 0.0)
    out["log1p_amount"] = np.log1p(amt).astype(np.float32)
    out["amount_cents"] = (amt - np.floor(amt)).astype(np.float32)
    out["is_zero_amount"] = (amt == 0.0).astype(np.float32)
    out["is_round_amount"] = (np.abs(amt - np.round(amt)) < 1e-4).astype(np.float32)

    hour24 = (time_s % 86400.0) / 3600.0
    out["hour_mod24"] = hour24.astype(np.float32)
    out["sin_24h"] = np.sin(2.0 * np.pi * hour24 / 24.0).astype(np.float32)
    out["cos_24h"] = np.cos(2.0 * np.pi * hour24 / 24.0).astype(np.float32)
    out["is_night_window"] = ((hour24 >= 0.0) & (hour24 <= 6.0)).astype(np.float32)

    v_mat = out[PCA_COLS].to_numpy(dtype=np.float64)
    v_top = out[TOP_FRAUD_PCS].to_numpy(dtype=np.float64)
    out["v_l2_norm"] = np.sqrt(np.sum(v_mat * v_mat, axis=1)).astype(np.float32)
    out["v_top_fraud_l2"] = np.sqrt(np.sum(v_top * v_top, axis=1)).astype(np.float32)
    out["v_max_abs"] = np.max(np.abs(v_mat), axis=1).astype(np.float32)
    out["v_min_val"] = np.min(v_mat, axis=1).astype(np.float32)
    out["v_std_row"] = np.std(v_mat, axis=1).astype(np.float32)
    out["v_neg_count"] = np.sum(v_mat < -3.0, axis=1).astype(np.float32)

    n = len(time_s)
    idx_all = np.arange(n, dtype=np.int64)
    prefix_amt = np.concatenate([[0.0], np.cumsum(amt)])
    prefix_amt2 = np.concatenate([[0.0], np.cumsum(amt * amt)])

    for w in windows_sec:
        left = np.searchsorted(time_s, time_s - float(w), side="left")
        right = idx_all + 1
        cnt = np.maximum(right - left, 1)
        win_sum = prefix_amt[right] - prefix_amt[left]
        win_sq = prefix_amt2[right] - prefix_amt2[left]
        win_mean = win_sum / cnt
        win_std = np.sqrt(np.maximum(win_sq / cnt - win_mean * win_mean, 0.0)) + 1.0
        out[f"tx_count_past_{w}s"] = np.log1p(cnt).astype(np.float32)
        out[f"amt_mean_past_{w}s"] = np.log1p(np.maximum(win_mean, 0.0)).astype(np.float32)
        out[f"amt_ratio_past_{w}s"] = (amt / (win_mean + 1.0)).astype(np.float32)
        out[f"amt_z_past_{w}s"] = ((amt - win_mean) / win_std).astype(np.float32)

    dt_prev = np.empty(n, dtype=np.float32)
    if n > 0:
        dt_prev[0] = 0.0
        dt_prev[1:] = np.diff(time_s).astype(np.float32)
    out["dt_prev_tx"] = np.log1p(np.maximum(dt_prev, 0.0)).astype(np.float32)

    if drop_raw_time and "Time" in out.columns:
        out = out.drop(columns=["Time"])
    return out


def add_fold_safe_mahalanobis(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_eval_list: list[pd.DataFrame],
    *,
    ridge: float = 1e-4,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Add log-scaled Mahalanobis distance to the fold-train legitimate PCA centroid."""
    legit_mask = np.asarray(y_tr) == 0
    legit_v = X_tr.loc[legit_mask, PCA_COLS].to_numpy(dtype=np.float64)
    mu = legit_v.mean(axis=0)
    cov = np.cov(legit_v, rowvar=False) + ridge * np.eye(len(PCA_COLS))
    inv_cov = np.linalg.inv(cov)

    def _dist(df_in: pd.DataFrame) -> np.ndarray:
        diff = df_in[PCA_COLS].to_numpy(dtype=np.float64) - mu
        d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        return np.log1p(np.maximum(d2, 0.0)).astype(np.float32)

    tr_out = X_tr.copy()
    tr_out["maha_legit_log"] = _dist(tr_out)
    eval_outs = []
    for df_e in X_eval_list:
        d = df_e.copy()
        d["maha_legit_log"] = _dist(d)
        eval_outs.append(d)
    return tr_out, eval_outs
