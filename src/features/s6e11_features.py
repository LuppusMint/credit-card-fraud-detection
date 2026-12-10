"""Domain feature engineering and fold-safe cross-fitted encodings for Kaggle S6E11."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.s6e11_loader import BOOL_COLS, CAT_COLS


def compute_s6e11_row_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic domain ratios, cyclical encodings, risk bitmask, and numeric keys."""
    df = df_in.copy()
    amt = df["amount_usd"].to_numpy(dtype=np.float32)
    bal = df["account_balance_usd"].to_numpy(dtype=np.float32)
    dist = df["distance_from_home_km"].to_numpy(dtype=np.float32)
    hrs = df["hours_since_last_txn"].to_numpy(dtype=np.float32)
    tx24 = df["txn_count_last_24h"].to_numpy(dtype=np.float32)
    vel = df["velocity_score"].to_numpy(dtype=np.float32)
    mrisk = df["merchant_risk_score"].to_numpy(dtype=np.float32)
    cvv = df["cvv_retry_count"].to_numpy(dtype=np.float32)
    disp = df["prior_disputes"].to_numpy(dtype=np.float32)
    cage = df["card_age_months"].to_numpy(dtype=np.float32)
    uage = df["customer_age"].to_numpy(dtype=np.float32)
    hr = df["time_of_day_hour"].to_numpy(dtype=np.float32)
    dow = df["day_of_week"].to_numpy(dtype=np.float32)

    df["log_amount"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
    df["log_balance"] = np.log1p(np.maximum(bal, 0.0)).astype(np.float32)
    df["amt_to_bal"] = (amt / (bal + 1.0)).astype(np.float32)
    df["log_amt_to_bal"] = np.log1p(np.maximum(amt / (bal + 1.0), 0.0)).astype(np.float32)
    df["amt_cents"] = (amt - np.floor(amt)).astype(np.float32)
    df["is_round_amt_5"] = (np.abs(amt % 5.0) < 0.01).astype(np.int8)

    df["log_distance"] = np.log1p(np.maximum(dist, 0.0)).astype(np.float32)
    df["dist_per_hour"] = (dist / (hrs + 0.05)).astype(np.float32)
    df["log_dist_per_hour"] = np.log1p(np.maximum(dist / (hrs + 0.05), 0.0)).astype(np.float32)
    df["tx_rate_24h"] = (tx24 / (hrs + 0.25)).astype(np.float32)
    df["vel_x_mrisk"] = (vel * mrisk / 100.0).astype(np.float32)
    df["vel_plus_mrisk"] = (vel + mrisk).astype(np.float32)
    df["amt_x_mrisk"] = (df["log_amount"].to_numpy(dtype=np.float32) * mrisk).astype(np.float32)

    df["sin_hour"] = np.sin(2.0 * np.pi * hr / 24.0).astype(np.float32)
    df["cos_hour"] = np.cos(2.0 * np.pi * hr / 24.0).astype(np.float32)
    df["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["is_night"] = ((hr <= 5) | (hr >= 23)).astype(np.int8)
    df["is_weekend"] = (dow >= 5).astype(np.int8)

    flag_sum = np.zeros(len(df), dtype=np.float32)
    bmask = np.zeros(len(df), dtype=np.int32)
    for bi, bcol in enumerate(BOOL_COLS):
        arr_b = df[bcol].to_numpy(dtype=np.int32)
        flag_sum += arr_b.astype(np.float32)
        bmask += arr_b << bi
    df["risk_flag_sum"] = flag_sum
    df["bool_mask_6bit"] = bmask
    df["weighted_risk_score"] = (
        2.0 * df["ip_country_mismatch"].to_numpy(dtype=np.float32)
        + 2.0 * df["is_ai_generated_scam_attempt"].to_numpy(dtype=np.float32)
        + 1.6 * df["billing_shipping_mismatch"].to_numpy(dtype=np.float32)
        + 1.6 * df["is_foreign_transaction"].to_numpy(dtype=np.float32)
        + 1.0 * df["used_vpn"].to_numpy(dtype=np.float32)
        + 0.8 * df["is_new_merchant"].to_numpy(dtype=np.float32)
        + 0.7 * cvv
        + 0.5 * disp
    ).astype(np.float32)

    no_auth = (df["auth_method"].astype(str) == "No Authentication").to_numpy(dtype=np.float32)
    df["is_no_auth"] = no_auth.astype(np.int8)
    df["no_auth_x_log_amt"] = (no_auth * df["log_amount"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["no_auth_x_risk"] = (no_auth * (1.0 + flag_sum)).astype(np.float32)
    df["foreign_x_ip_mismatch"] = (
        df["is_foreign_transaction"].to_numpy(dtype=np.int8)
        * df["ip_country_mismatch"].to_numpy(dtype=np.int8)
    ).astype(np.int8)
    df["cvv_plus_disputes"] = (cvv + disp).astype(np.float32)
    df["card_age_to_cust_age"] = (cage / np.maximum(uage * 12.0, 1.0)).astype(np.float32)

    df["amount_cents_int"] = np.round((amt - np.floor(amt)) * 100.0).astype(np.int32)
    df["amount_int"] = np.floor(amt).astype(np.int32)
    df["amount_tens"] = np.floor(amt / 10.0).astype(np.int32)
    log10_amt = np.floor(np.log10(np.maximum(amt, 1.0))).astype(np.float32)
    df["amount_leading_digit"] = np.floor(amt / np.power(10.0, log10_amt)).astype(np.int8)
    df["bal_hundreds"] = np.floor(bal / 100.0).astype(np.int32)
    df["vel_int"] = np.floor(vel).astype(np.int32)
    df["mrisk_int"] = np.floor(mrisk).astype(np.int32)
    df["dist_int"] = np.floor(dist).astype(np.int32)
    df["hrs_int"] = np.floor(hrs).astype(np.int32)

    df["pair_mcat_auth"] = (df["merchant_category"].astype(str) + "__" + df["auth_method"].astype(str)).astype("category")
    df["pair_mcat_new"] = (df["merchant_category"].astype(str) + "__" + df["is_new_merchant"].astype(str)).astype("category")
    df["pair_auth_chan"] = (df["auth_method"].astype(str) + "__" + df["channel"].astype(str)).astype("category")
    return df


def add_fold_safe_statistical_features(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_eval_list: list[pd.DataFrame],
    *,
    seed: int = 42,
    n_inner_splits: int = 5,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Compute cross-fitted OOF smoothed Target Encoding, train frequencies, and group stats."""
    tr = X_tr.copy()
    evals = [df.copy() for df in X_eval_list]

    y_arr = np.asarray(y_tr, dtype=np.float64)
    prior = float(y_arr.mean())
    skf = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=seed)
    skf_splits = list(skf.split(tr, y_arr))

    def _encode_series(name: str, tr_s: pd.Series, ev_series: list[pd.Series], smoothing: float) -> None:
        oof_te = np.full(len(tr), prior, dtype=np.float32)
        for in_tr, in_va in skf_splits:
            s_sub = pd.DataFrame({"k": tr_s.iloc[in_tr].values, "y": y_arr[in_tr]})
            stats_df = s_sub.groupby("k", observed=False)["y"].agg(["count", "mean"])
            enc = (stats_df["count"] * stats_df["mean"] + smoothing * prior) / (stats_df["count"] + smoothing)
            oof_te[in_va] = tr_s.iloc[in_va].map(enc).fillna(prior).to_numpy(dtype=np.float32)
        tr[f"te_{name}"] = oof_te

        full_df = pd.DataFrame({"k": tr_s.values, "y": y_arr})
        full_stats = full_df.groupby("k", observed=False)["y"].agg(["count", "mean"])
        full_enc = (full_stats["count"] * full_stats["mean"] + smoothing * prior) / (full_stats["count"] + smoothing)
        freq_map = (full_stats["count"] / len(tr)).astype(np.float32)
        tr[f"freq_{name}"] = tr_s.map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)

        for idx_e, df_e in enumerate(evals):
            ev_s = ev_series[idx_e]
            df_e[f"te_{name}"] = ev_s.map(full_enc).fillna(prior).to_numpy(dtype=np.float32)
            df_e[f"freq_{name}"] = ev_s.map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)

    te_cat_cols = [*CAT_COLS, "pair_mcat_auth", "pair_mcat_new", "pair_auth_chan"]
    for col in te_cat_cols:
        _encode_series(col, tr[col].astype(str), [d[col].astype(str) for d in evals], smoothing=20.0)

    def _build_pair(df_in: pd.DataFrame, mode: str) -> pd.Series:
        if mode == "pair_mask_auth":
            return df_in["bool_mask_6bit"].astype(str) + "__" + df_in["auth_method"].astype(str)
        if mode == "pair_mask_mcat":
            return df_in["bool_mask_6bit"].astype(str) + "__" + df_in["merchant_category"].astype(str)
        if mode == "pair_mask_cvv":
            return df_in["bool_mask_6bit"].astype(str) + "__" + df_in["cvv_retry_count"].astype(str)
        return df_in["merchant_category"].astype(str) + "__" + df_in["auth_method"].astype(str) + "__" + df_in["channel"].astype(str)

    for pmode in ("pair_mask_auth", "pair_mask_mcat", "pair_mask_cvv", "triple_mcat_auth_chan"):
        _encode_series(pmode, _build_pair(tr, pmode), [_build_pair(d, pmode) for d in evals], smoothing=20.0)

    granular_cols = (
        "merchant_risk_score",
        "velocity_score",
        "distance_from_home_km",
        "hours_since_last_txn",
        "amount_usd",
        "account_balance_usd",
        "customer_age",
        "card_age_months",
        "amount_cents_int",
        "amount_tens",
        "bool_mask_6bit",
        "cvv_retry_count",
        "txn_count_last_24h",
    )
    for col in granular_cols:
        _encode_series(col, tr[col], [d[col] for d in evals], smoothing=15.0)

    for gcol in ("merchant_category", "auth_method"):
        gk_tr = tr[gcol].astype(str)
        for ncol in ("amount_usd", "velocity_score", "merchant_risk_score"):
            gdf = pd.DataFrame({"g": gk_tr.values, "v": tr[ncol].to_numpy(dtype=np.float32)})
            gstats = gdf.groupby("g")["v"].agg(["mean", "std"]).fillna(1.0)
            gmean = gstats["mean"]
            gstd = gstats["std"].replace(0.0, 1.0)
            tr_vals = tr[ncol].to_numpy(dtype=np.float32)
            tr[f"{ncol}_ratio_{gcol}"] = (tr_vals / gk_tr.map(gmean).fillna(1.0).to_numpy(dtype=np.float32)).astype(np.float32)
            tr[f"{ncol}_z_{gcol}"] = ((tr_vals - gk_tr.map(gmean).fillna(0.0).to_numpy(dtype=np.float32)) / gk_tr.map(gstd).fillna(1.0).to_numpy(dtype=np.float32)).astype(np.float32)
            for df_e in evals:
                gk_ev = df_e[gcol].astype(str)
                ev_vals = df_e[ncol].to_numpy(dtype=np.float32)
                df_e[f"{ncol}_ratio_{gcol}"] = (ev_vals / gk_ev.map(gmean).fillna(1.0).to_numpy(dtype=np.float32)).astype(np.float32)
                df_e[f"{ncol}_z_{gcol}"] = ((ev_vals - gk_ev.map(gmean).fillna(0.0).to_numpy(dtype=np.float32)) / gk_ev.map(gstd).fillna(1.0).to_numpy(dtype=np.float32)).astype(np.float32)

    return tr, evals
