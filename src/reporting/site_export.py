"""Export verified benchmark CSVs, summary JSON, and strict RFC-8259 GitHub Pages payloads."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.decision.cost_matrix import FraudCostParameters, bayes_optimal_threshold, evaluate_cost_policy
from src.decision.evaluation import delong_paired_test, mcnemar_test, stratified_bootstrap_ci


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and reject NaN/Inf for strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON export: {val}")
        return val
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def write_strict_json(path: Path, payload: Any, *, indent: int | None = 2) -> Path:
    """Write strict RFC-8259 JSON with allow_nan=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=indent, allow_nan=False)
    path.write_text(text + ("\n" if indent else ""), encoding="utf-8")
    return path


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 180) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(a), 6) for a in x], [round(float(b), 6) for b in y]
    idx = np.unique(np.round(np.linspace(0, len(x) - 1, max_points)).astype(int))
    return [round(float(x[i]), 6) for i in idx], [round(float(y[i]), 6) for i in idx]


def export_all_portfolio_artifacts(
    ops_root: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Read verified scratch artifacts and emit tracked CSVs, summary JSON, and site JSONs."""
    ulb_dir = ops_root / "ulb"
    s6_dir = ops_root / "s6e11"

    ulb_eda = json.loads((ulb_dir / "artifacts" / "eda_audit.json").read_text(encoding="utf-8"))
    ulb_sum = json.loads((ulb_dir / "artifacts" / "ulb_summary.json").read_text(encoding="utf-8"))
    s6_eda = json.loads((s6_dir / "artifacts" / "eda_audit.json").read_text(encoding="utf-8"))
    s6_sum = json.loads((s6_dir / "artifacts" / "s6e11_summary.json").read_text(encoding="utf-8"))
    s6_lb = json.loads((s6_dir / "artifacts" / "kaggle_lb_verified.json").read_text(encoding="utf-8"))

    metrics_dir = repo_root / "reports" / "metrics"
    site_data_dir = repo_root / "site" / "data"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    site_data_dir.mkdir(parents=True, exist_ok=True)

    # Load exact ULB holdout probabilities & amounts to build exact payload and unclipped DeLong tests
    hold_dedup = pd.read_parquet(ulb_dir / "data" / "ulb_dedup.parquet", columns=["tx_id", "Amount", "Class"])
    ho_cal_df = pd.read_parquet(ulb_dir / "artifacts" / "models" / "ulb-final-calibrated" / "holdout.parquet")
    ho_merged = ho_cal_df.merge(hold_dedup, on="tx_id", how="inner")
    assert len(ho_merged) == len(ho_cal_df), "Holdout tx_id alignment mismatch."

    y_hold = ho_merged["y_true"].to_numpy(dtype=np.int32)
    amt_hold = ho_merged["Amount"].to_numpy(dtype=np.float64)
    p_cal_hold = ho_merged["prob_1"].to_numpy(dtype=np.float64)

    # Load baseline holdouts for exact curve & DeLong comparisons
    p_log_hold = pd.read_parquet(ulb_dir / "artifacts" / "models" / "ulb-001-logistic" / "holdout.parquet")["prob_1"].to_numpy(dtype=np.float64)
    p_rf_hold = pd.read_parquet(ulb_dir / "artifacts" / "models" / "ulb-002-random_forest" / "holdout.parquet")["prob_1"].to_numpy(dtype=np.float64)
    p_lgb_base_hold = pd.read_parquet(ulb_dir / "artifacts" / "models" / "ulb-004-lgbm_base" / "holdout.parquet")["prob_1"].to_numpy(dtype=np.float64)
    p_xgb_hold = pd.read_parquet(ulb_dir / "artifacts" / "models" / "ulb-007-xgb_optuna" / "holdout.parquet")["prob_1"].to_numpy(dtype=np.float64)

    # Recompute exact statistical tests on unclipped holdout probabilities (auditor fix)
    p_cal_clip = np.clip(p_cal_hold, 1e-7, 1.0 - 1e-7)
    p_lgb_clip = np.clip(p_lgb_base_hold, 1e-7, 1.0 - 1e-7)
    p_log_clip = np.clip(p_log_hold, 1e-7, 1.0 - 1e-7)
    p_xgb_clip = np.clip(p_xgb_hold, 1e-7, 1.0 - 1e-7)

    default_cost = FraudCostParameters()
    tau_hold = bayes_optimal_threshold(amt_hold, default_cost)
    bayes_mask = p_cal_hold >= tau_hold
    naive_mask = p_cal_hold >= 0.50
    f1_thresh = float(ulb_sum["oof_optimal_thresholds"]["f1"])
    f1_mask = p_cal_hold >= f1_thresh

    stat_tests = {
        "holdout_final_bootstrap": stratified_bootstrap_ci(y_hold, p_cal_clip, p_log_clip, n_boot=2000, seed=42),
        "delong_final_vs_logistic": delong_paired_test(y_hold, p_cal_clip, p_log_clip),
        "delong_final_vs_lgbm_base": delong_paired_test(y_hold, p_cal_clip, p_lgb_clip),
        "delong_final_vs_xgb_optuna": delong_paired_test(y_hold, p_cal_clip, p_xgb_clip),
        "mcnemar_bayes_vs_naive050": mcnemar_test(y_hold, bayes_mask.astype(int), naive_mask.astype(int)),
        "mcnemar_bayes_vs_f1": mcnemar_test(y_hold, bayes_mask.astype(int), f1_mask.astype(int)),
    }

    # Build compact full-precision browser simulator payload (all positives + top 4000 highest-p negatives)
    pos_m = y_hold == 1
    neg_idx = np.flatnonzero(~pos_m)
    top_neg = neg_idx[np.argsort(-p_cal_hold[neg_idx])[:4000]]
    keep_mask = pos_m.copy()
    keep_mask[top_neg] = True
    tail_m = ~keep_mask

    sim_payload = {
        "n_holdout": int(len(y_hold)),
        "holdout_fraud_count": int(pos_m.sum()),
        "holdout_fraud_eur": round(float(amt_hold[pos_m].sum()), 2),
        "oof_f1_threshold": float(ulb_sum["oof_optimal_thresholds"]["f1"]),
        "oof_net_savings_threshold": float(ulb_sum["oof_optimal_thresholds"]["net_savings_global"]),
        "tail_legit_count": int(tail_m.sum()),
        "tail_legit_max_p": float(p_cal_hold[tail_m].max()) if tail_m.any() else 0.0,
        "tail_legit_amount_sum": round(float(amt_hold[tail_m].sum()), 2),
        "p": [float(f"{x:.10g}") for x in p_cal_hold[keep_mask]],
        "amt": [round(float(x), 2) for x in amt_hold[keep_mask]],
        "y": [int(x) for x in y_hold[keep_mask]],
    }
    # Assert browser simulator reproduces exact holdout policy results
    sim_p = np.asarray(sim_payload["p"], dtype=np.float64)
    sim_amt = np.asarray(sim_payload["amt"], dtype=np.float64)
    sim_y = np.asarray(sim_payload["y"], dtype=np.int32)
    sim_tau = bayes_optimal_threshold(sim_amt, default_cost)
    sim_bayes = evaluate_cost_policy(sim_y, sim_amt, sim_p >= sim_tau, default_cost)
    full_bayes = ulb_sum["holdout_policies"]["bayes_amount_tau_star"]
    assert sim_bayes["tp"] == full_bayes["tp"] and sim_bayes["fp"] == full_bayes["fp"], (
        f"Simulator mismatch: {sim_bayes} vs {full_bayes}"
    )

    # 1. Tracked CSV: ULB Model Benchmark
    ulb_rows = []
    for mid, rec in ulb_sum["models_and_stacking"]["models"].items():
        om, hm = rec["oof_metrics"], rec["holdout_metrics"]
        mfam = "lightgbm_platt" if mid == "ulb-final-calibrated" else rec["model"]
        ulb_rows.append({
            "experiment_id": mid,
            "model_family": mfam,
            "oof_pr_auc": round(om["pr_auc"], 6),
            "oof_roc_auc": round(om["roc_auc"], 6),
            "oof_brier": round(om["brier"], 6),
            "oof_log_loss": round(om["log_loss"], 6),
            "oof_ece": round(om["ece"], 6),
            "holdout_pr_auc": round(hm["pr_auc"], 6),
            "holdout_roc_auc": round(hm["roc_auc"], 6),
            "holdout_brier": round(hm["brier"], 6),
            "holdout_ece": round(hm["ece"], 6),
        })
    pd.DataFrame(ulb_rows).to_csv(metrics_dir / "ulb_model_benchmark.csv", index=False)

    # 2. Tracked CSV: ULB Holdout Decision Policies
    pol_rows = []
    for pname, pol in ulb_sum["holdout_policies"].items():
        pol_rows.append({"policy": pname, **pol})
    pd.DataFrame(pol_rows).to_csv(metrics_dir / "ulb_policy_comparison.csv", index=False)

    # 3. Tracked CSV: S6E11 Ablation, L1, L2 Stack & Full5 Refit
    s6_rows = []
    for mid, rec in s6_sum["cert_models"].items():
        ho = rec.get("holdout_metrics") or {}
        f5 = s6_sum["full5_models"].get(mid, {})
        s6_rows.append({
            "experiment_id": mid,
            "model_family": rec["model"],
            "cert_oof_roc_auc": round(rec["oof_roc_auc"], 6),
            "cert_oof_pr_auc": round(rec["oof_pr_auc"], 6),
            "cert_oof_log_loss": round(rec["oof_log_loss"], 6),
            "cert_holdout_roc_auc": round(ho.get("roc_auc", 0.0), 6),
            "full5_oof_roc_auc": round(f5.get("oof_roc_auc", np.nan), 6) if f5 else None,
        })
    pd.DataFrame(s6_rows).to_csv(metrics_dir / "s6e11_ablation_ladder.csv", index=False)

    # 4. Exact Curves JSON for Browser Interactive Plots
    curves_data = {"pr_curves": {}, "roc_curves": {}}
    for label, probs in [
        ("LightGBM Optuna + Platt", p_cal_hold),
        ("XGBoost Optuna", p_xgb_hold),
        ("Random Forest", p_rf_hold),
        ("Logistic Regression", p_log_hold),
    ]:
        prec, rec_c, _ = precision_recall_curve(y_hold, probs)
        # Reverse precision_recall_curve order so recall increases from 0 -> 1
        rec_inc, prec_inc = rec_c[::-1], prec[::-1]
        rx, py = _downsample_curve(rec_inc, prec_inc, max_points=160)
        fpr, tpr, _ = roc_curve(y_hold, probs)
        fx, ty = _downsample_curve(fpr, tpr, max_points=160)
        curves_data["pr_curves"][label] = {
            "recall": rx,
            "precision": py,
            "pr_auc": round(float(average_precision_score(y_hold, probs)), 6),
        }
        curves_data["roc_curves"][label] = {
            "fpr": fx,
            "tpr": ty,
            "roc_auc": round(float(roc_auc_score(y_hold, np.clip(probs, 1e-7, 1.0 - 1e-7))), 6),
        }

    # 5. Master Verified Summary (also mirrored to site/data/summary.json)
    summary_payload = {
        "track1_ulb": {
            "raw_rows": ulb_eda["raw_stats"]["n_rows"],
            "raw_frauds": ulb_eda["raw_stats"]["n_fraud"],
            "dedup_rows": ulb_eda["dedup_stats"]["n_rows"],
            "dedup_frauds": ulb_eda["dedup_stats"]["n_fraud"],
            "exact_duplicates_removed": ulb_eda["exact_duplicates_removed"],
            "duplicate_frauds_removed": ulb_eda["duplicate_frauds_removed"],
            "dedup_fraud_eur": round(float(ulb_eda["dedup_stats"]["total_fraud_amount"]), 2),
            "winner_id": "ulb-final-calibrated",
            "winner_description": "Optuna-tuned LightGBM with strictly causal features and fold-wise Platt calibration",
            "leakage_diagnostic": ulb_sum["leakage_diagnostic"]["results"],
            "causal_fe_ablation": ulb_sum["causal_fe_ablation"],
            "imbalance_calibration_study": ulb_sum["imbalance_calibration_study"]["results"],
            "reliability_curves": ulb_sum["imbalance_calibration_study"]["reliability_curves"],
            "expanding_temporal_check": ulb_sum["imbalance_calibration_study"]["expanding_temporal_check"],
            "calibration_comparison": ulb_sum["models_and_stacking"]["calibration_comparison"],
            "model_benchmark": ulb_rows,
            "g8_certification": ulb_sum["g8_certification"],
            "oof_optimal_thresholds": ulb_sum["oof_optimal_thresholds"],
            "holdout_policies": ulb_sum["holdout_policies"],
            "holdout_alert_budgets": ulb_sum["holdout_alert_budgets"],
            "statistical_tests": stat_tests,
            "shap_holdout_top15": ulb_sum["shap_holdout_top15"],
            "feature_stability": ulb_sum["feature_stability"],
        },
        "track2_s6e11": {
            "n_train": s6_eda["n_train"],
            "n_test": s6_eda["n_test"],
            "n_raw_features": s6_eda["n_features"],
            "target_positives": s6_eda["target_positives"],
            "target_rate": s6_eda["target_rate"],
            "adversarial_auc": s6_eda["adversarial_auc"],
            "fe_ablation": s6_sum["fe_ablation"],
            "best_single_cert_id": s6_sum["best_single_cert_id"],
            "best_l2_cert_id": s6_sum["best_l2_cert_id"],
            "overall_winner_cert_id": s6_sum["overall_winner_cert_id"],
            "g8_certification": s6_sum["g8_certification"],
            "best_single_full5_id": s6_sum["best_single_full5_id"],
            "final_full5_id": s6_sum["final_full5_id"],
            "ablation_ladder": s6_rows,
            "shap_holdout_top15": s6_sum["shap_holdout_top15"],
            "kaggle_lb": {
                "total_teams": s6_lb["total_teams_private_lb"],
                "submissions": s6_lb["submissions"],
                "private_lb_percentiles": s6_lb["private_lb_percentiles"],
                "public_lb_percentiles": s6_lb["public_lb_percentiles"],
                "private_hist": s6_lb["private_hist"],
            },
        },
    }

    write_strict_json(metrics_dir / "verified_summary.json", summary_payload)
    write_strict_json(site_data_dir / "summary.json", summary_payload, indent=None)
    write_strict_json(site_data_dir / "sim_payload.json", sim_payload, indent=None)
    write_strict_json(site_data_dir / "curves.json", curves_data, indent=None)
    return summary_payload
