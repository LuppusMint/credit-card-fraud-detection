"""Publication-grade 300-DPI Matplotlib figures for both fraud detection tracks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "navy": "#1E3A5F",
    "teal": "#0F766E",
    "amber": "#B45309",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
    })


def generate_all_figures(
    summary: dict[str, Any],
    curves: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Render all 6 verified 300-DPI PNG figures from summary and curve payloads."""
    _configure_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    ulb = summary["track1_ulb"]
    s6 = summary["track2_s6e11"]

    # 1. ULB Leakage Diagnostic & Causal Time-Drift Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    leak_res = ulb["leakage_diagnostic"]
    regimes = ["raw_random_80_20", "dedup_random_80_20", "dedup_temporal_80_20"]
    reg_labels = ["Raw + Random 80/20\n(Duplicate & Future Leak)", "Dedup + Random 80/20\n(Burst / Future Leak)", "Dedup + Temporal 80/20\n(Leak-Free Holdout)"]
    models = ["RandomForest", "XGBoost", "LightGBM"]
    x = np.arange(len(regimes))
    width = 0.25
    colors_m = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
    for mi, mname in enumerate(models):
        vals = [next(r["pr_auc"] for r in leak_res if r["regime"] == rg and r["model"] == mname) for rg in regimes]
        bars = ax1.bar(x + (mi - 1) * width, vals, width=width, label=mname, color=colors_m[mi])
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x, reg_labels)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Precision-Recall AUC (PR-AUC)")
    ax1.set_title("A. Split Leakage Inflation Across 80/20 Regimes")
    ax1.legend(loc="lower left")

    fe_abl = ulb["causal_fe_ablation"]
    fe_names = ["Raw 30 Features\n(Monotonic Time Kept)", "Causal FE + Monotonic\nTime Kept (Drift Collapse)", "Causal FE Only\n(Monotonic Time Dropped)"]
    fe_vals = [
        fe_abl["raw_30"]["oof_pr_auc"],
        fe_abl["causal_fe_with_time"]["oof_pr_auc"],
        fe_abl["causal_fe_no_raw_time"]["oof_pr_auc"],
    ]
    fe_cols = [PALETTE["slate"], PALETTE["crimson"], PALETTE["teal"]]
    bars2 = ax2.bar(np.arange(3), fe_vals, width=0.52, color=fe_cols)
    for bar, v in zip(bars2, fe_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(np.arange(3), fe_names)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_ylabel("5-Fold Chronological OOF PR-AUC")
    ax2.set_title("B. Temporal Shift Sensitivity & Causal Feature Gain")
    fig.suptitle("ULB Real Transaction Audit: Duplicate & Temporal Leakage Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = out_dir / "01_ulb_leakage_and_temporal_drift.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Calibration & Dal Pozzolo Prior Shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    imb_rows = [r for r in ulb["imbalance_calibration_study"] if r["model"] == "LightGBM"]
    strats = ["cost_sensitive", "undersampling", "smote"]
    s_labels = ["Cost-Sensitive\n(Balanced Weight)", "Random\nUndersampling", "SMOTE\nOversampling"]
    cal_modes = ["uncalibrated", "dal_pozzolo_bayes", "platt_oof"]
    cal_labels = ["Uncalibrated (F1@0.50 collapsed)", "Dal Pozzolo Analytical Shift", "OOF Platt Calibration"]
    cal_cols = [PALETTE["crimson"], PALETTE["amber"], PALETTE["teal"]]
    x_s = np.arange(len(strats))
    for ci, cm in enumerate(cal_modes):
        eces = [next(r["ece"] * 100.0 for r in imb_rows if r["strategy"] == st and r["calibration"] == cm) for st in strats]
        bars = ax1.bar(x_s + (ci - 1) * 0.25, eces, width=0.25, label=cal_labels[ci], color=cal_cols[ci])
        for bar, v in zip(bars, eces):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x_s, s_labels)
    ax1.set_ylabel("Expected Calibration Error (% ECE, lower is better)")
    ax1.set_title("A. Calibration Error Before vs. After Bayes Prior Shift")
    ax1.legend(loc="upper right")

    rel = ulb["reliability_curves"]
    ax2.plot([0, 1], [0, 1], "--", color=PALETTE["muted"], lw=1.2, label="Perfect Calibration")
    curve_specs = [
        ("LightGBM_undersampling_uncalibrated", "Undersampling (Uncalibrated)", PALETTE["crimson"], "s"),
        ("LightGBM_undersampling_dal_pozzolo_bayes", "Undersampling + Dal Pozzolo Shift", PALETTE["amber"], "^"),
        ("LightGBM_cost_sensitive_uncalibrated", "Cost-Sensitive (Uncalibrated)", PALETTE["slate"], "D"),
        ("LightGBM_natural_prior_isotonic_oof", "Natural Prior + Isotonic OOF", PALETTE["teal"], "o"),
    ]
    for key, label, col, mk in curve_specs:
        pts = rel.get(key, [])
        if pts:
            ax2.plot([pt["mean_pred"] for pt in pts], [pt["frac_pos"] for pt in pts], marker=mk, lw=1.8, ms=5, color=col, label=label)
    ax2.set_xlabel("Mean Predicted Fraud Probability")
    ax2.set_ylabel("Observed Empirical Fraud Frequency")
    ax2.set_title("B. Out-of-Fold Reliability Diagrams (LightGBM)")
    ax2.legend(loc="upper left", fontsize=8)
    fig.suptitle("Probability Calibration Under Extreme Imbalance (0.173% Base Rate)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = out_dir / "02_calibration_and_prior_shift.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Model Comparison & Exact Holdout PR/ROC Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)
    bench = [r for r in ulb["model_benchmark"] if r["experiment_id"] not in {"ulb-000-dummy", "ulb-003-isolation_forest"}]
    bench_sorted = sorted(bench, key=lambda r: r["oof_pr_auc"])
    labels_b = [r["experiment_id"].replace("ulb-", "") for r in bench_sorted]
    y_pos = np.arange(len(bench_sorted))
    ax1.barh(y_pos - 0.17, [r["oof_pr_auc"] for r in bench_sorted], height=0.34, color=PALETTE["navy"], label="5-Fold Temporal OOF")
    ax1.barh(y_pos + 0.17, [r["holdout_pr_auc"] for r in bench_sorted], height=0.34, color=PALETTE["teal"], label="Locked Holdout (40-48h)")
    ax1.set_yticks(y_pos, labels_b, fontsize=8.5)
    ax1.set_xlim(0.55, 0.88)
    ax1.set_xlabel("PR-AUC (Average Precision)")
    ax1.set_title("A. ULB Chronological OOF vs. Locked Holdout PR-AUC")
    ax1.legend(loc="lower right")

    pr_map = curves["pr_curves"]
    c_cols = {
        "LightGBM Optuna + Platt": PALETTE["teal"],
        "XGBoost Optuna": PALETTE["navy"],
        "Random Forest": PALETTE["amber"],
        "Logistic Regression": PALETTE["slate"],
    }
    for name, cdata in pr_map.items():
        ax2.plot(cdata["recall"], cdata["precision"], lw=2.0, color=c_cols.get(name, PALETTE["navy"]), label=f"{name} (AP={cdata['pr_auc']:.4f})")
    ax2.set_xlabel("Recall (Fraud Detection Rate)")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_title("B. Precision-Recall Curves on Locked Temporal Holdout")
    ax2.legend(loc="lower left", fontsize=8)
    fig.suptitle("Track 1 ULB Benchmark Across Regularized Model Families", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p3 = out_dir / "03_pr_roc_and_model_comparison.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    # 4. Bayesian Cost Policies & Alert Budget Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    pols = ulb["holdout_policies"]
    p_keys = ["naive_p050", "oof_f1_optimal", "bayes_amount_tau_star", "oof_net_savings_global"]
    p_names = ["Naive\np >= 0.50", "OOF F1-Opt\n(p >= 0.49)", "Bayes Rule\ntau*(A_i)", "OOF Savings\nOpt (p >= 0.06)"]
    sav_vals = [pols[k]["net_savings_eur"] for k in p_keys]
    cap_vals = [pols[k]["value_capture_pct"] for k in p_keys]
    p_cols = [PALETTE["slate"], PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
    bars = ax1.bar(np.arange(len(p_keys)), sav_vals, width=0.55, color=p_cols)
    for bar, sv, cv, k in zip(bars, sav_vals, cap_vals, p_keys):
        ax1.text(bar.get_x() + bar.get_width() / 2, sv + 110, f"EUR {sv:,.0f}\n({cv:.1f}% EUR)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(np.arange(len(p_keys)), p_names)
    ax1.set_ylim(0, max(sav_vals) * 1.22)
    ax1.set_ylabel("Net Savings Over Zero Defense (EUR)")
    ax1.set_title("A. Holdout Economic Value Across Threshold Policies")

    budgets = ulb["holdout_alert_budgets"]
    b_pct = [b["budget_pct"] for b in budgets]
    b_sav = [b["net_savings_eur"] for b in budgets]
    b_rec = [b["recall"] * 100.0 for b in budgets]
    ax2.plot(b_pct, b_sav, marker="o", lw=2.2, color=PALETTE["teal"], label="Net Savings (EUR)")
    ax2.set_xlabel("Analyst Alert Review Budget (% of Holdout Transactions)")
    ax2.set_ylabel("Net Savings (EUR)", color=PALETTE["teal"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(b_pct, b_rec, marker="s", ls="--", lw=1.8, color=PALETTE["navy"], label="Fraud Recall (%)")
    ax2b.set_ylabel("Fraud Count Recall (%)", color=PALETTE["navy"])
    ax2b.tick_params(axis="y", labelcolor=PALETTE["navy"])
    ax2.set_title("B. Capacity-Constrained Alert Budget Curve (Top K%)")
    fig.suptitle("Expected-Cost Decision Theory vs. Standard Thresholding (Holdout EUR 8,395.22 Exposure)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p4 = out_dir / "04_bayesian_cost_policy_and_alert_budget.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p4)

    # 5. Dual-Track Out-of-Sample TreeSHAP Top Drivers
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=300)
    u_shap = ulb["shap_holdout_top15"][:12][::-1]
    ax1.barh(np.arange(len(u_shap)), [d["mean_abs_shap"] for d in u_shap], color=PALETTE["navy"], height=0.65)
    ax1.set_yticks(np.arange(len(u_shap)), [d["feature"] for d in u_shap], fontsize=9)
    ax1.set_xlabel("Mean |SHAP Value| (log-odds impact on Holdout)")
    ax1.set_title("A. Track 1 (ULB Temporal Holdout) Top-12 Drivers")

    s_shap = s6["shap_holdout_top15"][:12][::-1]
    ax2.barh(np.arange(len(s_shap)), [d["mean_abs_shap"] for d in s_shap], color=PALETTE["teal"], height=0.65)
    ax2.set_yticks(np.arange(len(s_shap)), [d["feature"] for d in s_shap], fontsize=9)
    ax2.set_xlabel("Mean |SHAP Value| (log-odds impact on Holdout)")
    ax2.set_title("B. Track 2 (Kaggle S6E11 Holdout) Top-12 Drivers")
    fig.suptitle("Out-of-Sample TreeSHAP Global Feature Attribution Across Both Datasets", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p5 = out_dir / "05_shap_interpretability_dual_track.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p5)

    # 6. Kaggle S6E11 Ablation Ladder & Private Leaderboard Position
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=300)
    ladder = sorted(s6["ablation_ladder"], key=lambda r: r["cert_oof_roc_auc"])
    l_names = [r["experiment_id"].replace("s6-", "") for r in ladder]
    l_vals = [r["cert_oof_roc_auc"] for r in ladder]
    l_cols = [PALETTE["teal"] if "l2-" in r["experiment_id"] else (PALETTE["amber"] if "optuna" in r["experiment_id"] else PALETTE["slate"]) for r in ladder]
    y_l = np.arange(len(ladder))
    bars_l = ax1.barh(y_l, l_vals, color=l_cols, height=0.65)
    for bar, v in zip(bars_l, l_vals):
        ax1.text(v + 0.00008, bar.get_y() + bar.get_height() / 2, f"{v:.5f}", va="center", fontsize=7.8)
    ax1.set_yticks(y_l, l_names, fontsize=8.5)
    ax1.set_xlim(0.9435, 0.9510)
    ax1.set_xlabel("5-Fold Stratified OOF ROC-AUC (90% Certification Set)")
    ax1.set_title("A. S6E11 Controlled Ablation & L2 Ensemble Ladder")

    hist = s6["kaggle_lb"]["private_hist"]
    edges = np.asarray(hist["edges"], dtype=np.float64)
    counts = np.asarray(hist["counts"], dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    zoom_mask = mids >= 0.935
    ax2.bar(mids[zoom_mask], counts[zoom_mask], width=widths[zoom_mask] * 0.9, color="#CBD5E1", edgecolor="#94A3B8", label="All 3,769 Teams (Zoom >= 0.935)")
    subs = {s["file"]: s for s in s6["kaggle_lb"]["submissions"]}
    sub1_s = subs["sub1_lgbm_raw.csv"]["private_score"]
    sub3_s = subs["sub3_final_ensemble_full5.csv"]["private_score"]
    ax2.axvline(sub1_s, color=PALETTE["crimson"], ls="--", lw=2.0, label=f"Sub1 Raw Baseline: {sub1_s:.5f} (Rank 2,626)")
    ax2.axvline(sub3_s, color=PALETTE["teal"], ls="-", lw=2.4, label=f"Sub3 L2 Ensemble: {sub3_s:.5f} (Rank 1,818 / +808)")
    ax2.axvline(s6["kaggle_lb"]["private_lb_percentiles"]["rank_1_score"], color=PALETTE["navy"], ls=":", lw=1.8, label="1st Place Private LB: 0.95019")
    ax2.set_xlabel("Kaggle S6E11 Private Leaderboard ROC-AUC")
    ax2.set_ylabel("Number of Teams")
    ax2.set_title("B. Verified Private LB Climb Across 3,769 Teams")
    ax2.legend(loc="upper left", fontsize=7.8)
    fig.suptitle("Kaggle Playground Series S6E11: CV Progression & Verified Private Leaderboard", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p6 = out_dir / "06_kaggle_s6e11_ablation_and_lb_rank.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p6)

    return generated
