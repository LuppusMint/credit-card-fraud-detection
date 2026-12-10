"""Reproducible Track 1 CLI pipeline for the European cardholder (ULB) fraud benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from src.data.ulb_loader import load_ulb_deduplicated, make_temporal_splits
from src.decision.cost_matrix import FraudCostParameters, bayes_optimal_threshold, evaluate_cost_policy
from src.decision.evaluation import compute_binary_metrics
from src.features.ulb_features import add_fold_safe_mahalanobis, build_causal_ulb_features
from src.models.calibration import calibrate_foldwise
from src.models.training import make_estimator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/creditcard.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    args = parser.parse_args()

    dedup_df, audit = load_ulb_deduplicated(args.data)
    print(f"Loaded {audit.raw_rows} raw -> {audit.dedup_rows} unique rows ({audit.dedup_frauds} unique frauds)")

    splits = make_temporal_splits(dedup_df, holdout_frac=args.holdout_frac, n_folds=args.folds)
    sel_df = splits["selection_df"]
    hold_df = splits["holdout_df"]
    fold_ids = splits["fold_ids"]

    X_sel = build_causal_ulb_features(sel_df, drop_raw_time=True)
    X_hold = build_causal_ulb_features(hold_df, drop_raw_time=True)
    y_sel = sel_df["Class"].to_numpy(dtype=np.int32)
    y_hold = hold_df["Class"].to_numpy(dtype=np.int32)
    amt_hold = hold_df["Amount"].to_numpy(dtype=np.float64)

    oof = np.zeros(len(sel_df), dtype=np.float64)
    hold_p = np.zeros(len(hold_df), dtype=np.float64)
    for f in range(args.folds):
        va = fold_ids == f
        tr = ~va
        Xtr, [Xva, Xho] = add_fold_safe_mahalanobis(X_sel.loc[tr], y_sel[tr], [X_sel.loc[va], X_hold])
        clf = make_estimator("lightgbm", params={"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 38})
        clf.fit(Xtr, y_sel[tr])
        oof[va] = clf.predict_proba(Xva)[:, 1]
        hold_p += clf.predict_proba(Xho)[:, 1] / args.folds

    cal_oof, cal_hold = calibrate_foldwise(oof, y_sel, fold_ids, method="platt", holdout_prob=hold_p)
    oof_m = compute_binary_metrics(y_sel, cal_oof)
    hold_m = compute_binary_metrics(y_hold, cal_hold)
    print(f"OOF PR-AUC={oof_m['pr_auc']:.5f}, ECE={oof_m['ece']:.5f} | Holdout PR-AUC={hold_m['pr_auc']:.5f}")

    cost = FraudCostParameters()
    tau = bayes_optimal_threshold(amt_hold, cost)
    pol_bayes = evaluate_cost_policy(y_hold, amt_hold, cal_hold >= tau, cost)
    f1_th = max(np.linspace(0.05, 0.95, 91), key=lambda t: f1_score(y_sel, cal_oof >= t, zero_division=0))
    pol_f1 = evaluate_cost_policy(y_hold, amt_hold, cal_hold >= f1_th, cost)
    print(f"Holdout Net Savings: F1-Opt=EUR {pol_f1['net_savings_eur']:.2f} | Bayes tau*(A_i)=EUR {pol_bayes['net_savings_eur']:.2f}")
    print(f"Selection fold AP check: {average_precision_score(y_sel, cal_oof):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
