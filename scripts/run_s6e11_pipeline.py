"""Reproducible Track 2 CLI pipeline for Kaggle Playground Series S6E11."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.s6e11_loader import ID_COL, TARGET_COL, load_s6e11_frames, validate_submission_frame
from src.features.s6e11_features import add_fold_safe_statistical_features, compute_s6e11_row_features
from src.models.ensemble import logit_stacker_foldwise, weighted_rank_average
from src.models.training import make_estimator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Path to S6E11 train CSV/Parquet.")
    parser.add_argument("--test", type=Path, required=True, help="Path to S6E11 test CSV/Parquet.")
    parser.add_argument("--out", type=Path, default=Path("submissions/s6e11_ensemble.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df, test_df = load_s6e11_frames(args.train, args.test)
    raw_cols = [c for c in train_df.columns if c not in {ID_COL, TARGET_COL}]
    y = train_df[TARGET_COL].to_numpy(dtype=np.int32)

    X_row = compute_s6e11_row_features(train_df[raw_cols])
    X_test_row = compute_s6e11_row_features(test_df[raw_cols])

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_ids = np.zeros(len(train_df), dtype=np.int32)
    for k, (_, va_idx) in enumerate(skf.split(X_row, y)):
        fold_ids[va_idx] = k

    oof_lgb = np.zeros(len(train_df), dtype=np.float64)
    oof_xgb = np.zeros(len(train_df), dtype=np.float64)
    test_lgb = np.zeros(len(test_df), dtype=np.float64)
    test_xgb = np.zeros(len(test_df), dtype=np.float64)

    for k in range(args.folds):
        va = fold_ids == k
        tr = ~va
        Xtr, [Xva, Xte] = add_fold_safe_statistical_features(
            X_row.loc[tr].reset_index(drop=True),
            y[tr],
            [X_row.loc[va].reset_index(drop=True), X_test_row],
            seed=args.seed + k,
        )
        clf_lgb = make_estimator("lightgbm", params={"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 56}, seed=args.seed + k)
        clf_lgb.fit(Xtr, y[tr])
        oof_lgb[va] = clf_lgb.predict_proba(Xva)[:, 1]
        test_lgb += clf_lgb.predict_proba(Xte)[:, 1] / args.folds

        clf_xgb = make_estimator("xgboost", params={"n_estimators": 800, "learning_rate": 0.03, "max_depth": 3, "enable_categorical": True}, seed=args.seed + k)
        clf_xgb.fit(Xtr, y[tr])
        oof_xgb[va] = clf_xgb.predict_proba(Xva)[:, 1]
        test_xgb += clf_xgb.predict_proba(Xte)[:, 1] / args.folds

    oof_mat = np.column_stack([oof_lgb, oof_xgb])
    test_mat = np.column_stack([test_lgb, test_xgb])
    _, _, coefs = logit_stacker_foldwise(oof_mat, y, fold_ids, test_mat, seed=args.seed)
    rank_oof, rank_test = weighted_rank_average(oof_mat, fold_ids, np.maximum(coefs, 0.0), test_mat)
    print(f"LGBM OOF={roc_auc_score(y, oof_lgb):.6f} | XGB OOF={roc_auc_score(y, oof_xgb):.6f} | Rank Ens={roc_auc_score(y, rank_oof):.6f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({ID_COL: test_df[ID_COL].to_numpy(dtype=np.int64), TARGET_COL: rank_test})
    errors = validate_submission_frame(sub_df, test_df[ID_COL])
    if errors:
        raise RuntimeError("; ".join(errors))
    sub_df.to_csv(args.out, index=False)
    print(f"Wrote validated submission to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
