"""Unit tests for ULB causal feature engineering, deduplication, and chronological splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.ulb_loader import PCA_COLS, load_ulb_deduplicated, make_temporal_splits
from src.features.ulb_features import add_fold_safe_mahalanobis, build_causal_ulb_features


def _make_synthetic_ulb(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    times = np.sort(rng.uniform(0, 170000, size=n)).astype(np.float32)
    data = {"Time": times}
    for col in PCA_COLS:
        data[col] = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    data["Amount"] = rng.exponential(50.0, size=n).astype(np.float32)
    y = np.zeros(n, dtype=np.int8)
    pos_idx = np.unique(np.linspace(1, max(n - 2, 1), min(4, n)).astype(int))
    y[pos_idx] = 1
    data["Class"] = y
    return pd.DataFrame(data)


def test_deduplication_and_temporal_split_zero_overlap(tmp_path) -> None:
    df = _make_synthetic_ulb(80)
    fraud_idx = int(df.index[df["Class"] == 1][0])
    legit_indices = [int(i) for i in df.index[df["Class"] == 0][:2]]
    # Inject 3 exact duplicate rows (including 1 fraud duplicate)
    dup_rows = pd.concat([df, df.iloc[[*legit_indices, fraud_idx]]], ignore_index=True)
    csv_path = tmp_path / "ulb_synth.csv"
    dup_rows.to_csv(csv_path, index=False)

    dedup_df, audit = load_ulb_deduplicated(csv_path, temp_dir=tmp_path / "duck")
    assert audit.raw_rows == 83
    assert audit.dedup_rows == 80
    assert audit.exact_duplicates_removed == 3
    assert audit.duplicate_frauds_removed == 1

    splits = make_temporal_splits(dedup_df, holdout_frac=0.25, n_folds=3)
    sel_df = splits["selection_df"]
    hold_df = splits["holdout_df"]
    assert len(sel_df) == 60
    assert len(hold_df) == 20
    assert float(sel_df["Time"].max()) <= float(hold_df["Time"].min())
    assert set(sel_df["tx_id"]).isdisjoint(set(hold_df["tx_id"]))


def test_causal_features_strictly_no_future_lookahead() -> None:
    df = _make_synthetic_ulb(60)
    feats_before = build_causal_ulb_features(df, drop_raw_time=True)
    assert "Time" not in feats_before.columns

    # Mutate all future rows strictly after index 30 and confirm row 30 features are bit-identical
    df_mut = df.copy()
    df_mut.loc[31:, "Amount"] = 99999.0
    df_mut.loc[31:, "V14"] = -50.0
    feats_after = build_causal_ulb_features(df_mut, drop_raw_time=True)

    pd.testing.assert_frame_equal(
        feats_before.iloc[:31].reset_index(drop=True),
        feats_after.iloc[:31].reset_index(drop=True),
    )


def test_causal_features_requires_sorted_time() -> None:
    df = _make_synthetic_ulb(20).iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="monotonically sorted"):
        build_causal_ulb_features(df)


def test_fold_safe_mahalanobis_ignores_evaluation_distribution() -> None:
    df = _make_synthetic_ulb(100)
    X = build_causal_ulb_features(df, drop_raw_time=True)
    y = df["Class"].to_numpy()
    X_tr, y_tr = X.iloc[:70], y[:70]
    X_val = X.iloc[70:].copy()

    tr_1, [val_1] = add_fold_safe_mahalanobis(X_tr, y_tr, [X_val])
    X_val_extreme = X_val.copy()
    X_val_extreme.iloc[1:] = 500.0
    tr_2, [val_2] = add_fold_safe_mahalanobis(X_tr, y_tr, [X_val_extreme])

    np.testing.assert_allclose(tr_1["maha_legit_log"], tr_2["maha_legit_log"], rtol=1e-6)
    assert float(val_1["maha_legit_log"].iloc[0]) == pytest.approx(float(val_2["maha_legit_log"].iloc[0]), rel=1e-6)
