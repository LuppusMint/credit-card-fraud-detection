"""Data loading, exact-duplicate audit, and chronological splitting for the ULB dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.duckdb_helper import get_duckdb_connection

PCA_COLS: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLS: list[str] = ["Time", *PCA_COLS, "Amount"]
TARGET_COL: str = "Class"


@dataclass(frozen=True)
class ULBAuditReport:
    """Summary statistics comparing raw vs. deduplicated ULB records."""

    raw_rows: int
    raw_frauds: int
    dedup_rows: int
    dedup_frauds: int
    exact_duplicates_removed: int
    duplicate_frauds_removed: int
    raw_fraud_amount_eur: float
    dedup_fraud_amount_eur: float


def load_ulb_deduplicated(
    csv_or_parquet_path: Path,
    *,
    temp_dir: Path | None = None,
) -> tuple[pd.DataFrame, ULBAuditReport]:
    """Load the ULB dataset, audit exact duplicates via DuckDB, and preserve first occurrence."""
    path = Path(csv_or_parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"ULB dataset not found at {path}")

    con = get_duckdb_connection(temp_dir=temp_dir)
    try:
        reader = (
            f"read_parquet('{path.as_posix()}')"
            if path.suffix.lower() == ".parquet"
            else f"read_csv_auto('{path.as_posix()}')"
        )
        raw_row = con.execute(
            f"SELECT COUNT(*) AS n, SUM(Class) AS f, SUM(CASE WHEN Class=1 THEN Amount ELSE 0 END) AS fa FROM {reader}"
        ).fetchone()
        raw_rows, raw_frauds, raw_amt = int(raw_row[0]), int(raw_row[1]), float(raw_row[2])

        v_casts = ", ".join(f"CAST(V{i} AS FLOAT) AS V{i}" for i in range(1, 29))
        v_cols = ", ".join(PCA_COLS)
        dedup_df = con.execute(
            f"""
            WITH casted AS (
                SELECT ROW_NUMBER() OVER () - 1 AS _rid,
                       CAST(Time AS FLOAT) AS Time,
                       {v_casts},
                       CAST(Amount AS FLOAT) AS Amount,
                       CAST(Class AS TINYINT) AS Class
                FROM {reader}
            ),
            grouped AS (
                SELECT Time, {v_cols}, Amount, Class, MIN(_rid) AS first_row_id
                FROM casted
                GROUP BY Time, {v_cols}, Amount, Class
            )
            SELECT ROW_NUMBER() OVER (ORDER BY Time, first_row_id) - 1 AS tx_id,
                   Time, {v_cols}, Amount, Class
            FROM grouped
            ORDER BY Time, first_row_id
            """
        ).fetchdf()
    finally:
        con.close()

    dedup_rows = int(len(dedup_df))
    dedup_frauds = int(dedup_df[TARGET_COL].sum())
    dedup_amt = float(dedup_df.loc[dedup_df[TARGET_COL] == 1, "Amount"].sum())
    audit = ULBAuditReport(
        raw_rows=raw_rows,
        raw_frauds=raw_frauds,
        dedup_rows=dedup_rows,
        dedup_frauds=dedup_frauds,
        exact_duplicates_removed=raw_rows - dedup_rows,
        duplicate_frauds_removed=raw_frauds - dedup_frauds,
        raw_fraud_amount_eur=raw_amt,
        dedup_fraud_amount_eur=dedup_amt,
    )
    return dedup_df, audit


def make_temporal_splits(
    df: pd.DataFrame,
    *,
    holdout_frac: float = 0.2,
    n_folds: int = 5,
    time_col: str = "Time",
) -> dict[str, Any]:
    """Create strict chronological selection folds and a locked trailing temporal holdout."""
    if not 0.0 < holdout_frac < 0.9:
        raise ValueError("holdout_frac must lie strictly in (0, 0.9)")
    ordered = df.sort_values([time_col], kind="mergesort").reset_index(drop=True)
    n_total = len(ordered)
    n_hold = max(1, int(round(n_total * holdout_frac)))
    n_sel = n_total - n_hold

    sel_df = ordered.iloc[:n_sel].reset_index(drop=True)
    hold_df = ordered.iloc[n_sel:].reset_index(drop=True)
    fold_ids = np.array_split(np.arange(n_sel), n_folds)
    fold_assign = np.empty(n_sel, dtype=np.int32)
    for k, idx_arr in enumerate(fold_ids):
        fold_assign[idx_arr] = k

    return {
        "selection_df": sel_df,
        "holdout_df": hold_df,
        "fold_ids": fold_assign,
        "boundary_time_sec": float(hold_df[time_col].min()),
    }


def make_leakage_benchmark_splits(
    raw_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]:
    """Construct raw-random, dedup-random, and dedup-temporal 80/20 partitions."""
    Xr = raw_df[RAW_FEATURE_COLS]
    yr = raw_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(Xr, yr, test_size=test_size, random_state=seed, stratify=yr)

    Xd = dedup_df[RAW_FEATURE_COLS]
    yd = dedup_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(Xd, yd, test_size=test_size, random_state=seed, stratify=yd)

    ordered = dedup_df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cut = len(ordered) - max(1, int(round(len(ordered) * test_size)))
    return {
        "raw_random_80_20": (X_tr_r, y_tr_r, X_te_r, y_te_r),
        "dedup_random_80_20": (X_tr_d, y_tr_d, X_te_d, y_te_d),
        "dedup_temporal_80_20": (
            ordered.iloc[:cut][RAW_FEATURE_COLS],
            ordered.iloc[:cut][TARGET_COL].to_numpy(dtype=np.int32),
            ordered.iloc[cut:][RAW_FEATURE_COLS],
            ordered.iloc[cut:][TARGET_COL].to_numpy(dtype=np.int32),
        ),
    }
