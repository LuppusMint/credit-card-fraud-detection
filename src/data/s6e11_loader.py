"""Data loading, schema alignment, and submission validation for Kaggle Playground S6E11."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COL: str = "id"
TARGET_COL: str = "is_fraud"
CAT_COLS: tuple[str, ...] = (
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
)
BOOL_COLS: tuple[str, ...] = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)


def downcast_s6e11_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align shared categories and downcast numeric types to float32/int32/int8."""
    tr = train_df.copy()
    te = test_df.copy()

    for col in CAT_COLS:
        cats = sorted(set(tr[col].dropna().astype(str)).union(set(te[col].dropna().astype(str))))
        ct = pd.CategoricalDtype(categories=cats)
        tr[col] = tr[col].astype(str).astype(ct)
        te[col] = te[col].astype(str).astype(ct)

    for frame in (tr, te):
        for col in frame.columns:
            if col in CAT_COLS:
                continue
            dt = frame[col].dtype
            if col == TARGET_COL or pd.api.types.is_bool_dtype(dt):
                frame[col] = frame[col].astype(np.int8)
            elif pd.api.types.is_integer_dtype(dt):
                if col == ID_COL:
                    frame[col] = frame[col].astype(np.int64)
                else:
                    frame[col] = frame[col].astype(np.int32)
            elif pd.api.types.is_float_dtype(dt):
                frame[col] = frame[col].astype(np.float32)
    return tr, te


def load_s6e11_frames(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load S6E11 train and test sets from Parquet or CSV with consistent compact dtypes."""
    tr = pd.read_parquet(train_path) if train_path.suffix == ".parquet" else pd.read_csv(train_path)
    te = pd.read_parquet(test_path) if test_path.suffix == ".parquet" else pd.read_csv(test_path)
    return downcast_s6e11_frames(tr, te)


def validate_submission_frame(
    submission_df: pd.DataFrame,
    expected_ids: pd.Series | np.ndarray,
    *,
    id_col: str = ID_COL,
    target_col: str = TARGET_COL,
) -> list[str]:
    """Verify Kaggle submission columns, row count, ID alignment, finiteness, and [0, 1] bounds."""
    errors: list[str] = []
    if list(submission_df.columns) != [id_col, target_col]:
        errors.append(f"Unexpected columns: {list(submission_df.columns)} != [{id_col}, {target_col}]")
        return errors

    exp_arr = np.asarray(expected_ids, dtype=np.int64)
    got_arr = submission_df[id_col].to_numpy(dtype=np.int64)
    if len(got_arr) != len(exp_arr):
        errors.append(f"Row count mismatch: {len(got_arr)} != {len(exp_arr)}")
    elif not np.array_equal(got_arr, exp_arr):
        errors.append("Submission IDs do not match expected test ID ordering.")

    preds = submission_df[target_col].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        errors.append("Submission contains NaN or non-finite predictions.")
    if np.any(preds < 0.0) or np.any(preds > 1.0):
        errors.append("Submission probabilities fall outside [0, 1].")
    return errors
