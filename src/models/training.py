"""CPU-bounded tabular model builders and cross-validation training helpers."""
from __future__ import annotations

from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler


def make_estimator(
    family: str,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 42,
    n_jobs: int = 4,
):
    """Instantiate a regularized CPU-bounded binary fraud classifier."""
    cfg = dict(params or {})
    if family == "logistic":
        cfg.setdefault("C", 0.5)
        cfg.setdefault("max_iter", 1000)
        cfg.setdefault("random_state", seed)
        return LogisticRegression(**cfg)
    if family == "random_forest":
        cfg.setdefault("n_estimators", 200)
        cfg.setdefault("max_depth", 14)
        cfg.setdefault("min_samples_leaf", 3)
        cfg.setdefault("n_jobs", n_jobs)
        cfg.setdefault("random_state", seed)
        return RandomForestClassifier(**cfg)
    if family == "lightgbm":
        cfg.setdefault("n_estimators", 400)
        cfg.setdefault("learning_rate", 0.04)
        cfg.setdefault("num_leaves", 31)
        cfg.setdefault("force_col_wise", True)
        cfg.setdefault("verbose", -1)
        cfg.setdefault("n_jobs", n_jobs)
        cfg.setdefault("random_state", seed)
        return lgb.LGBMClassifier(**cfg)
    if family == "xgboost":
        cfg.setdefault("n_estimators", 400)
        cfg.setdefault("learning_rate", 0.04)
        cfg.setdefault("max_depth", 5)
        cfg.setdefault("tree_method", "hist")
        cfg.setdefault("eval_metric", "aucpr")
        cfg.setdefault("n_jobs", n_jobs)
        cfg.setdefault("random_state", seed)
        return xgb.XGBClassifier(**cfg)
    if family == "catboost":
        cfg.setdefault("iterations", 600)
        cfg.setdefault("learning_rate", 0.04)
        cfg.setdefault("depth", 6)
        cfg.setdefault("thread_count", n_jobs)
        cfg.setdefault("random_seed", seed)
        cfg.setdefault("verbose", 0)
        return CatBoostClassifier(**cfg)
    raise ValueError(f"Unknown model family: {family}")


def fit_predict_cv(
    X_sel: pd.DataFrame,
    y_sel: np.ndarray,
    fold_ids: np.ndarray,
    *,
    fit_fold_fn: Callable[[int, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray], Any],
    X_hold: pd.DataFrame | None = None,
    use_robust_scaler: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run deterministic cross-validation returning aligned OOF and averaged holdout probabilities."""
    folds = sorted(np.unique(fold_ids).tolist())
    oof = np.zeros(len(X_sel), dtype=np.float64)
    hold_acc = np.zeros(len(X_hold), dtype=np.float64) if X_hold is not None else None

    for f in folds:
        va = fold_ids == f
        tr = ~va
        Xtr_df, Xva_df = X_sel.loc[tr], X_sel.loc[va]
        Xho_df = X_hold
        if use_robust_scaler:
            sc = RobustScaler()
            Xtr_in = pd.DataFrame(sc.fit_transform(Xtr_df), columns=Xtr_df.columns, index=Xtr_df.index)
            Xva_in = pd.DataFrame(sc.transform(Xva_df), columns=Xva_df.columns, index=Xva_df.index)
            Xho_in = pd.DataFrame(sc.transform(Xho_df), columns=Xho_df.columns, index=Xho_df.index) if Xho_df is not None else None
        else:
            Xtr_in, Xva_in, Xho_in = Xtr_df, Xva_df, Xho_df

        clf = fit_fold_fn(int(f), Xtr_in, y_sel[tr], Xva_in, y_sel[va])
        oof[va] = clf.predict_proba(Xva_in)[:, 1]
        if hold_acc is not None and Xho_in is not None:
            hold_acc += clf.predict_proba(Xho_in)[:, 1] / len(folds)

    return oof, hold_acc
