"""Out-of-fold Level-2 stacking, simplex probability blending, and weighted rank averaging."""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def verify_oof_alignment(
    ids_list: list[np.ndarray],
    folds_list: list[np.ndarray],
) -> None:
    """Assert identical sample IDs and fold assignments across all Level-1 OOF matrices."""
    if len(ids_list) != len(folds_list) or not ids_list:
        raise ValueError("Must provide non-empty matching lists of ID and fold arrays.")
    ref_ids = np.asarray(ids_list[0])
    ref_folds = np.asarray(folds_list[0])
    for i in range(1, len(ids_list)):
        if not np.array_equal(ref_ids, np.asarray(ids_list[i])):
            raise ValueError(f"OOF ID alignment mismatch at component {i}.")
        if not np.array_equal(ref_folds, np.asarray(folds_list[i])):
            raise ValueError(f"OOF fold assignment mismatch at component {i}.")


def logit_stacker_foldwise(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    fold_ids: np.ndarray,
    eval_probs: np.ndarray | None = None,
    *,
    c_reg: float = 0.5,
    seed: int = 42,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fit a fold-wise L2-regularized LogisticRegression stacker in logit space."""
    p_oof = np.clip(np.asarray(oof_probs, dtype=np.float64), eps, 1.0 - eps)
    z_oof = np.log(p_oof / (1.0 - p_oof))
    y_arr = np.asarray(y_true, dtype=np.int32)
    f_arr = np.asarray(fold_ids, dtype=np.int32)
    folds = sorted(np.unique(f_arr).tolist())

    z_eval = None
    out_eval = None
    if eval_probs is not None:
        p_ev = np.clip(np.asarray(eval_probs, dtype=np.float64), eps, 1.0 - eps)
        z_eval = np.log(p_ev / (1.0 - p_ev))
        out_eval = np.zeros(len(p_ev), dtype=np.float64)

    out_oof = np.zeros(len(y_arr), dtype=np.float64)
    coefs = []
    for f in folds:
        va = f_arr == f
        tr = ~va
        meta = LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)
        meta.fit(z_oof[tr], y_arr[tr])
        out_oof[va] = meta.predict_proba(z_oof[va])[:, 1]
        if out_eval is not None and z_eval is not None:
            out_eval += meta.predict_proba(z_eval)[:, 1] / len(folds)
        coefs.append(meta.coef_[0])

    return out_oof, out_eval, np.mean(coefs, axis=0)


def simplex_blend_foldwise(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    fold_ids: np.ndarray,
    eval_probs: np.ndarray | None = None,
    *,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Learn convex simplex weights minimizing fold-train Log-Loss via SLSQP."""
    p_oof = np.clip(np.asarray(oof_probs, dtype=np.float64), eps, 1.0 - eps)
    y_arr = np.asarray(y_true, dtype=np.int32)
    f_arr = np.asarray(fold_ids, dtype=np.int32)
    folds = sorted(np.unique(f_arr).tolist())
    k_comp = p_oof.shape[1]

    out_oof = np.zeros(len(y_arr), dtype=np.float64)
    out_eval = np.zeros(len(eval_probs), dtype=np.float64) if eval_probs is not None else None
    weights_list = []

    for f in folds:
        va = f_arr == f
        tr = ~va

        def _obj(w: np.ndarray) -> float:
            w_pos = np.maximum(w, 0.0)
            w_norm = w_pos / max(w_pos.sum(), 1e-12)
            pred = np.clip(p_oof[tr] @ w_norm, eps, 1.0 - eps)
            return float(log_loss(y_arr[tr], pred, labels=[0, 1]))

        res = optimize.minimize(
            _obj,
            x0=np.ones(k_comp) / k_comp,
            bounds=[(0.0, 1.0)] * k_comp,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        w_opt = np.maximum(res.x, 0.0)
        w_opt /= max(w_opt.sum(), 1e-12)
        weights_list.append(w_opt)
        out_oof[va] = p_oof[va] @ w_opt
        if out_eval is not None and eval_probs is not None:
            out_eval += (np.asarray(eval_probs, dtype=np.float64) @ w_opt) / len(folds)

    return out_oof, out_eval, np.mean(weights_list, axis=0)


def weighted_rank_average(
    oof_probs: np.ndarray,
    fold_ids: np.ndarray,
    weights: np.ndarray,
    eval_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute fold-wise percentile rank averaging using normalized weights."""
    p_oof = np.asarray(oof_probs, dtype=np.float64)
    f_arr = np.asarray(fold_ids, dtype=np.int32)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w /= max(w.sum(), 1e-12)

    rank_oof = np.zeros(len(p_oof), dtype=np.float64)
    for f in sorted(np.unique(f_arr).tolist()):
        va = f_arr == f
        cols = [stats.rankdata(p_oof[va, j]) / va.sum() for j in range(p_oof.shape[1])]
        rank_oof[va] = np.column_stack(cols) @ w

    rank_eval = None
    if eval_probs is not None:
        p_ev = np.asarray(eval_probs, dtype=np.float64)
        cols_e = [stats.rankdata(p_ev[:, j]) / len(p_ev) for j in range(p_ev.shape[1])]
        rank_eval = np.column_stack(cols_e) @ w

    return rank_oof, rank_eval
