"""Probability calibration and Dal Pozzolo analytical Bayes prior recalibration."""
from __future__ import annotations

import numpy as np
from scipy import optimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def dal_pozzolo_prior_shift(
    p_sampled: np.ndarray,
    pi_natural: float,
    pi_sampled: float,
    *,
    eps: float = 1e-7,
) -> np.ndarray:
    """Apply exact Bayes-rule prior shift correction (Dal Pozzolo et al., 2015).

    Given posterior probabilities p_s estimated under a resampled prior pi_s,
    recover the natural-prior posterior p = (beta * p_s) / (beta * p_s + 1 - p_s),
    where beta = (pi_nat / (1 - pi_nat)) / (pi_s / (1 - pi_s)).
    """
    if not 0.0 < pi_natural < 1.0 or not 0.0 < pi_sampled < 1.0:
        raise ValueError("Both pi_natural and pi_sampled must lie strictly inside (0, 1).")
    p_s = np.clip(np.asarray(p_sampled, dtype=np.float64), eps, 1.0 - eps)
    beta = (pi_natural / (1.0 - pi_natural)) / (pi_sampled / (1.0 - pi_sampled))
    return np.clip((beta * p_s) / (beta * p_s + (1.0 - p_s)), eps, 1.0 - eps)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 15,
    eps: float = 1e-7,
) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(yt)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (yp >= lo) & (yp < hi if b < n_bins - 1 else yp <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def reliability_diagram_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Return populated reliability curve bin statistics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (yp >= lo) & (yp < hi if b < n_bins - 1 else yp <= hi)
        if mask.any():
            out.append({
                "bin_mid": float(0.5 * (lo + hi)),
                "mean_pred": float(yp[mask].mean()),
                "frac_pos": float(yt[mask].mean()),
                "count": int(mask.sum()),
            })
    return out


def calibrate_foldwise(
    oof_prob: np.ndarray,
    y_true: np.ndarray,
    fold_ids: np.ndarray,
    *,
    method: str = "platt",
    holdout_prob: np.ndarray | None = None,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit post-hoc probability calibration strictly out-of-fold."""
    p = np.clip(np.asarray(oof_prob, dtype=np.float64), eps, 1.0 - eps)
    y_arr = np.asarray(y_true, dtype=np.int32)
    f_arr = np.asarray(fold_ids, dtype=np.int32)
    folds = sorted(np.unique(f_arr).tolist())

    cal_oof = np.zeros_like(p)
    hp = np.clip(np.asarray(holdout_prob, dtype=np.float64), eps, 1.0 - eps) if holdout_prob is not None else None
    cal_hold = np.zeros(len(hp), dtype=np.float64) if hp is not None else None

    for f in folds:
        va = f_arr == f
        tr = ~va
        if method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(p[tr], y_arr[tr])
            cal_oof[va] = np.clip(iso.predict(p[va]), eps, 1.0 - eps)
            if cal_hold is not None and hp is not None:
                cal_hold += np.clip(iso.predict(hp), eps, 1.0 - eps) / len(folds)
        elif method == "platt":
            logits_tr = np.log(p[tr] / (1.0 - p[tr])).reshape(-1, 1)
            logits_va = np.log(p[va] / (1.0 - p[va])).reshape(-1, 1)
            lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
            lr.fit(logits_tr, y_arr[tr])
            cal_oof[va] = np.clip(lr.predict_proba(logits_va)[:, 1], eps, 1.0 - eps)
            if cal_hold is not None and hp is not None:
                logits_h = np.log(hp / (1.0 - hp)).reshape(-1, 1)
                cal_hold += np.clip(lr.predict_proba(logits_h)[:, 1], eps, 1.0 - eps) / len(folds)
        elif method == "temperature":
            logits_tr = np.log(p[tr] / (1.0 - p[tr]))
            logits_va = np.log(p[va] / (1.0 - p[va]))
            yt_tr = y_arr[tr]

            def _nll(params: np.ndarray) -> float:
                temp = max(float(params[0]), 0.05)
                bias = float(params[1])
                z = np.clip(logits_tr / temp + bias, -30.0, 30.0)
                q = 1.0 / (1.0 + np.exp(-z))
                return float(log_loss(yt_tr, q, labels=[0, 1]))

            opt = optimize.minimize(_nll, x0=[1.0, 0.0], method="Nelder-Mead")
            t_hat = max(float(opt.x[0]), 0.05)
            b_hat = float(opt.x[1])
            z_va = np.clip(logits_va / t_hat + b_hat, -30.0, 30.0)
            cal_oof[va] = np.clip(1.0 / (1.0 + np.exp(-z_va)), eps, 1.0 - eps)
            if cal_hold is not None and hp is not None:
                logits_h = np.log(hp / (1.0 - hp))
                z_h = np.clip(logits_h / t_hat + b_hat, -30.0, 30.0)
                cal_hold += np.clip(1.0 / (1.0 + np.exp(-z_h)), eps, 1.0 - eps) / len(folds)
        else:
            raise ValueError(f"Unsupported calibration method: {method}")

    return cal_oof, cal_hold
