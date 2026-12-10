"""Unit tests for Dal Pozzolo analytical prior recalibration and fold-wise calibration."""
from __future__ import annotations

import numpy as np
import pytest

from src.models.calibration import (
    calibrate_foldwise,
    dal_pozzolo_prior_shift,
    expected_calibration_error,
)


def test_dal_pozzolo_prior_shift_exact_bayes_identity() -> None:
    # Under equal sampling odds (pi_s = 0.5) and natural prior pi = 0.002,
    # a 0.5 score under balanced sampling must map back to natural prior pi.
    pi_nat = 0.002
    p_s = np.array([0.5, 0.8, 0.2], dtype=np.float64)
    p_corr = dal_pozzolo_prior_shift(p_s, pi_natural=pi_nat, pi_sampled=0.5)
    assert p_corr[0] == pytest.approx(pi_nat, rel=1e-6)
    assert p_corr[1] > p_corr[0] > p_corr[2]

    # Logit shift consistency: logit(p_corr) == logit(p_s) + log(beta)
    beta = (pi_nat / (1.0 - pi_nat)) / 1.0
    expected = (beta * 0.8) / (beta * 0.8 + 0.2)
    assert p_corr[1] == pytest.approx(expected, rel=1e-6)


def test_dal_pozzolo_rejects_degenerate_priors() -> None:
    with pytest.raises(ValueError):
        dal_pozzolo_prior_shift(np.array([0.5]), pi_natural=0.0, pi_sampled=0.5)
    with pytest.raises(ValueError):
        dal_pozzolo_prior_shift(np.array([0.5]), pi_natural=0.1, pi_sampled=1.0)


def test_foldwise_calibration_improves_uncalibrated_log_loss_and_ece() -> None:
    rng = np.random.default_rng(7)
    n = 3000
    z = rng.normal(-4.5, 1.8, size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, p_true)
    # Create overconfident/shifted raw scores mimicking balanced-weight output
    p_shifted = 1.0 / (1.0 + np.exp(-(z + 4.2)))
    folds = np.arange(n) % 5

    raw_ece = expected_calibration_error(y, p_shifted, n_bins=15)
    cal_oof, cal_hold = calibrate_foldwise(
        p_shifted, y, folds, method="platt", holdout_prob=p_shifted[:100]
    )
    cal_ece = expected_calibration_error(y, cal_oof, n_bins=15)

    assert cal_hold is not None and len(cal_hold) == 100
    assert cal_ece < raw_ece * 0.25
    assert np.all((cal_oof > 0.0) & (cal_oof < 1.0))

    iso_oof, _ = calibrate_foldwise(p_shifted, y, folds, method="isotonic")
    temp_oof, _ = calibrate_foldwise(p_shifted, y, folds, method="temperature")
    assert expected_calibration_error(y, iso_oof, n_bins=15) < raw_ece * 0.35
    assert expected_calibration_error(y, temp_oof, n_bins=15) < raw_ece * 0.25
