"""Unit tests for statistical inference (DeLong, McNemar, bootstrap) and L2 ensembles."""
from __future__ import annotations

import numpy as np
import pytest

from src.decision.evaluation import delong_paired_test, mcnemar_test, stratified_bootstrap_ci
from src.models.ensemble import logit_stacker_foldwise, verify_oof_alignment, weighted_rank_average


def test_delong_detects_stronger_ranking_model() -> None:
    rng = np.random.default_rng(11)
    y = np.array([1] * 80 + [0] * 420, dtype=np.int32)
    strong = np.where(y == 1, rng.uniform(0.6, 0.95, len(y)), rng.uniform(0.05, 0.45, len(y)))
    weak = np.where(y == 1, rng.uniform(0.35, 0.75, len(y)), rng.uniform(0.2, 0.65, len(y)))

    dl = delong_paired_test(y, strong, weak)
    assert dl["auc_a"] > dl["auc_b"]
    assert dl["diff"] > 0.15
    assert dl["z_stat"] > 3.0
    assert dl["p_value"] < 0.01

    boot = stratified_bootstrap_ci(y, strong, weak, n_boot=200, seed=42)
    assert boot["diff_pr_auc_ci95"][0] > 0.0
    assert boot["diff_roc_auc_ci95"][0] > 0.0


def test_mcnemar_symmetry() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    a = np.array([1, 1, 0, 0, 1, 1])
    b = np.array([0, 0, 0, 0, 1, 0])
    res = mcnemar_test(y, a, b)
    assert res["b_only_a_correct"] == 2
    assert res["c_only_b_correct"] == 1
    assert 0.0 <= float(res["p_value"]) <= 1.0


def test_l2_stacker_and_oof_alignment_guard() -> None:
    ids = np.arange(100)
    folds = np.arange(100) % 5
    verify_oof_alignment([ids, ids], [folds, folds])
    with pytest.raises(ValueError, match="ID alignment"):
        verify_oof_alignment([ids, ids[::-1]], [folds, folds])

    rng = np.random.default_rng(9)
    y = (rng.uniform(size=200) < 0.15).astype(np.int32)
    f = np.arange(200) % 5
    oof_mat = np.column_stack([
        np.clip(0.6 * y + rng.normal(0.2, 0.15, 200), 0.01, 0.99),
        np.clip(0.5 * y + rng.normal(0.25, 0.18, 200), 0.01, 0.99),
    ])
    stack_oof, stack_ev, coefs = logit_stacker_foldwise(oof_mat, y, f, eval_probs=oof_mat[:20])
    rank_oof, rank_ev = weighted_rank_average(oof_mat, f, np.maximum(coefs, 0.0), eval_probs=oof_mat[:20])
    assert len(stack_oof) == 200 and stack_ev is not None and len(stack_ev) == 20
    assert len(rank_oof) == 200 and rank_ev is not None and np.all((rank_oof > 0) & (rank_oof <= 1))
