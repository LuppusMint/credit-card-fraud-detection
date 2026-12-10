"""Schema and accounting verification tests over committed benchmark outputs and site payloads."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.s6e11_loader import validate_submission_frame
from src.decision.cost_matrix import FraudCostParameters, bayes_optimal_threshold, evaluate_cost_policy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_finite_json(obj) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_finite_json(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite_json(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj)


def test_verified_summary_and_site_json_integrity() -> None:
    summary_path = REPO_ROOT / "reports" / "metrics" / "verified_summary.json"
    site_summary_path = REPO_ROOT / "site" / "data" / "summary.json"
    sim_path = REPO_ROOT / "site" / "data" / "sim_payload.json"
    curves_path = REPO_ROOT / "site" / "data" / "curves.json"

    for p in (summary_path, site_summary_path, sim_path, curves_path):
        assert p.is_file(), f"Missing exported artifact: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        _assert_finite_json(data)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ulb = summary["track1_ulb"]
    s6 = summary["track2_s6e11"]

    assert ulb["raw_rows"] == 284807
    assert ulb["dedup_rows"] == 283726
    assert ulb["exact_duplicates_removed"] == 1081
    assert ulb["g8_certification"]["status"] == "PASS"

    assert s6["n_train"] == 699960
    assert s6["n_test"] == 299984
    assert s6["g8_certification"]["status"] == "PASS"
    assert s6["kaggle_lb"]["total_teams"] == 3769


def test_sim_payload_matches_reported_bayes_net_savings() -> None:
    summary = json.loads((REPO_ROOT / "reports" / "metrics" / "verified_summary.json").read_text(encoding="utf-8"))
    sim = json.loads((REPO_ROOT / "site" / "data" / "sim_payload.json").read_text(encoding="utf-8"))

    p = np.asarray(sim["p"], dtype=np.float64)
    amt = np.asarray(sim["amt"], dtype=np.float64)
    y = np.asarray(sim["y"], dtype=np.int32)

    assert len(p) + sim["tail_legit_count"] == sim["n_holdout"]
    assert int(y.sum()) == sim["holdout_fraud_count"]

    cost = FraudCostParameters()
    tau = bayes_optimal_threshold(amt, cost)
    res = evaluate_cost_policy(y, amt, p >= tau, cost)
    reported = summary["track1_ulb"]["holdout_policies"]["bayes_amount_tau_star"]
    assert res["tp"] == reported["tp"]
    assert res["fp"] == reported["fp"]
    assert res["net_savings_eur"] == reported["net_savings_eur"]


def test_s6e11_submission_validator_and_tracked_csvs() -> None:
    for csv_name in ("ulb_model_benchmark.csv", "ulb_policy_comparison.csv", "s6e11_ablation_ladder.csv"):
        df = pd.read_csv(REPO_ROOT / "reports" / "metrics" / csv_name)
        assert not df.empty

    good = pd.DataFrame({"id": [10, 11, 12], "is_fraud": [0.01, 0.5, 0.99]})
    assert validate_submission_frame(good, [10, 11, 12]) == []
    bad = pd.DataFrame({"id": [10, 12, 11], "is_fraud": [0.01, 1.2, 0.5]})
    errs = validate_submission_frame(bad, [10, 11, 12])
    assert len(errs) == 2
