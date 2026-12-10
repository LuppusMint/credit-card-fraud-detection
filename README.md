# Quantitative Credit Card Fraud Detection: Temporal Auditing, Prior Calibration, Bayesian Cost Decisions, and Kaggle S6E11 Ensembling

**Interactive Financial Risk & Threshold Simulator (GitHub Pages):** https://luppusmint.github.io/credit-card-fraud-detection/

---

## Executive Overview

Standard fraud classification benchmarks frequently suffer from three compounding methodological failures: evaluating on duplicated records under random train/test splits, interpreting resampled or cost-weighted scores as calibrated probabilities, and thresholding predictions at $p = 0.50$ regardless of monetary exposure asymmetry.

This repository addresses those failures across two complementary empirical tracks executed on bounded CPU hardware (`DuckDB` + `ZSTD Parquet`, native `float32` / categorical representations, frozen cross-validation splits, and strict out-of-fold certification):

1. **Track 1 — European Cardholder Financial Benchmark (`ULB`, `284,807` raw -> `283,726` unique transactions):** Forensically removes `1,081` exact duplicates (including `19` duplicate frauds), enforces strict chronological validation (`0.00–39.97 h` selection vs. `39.97–48.00 h` locked holdout), applies analytical Dal Pozzolo prior recalibration and fold-wise Platt scaling, and optimizes transaction-specific Bayesian decision thresholds $\tau^*(A_i)$ in EUR.
2. **Track 2 — Kaggle Playground Series S6E11 (`699,960` train / `299,984` test, `3,769` teams):** Designs leak-free granular domain decompositions, 6-bit risk regime masks, and cross-fitted out-of-fold smoothed target encodings combined across seven diverse model families (`LightGBM`, `LightGBM ExtraTrees`, `XGBoost`, `CatBoost`, `HistGradientBoosting`, `PyTorch Tabular ResNet`, and `Logistic Regression`) via fold-wise Level-2 weighted rank averaging.

---

## Key Verified Findings

| Track / Metric | Baseline | Final Certified System | Verified Delta / Impact |
| :--- | :--- | :--- | :--- |
| **ULB Leakage & Time-Drift Audit** | Raw 30 features (`0.54630` PR-AUC); Causal FE + monotonic `Time` (`0.27238`) | Causal FE without raw `Time` (`0.74424`) -> Optuna LightGBM + Platt (`0.81573` OOF PR-AUC) | **`+0.26943` PR-AUC** over raw chronological baseline |
| **ULB Holdout Discrimination & Calibration** | `LogisticRegression`: `0.97640` ROC-AUC | **`LightGBM (Optuna) + Platt`**: `0.80327` PR-AUC, `0.98871` ROC-AUC, **`0.00016` OOF ECE** | Paired DeLong $p = 0.0326$ vs. Logistic |
| **ULB Financial Decision Policy (EUR)** | Naive `p >= 0.50`: `EUR 4,483.28` (`53.3%` EUR captured) | **Bayes Rule $\tau^*(A_i)$**: **`EUR 5,658.45`** (`71.4%` EUR captured, `28` FP / `59,811` legit) | **`+26.2%` (`+EUR 1,175.17`)** Net Savings; McNemar $p = 5.23 \times 10^{-4}$ |
| **Kaggle S6E11 Competition (3,769 Teams)** | Raw LightGBM (`sub1`): `0.94646` CV / `0.94329` Private LB (`2,626 / 3,769`) | **7-Model L2 Rank Ensemble (`sub3`)**: `0.94969` Cert CV / `0.94914` Full5 / **`0.94601` Private LB** | **`+808` Private LB ranks** (`1,818 / 3,769`, Top `48.2%`, `101.5%` CV-to-LB transfer) |

---

## Visual Synthesis

### 1. Leakage Diagnostics, Probability Calibration, and Expected-Cost Decisions (Track 1)

![ULB Leakage and Temporal Drift](reports/figures/01_ulb_leakage_and_temporal_drift.png)

![Calibration and Dal Pozzolo Prior Shift](reports/figures/02_calibration_and_prior_shift.png)

![Bayesian Cost Policy and Alert Budget](reports/figures/04_bayesian_cost_policy_and_alert_budget.png)

### 2. Dual-Track TreeSHAP Drivers and Verified Kaggle S6E11 Private LB Climb (Track 2)

![Dual-Track SHAP Attribution](reports/figures/05_shap_interpretability_dual_track.png)

![Kaggle S6E11 Ablation Ladder and Private Leaderboard](reports/figures/06_kaggle_s6e11_ablation_and_lb_rank.png)

---

## Repository Architecture

```text
.
├── docs/
│   ├── 01_MATHEMATICAL_FOUNDATIONS_AND_DECISION_THEORY.md
│   ├── 02_DATA_AUDIT_TEMPORAL_VALIDATION_AND_LEAKAGE.md
│   └── 03_EMPIRICAL_RESULTS_COST_SIMULATION_AND_KAGGLE_BENCHMARK.md
├── notebooks/
│   ├── 01_ulb_forensic_audit_and_leakage_quantification.ipynb
│   ├── 02_calibration_bayesian_cost_decision_and_shap.ipynb
│   └── 03_kaggle_s6e11_feature_engineering_stacking_and_lb.ipynb
├── reports/
│   ├── figures/                  # 6 publication-grade 300-DPI PNG diagnostics
│   └── metrics/                  # Verified CSV tables and strict JSON summaries
├── scripts/
│   ├── build_portfolio_outputs.py
│   ├── run_s6e11_pipeline.py
│   └── run_ulb_benchmark.py
├── site/                         # Static interactive Risk & Cost Simulator (GitHub Pages)
├── src/
│   ├── core/duckdb_helper.py     # Bounded DuckDB (2 GB, 4 threads, ZSTD Parquet)
│   ├── data/                     # ULB deduplicator/temporal splitter & S6E11 validators
│   ├── decision/                 # EUR cost matrix, tau*(A_i), DeLong, McNemar, bootstrap
│   ├── features/                 # Causal ULB rolling windows & cross-fitted S6E11 encoders
│   ├── models/                   # Dal Pozzolo shift, OOF calibration, L2 stackers
│   └── reporting/                # 300-DPI figure suite & strict RFC-8259 JSON exporter
└── tests/                        # Unit & accounting consistency suite (pytest)
```

---

## Reproducibility (`uv` + Python 3.12)

```bash
# 1. Create isolated Python 3.12 environment and verify static checks & unit tests
uv venv --python 3.12 --clear .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/ruff check src scripts tests
.venv/bin/pytest -q

# 2. Run Track 1 (requires local ULB creditcard.csv placed at data/raw/creditcard.csv)
PYTHONPATH=. .venv/bin/python scripts/run_ulb_benchmark.py --data data/raw/creditcard.csv

# 3. Run Track 2 (requires Kaggle playground-series-s6e11 train/test CSV or Parquet)
PYTHONPATH=. .venv/bin/python scripts/run_s6e11_pipeline.py --train path/to/train.parquet --test path/to/test.parquet
```

---

## Technical Documentation & Attribution

- **Mathematical Derivations:** [01_MATHEMATICAL_FOUNDATIONS_AND_DECISION_THEORY.md](docs/01_MATHEMATICAL_FOUNDATIONS_AND_DECISION_THEORY.md)
- **Data Audit & Leakage Forensics:** [02_DATA_AUDIT_TEMPORAL_VALIDATION_AND_LEAKAGE.md](docs/02_DATA_AUDIT_TEMPORAL_VALIDATION_AND_LEAKAGE.md)
- **Empirical Tables & Kaggle Benchmark:** [03_EMPIRICAL_RESULTS_COST_SIMULATION_AND_KAGGLE_BENCHMARK.md](docs/03_EMPIRICAL_RESULTS_COST_SIMULATION_AND_KAGGLE_BENCHMARK.md)

**Data Sources:**
- Machine Learning Group — ULB, *Credit Card Fraud Detection* (`mlg-ulb/creditcardfraud`, European cardholder transactions, September 2013).
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE SSCI / CIDM.
- Kaggle Playground Series — Season 6, Episode 11: *Predicting Credit Card Fraud* (`playground-series-s6e11`).
