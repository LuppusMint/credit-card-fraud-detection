# Data Forensics, Temporal Validation, and Leakage Auditing

## 1. Track 1 — ULB European Cardholder Dataset Audit (`mlg-ulb/creditcardfraud`)

Exact SQL aggregation with DuckDB (`1 GB` bounded memory limit, 4 threads, ZSTD Parquet persistence) uncovered two critical structural defects that invalidate standard random train/test evaluations on the ULB dataset:

| Audit Dimension | Raw ULB (`creditcard.csv`) | Deduplicated ULB | Difference / Impact |
| :--- | ---: | ---: | :--- |
| Total Transactions | `284,807` | `283,726` | **`1,081`** exact duplicates removed |
| Fraudulent Transactions (`Class = 1`) | `492` | `473` | **`19`** duplicate fraud records removed |
| Fraud Prevalence ($\pi$) | `0.17275%` | `0.16671%` | `-0.00604 pp` |
| Total Transaction Volume (EUR) | `25,162,590.01` | `25,102,001.68` | `-60,588.33` duplicated EUR |
| Total Fraud Exposure (EUR) | `60,127.97` | `58,591.39` | `-1,536.58` duplicated fraud EUR |
| Fraud Ticket Mean / Median (EUR) | `122.21 / 9.25` | `123.87 / 9.82` | Right-skewed exposure (`max = 25,691.16`) |

### 1.1 Quantified Leakage Inflation Across Split Regimes

Under naive `train_test_split(..., stratify=y)`, exact duplicates and same-burst compromised card events cross freely between training and test partitions. Measuring identical 80/20 models across three controlled regimes demonstrates the distortion:

| Split Regime | LightGBM PR-AUC | XGBoost PR-AUC | Random Forest PR-AUC |
| :--- | ---: | ---: | ---: |
| `raw_random_80_20` (Duplicate + Future Burst Leak) | `0.5697` | **`0.8742`** | **`0.8661`** |
| `dedup_random_80_20` (Exact Duplicates Removed; Future Leak Remains) | `0.6533` | `0.8330` | `0.7931` |
| `dedup_temporal_80_20` (Strict Future Holdout, 0 Overlap) | `0.7427` | `0.7963` | `0.7899` |

Two lessons follow directly:
1. Removing exact duplicates drops inflated Random Forest PR-AUC from `0.8661` to `0.7931` (`-0.0730`), proving that memorized repeated vectors account for most of the apparent gain under random splits.
2. Enforcing a chronological boundary (`Time <= 40.35 h` vs. `40.35–48.00 h`) exposes real temporal non-stationarity: Day 1–2 selection prevalence varies between `0.1028%` and `0.3150%` across chronological folds, dropping to `0.1269%` on the locked trailing holdout (`59,887` rows, `76` frauds, `EUR 8,395.22` exposure) with **zero** cross-boundary duplicate overlap.

### 1.2 Frozen Chronological Partitions and Causal Feature Ablation

Selection experiments run on `223,839` deduplicated transactions partitioned into 5 contiguous chronological blocks (`44,768` rows each; `44,767` in fold 4), keeping the final `59,887` rows (`~39.97–48.00 h`) strictly locked until G8 certification:

- **Causal Features (`src/features/ulb_features.py`):** Log/cent/roundness amount indicators, 24-hour cyclical phase (`sin_24h`, `cos_24h`, `hour_mod24`), row PCA anomaly geometry (`v_l2_norm`, `v_top_fraud_l2`, `v_max_abs`, `v_min_val`, `v_std_row`, `v_neg_count`), fold-safe regularized Mahalanobis distance to the legitimate fold-train centroid (`maha_legit_log`), and **strictly backward-looking** rolling velocity/amount windows over `60 s`, `600 s`, and `3,600 s` (`t' <= t`, via `np.searchsorted`).
- **Temporal Drift Collapse Discovery:** Controlled 5-fold chronological ablation on LightGBM established:
  - Raw 30 features (including monotonic `Time`): OOF PR-AUC = `0.54630`
  - Causal FE **with monotonic `Time` kept**: OOF PR-AUC = **`0.27238`** (severe collapse because tree splits memorize training timestamp ranges that never recur in later blocks)
  - Causal FE **with monotonic `Time` dropped**: OOF PR-AUC = **`0.74424`** (**`+0.19794`** gain over raw features).

---

## 2. Track 2 — Kaggle Playground Series S6E11 Forensic Audit

The Kaggle `playground-series-s6e11` (*Predicting Credit Card Fraud*) dataset represents 2026-era digital payment telemetry with 24 interpretable features (`id`, 13 numeric/discrete variables, 5 native categoricals, and 6 boolean behavioral risk flags):

- **Dimensions & Integrity:** `n_train = 699,960` (`id` in `[0, 699959]`, `11,689` frauds, $\pi = 1.66995\%$), `n_test = 299,984` (`id` in `[699960, 999943]`), zero nulls, zero exact duplicates in train or test, and `id`-target Pearson correlation `-0.000644`.
- **Adversarial Validation (5-fold LightGBM `train` vs. `test`):** **`ROC-AUC = 0.50097`** — confirming exact covariate exchangeability between training and test splits with no temporal drift.
- **High-Leverage Signal Structure:**
  - Unsupervised categorical/boolean separation: `ip_country_mismatch = True` raises fraud incidence to `16.50%` (vs. `1.43%`), `is_ai_generated_scam_attempt = True` to `15.22%`, `billing_shipping_mismatch = True` to `12.99%`, `is_foreign_transaction = True` to `12.57%`, `Auth = No Authentication` to `6.45%` (vs. `Biometric = 0.50%`), and `Gift Cards / Crypto Exchange` to `7.30% / 6.53%`.
  - Discrete numerical overlap: Test-in-train value overlap is `99.0%` on `merchant_risk_score`, `98.8%` on `velocity_score`, `97.6%` on `distance_from_home_km`, `96.3%` on `hours_since_last_txn`, and `86.6%` on `amount_usd`, while amount cent residues (`0..99`) span a `2.4x` empirical fraud-rate gradient (`1.03%` to `2.49%`).
- **Dual Split Isolation Protocol:**
  1. `splits_cert.json`: `StratifiedKFold(5, seed=42)` on `90%` selection (`629,964` rows) + locked `10%` G8 holdout (`69,996` rows, `1,169` positives).
  2. `splits_full5.json`: `StratifiedKFold(5, seed=42)` across all `699,960` rows, unlocked **strictly after** G8 holdout certification passes on `splits_cert.json`.
- **Zero-Leakage Statistical Encodings (`src/features/s6e11_features.py`):** All target encodings (`te_*`) are cross-fitted via an internal 5-fold stratified loop strictly inside each outer training fold (`smoothing = 15.0` on granular numeric/bitmask keys, `20.0` on 2-way/3-way behavioral regimes), paired with train-only frequency encodings and category-grouped amount/velocity/risk Z-scores.
