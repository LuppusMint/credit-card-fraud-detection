# Empirical Results, Cost Simulation, and Kaggle S6E11 Benchmark

## 1. Track 1 — ULB Chronological Benchmark (`283,726` Unique Transactions)

All models were trained and compared under identical frozen 5-fold chronological splits (`splits.json`, `223,839` selection rows spanning `0.00–39.97 h`) and evaluated once on the locked trailing holdout (`59,887` rows, `76` frauds, `EUR 8,395.22` fraud exposure, `39.97–48.00 h`).

### 1.1 Model Discrimination and Calibration Table

| Experiment ID | Family | OOF PR-AUC | OOF ROC-AUC | OOF Log-Loss | OOF ECE | Holdout PR-AUC | Holdout ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ulb-000-dummy` | Prior Dummy | `0.00143` | `0.38494` | `0.01311` | `0.00000` | `0.00127` | `0.50000` |
| `ulb-003-isolation_forest` | Isolation Forest | `0.18780` | `0.94149` | `0.00808` | `0.00046` | `0.06364` | `0.95083` |
| `ulb-001-logistic` | Logistic (`L2`) | `0.68307` | `0.95677` | `0.00490` | `0.00032` | `0.81534` | `0.97640` |
| `ulb-010-torch_mlp` | PyTorch ResNet/MLP | `0.72864` | `0.96530` | `0.00715` | `0.00266` | `0.81120` | `0.98513` |
| `ulb-002-random_forest` | Random Forest | `0.73222` | `0.96377` | `0.00354` | `0.00051` | `0.78719` | `0.97779` |
| `ulb-004-lgbm_base` | LightGBM (Base) | `0.64166` | `0.92911` | `0.01072` | `0.00096` | `0.80347` | `0.98042` |
| `ulb-008-catboost_base` | CatBoost (Base) | `0.76454` | `0.97426` | `0.00328` | `0.00032` | `0.80633` | `0.98767` |
| `ulb-009-catboost_optuna` | CatBoost (25 trials) | `0.76562` | `0.95136` | `0.01536` | `0.01221` | `0.80472` | `0.97002` |
| `ulb-007-xgb_optuna` | XGBoost (40 trials) | `0.80577` | `0.95626` | `0.00533` | `0.00257` | `0.80952` | `0.98304` |
| `ulb-l2-logit_stacker` | L2 Logit Stacker | `0.77182` | `0.96899` | `0.00323` | `0.00030` | `0.81371` | **`0.98966`** |
| `ulb-l2-simplex_blend` | L2 Simplex Blend | `0.75830` | `0.95454` | `0.00639` | `0.00379` | **`0.82081`** | `0.98435` |
| `ulb-l2-gbdt_logit_mean` | L2 GBDT Logit Mean | `0.81535` | `0.96367` | `0.00320` | `0.00049` | `0.81105` | `0.98833` |
| **`ulb-005-lgbm_optuna`** | LightGBM (40 trials) | `0.81549` | **`0.97705`** | `0.00303` | `0.00023` | `0.80327` | `0.98871` |
| **`ulb-final-calibrated`** | **LightGBM (Optuna) + Platt** | **`0.81573`** | `0.97532` | **`0.00303`** | **`0.00016`** | `0.80327` | `0.98871` |

On locked holdout `ulb-final-calibrated`, 2,000-resample stratified bootstrap 95% CIs establish:
- **Holdout PR-AUC:** `0.80327` (95% CI `[0.71616, 0.88159]`)
- **Holdout ROC-AUC:** `0.98871` (95% CI `[0.97819, 0.99624]`)
- **Paired DeLong ROC test vs. `LogisticRegression`:** $\Delta \text{AUC} = +0.01230$, $z = 2.137$, $p = 0.03258$.

---

## 2. Imbalance Strategy and Prior-Shift Calibration Outcomes

Evaluating `LogisticRegression` and `LightGBM` across 4 imbalance regimes on identical chronological folds confirms Dal Pozzolo et al. (2015):

- **LightGBM + Cost-Sensitive Weighting:** Uncalibrated outputs yield `PR-AUC = 0.7672`, `Brier = 0.00068`, `ECE = 0.00061`; fold-wise Platt calibration improves calibration error to **`ECE = 0.00026`** and `Brier = 0.00064`.
- **LightGBM + Random Undersampling:** Uncalibrated `F1@0.50` collapses to **`0.0973`** (`ECE = 0.03568`, `Brier = 0.02370`); analytical Bayes prior recalibration cuts ECE by **`91.6%`** (`0.03568 -> 0.00300`, `F1@0.50 -> 0.5161`), and fold-wise OOF Platt calibration reaches `ECE = 0.00048`, `F1@0.50 = 0.7322`.
- **LogisticRegression + SMOTE:** Uncalibrated `F1@0.50 = 0.1050` (`ECE = 0.05224`); Dal Pozzolo prior shift lifts `F1@0.50` to `0.7471` (`ECE = 0.00081`), and OOF Platt reaches `F1@0.50 = 0.8016` (`ECE = 0.00024`).

Across 5 chronological folds, LightGBM feature rankings stay highly consistent (`mean pairwise Spearman = 0.870`, `Top-10 Jaccard = 0.840`). Top out-of-sample holdout TreeSHAP drivers are `V14`, `V4`, `V12`, `V10`, `V17`, and `V26`.

---

## 3. Bayesian Cost Policy and Operational Alert Budget Evaluation (EUR)

Under European card-issuing parameters ($c_{\text{review}} = \text{EUR } 5.00$, $c_{\text{cb}} = \text{EUR } 15.00$, $\lambda = 1.0$, $\gamma m = 0.02$), zero defense loses `EUR 9,535.22` on the locked temporal holdout (`76` frauds totaling `EUR 8,395.22` + `EUR 1,140.00` chargeback overhead):

| Decision Policy | Alerts | TP / FP / FN | Recall | Precision | Fraud EUR Captured | Net Savings (EUR) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| Zero Defense | `0` | `0 / 0 / 76` | `0.0%` | `0.0%` | `EUR 0.00 (0.0%)` | `EUR 0.00` |
| Naive Fixed `p >= 0.50` | `57` | `54 / 3 / 22` | `71.1%` | `94.7%` | `EUR 4,472.16 (53.3%)` | `EUR 4,483.28` |
| OOF F1-Optimal (`p >= 0.49`) | `59` | `55 / 4 / 21` | `72.4%` | `93.2%` | `EUR 4,720.02 (56.2%)` | `EUR 4,736.13` |
| **Bayes Rule $\tau^*(A_i)$** | **`87`** | **`59 / 28 / 17`** | **`77.6%`** | **`67.8%`** | **`EUR 5,994.21 (71.4%)`** | **`EUR 5,658.45`** |
| OOF Global Savings (`p >= 0.06`) | `105` | `61 / 44 / 15` | `80.3%` | `58.1%` | `EUR 5,997.43 (71.4%)` | `EUR 5,787.78` |

Transaction-specific Bayesian thresholding captures **`+26.2%` higher net savings** (`+EUR 1,175.17`) than `p >= 0.50` while preserving a `0.047%` false-positive rate (`28 / 59,811` legitimate events; McNemar $p = 5.23 \times 10^{-4}$ vs. `0.50`, $p = 3.30 \times 10^{-4}$ vs. F1-optimal). Under strict analyst queue budgets, reviewing the Top `0.10%` highest-risk events (`60` alerts) captures `62.2%` of fraud EUR (`EUR 5,222.74`, Net Savings `EUR 5,049.87`), peaking at **`0.20%` alerts** (`120` alerts, `71.7%` EUR captured, Net Savings **`EUR 5,738.30`**).

---

## 4. Track 2 — Kaggle Playground Series S6E11 Progression and Verified LB

On `splits_cert.json` (`629,964` CV rows + `69,996` locked holdout rows) followed by full 5-fold refit (`699,960` rows, unlocked after `G8 = PASS`):

| Stage / Experiment | Cert OOF ROC-AUC | Cert OOF Log-Loss | Cert Holdout ROC-AUC | Full5 OOF ROC-AUC |
| :--- | ---: | ---: | ---: | ---: |
| `s6-000-lgbm_raw` (24 raw features) | `0.946460` | `0.04587` | `0.941726` | — |
| `s6-001-lgbm_row_fe` (64 row features) | `0.945178` | `0.04617` | `0.940492` | — |
| `s6-002-lgbm_full_fe` (126 FE + OOF TE + group stats) | `0.947302` | `0.04543` | `0.942404` | — |
| `s6-007-hgb` (`HistGradientBoosting`) | `0.945975` | `0.04589` | `0.941401` | `0.945489` |
| `s6-008-torch_resnet` (PyTorch Entity Embeddings) | `0.946879` | `0.04608` | `0.941023` | `0.946490` |
| `s6-009-logistic` (`L2` on engineered numeric keys) | `0.947729` | `0.04517` | `0.940854` | `0.947146` |
| `s6-004-lgbm_extratrees` (Randomized split LGBM) | `0.948664` | `0.04497` | `0.942287` | `0.948034` |
| `s6-006-catboost_optuna` (25 Optuna trials) | `0.948771` | `0.04482` | `0.942206` | `0.948311` |
| `s6-003-lgbm_optuna` (50 Optuna trials) | `0.948938` | `0.04481` | **`0.943608`** | `0.948250` |
| **`s6-005-xgb_optuna`** (40 Optuna trials, best single) | `0.949195` | `0.04483` | `0.943384` | `0.948733` |
| `s6-l2-logit_stacker` (OOF Logits Logistic Meta-Learner) | `0.949647` | **`0.04453`** | `0.943240` | `0.949092` |
| **`s6-l2-weighted_rank`** (**7-Model Rank-Average Winner**) | **`0.949690`** | `— (rank)` | `0.943306` | **`0.949137`** |

### Verified Kaggle Leaderboard Results (`3,769` Teams)

| Submission | Description | Public LB (Rank) | Private LB (Rank) | Net Private Climb |
| :--- | :--- | :---: | :---: | :---: |
| `sub1_lgbm_raw.csv` (`#59460138`) | Raw 24-feature LightGBM baseline | `0.94719` (`2,462 / 3,769`, Top `65.3%`) | `0.94329` (`2,626 / 3,769`, Top `69.7%`) | Baseline |
| `sub2_best_single_full5.csv` (`#59636830`) | `XGBoost Optuna + FE` (Full5) | `0.94854` (`2,012 / 3,769`, Top `53.4%`) | `0.94585` (`1,842 / 3,769`, Top `48.9%`) | `+784` places |
| **`sub3_final_ensemble_full5.csv` (`#59636831`)** | **7-Model L2 Weighted Rank (Full5)** | **`0.94889` (`1,966 / 3,769`, Top `52.2%`)** | **`0.94601` (`1,818 / 3,769`, Top `48.2%`)** | **`+808` places (`+0.00272` AUC)** |

Notice exact CV-to-Private-LB generalization transfer: a `+0.00268` Full5 OOF improvement (`0.94646` -> `0.94914`) produced an almost identical **`+0.00272` Private LB gain** (`0.94329` -> `0.94601`), climbing `+148` positions from Public to Private ranking while shakeup eroded overfit Public-LB blends (Public median `0.94956` dropped to Private median `0.94565`; Private `#1 = 0.95019`, Top 25% = `0.94828`).
