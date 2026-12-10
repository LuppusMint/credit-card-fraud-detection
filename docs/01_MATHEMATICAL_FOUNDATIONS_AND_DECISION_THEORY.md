# Mathematical Foundations and Bayesian Decision Theory for Fraud Detection

## 1. Geometry of Precision-Recall vs. ROC Under Extreme Imbalance

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ denote a transaction dataset with binary label $Y \in \{0, 1\}$, base fraud prevalence $\pi = \mathbb{P}(Y = 1) \ll 1$, and continuous risk score $s(x) \in \mathbb{R}$. At decision threshold $t$, define:

$$\text{TPR}(t) = \text{Recall}(t) = \mathbb{P}(s(X) \ge t \mid Y = 1), \qquad \text{FPR}(t) = \mathbb{P}(s(X) \ge t \mid Y = 0).$$

The Receiver Operating Characteristic (ROC) curve plots $\text{TPR}(t)$ against $\text{FPR}(t)$ and is invariant to the class prior $\pi$. In card-issuing operations, however, the operational workload is governed by the **Positive Predictive Value (Precision)**:

$$\text{Precision}(t) = \frac{\pi \, \text{TPR}(t)}{\pi \, \text{TPR}(t) + (1 - \pi) \, \text{FPR}(t)} = \frac{1}{1 + \frac{1 - \pi}{\pi} \cdot \frac{\text{FPR}(t)}{\text{TPR}(t)}}.$$

When $\pi = 0.001728$ (1.73 fraudulent events per 1,000 transactions in the deduplicated ULB dataset), the odds multiplier $(1 - \pi)/\pi \approx 577.8$ amplifies even minuscule false-positive rates: achieving $\text{TPR} = 0.80$ with $\text{FPR} = 0.01$ yields $\text{ROC-AUC} \gg 0.95$, yet produces Precision $\approx \frac{0.80}{0.80 + 577.8 \times 0.01} \approx 12.16\%$ — meaning nearly 7 out of 8 analyst alerts are false alarms.

Consequently:
- **Track 1 (ULB European Cardholder Benchmark, $\pi \approx 0.167\%$–$0.173\%$)** optimizes **Area Under the Precision-Recall Curve (PR-AUC / Average Precision)** as its primary ranking metric, complemented by proper scoring rules (Log-Loss, Brier Score, Expected Calibration Error) and expected monetary savings in EUR.
- **Track 2 (Kaggle Playground Series S6E11, $\pi = 1.670\%$)** uses **ROC-AUC**, matching the official competition evaluation criterion across all 3,769 participating teams while verifying transfer via Log-Loss and PR-AUC.

---

## 2. Analytical Prior Recalibration Under Resampling and Cost Weighting

Let $S \in \{0, 1\}$ be an indicator of selection into a resampled training set with positive prevalence $\pi_s = \mathbb{P}(Y = 1 \mid S = 1) \neq \pi$ (for example, $\pi_s = 0.50$ under random undersampling, SMOTE, or balanced class weighting). Assuming conditional selection invariance among negatives and positives, Dal Pozzolo et al. (2015) apply Bayes' theorem to relate the model's biased posterior $p_s(x) = \mathbb{P}(Y = 1 \mid x, S = 1)$ to the true population posterior $p(x) = \mathbb{P}(Y = 1 \mid x)$:

$$\frac{p(x)}{1 - p(x)} = \underbrace{\frac{\pi / (1 - \pi)}{\pi_s / (1 - \pi_s)}}_{\beta} \cdot \frac{p_s(x)}{1 - p_s(x)},$$

which yields the closed-form analytical prior-shift map:

$$p(x) = \frac{\beta \, p_s(x)}{\beta \, p_s(x) + 1 - p_s(x)}, \qquad \beta = \frac{\pi(1 - \pi_s)}{\pi_s(1 - \pi)}.$$

In log-odds space, prior shift corresponds to a pure intercept translation:

$$\operatorname{logit} p(x) = \operatorname{logit} p_s(x) + \ln \beta.$$

Because $\ln \beta$ is monotonic, ranking metrics (`PR-AUC`, `ROC-AUC`) remain invariant while **expected probability calibration error (ECE)** and **Brier score** drop sharply whenever threshold $t$ or a cost-sensitive rule interprets outputs as true fraud probabilities.

---

## 3. Proper Scoring Rules and Post-Hoc Fold-Wise Calibration

For calibrated risk estimation, probabilities must minimize a strictly proper scoring rule:

$$\text{Log-Loss}(y, \hat{p}) = -\frac{1}{N}\sum_{i=1}^{N} \left[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\right], \qquad \text{Brier}(y, \hat{p}) = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2.$$

The Brier score admits the Sanders–Murphy decomposition into **Reliability** (calibration error), **Resolution**, and **Uncertainty** ($\pi(1 - \pi)$). Across uniform probability bins $\{B_m\}_{m=1}^{M}$ ($M = 15$), Expected Calibration Error is:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \bar{y}_{B_m} - \bar{p}_{B_m} \right|.$$

To guarantee zero out-of-fold leakage, post-hoc calibration (Platt logistic scaling $\hat{p}_i = \sigma(a \operatorname{logit} \tilde{p}_i + b)$, Temperature scaling $\sigma(\operatorname{logit}(\tilde{p}_i)/T + b)$, and Isotonic regression via Pool Adjacent Violators) is fit strictly on folds $\{j \neq k\}$ before transforming fold $k$, and averaged across folds only when predicting on the locked holdout.

---

## 4. Expected-Cost Bayesian Decision Theory (EUR)

A uniform decision threshold $p_i \ge 0.50$ ignores the heavy-tailed transaction-amount asymmetry ($A_i \in [0, 25\,691.16]$ EUR, with fraudulent mean EUR $123.87$ vs. median EUR $9.82$). Following Elkan (2001) and Bahnsen et al. (2013), assign transaction-dependent error costs:

- **False Positive ($Y_i = 0, \hat{y}_i = 1$):** manual analyst/3DS review friction plus expected customer churn proportional to ticket value:
  $$c_{\text{FP}}(A_i) = c_{\text{review}} + \gamma m \, A_i.$$
- **False Negative ($Y_i = 1, \hat{y}_i = 0$):** direct fraud principal loss plus administrative chargeback/reissue cost:
  $$c_{\text{FN}}(A_i) = \lambda A_i + c_{\text{cb}}.$$
- **True Positive ($Y_i = 1, \hat{y}_i = 1$):** blocked fraud pays only verification overhead $c_{\text{review}}$, saving $\lambda A_i + c_{\text{cb}} - c_{\text{review}}$.

Default European card-issuing parameters used for the benchmark are $c_{\text{review}} = \text{EUR } 5.00$, $c_{\text{cb}} = \text{EUR } 15.00$, $\lambda = 1.0$, and $\gamma m = 0.02$. Given calibrated posterior probability $p_i = \mathbb{P}(Y_i = 1 \mid x_i)$, flagging transaction $i$ reduces expected loss relative to passing it iff:

$$p_i \, c_{\text{review}} + (1 - p_i)\left(c_{\text{review}} + \gamma m A_i\right) \le p_i (\lambda A_i + c_{\text{cb}}) + 0,$$

which simplifies under $c_{\text{FN}}(A_i) = \lambda A_i + c_{\text{cb}}$ and $c_{\text{FP}}(A_i) = c_{\text{review}} + \gamma m A_i$ to the **transaction-specific Bayes decision threshold**:

$$\tau^*(A_i) = \frac{c_{\text{FP}}(A_i)}{c_{\text{FN}}(A_i) + c_{\text{FP}}(A_i)} = \frac{c_{\text{review}} + \gamma m A_i}{(\lambda + \gamma m) A_i + c_{\text{cb}} + c_{\text{review}}}.$$

Observe the strict economic monotonicity: for micro-transactions ($A_i \to 0$), $\tau^*(0) = \frac{5}{15 + 5} = 0.25$ avoids wasting EUR $5$ reviewing trivial sums unless risk exceeds $25\%$; for large purchases ($A_i = \text{EUR } 1\,000$), $\tau^*(1000) = \frac{25}{1035} \approx 2.42\%$, aggressively intercepting high-exposure events.

**Net Savings over Zero-Defense Baseline:**

$$\text{NetSavings} = \sum_{i : Y_i = 1} (\lambda A_i + c_{\text{cb}}) - \left[\sum_{i \in \text{TP}} c_{\text{review}} + \sum_{i \in \text{FP}} (c_{\text{review}} + \gamma m A_i) + \sum_{i \in \text{FN}} (\lambda A_i + c_{\text{cb}})\right].$$

---

## 5. Non-Parametric Statistical Inference

Model comparisons on held-out sets avoid uncalibrated asymptotic normality assumptions on imbalanced counts:
1. **Stratified Paired Bootstrap ($B = 2{,}000$):** Resamples positives ($n_1$) and negatives ($n_0$) independently with replacement to preserve exact class prevalence $\pi$, yielding empirical $95\%$ percentile CIs for PR-AUC, ROC-AUC, and pairwise metric differences $\Delta$.
2. **Paired DeLong Variance Estimator (Sun & Xu, 2014):** Computes exact structural placement components $V_{10}, V_{01}$ for two correlated predictors on the same cohort, forming two-sided normal $z$-statistics for $\text{AUC}_A - \text{AUC}_B$.
3. **Continuity-Corrected McNemar Test:** Evaluates discordant binary policy decisions ($n_{10}$ vs. $n_{01}$) on identical holdout transactions using $\chi^2 = \frac{(|n_{10} - n_{01}| - 1)^2}{n_{10} + n_{01}} \sim \chi^2_1$.
