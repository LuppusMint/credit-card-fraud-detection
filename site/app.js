(() => {
  "use strict";

  const PALETTE = {
    navy: "#1e3a5f",
    teal: "#0f766e",
    amber: "#b45309",
    crimson: "#b91c1c",
    slate: "#475569",
    muted: "#94a3b8",
  };

  let SUMMARY = null;
  let SIM = null;
  let CURVES = null;

  function setupTabs() {
    const tablist = document.querySelector('[role="tablist"]');
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = tabs.map((t) => document.querySelector(`[aria-labelledby="${t.id}"]`));

    function activate(tab, moveFocus = false) {
      tabs.forEach((t, i) => {
        const active = t === tab;
        t.setAttribute("aria-selected", String(active));
        t.tabIndex = active ? 0 : -1;
        panels[i].hidden = !active;
        if (active) {
          panels[i].setAttribute("tabindex", "0");
        } else {
          panels[i].removeAttribute("tabindex");
        }
      });
      if (moveFocus) {
        tab.focus();
      }
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
      window.requestAnimationFrame(() => {
        if (window.Plotly) {
          panels.forEach((p) => {
            if (!p.hidden) {
              p.querySelectorAll(".chart-box").forEach((el) => {
                if (el.data) Plotly.Plots.resize(el);
              });
            }
          });
        }
      });
    }

    tabs.forEach((t, idx) => {
      t.addEventListener("click", () => activate(t));
      t.addEventListener("keydown", (e) => {
        let next = null;
        if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
        else if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
        else if (e.key === "Home") next = tabs[0];
        else if (e.key === "End") next = tabs[tabs.length - 1];
        if (next) {
          e.preventDefault();
          activate(next, true);
        }
      });
    });
  }

  function renderMath() {
    const el = document.getElementById("math-bayes-tau");
    if (el && window.katex) {
      window.katex.render(
        "\\tau^*(A_i) = \\frac{c_{\\text{FP}}(A_i)}{c_{\\text{FN}}(A_i) + c_{\\text{FP}}(A_i)} = \\frac{c_{\\text{review}} + \\gamma m A_i}{(\\lambda + \\gamma m) A_i + c_{\\text{cb}} + c_{\\text{review}}}",
        el,
        { displayMode: true, throwOnError: false }
      );
    }
  }

  function formatEUR(val) {
    return `EUR ${Number(val).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function renderOverview() {
    const ulb = SUMMARY.track1_ulb;
    const s6 = SUMMARY.track2_s6e11;
    const winCal = ulb.g8_certification.holdout_calibrated_metrics;
    const bayes = ulb.holdout_policies.bayes_amount_tau_star;
    const sub3 = s6.kaggle_lb.submissions.find((s) => s.file === "sub3_final_ensemble_full5.csv");

    document.getElementById("kpi-ulb-pr").textContent = winCal.pr_auc.toFixed(4);
    document.getElementById("kpi-ulb-sav").textContent = formatEUR(bayes.net_savings_eur);
    document.getElementById("kpi-ulb-ece").textContent = ulb.calibration_comparison.platt.ece.toFixed(5);
    document.getElementById("kpi-s6-priv").textContent = sub3.private_score.toFixed(5);
    document.getElementById("kpi-s6-rank").textContent = `Rank ${sub3.private_rank.toLocaleString()} / ${sub3.private_total.toLocaleString()} (+808 vs. baseline)`;

    const tbody = document.getElementById("tbody-ulb-models");
    const sorted = [...ulb.model_benchmark].sort((a, b) => b.oof_pr_auc - a.oof_pr_auc);
    tbody.innerHTML = sorted
      .map((r) => {
        const hi = r.experiment_id === "ulb-final-calibrated" ? ' class="row-highlight"' : "";
        return `<tr${hi}>
          <th scope="row">${r.experiment_id}</th>
          <td>${r.model_family}</td>
          <td class="num">${r.oof_pr_auc.toFixed(5)}</td>
          <td class="num">${r.oof_ece.toFixed(5)}</td>
          <td class="num">${r.holdout_pr_auc.toFixed(5)}</td>
          <td class="num">${r.holdout_roc_auc.toFixed(5)}</td>
        </tr>`;
      })
      .join("");

    const st = ulb.statistical_tests;
    const statItems = [
      `<strong>Holdout PR-AUC 95% CI:</strong> [${st.holdout_final_bootstrap.pr_auc_ci95[0].toFixed(4)}, ${st.holdout_final_bootstrap.pr_auc_ci95[1].toFixed(4)}] (2,000 stratified bootstrap resamples).`,
      `<strong>Holdout ROC-AUC 95% CI:</strong> [${st.holdout_final_bootstrap.roc_auc_ci95[0].toFixed(4)}, ${st.holdout_final_bootstrap.roc_auc_ci95[1].toFixed(4)}].`,
      `<strong>Paired DeLong vs. Logistic:</strong> delta AUC = +${st.delong_final_vs_logistic.diff.toFixed(5)} (z = ${st.delong_final_vs_logistic.z_stat.toFixed(2)}, p = ${st.delong_final_vs_logistic.p_value.toFixed(4)}).`,
      `<strong>McNemar (Bayes vs. Naive 0.50):</strong> chi2 = ${st.mcnemar_bayes_vs_naive050.chi2.toFixed(2)}, p = ${st.mcnemar_bayes_vs_naive050.p_value.toExponential(2)}.`,
      `<strong>Cross-Fold Rank Stability:</strong> Spearman = ${ulb.feature_stability.mean_pairwise_spearman.toFixed(3)}, Top-10 Jaccard = ${ulb.feature_stability.mean_top10_jaccard.toFixed(3)}.`,
    ];
    document.getElementById("ulb-stat-list").innerHTML = statItems.map((s) => `<li>${s}</li>`).join("");
  }

  function evaluateMaskInHoldout(flagMask, cReview, cCb, churnRate) {
    const p = SIM.p;
    const amt = SIM.amt;
    const y = SIM.y;
    let tp = 0, fp = 0, fn = 0, capturedEur = 0, fraudTotal = 0;
    let lossTp = 0, lossFp = 0, lossFn = 0, baseLoss = 0;

    for (let i = 0; i < p.length; i++) {
      const yi = y[i];
      const ai = amt[i];
      const flg = flagMask[i];
      if (yi === 1) {
        fraudTotal += ai;
        baseLoss += ai + cCb;
        if (flg) {
          tp++;
          capturedEur += ai;
          lossTp += cReview;
        } else {
          fn++;
          lossFn += ai + cCb;
        }
      } else if (flg) {
        fp++;
        lossFp += cReview + churnRate * ai;
      }
    }
    const netSavings = baseLoss - (lossTp + lossFp + lossFn);
    const alerts = tp + fp;
    return {
      tp,
      fp,
      fn,
      alerts,
      recall: tp / Math.max(tp + fn, 1),
      precision: tp / Math.max(alerts, 1),
      capturedEur,
      capturePct: (100 * capturedEur) / Math.max(fraudTotal, 1e-9),
      netSavings,
    };
  }

  function updateSimulator() {
    const slRev = document.getElementById("sl-review");
    const slCb = document.getElementById("sl-cb");
    const slCh = document.getElementById("sl-churn");
    const slBud = document.getElementById("sl-budget");

    const cRev = parseFloat(slRev.value);
    const cCb = parseFloat(slCb.value);
    const churn = parseFloat(slCh.value) / 100.0;
    const budgetPct = parseFloat(slBud.value);

    [slRev, slCb, slCh, slBud].forEach((sl) => {
      sl.style.setProperty("--attr-min", sl.min);
      sl.style.setProperty("--attr-max", sl.max);
      sl.style.setProperty("--control-value", sl.value);
    });

    document.getElementById("val-review").textContent = formatEUR(cRev);
    document.getElementById("val-cb").textContent = formatEUR(cCb);
    document.getElementById("val-churn").textContent = `${(churn * 100).toFixed(1)}%`;
    document.getElementById("val-budget").textContent = `${budgetPct.toFixed(2)}%`;

    slRev.setAttribute("aria-valuetext", formatEUR(cRev));
    slCb.setAttribute("aria-valuetext", formatEUR(cCb));
    slCh.setAttribute("aria-valuetext", `${(churn * 100).toFixed(1)}%`);
    slBud.setAttribute("aria-valuetext", `${budgetPct.toFixed(2)}%`);

    const n = SIM.p.length;
    const p = SIM.p;
    const amt = SIM.amt;
    const f1T = SIM.oof_f1_threshold;
    const savT = SIM.oof_net_savings_threshold;

    const mZero = new Uint8Array(n);
    const mNaive = new Uint8Array(n);
    const mF1 = new Uint8Array(n);
    const mGlobalSav = new Uint8Array(n);
    const mBayes = new Uint8Array(n);
    const mBudget = new Uint8Array(n);

    const kBudget = Math.min(n, Math.max(1, Math.round((SIM.n_holdout * budgetPct) / 100.0)));
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[b] - p[a]);
    for (let j = 0; j < kBudget; j++) mBudget[order[j]] = 1;

    for (let i = 0; i < n; i++) {
      const cFp = cRev + churn * amt[i];
      const cFn = amt[i] + cCb;
      const tau = cFp / Math.max(cFn + cFp, 1e-12);
      if (p[i] >= 0.5) mNaive[i] = 1;
      if (p[i] >= f1T) mF1[i] = 1;
      if (p[i] >= savT) mGlobalSav[i] = 1;
      if (p[i] >= tau) mBayes[i] = 1;
    }

    const rZero = evaluateMaskInHoldout(mZero, cRev, cCb, churn);
    const rNaive = evaluateMaskInHoldout(mNaive, cRev, cCb, churn);
    const rF1 = evaluateMaskInHoldout(mF1, cRev, cCb, churn);
    const rSav = evaluateMaskInHoldout(mGlobalSav, cRev, cCb, churn);
    const rBayes = evaluateMaskInHoldout(mBayes, cRev, cCb, churn);
    const rBudget = evaluateMaskInHoldout(mBudget, cRev, cCb, churn);

    document.getElementById("sim-bayes-sav").textContent = formatEUR(rBayes.netSavings);
    document.getElementById("sim-bayes-sub").textContent = `${rBayes.alerts} alerts (${rBayes.tp} TP, ${rBayes.fp} FP) | ${rBayes.capturePct.toFixed(1)}% EUR captured`;
    document.getElementById("sim-naive-sav").textContent = formatEUR(rNaive.netSavings);
    document.getElementById("sim-naive-sub").textContent = `${rNaive.alerts} alerts (${rNaive.tp} TP, ${rNaive.fp} FP) | ${rNaive.capturePct.toFixed(1)}% EUR captured`;

    const lift = rBayes.netSavings - rNaive.netSavings;
    const sign = lift >= 0 ? "+" : "";
    document.getElementById("sim-lift-eur").textContent = `${sign}${formatEUR(lift)}`;
    document.getElementById("sim-queue-sub").textContent = `Top ${budgetPct.toFixed(2)}% queue (${rBudget.alerts} alerts): ${formatEUR(rBudget.netSavings)}`;
    document.getElementById("sim-live-note").textContent = `Bayes threshold at EUR 10: ${((cRev + churn * 10) / (10 + cCb + cRev + churn * 10) * 100).toFixed(1)}% | at EUR 500: ${((cRev + churn * 500) / (500 + cCb + cRev + churn * 500) * 100).toFixed(2)}%.`;

    const rows = [
      ["Zero Defense", rZero, false],
      ["Naive p >= 0.50", rNaive, false],
      [`OOF F1-Opt (p >= ${f1T.toFixed(2)})`, rF1, false],
      [`Top ${budgetPct.toFixed(2)}% Queue`, rBudget, false],
      ["Bayes Rule tau*(A_i)", rBayes, true],
      [`OOF Savings Opt (p >= ${savT.toFixed(2)})`, rSav, false],
    ];
    document.getElementById("tbody-sim-policies").innerHTML = rows
      .map(([name, r, hi]) => `<tr${hi ? ' class="row-highlight"' : ""}>
        <th scope="row">${name}</th>
        <td class="num">${r.alerts}</td>
        <td class="num">${r.tp} / ${r.fp} / ${r.fn}</td>
        <td class="num">${(r.recall * 100).toFixed(1)}%</td>
        <td class="num">${(r.precision * 100).toFixed(1)}%</td>
        <td class="num">${r.capturePct.toFixed(1)}%</td>
        <td class="num">${formatEUR(r.netSavings)}</td>
      </tr>`)
      .join("");

    Plotly.react(
      "chart-sim-policies",
      [
        {
          x: ["Naive 0.50", "OOF F1-Opt", `Top ${budgetPct.toFixed(2)}%`, "Bayes tau*(A_i)", "Global Sav-Opt"],
          y: [rNaive.netSavings, rF1.netSavings, rBudget.netSavings, rBayes.netSavings, rSav.netSavings],
          type: "bar",
          marker: { color: [PALETTE.slate, PALETTE.navy, PALETTE.amber, PALETTE.teal, "#334155"] },
        },
      ],
      {
        title: { text: "Holdout Net Savings by Policy (EUR)", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 64 },
        yaxis: { title: "Net Savings (EUR)" },
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#ffffff",
      },
      { responsive: true, displayModeBar: false }
    );

    const xs = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500];
    const ys = xs.map((a) => ((cRev + churn * a) / (a + cCb + cRev + churn * a)) * 100.0);
    Plotly.react(
      "chart-sim-tau",
      [
        {
          x: xs,
          y: ys,
          type: "scatter",
          mode: "lines+markers",
          line: { color: PALETTE.teal, width: 2.5 },
          name: "Bayes tau*(A_i)",
        },
      ],
      {
        title: { text: "Bayes Decision Boundary tau*(A_i) vs. Ticket Value", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 60 },
        xaxis: { title: "Transaction Amount (EUR, log scale)", type: "log" },
        yaxis: { title: "Alert Probability Threshold (%)" },
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#ffffff",
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function setupSimulator() {
    const ids = ["sl-review", "sl-cb", "sl-churn", "sl-budget"];
    ids.forEach((id) => document.getElementById(id).addEventListener("input", updateSimulator));
    document.getElementById("btn-reset-sim").addEventListener("click", () => {
      document.getElementById("sl-review").value = "5";
      document.getElementById("sl-cb").value = "15";
      document.getElementById("sl-churn").value = "2";
      document.getElementById("sl-budget").value = "0.20";
      updateSimulator();
    });
    updateSimulator();
  }

  function renderCalibrationAndLeakage() {
    const ulb = SUMMARY.track1_ulb;
    const leak = ulb.leakage_diagnostic;
    const regimes = ["raw_random_80_20", "dedup_random_80_20", "dedup_temporal_80_20"];
    const rLabels = ["Raw Random 80/20", "Dedup Random 80/20", "Dedup Temporal 80/20"];

    Plotly.newPlot(
      "chart-leakage",
      ["RandomForest", "XGBoost", "LightGBM"].map((m, idx) => ({
        name: m,
        x: rLabels,
        y: regimes.map((rg) => leak.find((r) => r.regime === rg && r.model === m).pr_auc),
        type: "bar",
        marker: { color: [PALETTE.navy, PALETTE.teal, PALETTE.amber][idx] },
      })),
      {
        barmode: "group",
        title: { text: "Split Leakage Inflation (PR-AUC)", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 55 },
        yaxis: { title: "PR-AUC", range: [0, 1] },
        legend: { orientation: "h", y: -0.22 },
      },
      { responsive: true, displayModeBar: false }
    );

    const rel = ulb.reliability_curves;
    const relTraces = [
      {
        x: [0, 1],
        y: [0, 1],
        name: "Perfect Calibration",
        mode: "lines",
        line: { dash: "dash", color: PALETTE.muted },
      },
    ];
    [
      ["LightGBM_undersampling_uncalibrated", "Undersampling (Raw)", PALETTE.crimson],
      ["LightGBM_undersampling_dal_pozzolo_bayes", "Undersampling + Dal Pozzolo", PALETTE.amber],
      ["LightGBM_natural_prior_isotonic_oof", "Natural Prior + Isotonic OOF", PALETTE.teal],
    ].forEach(([key, label, col]) => {
      const pts = rel[key] || [];
      relTraces.push({
        x: pts.map((p) => p.mean_pred),
        y: pts.map((p) => p.frac_pos),
        name: label,
        mode: "lines+markers",
        line: { color: col, width: 2 },
      });
    });

    Plotly.newPlot(
      "chart-reliability",
      relTraces,
      {
        title: { text: "OOF Reliability Diagrams (LightGBM)", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 55 },
        xaxis: { title: "Mean Predicted Probability" },
        yaxis: { title: "Empirical Positive Rate" },
        legend: { orientation: "h", y: -0.24 },
      },
      { responsive: true, displayModeBar: false }
    );

    const prCols = [PALETTE.teal, PALETTE.navy, PALETTE.amber, PALETTE.slate];
    Plotly.newPlot(
      "chart-pr-curves",
      Object.entries(CURVES.pr_curves).map(([name, c], i) => ({
        x: c.recall,
        y: c.precision,
        name: `${name} (${c.pr_auc.toFixed(4)})`,
        mode: "lines",
        line: { color: prCols[i % prCols.length], width: 2.2 },
      })),
      {
        title: { text: "Locked Holdout Precision-Recall Curves", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 55 },
        xaxis: { title: "Recall" },
        yaxis: { title: "Precision", range: [0, 1.03] },
        legend: { orientation: "h", y: -0.26 },
      },
      { responsive: true, displayModeBar: false }
    );

    Plotly.newPlot(
      "chart-roc-curves",
      Object.entries(CURVES.roc_curves).map(([name, c], i) => ({
        x: c.fpr,
        y: c.tpr,
        name: `${name} (${c.roc_auc.toFixed(4)})`,
        mode: "lines",
        line: { color: prCols[i % prCols.length], width: 2.2 },
      })),
      {
        title: { text: "Locked Holdout ROC Curves", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 55 },
        xaxis: { title: "False Positive Rate" },
        yaxis: { title: "True Positive Rate" },
        legend: { orientation: "h", y: -0.26 },
      },
      { responsive: true, displayModeBar: false }
    );

    const calRows = ulb.imbalance_calibration_study.filter((r) => r.model === "LightGBM");
    document.getElementById("tbody-cal-study").innerHTML = calRows
      .map(
        (r) => `<tr>
          <th scope="row">${r.strategy}</th>
          <td>${r.calibration}</td>
          <td class="num">${r.pr_auc.toFixed(5)}</td>
          <td class="num">${r.brier.toFixed(5)}</td>
          <td class="num">${r.ece.toFixed(5)}</td>
          <td class="num">${r.f1.toFixed(4)}</td>
        </tr>`
      )
      .join("");
  }

  function renderKaggleAndShap() {
    const ulb = SUMMARY.track1_ulb;
    const s6 = SUMMARY.track2_s6e11;

    const ladder = [...s6.ablation_ladder].sort((a, b) => a.cert_oof_roc_auc - b.cert_oof_roc_auc);
    Plotly.newPlot(
      "chart-s6-ladder",
      [
        {
          y: ladder.map((r) => r.experiment_id.replace("s6-", "")),
          x: ladder.map((r) => r.cert_oof_roc_auc),
          type: "bar",
          orientation: "h",
          marker: {
            color: ladder.map((r) =>
              r.experiment_id.includes("l2-") ? PALETTE.teal : r.experiment_id.includes("optuna") ? PALETTE.amber : PALETTE.navy
            ),
          },
        },
      ],
      {
        title: { text: "Kaggle S6E11 Ablation & Ensemble CV Ladder", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 24, b: 48, l: 135 },
        xaxis: { title: "5-Fold Cert OOF ROC-AUC", range: [0.944, 0.9502] },
      },
      { responsive: true, displayModeBar: false }
    );

    const hist = s6.kaggle_lb.private_hist;
    const mids = [];
    const cnts = [];
    for (let i = 0; i < hist.counts.length; i++) {
      const mid = 0.5 * (hist.edges[i] + hist.edges[i + 1]);
      if (mid >= 0.935) {
        mids.push(mid);
        cnts.push(hist.counts[i]);
      }
    }
    const sub1 = s6.kaggle_lb.submissions.find((s) => s.file === "sub1_lgbm_raw.csv");
    const sub3 = s6.kaggle_lb.submissions.find((s) => s.file === "sub3_final_ensemble_full5.csv");
    Plotly.newPlot(
      "chart-s6-lb",
      [{ x: mids, y: cnts, type: "bar", name: "3,769 Teams", marker: { color: "#cbd5e1" } }],
      {
        title: { text: "Kaggle S6E11 Verified Private LB Distribution", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 20, b: 48, l: 55 },
        xaxis: { title: "Private Leaderboard ROC-AUC" },
        yaxis: { title: "Teams" },
        shapes: [
          { type: "line", x0: sub1.private_score, x1: sub1.private_score, y0: 0, y1: 1, yref: "paper", line: { color: PALETTE.crimson, width: 2, dash: "dash" } },
          { type: "line", x0: sub3.private_score, x1: sub3.private_score, y0: 0, y1: 1, yref: "paper", line: { color: PALETTE.teal, width: 2.5 } },
        ],
        annotations: [
          { x: sub1.private_score, y: 0.9, yref: "paper", text: `Sub1: ${sub1.private_score}`, showarrow: true, ax: -36, ay: -20 },
          { x: sub3.private_score, y: 0.78, yref: "paper", text: `Sub3: ${sub3.private_score} (Rank 1,818)`, showarrow: true, ax: 36, ay: -20 },
        ],
      },
      { responsive: true, displayModeBar: false }
    );

    const uShap = ulb.shap_holdout_top15.slice(0, 12).reverse();
    Plotly.newPlot(
      "chart-shap-ulb",
      [{ y: uShap.map((d) => d.feature), x: uShap.map((d) => d.mean_abs_shap), type: "bar", orientation: "h", marker: { color: PALETTE.navy } }],
      {
        title: { text: "Track 1 (ULB Holdout) Top-12 TreeSHAP", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 120 },
        xaxis: { title: "Mean |SHAP Value|" },
      },
      { responsive: true, displayModeBar: false }
    );

    const sShap = s6.shap_holdout_top15.slice(0, 12).reverse();
    Plotly.newPlot(
      "chart-shap-s6",
      [{ y: sShap.map((d) => d.feature), x: sShap.map((d) => d.mean_abs_shap), type: "bar", orientation: "h", marker: { color: PALETTE.teal } }],
      {
        title: { text: "Track 2 (S6E11 Holdout) Top-12 TreeSHAP", font: { size: 14, family: "IBM Plex Serif" } },
        margin: { t: 48, r: 16, b: 48, l: 155 },
        xaxis: { title: "Mean |SHAP Value|" },
      },
      { responsive: true, displayModeBar: false }
    );

    const pipeLabels = {
      "sub1_lgbm_raw.csv": "Raw 24-Feature LightGBM",
      "sub2_best_single_full5.csv": "XGBoost Optuna + FE",
      "sub3_final_ensemble_full5.csv": "7-Model L2 Weighted Rank",
    };

    document.getElementById("tbody-s6-subs").innerHTML = s6.kaggle_lb.submissions
      .slice()
      .reverse()
      .map((s) => {
        const hi = s.file === "sub3_final_ensemble_full5.csv" ? ' class="row-highlight"' : "";
        return `<tr${hi}>
          <th scope="row">${s.file}</th>
          <td>${pipeLabels[s.file] || "Pipeline"} (#${s.ref})</td>
          <td class="num">${s.public_score.toFixed(5)} (${s.public_rank})</td>
          <td class="num">${s.private_score.toFixed(5)} (${s.private_rank})</td>
          <td class="num">Top ${s.private_top_pct.toFixed(2)}%</td>
        </tr>`;
      })
      .join("");
  }

  async function init() {
    setupTabs();
    const [sumRes, simRes, curRes] = await Promise.all([
      fetch("data/summary.json"),
      fetch("data/sim_payload.json"),
      fetch("data/curves.json"),
    ]);
    SUMMARY = await sumRes.json();
    SIM = await simRes.json();
    CURVES = await curRes.json();

    renderMath();
    renderOverview();
    setupSimulator();
    renderCalibrationAndLeakage();
    renderKaggleAndShap();
  }

  window.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => {
      console.error("Initialization error:", err);
      const live = document.getElementById("sim-live-note");
      if (live) live.textContent = "Failed to load static JSON telemetry payloads.";
    });
  });
})();
