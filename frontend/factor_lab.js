/* AlphaPulse AI — Phase 3 Factor Lab frontend controller.
   Zero-build vanilla JS + Apache ECharts 5.5.1, matching existing dark/light terminal style. */
"use strict";

(function () {
  const flState = {
    initialized: false,
    universe: "sp500_pit",
    split: "inner_mining_cv",
    category: "",
    lifecycle: "",
    search: "",
    sortBy: "j2_topk_excess",
    includeLazy: false,
    selectedFactorId: null,
    selectedReport: null,
    compareIds: new Set(),
    activeRunId: null,
    pollTimer: null,
    runs: [],
    expReport: null,
    robReport: null,
    robSplit: "retrospective_validation_2024_2026",
    robMetric: "top_12_net_sharpe",
    robStabArm: "LLM_pareto_TypeB",
  };

  const flCharts = {
    icSeries: null,
    icDecay: null,
    deciles: null,
    styles: null,
    heatmap: null,
    radar: null,
    pareto: null,
    robBox: null,
    robLoo: null,
    robYearly: null,
    robStyles: null,
    robSectors: null,
    robStab: null,
  };

  function flChart(key, el) {
    if (!el) return null;
    let c = flCharts[key];
    if (c && (c.isDisposed() || c.getDom() !== el)) {
      if (!c.isDisposed()) c.dispose();
      c = null;
    }
    if (!c) {
      el.innerHTML = "";
      c = flCharts[key] = echarts.init(el);
    }
    return c;
  }

  function resizeFlCharts() {
    requestAnimationFrame(() => {
      for (const c of Object.values(flCharts)) {
        if (c && !c.isDisposed() && isShown(c.getDom())) c.resize();
      }
    });
  }
  window.addEventListener("resize", resizeFlCharts);

  function statePill(st) {
    const s = String(st || "Candidate");
    const m = {
      Validated: "up",
      Monitoring: "up",
      Candidate: "neutral",
      Evaluating: "warn",
      Degraded: "warn",
      Retired: "down",
    };
    return `<span class="pill ${m[s] || "neutral"}">${esc(s)}</span>`;
  }

  function fmtPct(x, d = 2) {
    return isNum(x) ? `${x >= 0 ? "+" : ""}${(100 * Number(x)).toFixed(d)}%` : "–";
  }
  function fmtNum(x, d = 3) {
    return isNum(x) ? Number(x).toFixed(d) : "–";
  }

  // ------------------------------------------------------------------ Overview & KPIs
  async function loadOverview() {
    try {
      const ov = await api(`/factors/overview?universe_id=${encodeURIComponent(flState.universe)}`);
      const pill = $("fl-status-pill");
      if (pill) {
        pill.textContent = `${ov.evaluated_inner_count || 0} Evaluated · ${ov.fdr_significant_count || 0} FDR≤0.10`;
        pill.className = "pill up";
      }
      const tiles = [
        { label: "Registered Factors", value: ov.total_registered ?? 0, hint: `${ov.active_non_lazy ?? 0} cached · ${ov.alpha360_lazy_count ?? 0} Alpha360 lazy` },
        { label: "FDR Significant (q≤0.10)", value: ov.fdr_significant_count ?? 0, cls: "up", hint: `BH-FDR adjusted on inner 2011–2021` },
        { label: "Coverage-Bias Flagged", value: ov.coverage_bias_flagged ?? 0, cls: (ov.coverage_bias_flagged || 0) > 0 ? "warn" : "up", hint: `core99 vs non-99 gap > 25% blocked` },
        { label: "Mining & Ablation Runs", value: ov.mining_runs_count ?? 0, hint: `${ov.research_memory_count ?? 0} isolated memory lessons` },
        { label: "Lifecycle Health", value: `${ov.health_summary?.healthy ?? 0}H / ${ov.health_summary?.warn ?? 0}W / ${ov.health_summary?.critical ?? 0}C`, hint: `Rolling IC, turnover & corr drift` },
        { label: "Production Isolation", value: "LOCKED", cls: "up", hint: `Live serving model never auto-replaced` },
      ];
      $("fl-kpi-tiles").innerHTML = tiles
        .map((t) => `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value ${t.cls || ""}">${esc(t.value)}</div><div class="hint">${esc(t.hint)}</div></div>`)
        .join("");
    } catch (err) {
      showError($("fl-kpi-tiles"), err);
    }
  }

  // ------------------------------------------------------------------ Factor Library & Leaderboard
  async function loadLibrary() {
    const tbl = $("fl-lib-table");
    if (!tbl) return;
    tbl.innerHTML = `<tbody><tr><td colspan="12" class="muted">Loading factor library…</td></tr></tbody>`;
    try {
      const qs = new URLSearchParams({
        universe_id: flState.universe,
        split_tag: flState.split,
        sort_by: flState.sortBy,
        include_lazy: String(flState.includeLazy),
        limit: "150",
      });
      if (flState.category) qs.set("category", flState.category);
      if (flState.lifecycle) qs.set("lifecycle_state", flState.lifecycle);
      if (flState.search) qs.set("search", flState.search);

      const data = await api(`/factors/library?${qs.toString()}`);
      const items = data.items || [];
      $("fl-lib-count").textContent = `(${items.length} of ${data.total ?? items.length})`;
      if (!items.length) {
        tbl.innerHTML = `<tbody><tr><td colspan="12" class="muted">No factors match current filters.</td></tr></tbody>`;
        return;
      }

      const head = `<thead><tr>
        <th title="Select for comparison">Cmp</th>
        <th>Factor ID</th>
        <th>Category</th>
        <th>State</th>
        <th>Rank IC</th>
        <th>ICIR</th>
        <th>FDR q</th>
        <th>Top-12 Net Ex</th>
        <th>Net Sharpe</th>
        <th>Tail AUC</th>
        <th>Turnover</th>
        <th>Cov / Bias</th>
      </tr></thead>`;

      const body = items
        .map((r) => {
          const checked = flState.compareIds.has(r.factor_id) ? "checked" : "";
          const active = flState.selectedFactorId === r.factor_id ? ' class="row-selected"' : "";
          const biasTag = r.coverage_bias_flag ? `<span class="pill down" title="core99 vs non99 coverage gap ${fmtPct(r.coverage_gap, 1)}">BIAS</span>` : `<span class="muted">${fmtPct(r.coverage_all, 0)}</span>`;
          return `<tr data-fid="${esc(r.factor_id)}"${active} style="cursor:pointer">
            <td><input type="checkbox" class="fl-cmp-chk" data-fid="${esc(r.factor_id)}" ${checked}></td>
            <td><strong class="mono">${esc(r.factor_id)}</strong><div class="muted small">${esc(r.name || "")}</div></td>
            <td><span class="pill neutral">${esc(r.category)}</span></td>
            <td>${statePill(r.lifecycle_state)}</td>
            <td class="mono ${cls(r.rank_ic_aligned)}">${fmtNum(r.rank_ic_mean, 4)}</td>
            <td class="mono">${fmtNum(r.rank_icir, 3)}</td>
            <td class="mono ${isNum(r.fdr_qvalue) && r.fdr_qvalue <= 0.1 ? "up" : "muted"}">${fmtNum(r.fdr_qvalue, 3)}</td>
            <td class="mono ${cls(r.topk_net_excess_ann)}">${fmtPct(r.topk_net_excess_ann, 2)}</td>
            <td class="mono ${cls(r.net_sharpe)}">${fmtNum(r.net_sharpe, 2)}</td>
            <td class="mono">${fmtNum(r.downside_auc, 3)}</td>
            <td class="mono">${fmtPct(r.turnover_mean, 1)}</td>
            <td>${biasTag}</td>
          </tr>`;
        })
        .join("");

      tbl.innerHTML = head + `<tbody>${body}</tbody>`;

      tbl.querySelectorAll("tr[data-fid]").forEach((tr) => {
        tr.addEventListener("click", (ev) => {
          if (ev.target && ev.target.classList.contains("fl-cmp-chk")) return;
          loadFactorReport(tr.getAttribute("data-fid"));
        });
      });
      tbl.querySelectorAll(".fl-cmp-chk").forEach((chk) => {
        chk.addEventListener("change", () => {
          const fid = chk.getAttribute("data-fid");
          if (chk.checked) flState.compareIds.add(fid);
          else flState.compareIds.delete(fid);
          $("fl-compare-btn").textContent = `Compare Selected (${flState.compareIds.size})`;
        });
      });

      if (!flState.selectedFactorId && items.length) {
        const firstClean = items.find((x) => !x.coverage_bias_flag && isNum(x.rank_ic_aligned)) || items[0];
        loadFactorReport(firstClean.factor_id);
      }
    } catch (err) {
      showError(tbl, err);
    }
  }

  // ------------------------------------------------------------------ Single-Factor Research Report
  async function loadFactorReport(factorId) {
    if (!factorId) return;
    flState.selectedFactorId = factorId;
    $("fl-report-title").textContent = `Loading ${factorId}…`;
    try {
      const rep = await api(`/factors/${encodeURIComponent(factorId)}/report?universe_id=${encodeURIComponent(flState.universe)}&split_tag=${encodeURIComponent(flState.split)}`);
      flState.selectedReport = rep;
      renderFactorReport(rep);
    } catch (err) {
      showError($("fl-report-meta"), err);
    }
  }

  function renderFactorReport(rep) {
    const m = rep.meta || {};
    const ev = rep.evaluation || {};
    const det = rep.details || {};
    const pn = det.post_neutral || {};
    const tk = det.topk_control || {};
    const mg = det.marginal || {};

    $("fl-report-title").textContent = `${m.factor_id || ev.factor_id} — ${m.name || ""}`;
    const shown = m.factor_id || ev.factor_id;
    const snapId = ev.snapshot_id ? `<p class="small muted">Evaluated on ${ResearchTrail.links([{ label: ev.snapshot_id, href: `#/datacenter/${ev.snapshot_id}` }])}</p>` : "";
    $("fl-report-trail").innerHTML = snapId;
    ResearchTrail.factorNote(shown).then((html) => { if (flState.selectedFactorId === shown) $("fl-report-trail").innerHTML = snapId + html; });
    $("fl-report-meta").innerHTML = `
      <div class="small" style="margin-bottom:6px">
        ${statePill(m.lifecycle_state)}
        <span class="pill neutral">${esc(m.category)}</span>
        <span class="pill ${ev.coverage_bias_flag ? "down" : "up"}">${esc(m.coverage_scope || "sp500_pit_full")} (all ${fmtPct(ev.coverage_all, 1)} · c99 ${fmtPct(ev.coverage_core99, 1)} · non99 ${fmtPct(ev.coverage_non99, 1)})</span>
        <span class="pill ${ev.leakage_passed ? "up" : "down"}">Leakage: ${ev.leakage_passed ? "PASS" : "FAIL"}</span>
      </div>
      <div class="mono small" style="padding:6px 8px;background:var(--card-2);border-radius:6px;margin-bottom:6px;overflow-x:auto">${esc(m.formula || "")}</div>
      <div class="muted small">${esc(m.economic_logic || "")}</div>
      <div class="tiles" style="margin-top:8px">
        <div class="tile"><div class="label">Rank IC / ICIR</div><div class="value ${cls(ev.rank_ic_mean)}">${fmtNum(ev.rank_ic_mean, 4)} / ${fmtNum(ev.rank_icir, 3)}</div><div class="hint">NW t=${fmtNum(ev.nw_tstat, 2)} · p=${fmtNum(ev.nw_pvalue, 4)} · q=${fmtNum(ev.fdr_qvalue, 3)}</div></div>
        <div class="tile"><div class="label">Top-12 Net Ex / Sharpe</div><div class="value ${cls(ev.topk_net_excess_ann)}">${fmtPct(ev.topk_net_excess_ann, 2)} / ${fmtNum(ev.net_sharpe, 2)}</div><div class="hint">5-offset Sharpe: [${fmtNum(tk.start_date_sharpe_min, 2)}, ${fmtNum(tk.start_date_sharpe_max, 2)}] · Hit ${fmtPct(ev.topk_hit_rate, 1)}</div></div>
        <div class="tile"><div class="label">Post-Barra Neutral IC</div><div class="value">${fmtNum(pn.rank_ic_mean, 4)}</div><div class="hint">Retention ${fmtNum(pn.ic_retention_ratio, 2)}x · Net Sh ${fmtNum(pn.topk_net_sharpe, 2)}</div></div>
        <div class="tile"><div class="label">Downside AUC / L-S</div><div class="value">${fmtNum(ev.downside_auc, 3)} / ${fmtPct(ev.ls_spread_ann, 1)}</div><div class="hint">Monotonicity ${fmtNum(ev.decile_monotonicity, 2)} · TO ${fmtPct(ev.turnover_mean, 1)}</div></div>
        <div class="tile"><div class="label">Pool Synergy (ΔIC / ΔTopK)</div><div class="value ${cls(mg.marginal_ic_gain)}">${fmtNum(mg.marginal_ic_gain, 4)} / ${fmtPct(mg.marginal_topk_net_gain, 2)}</div><div class="hint">Max |corr|=${fmtNum(ev.max_corr_library, 2)} (${esc(ev.max_corr_with || "–")})</div></div>
        <div class="tile"><div class="label">6-Obj Vector (J1..J6)</div><div class="value small mono">${fmtNum(ev.j1_cross_ic,2)} · ${fmtNum(ev.j2_topk_excess,2)} · ${fmtNum(ev.j3_downside_avoid,2)} · ${fmtNum(ev.j4_net_efficiency,2)}</div><div class="hint">J5=${fmtNum(ev.j5_marginal_synergy,3)} · J6=${fmtNum(ev.j6_regime_complement,3)}</div></div>
      </div>
    `;

    const p = palette();
    // 1. Rolling IC & Cumulative IC
    const rSeries = det.rolling_ic_series || [];
    const c1 = flChart("icSeries", $("fl-chart-ic"));
    if (c1) {
      c1.setOption({
        backgroundColor: "transparent",
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        legend: { textStyle: { color: p.muted, fontSize: 11 }, top: 0 },
        grid: { left: 46, right: 48, top: 28, bottom: 26 },
        xAxis: { type: "category", data: rSeries.map((x) => x.date), axisLabel: axisLabel(p) },
        yAxis: [
          { type: "value", name: "Roll IC", nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
          { type: "value", name: "Cum IC", nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p), splitLine: { show: false } },
        ],
        series: [
          { name: "60D Roll IC", type: "line", data: rSeries.map((x) => x.ic_60d), showSymbol: false, lineStyle: { width: 1.5, color: p.accent } },
          { name: "252D Roll IC", type: "line", data: rSeries.map((x) => x.ic_252d), showSymbol: false, lineStyle: { width: 2, color: p.warn } },
          { name: "Cumulative IC", type: "line", yAxisIndex: 1, data: rSeries.map((x) => x.cum_ic), showSymbol: false, areaStyle: { opacity: 0.12 }, lineStyle: { width: 1.8, color: p.up } },
        ],
      });
    }

    // 2. Multi-Horizon IC Decay
    const dec = det.ic_decay || {};
    const horizons = ["1", "5", "10", "20", "60"].filter((h) => dec[h]);
    const c2 = flChart("icDecay", $("fl-chart-decay"));
    if (c2) {
      c2.setOption({
        backgroundColor: "transparent",
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        grid: { left: 48, right: 16, top: 24, bottom: 28 },
        xAxis: { type: "category", data: horizons.map((h) => `${h}D`), axisLabel: axisLabel(p) },
        yAxis: { type: "value", axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
        series: [
          {
            name: "Rank IC",
            type: "bar",
            data: horizons.map((h) => ({
              value: dec[h].rank_ic_mean,
              itemStyle: { color: dec[h].rank_ic_mean >= 0 ? p.up : p.down },
            })),
            barMaxWidth: 34,
          },
        ],
      });
    }

    // 3. 10-Decile Returns
    const decRets = (det.deciles && det.deciles.decile_ann_returns) || [];
    const c3 = flChart("deciles", $("fl-chart-deciles"));
    if (c3) {
      c3.setOption({
        backgroundColor: "transparent",
        tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => fmtPct(v, 2) },
        grid: { left: 52, right: 16, top: 24, bottom: 28 },
        xAxis: { type: "category", data: decRets.map((_, i) => `D${i + 1}`), axisLabel: axisLabel(p) },
        yAxis: { type: "value", axisLabel: axisLabel(p, { formatter: (v) => `${(v * 100).toFixed(0)}%` }), splitLine: { lineStyle: { color: p.line } } },
        series: [
          {
            name: "Ann Return",
            type: "bar",
            data: decRets.map((v, i) => ({
              value: v,
              itemStyle: { color: i === decRets.length - 1 ? p.up : i === 0 ? p.down : p.accent },
            })),
          },
        ],
      });
    }

    // 4. Barra Style Exposures & Regime Breakdown
    const st = det.style_exposures || {};
    const rg = det.regime_breakdown || {};
    const stKeys = Object.keys(st);
    const c4 = flChart("styles", $("fl-chart-styles"));
    if (c4) {
      const labels = [...stKeys.map((k) => `Style:${k}`), "HighVol IC", "LowVol IC", "Bear IC", "Bull IC"];
      const vals = [...stKeys.map((k) => st[k]), (rg.high_vol_ic || 0) * 10, (rg.low_vol_ic || 0) * 10, (rg.bear_ic || 0) * 10, (rg.bull_ic || 0) * 10];
      c4.setOption({
        backgroundColor: "transparent",
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        grid: { left: 52, right: 16, top: 24, bottom: 44 },
        xAxis: { type: "category", data: labels, axisLabel: axisLabel(p, { rotate: 22 }) },
        yAxis: { type: "value", axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
        series: [
          {
            name: "Exposure / 10x Regime IC",
            type: "bar",
            data: vals.map((v) => ({ value: Number(v).toFixed(4), itemStyle: { color: v >= 0 ? p.accent : p.warn } })),
          },
        ],
      });
    }
  }

  // ------------------------------------------------------------------ Correlation Heatmap & Comparison
  async function loadHeatmap() {
    try {
      const data = await api(`/factors/correlations?universe_id=${encodeURIComponent(flState.universe)}&split_tag=${encodeURIComponent(flState.split)}&max_factors=22`);
      const fids = data.factors || [];
      const mat = data.matrix || [];
      const points = [];
      for (let i = 0; i < fids.length; i++) {
        for (let j = 0; j < fids.length; j++) {
          points.push([j, i, Number((mat[i] && mat[i][j]) || 0).toFixed(2)]);
        }
      }
      const p = palette();
      const ch = flChart("heatmap", $("fl-chart-heatmap"));
      if (ch) {
        ch.setOption({
          backgroundColor: "transparent",
          tooltip: {
            ...tooltipBase(p),
            formatter: (pr) => `${esc(fids[pr.value[1]])} × ${esc(fids[pr.value[0]])}: <b>${pr.value[2]}</b>`,
          },
          grid: { left: 110, right: 50, top: 12, bottom: 95 },
          xAxis: { type: "category", data: fids, axisLabel: axisLabel(p, { rotate: 45, fontSize: 9.5 }) },
          yAxis: { type: "category", data: fids, axisLabel: axisLabel(p, { fontSize: 9.5 }) },
          visualMap: {
            min: -1, max: 1, calculable: false, orient: "vertical", right: 4, top: "center",
            inRange: { color: ["#d9534f", "#242a35", "#2ecc71"] },
            textStyle: { color: p.muted, fontSize: 10 },
          },
          series: [{ type: "heatmap", data: points }],
        });
      }
    } catch (err) {
      showError($("fl-chart-heatmap"), err);
    }
  }

  async function runCompare() {
    const ids = Array.from(flState.compareIds);
    const out = $("fl-compare-out");
    if (ids.length < 2) {
      out.innerHTML = `<p class="muted small">Check 2 to 8 factors in the Factor Library table to compare side by side.</p>`;
      return;
    }
    out.innerHTML = loading("Comparing factors…");
    try {
      const res = await api("/factors/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ factor_ids: ids.slice(0, 8), universe_id: flState.universe, split_tag: flState.split }),
      });
      const facs = res.factors || [];
      const rows = facs
        .map((f) => {
          const e = f.evaluation || {};
          return `<tr>
            <td class="mono"><strong>${esc(e.factor_id)}</strong></td>
            <td class="mono">${fmtNum(e.rank_ic_mean, 4)}</td>
            <td class="mono">${fmtNum(e.rank_icir, 3)}</td>
            <td class="mono">${fmtPct(e.topk_net_excess_ann, 2)}</td>
            <td class="mono">${fmtNum(e.net_sharpe, 2)}</td>
            <td class="mono">${fmtNum(e.downside_auc, 3)}</td>
            <td class="mono">${fmtPct(e.turnover_mean, 1)}</td>
            <td class="mono">${fmtNum(e.marginal_ic_gain, 4)}</td>
          </tr>`;
        })
        .join("");
      out.innerHTML = `<table class="table"><thead><tr><th>Factor</th><th>Rank IC</th><th>ICIR</th><th>Top-12 Net Ex</th><th>Net Sharpe</th><th>Tail AUC</th><th>Turnover</th><th>ΔPool IC</th></tr></thead><tbody>${rows}</tbody></table>`;

      // 6-objective Radar chart
      const p = palette();
      const ch = flChart("radar", $("fl-chart-radar"));
      if (ch) {
        ch.setOption({
          backgroundColor: "transparent",
          tooltip: tooltipBase(p),
          legend: { textStyle: { color: p.muted, fontSize: 10 }, bottom: 0 },
          radar: {
            indicator: [
              { name: "J1 IC", max: 0.35 },
              { name: "J2 TopK", max: 0.25 },
              { name: "J3 Tail", max: 0.15 },
              { name: "J4 NetSh", max: 1.8 },
              { name: "J5 Syn", max: 0.3 },
              { name: "J6 Reg", max: 0.3 },
            ],
            axisName: { color: p.muted, fontSize: 10 },
          },
          series: [
            {
              type: "radar",
              data: facs.map((f) => {
                const e = f.evaluation || {};
                return {
                  name: e.factor_id,
                  value: [
                    Math.max(0, e.j1_cross_ic || 0),
                    Math.max(0, e.j2_topk_excess || 0),
                    Math.max(0, e.j3_downside_avoid || 0),
                    Math.max(0, e.j4_net_efficiency || 0),
                    Math.max(0, e.j5_marginal_synergy || 0),
                    Math.max(0, e.j6_regime_complement || 0),
                  ],
                };
              }),
            },
          ],
        });
      }
    } catch (err) {
      showError(out, err);
    }
  }

  // ------------------------------------------------------------------ Custom Formula Editor
  async function evaluateCustom(register) {
    const out = $("fl-custom-result");
    const formula = ($("fl-custom-formula").value || "").trim();
    const name = ($("fl-custom-name").value || "Custom Factor").trim();
    const logic = ($("fl-custom-logic").value || "User-defined PIT DSL factor.").trim();
    if (!formula) {
      out.innerHTML = `<p class="error small">Enter a DSL formula first.</p>`;
      return;
    }
    out.innerHTML = loading("Validating AST & running PIT evaluation…");
    try {
      const res = await api("/factors/custom/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          formula,
          name,
          economic_logic: logic,
          universe_id: flState.universe,
          split_tag: flState.split,
          register,
        }),
      });
      const ev = res.evaluation || {};
      const dup = res.duplicate_check || {};
      out.innerHTML = `
        <div class="small">
          <span class="pill up">AST VALID (${res.parsed.n_nodes} nodes · depth ${res.parsed.depth} · max window ${res.parsed.max_window}d)</span>
          <span class="pill ${dup.is_duplicate ? "warn" : "up"}">${dup.is_duplicate ? "Duplicate: " + esc(dup.reason) : "Original (max sim " + fmtNum(dup.max_subtree_similarity, 2) + ")"}</span>
          ${res.registered ? `<span class="pill up">Registered as ${esc(res.factor_id)}</span>` : ""}
        </div>
        <div class="small mono" style="margin-top:6px">
          Rank IC: <b>${fmtNum(ev.rank_ic_mean, 4)}</b> (NW p=${fmtNum(ev.nw_pvalue, 4)}) ·
          Top-12 Net Ex: <b>${fmtPct(ev.topk_net_excess_ann, 2)}</b> ·
          Net Sharpe: <b>${fmtNum(ev.net_sharpe, 2)}</b> ·
          Tail AUC: <b>${fmtNum(ev.downside_auc, 3)}</b> ·
          Turnover: <b>${fmtPct(ev.turnover_mean, 1)}</b> ·
          Cov Gap: <b>${fmtPct(ev.coverage_gap, 1)}</b>
        </div>
      `;
      if (res.registered) {
        loadOverview();
        loadLibrary();
      }
    } catch (err) {
      showError(out, err);
    }
  }

  // ------------------------------------------------------------------ Mining Console & Pareto Front
  async function loadMiningRuns() {
    try {
      const res = await api("/factors/mining/runs");
      flState.runs = res.runs || [];
      const tbl = $("fl-runs-table");
      if (!flState.runs.length) {
        tbl.innerHTML = `<tbody><tr><td colspan="8" class="muted">No mining runs recorded yet.</td></tr></tbody>`;
        return;
      }
      const head = `<thead><tr><th>Run ID</th><th>Tag / Mode</th><th>Status</th><th>Evaluated</th><th>Accepted</th><th>Front 0</th><th>Cutoff</th><th>Actions</th></tr></thead>`;
      const body = flState.runs
        .slice(0, 20)
        .map((r) => {
          const pr = r.progress || {};
          return `<tr data-rid="${esc(r.run_id)}" style="cursor:pointer">
            <td class="mono small">${esc(r.run_id)}</td>
            <td><strong>${esc(r.ablation_tag || "")}</strong> <span class="pill neutral">${esc(r.mode)}</span></td>
            <td>${statePill(r.status === "completed" ? "Validated" : r.status === "running" ? "Evaluating" : "Candidate")} <span class="small muted">${esc(r.status)}</span></td>
            <td class="mono">${pr.candidates_evaluated ?? "–"} / ${pr.max_candidates ?? "–"}</td>
            <td class="mono">${pr.passed_gates ?? "–"}</td>
            <td class="mono">${pr.pareto_front_size ?? "–"}</td>
            <td class="mono small">${esc(r.max_data_date || "2021-12-31")}</td>
            <td>
              ${r.status === "running" ? `<button class="btn-sm fl-pause-btn" data-rid="${esc(r.run_id)}">Pause</button>` : ""}
              ${r.status === "paused" ? `<button class="btn-sm fl-resume-btn" data-rid="${esc(r.run_id)}">Resume</button>` : ""}
            </td>
          </tr>`;
        })
        .join("");
      tbl.innerHTML = head + `<tbody>${body}</tbody>`;

      tbl.querySelectorAll("tr[data-rid]").forEach((tr) => {
        tr.addEventListener("click", (ev) => {
          if (ev.target.tagName === "BUTTON") return;
          loadMiningRunDetail(tr.getAttribute("data-rid"));
        });
      });
      tbl.querySelectorAll(".fl-pause-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          await api(`/factors/mining/runs/${encodeURIComponent(b.getAttribute("data-rid"))}/pause`, { method: "POST" });
          loadMiningRuns();
        });
      });
      tbl.querySelectorAll(".fl-resume-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          await api(`/factors/mining/runs/${encodeURIComponent(b.getAttribute("data-rid"))}/resume`, { method: "POST" });
          loadMiningRuns();
        });
      });

      if (!flState.activeRunId && flState.runs.length) {
        loadMiningRunDetail(flState.runs[0].run_id);
      }
    } catch (err) {
      showError($("fl-runs-table"), err);
    }
  }

  async function loadMiningRunDetail(runId) {
    flState.activeRunId = runId;
    try {
      const data = await api(`/factors/mining/runs/${encodeURIComponent(runId)}`);
      const run = data.run || {};
      const cands = data.candidates || [];
      const ft = data.failure_taxonomy || {};
      const pr = run.progress || {};
      $("fl-run-detail-meta").innerHTML = `
        <span class="mono small"><strong>${esc(run.run_id)}</strong></span>
        <span class="pill neutral">${esc(run.mode)} · ${esc(run.proposer_mode)}</span>
        <span class="small muted">Evaluated ${pr.candidates_evaluated ?? cands.length} · Accepted ${pr.passed_gates ?? 0} · Front 0: ${pr.pareto_front_size ?? 0} · Tokens: ${pr.tokens_used ?? 0} (¥${pr.cost_cny ?? 0})</span>
        <div class="small muted" style="margin-top:4px">Failure taxonomy: ${Object.entries(ft).map(([k, v]) => `<span class="pill warn">${esc(k)}: ${v}</span>`).join(" ") || "None"}</div>
      `;

      // Pareto Front 2D Scatter (J2 Top-K Excess vs J4 Net Sharpe)
      const p = palette();
      const ch = flChart("pareto", $("fl-chart-pareto"));
      if (ch) {
        const front0 = cands.filter((c) => c.status === "accepted" && c.pareto_rank === 0);
        const dom = cands.filter((c) => c.status === "accepted" && c.pareto_rank > 0);
        const rej = cands.filter((c) => c.status !== "accepted" && c.objective_vector);
        const pt = (c) => ({
          value: [Number(c.objective_vector?.J2_topk_excess || 0), Number(c.objective_vector?.J4_net_efficiency || 0)],
          name: c.formula,
          family: c.family,
          reason: c.reason || "Accepted",
        });
        ch.setOption({
          backgroundColor: "transparent",
          tooltip: {
            ...tooltipBase(p),
            formatter: (pr_) => `<div style="max-width:340px;white-space:normal"><b>${esc(pr_.data.family)}</b><br/><code>${esc(pr_.data.name)}</code><br/>J2 Top-K: ${fmtNum(pr_.value[0], 3)} · J4 NetSh: ${fmtNum(pr_.value[1], 3)}<br/><span class="muted">${esc(pr_.data.reason)}</span></div>`,
          },
          legend: { textStyle: { color: p.muted, fontSize: 10 }, bottom: 0 },
          grid: { left: 54, right: 20, top: 26, bottom: 52 },
          xAxis: { type: "value", name: "J2 Top-K Alpha", nameLocation: "middle", nameGap: 20, nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
          yAxis: { type: "value", name: "J4 Net Sharpe", nameGap: 10, nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
          series: [
            { name: "Pareto Front 0", type: "scatter", symbolSize: 11, itemStyle: { color: p.up }, data: front0.map(pt) },
            { name: "Accepted (Dominated)", type: "scatter", symbolSize: 8, itemStyle: { color: p.accent }, data: dom.map(pt) },
            { name: "Rejected", type: "scatter", symbolSize: 6, itemStyle: { color: p.muted, opacity: 0.55 }, data: rej.map(pt) },
          ],
        });
      }

      // Candidate history & failure table
      const ctbl = $("fl-cands-table");
      ctbl.innerHTML =
        `<thead><tr><th>Rd</th><th>Family</th><th>Formula</th><th>Status / Rank</th><th>J2 / J3 / J4 / J5</th><th>Failure / Note</th></tr></thead><tbody>` +
        cands
          .slice(0, 40)
          .map((c) => {
            const ov = c.objective_vector || {};
            return `<tr>
              <td class="mono">${c.round_idx}</td>
              <td class="small">${esc(c.family)}</td>
              <td class="mono small" style="max-width:340px;overflow:hidden;text-overflow:ellipsis">${esc(c.formula)}</td>
              <td>${c.status === "accepted" ? `<span class="pill up">Front ${c.pareto_rank}</span>` : `<span class="pill down">${esc(c.failure_taxonomy || "rejected")}</span>`}</td>
              <td class="mono small">${fmtNum(ov.J2_topk_excess, 2)} / ${fmtNum(ov.J3_downside_avoid, 2)} / ${fmtNum(ov.J4_net_efficiency, 2)} / ${fmtNum(ov.J5_marginal_synergy, 2)}</td>
              <td class="small muted">${esc(c.reason || c.hypothesis || "")}</td>
            </tr>`;
          })
          .join("") +
        `</tbody>`;

      if (run.status === "running") {
        clearTimeout(flState.pollTimer);
        flState.pollTimer = setTimeout(() => {
          loadMiningRuns();
          loadMiningRunDetail(runId);
        }, 3000);
      }
    } catch (err) {
      showError($("fl-run-detail-meta"), err);
    }
  }

  async function startMining() {
    const mode = $("fl-mine-mode").value;
    const budget = Number($("fl-mine-budget").value || 25);
    const useMem = $("fl-mine-mem").checked;
    const useUcb = $("fl-mine-ucb").checked;
    const objs = Array.from(document.querySelectorAll(".fl-obj-chk:checked")).map((x) => x.value);
    if (!objs.length) objs.push("J2_topk_excess", "J3_downside_avoid", "J4_net_efficiency", "J5_marginal_synergy");
    try {
      const res = await api("/factors/mining/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          universe_id: flState.universe,
          mode,
          proposer_mode: "deterministic",
          objectives: objs,
          use_memory: useMem,
          use_ucb: useUcb,
          ablation_tag: `ui_${mode}`,
          max_rounds: Math.max(1, Math.ceil(budget / 5)),
          candidates_per_round: 5,
          max_candidates: budget,
        }),
      });
      flState.activeRunId = res.run_id;
      $("fl-mine-msg").textContent = `Started zero-LLM deterministic run ${res.run_id}…`;
      setTimeout(() => {
        loadMiningRuns();
        loadMiningRunDetail(res.run_id);
      }, 1200);
    } catch (err) {
      $("fl-mine-msg").textContent = `Error: ${err.message}`;
    }
  }

  // ------------------------------------------------------------------ Lifecycle Health & Experiments Report
  async function loadHealthAndExperiments() {
    try {
      const h = await api(`/factors/lifecycle/health?universe_id=${encodeURIComponent(flState.universe)}`);
      const facs = (h.health_report && h.health_report.factors) || [];
      $("fl-health-table").innerHTML =
        `<thead><tr><th>Factor</th><th>State</th><th>Health</th><th>Base |IC|</th><th>252D IC</th><th>Decay Ratio</th><th>Turnover Spike</th><th>Alerts</th></tr></thead><tbody>` +
        facs
          .slice(0, 32)
          .map((f) => `<tr>
            <td class="mono small">${esc(f.factor_id)}</td>
            <td>${statePill(f.current_state)}</td>
            <td><span class="pill ${f.health_status === "HEALTHY" ? "up" : f.health_status === "WARN" ? "warn" : "down"}">${esc(f.health_status)}</span></td>
            <td class="mono">${fmtNum(f.baseline_abs_ic, 4)}</td>
            <td class="mono ${cls(f.recent_252d_ic)}">${fmtNum(f.recent_252d_ic, 4)}</td>
            <td class="mono">${fmtNum(f.ic_decay_ratio, 2)}x</td>
            <td class="mono">${fmtNum(f.turnover_spike_ratio, 2)}x</td>
            <td class="small muted">${esc((f.alerts || []).join("; ") || "OK")}</td>
          </tr>`)
          .join("") +
        `</tbody>`;
    } catch (err) {
      showError($("fl-health-table"), err);
    }

    try {
      const er = await api("/factors/experiments/report");
      const tbl = $("fl-exp-table");
      if (!er.available || !er.report) {
        tbl.innerHTML = `<tbody><tr><td colspan="9" class="muted">Phase 3 A–G benchmark & ablation report is currently generating…</td></tr></tbody>`;
        return;
      }
      flState.expReport = er.report;
      const sp = er.report.sp500_pit_benchmarks || {};
      const rows = Object.entries(sp)
        .map(([gname, g]) => {
          const outEns = g.splits?.outer_selection_2022_2023?.ensemble || {};
          const retEns = g.splits?.retrospective_validation_2024_2026?.ensemble || {};
          const k12Out = outEns.portfolios?.top_12 || {};
          const k12Ret = retEns.portfolios?.top_12 || {};
          const k20Ret = retEns.portfolios?.top_20 || {};
          return `<tr>
            <td class="mono small"><strong>${esc(gname)}</strong></td>
            <td class="mono">${g.n_factors ?? 0}</td>
            <td class="mono">${fmtNum(outEns.rank_ic_mean, 4)}</td>
            <td class="mono ${cls(k12Out.net_sharpe)}">${fmtNum(k12Out.net_sharpe, 2)}</td>
            <td class="mono ${cls(k12Out.net_excess_ann)}">${fmtPct(k12Out.net_excess_ann, 1)}</td>
            <td class="mono">${fmtNum(retEns.rank_ic_mean, 4)}</td>
            <td class="mono ${cls(k12Ret.net_sharpe)}">${fmtNum(k12Ret.net_sharpe, 2)}</td>
            <td class="mono ${cls(k12Ret.net_excess_ann)}">${fmtPct(k12Ret.net_excess_ann, 1)}</td>
            <td class="mono ${cls(k20Ret.net_sharpe)}">${fmtNum(k20Ret.net_sharpe, 2)}</td>
          </tr>`;
        })
        .join("");
      tbl.innerHTML =
        `<thead><tr>
          <th>Experiment Group (sp500_pit · Ensemble)</th>
          <th>#F</th>
          <th>Outer 22–23 IC</th>
          <th>Outer Top-12 Sh</th>
          <th>Outer Top-12 Ex</th>
          <th>Retro 24–26 IC</th>
          <th>Retro Top-12 Sh</th>
          <th>Retro Top-12 Ex</th>
          <th>Retro Top-20 Sh</th>
        </tr></thead><tbody>${rows}</tbody>`;
    } catch (err) {
      showError($("fl-exp-table"), err);
    }
  }

  // ------------------------------------------------------------------ Phase 3C: Robustness Analysis
  async function loadRobustnessAnalysis() {
    const pill = $("fl-rob-pill");
    const kpiEl = $("fl-rob-kpis");
    try {
      const res = await api("/factors/robustness/report");
      if (!res.available || !res.report) {
        if (pill) {
          pill.textContent = res.message || "In Progress";
          pill.className = "pill warn";
        }
        if (kpiEl) {
          kpiEl.innerHTML = `<div class="tile"><div class="label">Status</div><div class="value warn">Running</div><div class="hint">${esc(res.message || "Waiting for Phase 3C report…")}</div></div>`;
        }
        return;
      }
      flState.robReport = res.report;
      renderRobustnessAnalysis();
    } catch (err) {
      if (pill) {
        pill.textContent = "Error";
        pill.className = "pill down";
      }
      if (kpiEl) showError(kpiEl, err);
    }
  }

  function renderRobustnessAnalysis() {
    const rep = flState.robReport;
    if (!rep) return;
    const sp = flState.robSplit;
    const metricKey = flState.robMetric;
    const isPctMetric = metricKey.includes("ann");
    const arms = rep.arms || {};
    const audit = rep.audit_summary || {};
    const ce = rep.cost_efficiency || {};
    const pal = palette(), tc = { sub: pal.muted, grid: pal.line };

    const pill = $("fl-rob-pill");
    if (pill) {
      pill.textContent = `${audit.n_seeds_type_a || 30} Seeds · Part 1 ¥${Number(audit.part1_llm_api_cost_cny || 0).toFixed(2)} · BlockBoot L=20d`;
      pill.className = "pill up";
    }

    // 1. KPI Tiles
    const leak = audit.track_l_raw_extensive_leak_per_seed || {};
    const tiles = [
      { label: "Free Type-A Seeds", value: `${audit.n_seeds_type_a || 30}`, cls: "up", hint: "Track-H primary + Track-L forensic" },
      { label: "DeepSeek Part 1 Mode", value: `${audit.n_resamples_type_b || 30} Type-B`, hint: "Pool Resampling (Selection Stability, ¥0.00)" },
      { label: "Model Seed Control", value: `${audit.n_seeds_type_c || 30} Type-C`, hint: "Fixed factors · LightGBM variance floor" },
      { label: "Track-L Extensive Leak", value: `${leak.Random_Filtered_IC_L_mean_out_of_8 ?? "–"}/8`, cls: "warn", hint: `${leak.Random_Filtered_IC_L_pct_seeds_with_leak ?? 0}% seeds leaked raw $ size` },
      { label: "Track-H Extensive Leak", value: `${audit.track_h_raw_extensive_leak_count ?? 0}`, cls: "up", hint: "100% blocked by normalized DSL" },
      { label: "DeepSeek Cost / Acc", value: `¥${fmtNum(ce.phase3b_cost_per_accepted_factor_cny?.LLM_pareto, 3)}`, cls: "up", hint: `Pareto vs ¥${fmtNum(ce.phase3b_cost_per_accepted_factor_cny?.LLM_single_ic, 3)} Single-IC` },
    ];
    $("fl-rob-kpis").innerHTML = tiles
      .map((t) => `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value ${t.cls || ""}">${esc(t.value)}</div><div class="hint">${esc(t.hint)}</div></div>`)
      .join("");

    // 2. Paired Incremental Value Table (Base32 + Random / Det / DeepSeek)
    const incArms = [
      ["Base32_plus_Random_Unfiltered_H", "Base32 + Random Unfiltered (Track-H · Type-A)"],
      ["Base32_plus_Random_Filtered_IC_H", "Base32 + Random Filtered IC (Track-H · Type-A)"],
      ["Base32_plus_Random_Filtered_Pareto_H", "Base32 + Random Filtered Pareto (Track-H · Type-A)"],
      ["Base32_plus_Random_Filtered_IC_L", "Base32 + Random Filtered IC (Track-L Legacy · Type-A)"],
      ["Base32_plus_Det_single_ic_K8_H", "Base32 + Det Single-IC K=8 (Track-H · Type-A)"],
      ["Base32_plus_Det_pareto_ucb_H", "Base32 + Det Pareto+UCB (Track-H · Type-A)"],
      ["Base32_plus_LLM_single_ic_TypeB", "Base32 + DeepSeek Single-IC (Type-B 筛选稳定性)"],
      ["Base32_plus_LLM_pareto_TypeB", "Base32 + DeepSeek Pareto (Type-B 筛选稳定性)"],
      ["Base32_plus_LLM_single_ic_Part2", "Base32 + DeepSeek V4.1-Flash Single-IC (Part 2 独立5种子 · Type-A)"],
      ["Base32_plus_LLM_pareto_Part2", "Base32 + DeepSeek V4.1-Flash Pareto (Part 2 独立5种子 · Type-A)"],
      ["Base32_plus_LLM_single_ic_TypeC", "Base32 + DeepSeek Single-IC (Type-C 固定8因子·30模型种子)"],
      ["Base32_plus_LLM_pareto_TypeC", "Base32 + DeepSeek Pareto (Type-C 固定8因子·30模型种子)"],
    ];
    const incRows = incArms
      .filter(([k]) => arms[k] && arms[k].splits && arms[k].splits[sp])
      .map(([k, lbl]) => {
        const s = arms[k].splits[sp];
        const da = s.top_12_net_ann || {};
        const ds = s.top_12_net_sharpe || {};
        const dic = s.rank_ic || {};
        const dmd = s.top_12_maxdd || {};
        const dto = s.top_12_turnover || {};
        const mbb = s.market_block_bootstrap_vs_base32 || {};
        const ba = s.barra_incremental_alpha_vs_base32 || {};
        const mt = s.multiple_testing_vs_base32 || {};
        const srCls = (ds.diff_mean || 0) >= 0 ? "up" : "down";
        const annCls = (da.diff_mean || 0) >= 0 ? "up" : "down";
        const ciMkt = mbb.delta_sharpe_ci95 ? `[${fmtNum(mbb.delta_sharpe_ci95[0], 2)}, ${fmtNum(mbb.delta_sharpe_ci95[1], 2)}]` : "–";
        return `<tr>
          <td><b>${esc(lbl)}</b></td>
          <td class="num">${fmtNum(dic.diff_mean, 4)}</td>
          <td class="num ${annCls}">${fmtPct(da.diff_mean, 2)} ± ${fmtPct(da.diff_std, 2)}</td>
          <td class="num ${srCls}">${fmtNum(ds.diff_mean, 3)} ± ${fmtNum(ds.diff_std, 3)}</td>
          <td class="num">${isNum(ds.win_rate) ? (ds.win_rate * 100).toFixed(0) + "%" : "–"}</td>
          <td class="num">${fmtNum(mt.seed_wilcoxon_p, 4)} / ${fmtNum(mt.seed_bh_q, 3)}</td>
          <td class="num">${ciMkt}</td>
          <td class="num">${fmtNum(mbb.market_p_sharpe, 3)}</td>
          <td class="num">${fmtPct(dmd.diff_mean, 2)}</td>
          <td class="num">${fmtPct(dto.diff_mean, 1)}</td>
          <td class="num">${fmtPct(ba.alpha_ann, 2)} (t=${fmtNum(ba.alpha_nw_t, 2)})</td>
        </tr>`;
      })
      .join("");
    $("fl-rob-inc-table").innerHTML = `<thead><tr>
      <th>Incremental Group vs Paired Base32</th>
      <th>ΔIC</th>
      <th>ΔNet Ann (Seed Mean±SD)</th>
      <th>ΔNet Sharpe (Seed Mean±SD)</th>
      <th>Win%</th>
      <th>Seed Wilc p / BH q</th>
      <th>Market BlockBoot ΔSh 95%CI</th>
      <th>Mkt p</th>
      <th>ΔMaxDD</th>
      <th>ΔTurn</th>
      <th>Barra Resid α</th>
    </tr></thead><tbody>${incRows || '<tr><td colspan="11" class="muted">No data</td></tr>'}</tbody>`;

    // 3. Multi-Seed Boxplot Chart (with Phase 3B seed=42 dot overlay)
    const boxKeys = [
      ["Base32", "Base32"],
      ["Random_Unfiltered_H", "Rand Unfilt H"],
      ["Random_Filtered_IC_H", "Rand IC H"],
      ["Random_Filtered_Pareto_H", "Rand Par H"],
      ["Random_Filtered_IC_L", "Rand IC L*"],
      ["Det_single_ic_K8_H", "Det IC K8 H"],
      ["Det_single_ic_L", "Det IC L*"],
      ["Det_pareto_no_ucb_H", "Det Par NoUCB"],
      ["Det_pareto_ucb_H", "Det Par UCB"],
      ["LLM_single_ic_TypeB", "LLM IC (B)"],
      ["LLM_pareto_TypeB", "LLM Par (B)"],
      ["LLM_single_ic_Part2", "V4.1 IC (A5)"],
      ["LLM_pareto_Part2", "V4.1 Par (A5)"],
      ["Base32_plus_Random_Filtered_IC_H", "B32+Rand H"],
      ["Base32_plus_Det_pareto_ucb_H", "B32+Det H"],
      ["Base32_plus_LLM_pareto_TypeB", "B32+LLM Par"],
      ["Base32_plus_LLM_pareto_Part2", "B32+V4.1 Par"],
    ].filter(([k]) => arms[k] && arms[k].splits && arms[k].splits[sp]);

    const boxLabels = boxKeys.map(([, l]) => l);
    const scale = isPctMetric ? 100 : 1;
    const boxData = boxKeys.map(([k]) => {
      const m = arms[k].splits[sp][metricKey] || {};
      return [
        Number(((m.min || 0) * scale).toFixed(3)),
        Number(((m.q25 || 0) * scale).toFixed(3)),
        Number(((m.median || 0) * scale).toFixed(3)),
        Number(((m.q75 || 0) * scale).toFixed(3)),
        Number(((m.max || 0) * scale).toFixed(3)),
      ];
    });
    const seed42Pts = [];
    if (!isPctMetric) {
      boxKeys.forEach(([k], idx) => {
        const v42 = arms[k].splits[sp].seed42_top12_sharpe;
        if (isNum(v42)) seed42Pts.push([idx, Number(v42)]);
      });
    }
    const cBox = flChart("robBox", $("fl-chart-rob-box"));
    if (cBox) {
      cBox.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        grid: { left: 52, right: 16, top: 20, bottom: 72 },
        xAxis: { type: "category", data: boxLabels, axisLabel: { color: tc.sub, rotate: 32, fontSize: 10 }, axisLine: { lineStyle: { color: tc.grid } } },
        yAxis: {
          type: "value",
          name: isPctMetric ? "Net Ann %" : "Net Sharpe",
          nameTextStyle: { color: tc.sub, fontSize: 10 },
          axisLabel: { color: tc.sub, fontSize: 10 },
          splitLine: { lineStyle: { color: tc.grid, type: "dashed" } },
        },
        series: [
          { name: "30-Seed Dist", type: "boxplot", data: boxData, itemStyle: { color: "rgba(47,129,247,0.28)", borderColor: "#2f81f7", borderWidth: 1.5 } },
          { name: "Phase 3B seed=42", type: "scatter", data: seed42Pts, symbolSize: 8, itemStyle: { color: "#f85149" } },
        ],
      }, true);
    }

    // 4. Algorithm Leaderboard Table
    const rankKeys = Object.keys(arms).filter((k) => arms[k].splits && arms[k].splits[sp]);
    rankKeys.sort((a, b) => (arms[b].splits[sp].top_12_net_sharpe?.median || -9) - (arms[a].splits[sp].top_12_net_sharpe?.median || -9));
    const rankRows = rankKeys
      .map((k) => {
        const a = arms[k];
        const s = a.splits[sp];
        const sr = s.top_12_net_sharpe || {};
        const na = s.top_12_net_ann || {};
        const sr20 = s.top_20_net_sharpe || {};
        const wrB = isNum(sr.win_rate) ? `${(sr.win_rate * 100).toFixed(0)}%` : "–";
        const wrR = isNum(s.win_rate_vs_random_unfiltered_sr12) ? `${(s.win_rate_vs_random_unfiltered_sr12 * 100).toFixed(0)}%` : "–";
        const p42 = isNum(s.seed42_percentile_in_30seeds) ? `P${s.seed42_percentile_in_30seeds.toFixed(0)}` : "–";
        return `<tr>
          <td><b>${esc(k)}</b><div class="small muted">${esc(a.track)}</div></td>
          <td class="num">${fmtNum(sr.median, 3)}</td>
          <td class="num">${fmtNum(sr.mean, 3)} ± ${fmtNum(sr.std, 3)}</td>
          <td class="num">[${fmtNum(sr.q25, 2)}, ${fmtNum(sr.q75, 2)}]</td>
          <td class="num">${fmtPct(na.median, 2)}</td>
          <td class="num">${fmtNum(sr20.median, 3)}</td>
          <td class="num">${wrB}</td>
          <td class="num">${wrR}</td>
          <td class="num">${p42}</td>
        </tr>`;
      })
      .join("");
    $("fl-rob-rank-table").innerHTML = `<thead><tr>
      <th>Arm / Track</th><th>Med Sh12</th><th>Mean±SD Sh12</th><th>IQR</th><th>Med Ann12</th><th>Med Sh20</th><th>Win vs B32</th><th>Win vs RandU</th><th>s42 Pct</th>
    </tr></thead><tbody>${rankRows}</tbody>`;

    // 5. DeepSeek 16-Factor LOO Chart
    const looGroups = rep.deepseek_loo_ablation?.groups || {};
    const looItems = [];
    for (const gname of ["LLM_pareto", "LLM_single_ic"]) {
      for (const f of looGroups[gname]?.factors || []) {
        const mc = f.marginal_contribution?.[sp] || {};
        looItems.push({
          name: `${gname === "LLM_pareto" ? "P" : "S"}: ${f.formula.slice(0, 34)}`,
          fullFormula: f.formula,
          group: gname,
          dSh: Number(mc.delta_net_sharpe || 0),
          dAnn: Number((mc.delta_net_ann || 0) * 100),
        });
      }
    }
    looItems.sort((a, b) => a.dSh - b.dSh);
    const cLoo = flChart("robLoo", $("fl-chart-rob-loo"));
    if (cLoo && looItems.length) {
      cLoo.setOption({
        backgroundColor: "transparent",
        tooltip: {
          trigger: "axis",
          formatter: (ps) => {
            const it = looItems[ps[0].dataIndex];
            return `<b>${esc(it.group)}</b><br/><code>${esc(it.fullFormula)}</code><br/>ΔNet Sharpe: <b>${it.dSh >= 0 ? "+" : ""}${it.dSh.toFixed(4)}</b><br/>ΔNet Ann: ${it.dAnn >= 0 ? "+" : ""}${it.dAnn.toFixed(2)}%`;
          },
        },
        grid: { left: 195, right: 20, top: 14, bottom: 28 },
        xAxis: { type: "value", name: "ΔSharpe", axisLabel: { color: tc.sub, fontSize: 10 }, splitLine: { lineStyle: { color: tc.grid, type: "dashed" } } },
        yAxis: { type: "category", data: looItems.map((x) => x.name), axisLabel: { color: tc.sub, fontSize: 9.5 } },
        series: [
          {
            type: "bar",
            data: looItems.map((x) => ({ value: x.dSh, itemStyle: { color: x.dSh >= 0 ? "#3fb950" : "#f85149" } })),
          },
        ],
      }, true);
    }

    // 6. Annual Return Heatmap (2022–2026)
    const years = ["2022", "2023", "2024", "2025", "2026"];
    const hmArms = [
      "Base32",
      "Random_Unfiltered_H",
      "Random_Filtered_IC_H",
      "Random_Filtered_IC_L",
      "Det_single_ic_K8_H",
      "Det_pareto_no_ucb_H",
      "Det_pareto_ucb_H",
      "LLM_single_ic_TypeB",
      "LLM_pareto_TypeB",
      "LLM_single_ic_Part2",
      "LLM_pareto_Part2",
      "Base32_plus_Random_Filtered_IC_H",
      "Base32_plus_Det_pareto_ucb_H",
      "Base32_plus_LLM_pareto_TypeB",
      "Base32_plus_LLM_pareto_Part2",
    ].filter((k) => arms[k] && arms[k].yearly_top12);
    const hmData = [];
    hmArms.forEach((k, yi) => {
      years.forEach((yr, xi) => {
        const v = arms[k].yearly_top12[yr]?.net_ann_mean;
        hmData.push([xi, yi, isNum(v) ? Number((v * 100).toFixed(1)) : 0]);
      });
    });
    const cYr = flChart("robYearly", $("fl-chart-rob-yearly"));
    if (cYr && hmArms.length) {
      cYr.setOption({
        backgroundColor: "transparent",
        tooltip: { position: "top", formatter: (p) => `${hmArms[p.value[1]]} (${years[p.value[0]]}): <b>${p.value[2] >= 0 ? "+" : ""}${p.value[2]}%</b>` },
        grid: { left: 175, right: 20, top: 14, bottom: 42 },
        xAxis: { type: "category", data: years, axisLabel: { color: tc.sub, fontSize: 10 } },
        yAxis: { type: "category", data: hmArms, axisLabel: { color: tc.sub, fontSize: 9.5 } },
        visualMap: { min: -25, max: 35, calculable: false, orient: "horizontal", left: "center", bottom: 0, itemWidth: 10, itemHeight: 120, textStyle: { color: tc.sub, fontSize: 9 }, inRange: { color: ["#c0392b", "#f85149", "#2a2f3a", "#2ea043", "#3fb950"] } },
        series: [{ type: "heatmap", data: hmData, label: { show: true, fontSize: 9.5, color: "#fff", formatter: (p) => `${p.value[2] >= 0 ? "+" : ""}${p.value[2]}%` } }],
      }, true);
    }

    // 7. Barra 7-Style Exposures Chart
    const styleNames = ["size", "beta", "vol", "mom", "rev_5d", "value_bm", "quality_roe"];
    const styleArms = [
      ["Base32", "#8b949e"],
      ["Random_Filtered_IC_L", "#f85149"],
      ["Random_Filtered_IC_H", "#d29922"],
      ["Det_pareto_ucb_H", "#a371f7"],
      ["LLM_pareto_TypeB", "#3fb950"],
      ["Base32_plus_LLM_pareto_TypeB", "#2f81f7"],
    ].filter(([k]) => arms[k] && arms[k].splits && arms[k].splits[sp]);
    const cSt = flChart("robStyles", $("fl-chart-rob-styles"));
    if (cSt && styleArms.length) {
      cSt.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        legend: { top: 0, textStyle: { color: tc.sub, fontSize: 9.5 } },
        grid: { left: 45, right: 16, top: 36, bottom: 30 },
        xAxis: { type: "category", data: styleNames, axisLabel: { color: tc.sub, fontSize: 10 } },
        yAxis: { type: "value", axisLabel: { color: tc.sub, fontSize: 10 }, splitLine: { lineStyle: { color: tc.grid, type: "dashed" } } },
        series: styleArms.map(([k, col]) => ({
          name: k.replace("_TypeB", "").replace("Base32_plus_", "B32+"),
          type: "bar",
          itemStyle: { color: col },
          data: styleNames.map((sn) => Number((arms[k].splits[sp].style_exposures?.[sn] || 0).toFixed(3))),
        })),
      }, true);
    }

    // 8. Sector Exposure & Mag-7 / HHI Comparison
    const secArms = [
      "Base32",
      "Random_Unfiltered_H",
      "Random_Filtered_IC_H",
      "Random_Filtered_IC_L",
      "Det_single_ic_L",
      "Det_pareto_ucb_H",
      "LLM_pareto_TypeB",
      "Base32_plus_LLM_pareto_TypeB",
    ].filter((k) => arms[k] && arms[k].splits && arms[k].splits[sp]);
    const cSec = flChart("robSectors", $("fl-chart-rob-sectors"));
    if (cSec && secArms.length) {
      cSec.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        legend: { top: 0, textStyle: { color: tc.sub, fontSize: 10 } },
        grid: { left: 48, right: 16, top: 32, bottom: 68 },
        xAxis: { type: "category", data: secArms.map((k) => k.replace("_TypeB", "").replace("Base32_plus_", "B32+")), axisLabel: { color: tc.sub, rotate: 28, fontSize: 9.5 } },
        yAxis: { type: "value", name: "%", axisLabel: { color: tc.sub, fontSize: 10 }, splitLine: { lineStyle: { color: tc.grid, type: "dashed" } } },
        series: [
          { name: "Mag-7 Weight %", type: "bar", itemStyle: { color: "#f85149" }, data: secArms.map((k) => Number(((arms[k].splits[sp].mag7_weight_share_mean || 0) * 100).toFixed(1))) },
          { name: "IT Sector %", type: "bar", itemStyle: { color: "#2f81f7" }, data: secArms.map((k) => Number(((arms[k].splits[sp].sector_weights?.["Information Technology"] || 0) * 100).toFixed(1))) },
          { name: "Sector HHI ×100", type: "line", itemStyle: { color: "#3fb950" }, data: secArms.map((k) => Number(((arms[k].splits[sp].sector_hhi_mean || 0) * 100).toFixed(1))) },
        ],
      }, true);
    }

    // 9. Selection Stability Frequency Chart
    const stObj = rep.selection_stability?.[flState.robStabArm] || {};
    const topF = (stObj.top_formulas || []).slice(0, 8).reverse();
    const cStab = flChart("robStab", $("fl-chart-rob-stab"));
    if (cStab && topF.length) {
      cStab.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis", formatter: (p) => `<code>${esc(topF[p[0].dataIndex].formula)}</code><br/>Selected: <b>${topF[p[0].dataIndex].count}</b> (${(topF[p[0].dataIndex].freq * 100).toFixed(1)}%)` },
        grid: { left: 210, right: 20, top: 10, bottom: 26 },
        xAxis: { type: "value", max: 100, name: "%", axisLabel: { color: tc.sub, fontSize: 10 } },
        yAxis: { type: "category", data: topF.map((x) => x.formula.slice(0, 36)), axisLabel: { color: tc.sub, fontSize: 9 } },
        series: [{ type: "bar", itemStyle: { color: "#2f81f7" }, data: topF.map((x) => Number((x.freq * 100).toFixed(1))) }],
      }, true);
    }

    // 10. Forensic Decomposition & DeepSeek Cost Efficiency Table
    const pw = rep.pairwise_decompositions || {};
    const pwList = [
      ["Random_Extensive_Leak_Effect_L_vs_H", "1. Implied Market-Cap / Raw $ Leak (Rand L − H)"],
      ["Random_IC_Selector_Effect_H", "2. Deterministic Top-8 IC Selector (Rand IC − Unfilt)"],
      ["Random_NW_Gate_Effect_H", "3. NW p≤0.10 Gate Effect (Rand IC+NW − IC)"],
      ["Random_Pareto_Selector_Effect_H", "4. 4D Pareto Selector Effect (Rand Pareto − Unfilt)"],
      ["Factor_Count_K8_vs_Strict_Det_H", "5. Factor Count Quota Effect (Det K=8 − Strict n)"],
      ["Det_Pareto_vs_Single_IC_H", "6. Det Pareto vs Det Single-IC (Track-H)"],
      ["UCB_Effect_Det_H", "7. Fixed UCB1 Contribution (Det UCB − NoUCB)"],
      ["LLM_Pareto_vs_Single_IC_TypeB", "8. DeepSeek Pareto vs Single-IC (Type-B Resample)"],
      ["LLM_Pareto_vs_Single_IC_Part2_TypeA", "9. DeepSeek V4.1-Flash Pareto vs Single-IC (Part 2 独立5种子)"],
    ];
    const pwRows = pwList
      .filter(([k]) => pw[k] && pw[k].splits && pw[k].splits[sp])
      .map(([k, lbl]) => {
        const d = pw[k].splits[sp];
        const ds = d.seed_delta_sharpe || {};
        const mb = d.market_block_bootstrap || {};
        const cls = (ds.diff_mean || 0) >= 0 ? "up" : "down";
        return `<tr>
          <td>${esc(lbl)}</td>
          <td class="num ${cls}">${fmtNum(ds.diff_mean, 3)} ± ${fmtNum(ds.diff_std, 3)}</td>
          <td class="num">${fmtNum(ds.wilcoxon_p, 4)}</td>
          <td class="num">${fmtNum(mb.delta_sharpe_obs, 3)} (${fmtNum(mb.market_p_sharpe, 3)})</td>
        </tr>`;
      })
      .join("");
    const costNote = `<tr><td colspan="4" class="small muted">
      <b>API Budget &amp; Model Registry:</b> Part 1 Spend = <b>¥0.00</b> · Phase 3B Pool (<code>${esc(ce.phase3b_historical_llm_model || "deepseek-reasoner+chat")}</code>) = <b>¥${fmtNum(ce.phase3b_grand_total_with_probes_cny, 4)}</b>
      (Pareto ¥${fmtNum(ce.phase3b_cost_per_accepted_factor_cny?.LLM_pareto, 4)}/acc vs Single-IC ¥${fmtNum(ce.phase3b_cost_per_accepted_factor_cny?.LLM_single_ic, 4)}/acc) ·
      Part 2 Configured Model = <b><code>${esc(ce.part2_llm_model || "deepseek-flash")}</code> (${esc(ce.part2_llm_model_version || "DeepSeek-V4.1-Flash-1214")})</b>,
      Est. 5-Seed Dual-Arm = ¥${fmtNum(ce.part2_estimated_5seed_dual_arm_cny_peak ?? ce.part2_estimated_5seed_dual_arm_cny, 2)} peak / ¥${fmtNum(ce.part2_estimated_5seed_dual_arm_cny_off_peak ?? 2.75, 2)} off-peak (Status: ${esc(ce.part2_status || "AWAITING")})
    </td></tr>`;
    $("fl-rob-cost-table").innerHTML = `<thead><tr>
      <th>Controlled Decomposition (Arm A − Arm B)</th><th>Seed ΔSh (Mean±SD)</th><th>Wilc p</th><th>Mkt ΔSh (Boot p)</th>
    </tr></thead><tbody>${pwRows}${costNote}</tbody>`;
  }

  // ------------------------------------------------------------------ One-Click Qlib Handoff
  async function handoffToQlib() {
    const fid = flState.selectedFactorId;
    const msg = $("fl-handoff-msg");
    if (!fid) return;
    const tk = Number($("fl-handoff-k").value || 12);
    msg.textContent = `Exporting ${fid} and submitting Top-${tk} Qlib backtest…`;
    try {
      const res = await api(`/factors/${encodeURIComponent(fid)}/handoff-qlib`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ universe_id: flState.universe, strategy: "topk_inv_vol", top_k: tk }),
      });
      msg.innerHTML = `<span class="up">Submitted to Qlib Engine (Job ${esc(res.qlib_job?.job_id || "ok")})</span> — <a class="btn-link" href="#/research">Open Research Lab</a> to see the result.`;
    } catch (err) {
      msg.innerHTML = `<span class="error">${esc(err.message)}</span>`;
    }
  }

  // ------------------------------------------------------------------ Init & Wire Controls
  function bindEvents() {
    $("fl-univ-select")?.addEventListener("change", (e) => {
      flState.universe = e.target.value;
      refreshAll();
    });
    $("fl-split-select")?.addEventListener("change", (e) => {
      flState.split = e.target.value;
      loadLibrary();
      loadHeatmap();
      if (flState.selectedFactorId) loadFactorReport(flState.selectedFactorId);
    });
    $("fl-cat-select")?.addEventListener("change", (e) => {
      flState.category = e.target.value;
      loadLibrary();
    });
    $("fl-state-select")?.addEventListener("change", (e) => {
      flState.lifecycle = e.target.value;
      loadLibrary();
    });
    $("fl-sort-select")?.addEventListener("change", (e) => {
      flState.sortBy = e.target.value;
      loadLibrary();
    });
    $("fl-lazy-chk")?.addEventListener("change", (e) => {
      flState.includeLazy = e.target.checked;
      loadLibrary();
    });
    let searchTimer = null;
    $("fl-search-input")?.addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        flState.search = e.target.value.trim();
        loadLibrary();
      }, 220);
    });
    $("fl-compare-btn")?.addEventListener("click", runCompare);
    $("fl-custom-eval-btn")?.addEventListener("click", () => evaluateCustom(false));
    $("fl-custom-save-btn")?.addEventListener("click", () => evaluateCustom(true));
    $("fl-mine-start-btn")?.addEventListener("click", startMining);
    $("fl-handoff-btn")?.addEventListener("click", handoffToQlib);
    $("fl-rob-split")?.addEventListener("change", (e) => {
      flState.robSplit = e.target.value;
      renderRobustnessAnalysis();
    });
    $("fl-rob-metric")?.addEventListener("change", (e) => {
      flState.robMetric = e.target.value;
      renderRobustnessAnalysis();
    });
    $("fl-rob-stab-arm")?.addEventListener("change", (e) => {
      flState.robStabArm = e.target.value;
      renderRobustnessAnalysis();
    });
    $("fl-a360-btn")?.addEventListener("click", async () => {
      $("fl-a360-btn").disabled = true;
      try {
        const res = await api("/factors/alpha360/materialize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ universe_id: flState.universe }),
        });
        $("fl-handoff-msg").textContent = `Materialized ${res.materialized_count} Alpha360 factors on demand.`;
        loadOverview();
      } finally {
        $("fl-a360-btn").disabled = false;
      }
    });
  }

  function refreshAll() {
    loadOverview();
    loadLibrary();
    loadHeatmap();
    loadMiningRuns();
    loadHealthAndExperiments();
    loadRobustnessAnalysis();
  }

  window.FactorLab = {
    onEnter() {
      if (!flState.initialized) {
        flState.initialized = true;
        bindEvents();
      }
      refreshAll();
      resizeFlCharts();
    },
    open(factorId) {
      loadFactorReport(factorId).then(() => $("fl-report-title").scrollIntoView({ block: "start" }));
    },
    redrawCharts() {
      if (flState.selectedReport) renderFactorReport(flState.selectedReport);
      if (flState.robReport) renderRobustnessAnalysis();
      resizeFlCharts();
    },
  };
})();
