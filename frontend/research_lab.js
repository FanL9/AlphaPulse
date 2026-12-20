/* AlphaPulse AI — Qlib Research Lab & Experiment Center frontend controller.
   Zero-build vanilla JS + Apache ECharts 5.5.1, reusing global design tokens & helpers from app.js. */
"use strict";

(function () {
  const RL_COLORS = [
    "#3b82f6", "#10b981", "#f59e0b", "#a78bfa", "#ec4899",
    "#06b6d4", "#f97316", "#84cc16", "#ef4444", "#14b8a6",
  ];

  const rlState = {
    initialized: false,
    status: null,
    experiments: [],
    selectedIds: new Set(),
    compareData: null,
    activeDetail: null,
    benchmarks: null,
    lowTurnover: null,
    modelCompare: null,
    events: null,
    earnings: { ticker: "AAPL", asOf: "", compare: "qoq", data: null, error: null, loading: false },
    attribution: { mode: "live", live: null, replay: null, control: null, error: null },
    agents: null,
    crossVal: null,
    activeAuditTab: "attribution",
    tabOf: { forward: "attribution", studies: "lowturnover" },      // last open tab of each section
    section: null,
    loaded: {},
    pollTimer: null,
  };

  const SECTIONS = {
    backtest: ["Backtest", "Run a strategy on past data and see where its result comes from."],
    robust: ["Robust Settings", "Choose settings that hold up in several separate periods."],
    runs: ["Run History", "Every recorded backtest. Tick runs to compare them."],
    studies: ["Studies", "Saved results of earlier research."],
    forward: ["Forward Strategies", "Three frozen strategies and their control group, with orders saved before each open."],
  };
  const DEFAULT_SPAN = { start: "2024-01-03", end: "2026-11-18" };
  const OWN_DATA_TABS = ["lowturnover", "modelcompare", "events", "earnings", "attribution", "agents"];

  const rlCharts = { nav: null, dd: null, cost: null, sector: null, ltDecomp: null, ltNav: null, mcBar: null, mcNav: null };

  function rlChart(key, el) {
    let c = rlCharts[key];
    if (c && (c.isDisposed() || c.getDom() !== el)) {
      if (!c.isDisposed()) c.dispose();
      c = null;
    }
    if (!c) {
      el.innerHTML = "";
      c = rlCharts[key] = echarts.init(el);
    }
    return c;
  }

  function resizeRlCharts() {
    requestAnimationFrame(() => {
      for (const c of Object.values(rlCharts)) {
        if (c && !c.isDisposed() && isShown(c.getDom())) c.resize();
      }
    });
  }
  window.addEventListener("resize", resizeRlCharts);

  function formToPayload() {
    const useYaml = $("rl-use-yaml")?.checked;
    if (useYaml) {
      return { yaml_config: $("rl-yaml-editor").value };
    }
    const fee = Number($("rl-cost-bps").value);
    const dealPrice = $("rl-deal-price").value;
    const strat = $("rl-strategy").value;
    const payload = {
      experiment_name: "alphapulse_qlib_us",
      universe: $("rl-universe")?.value || "sp500_leaders99",
      data_snapshot_id: $("rl-snapshot")?.value || null,
      model_id: $("rl-model").value,
      signal_mode: $("rl-signal-mode").value,
      strategy: strat,
      top_k: Number($("rl-topk").value),
      rebalance_period: Number($("rl-reb-period").value),
      rebalance_offset: Number($("rl-reb-offset").value),
      max_single_weight: Number($("rl-max-single").value),
      max_sector_weight: Number($("rl-max-sector").value),
      open_cost_bps: fee,
      close_cost_bps: fee,
      slippage_bps: Number($("rl-slippage-bps").value),
      deal_price: dealPrice,
      signal_shift_days: dealPrice === "close" ? 0 : 1,
      account: Number($("rl-capital").value) || 1000000,
      // the first signal is from 2 January 2024, so a close-to-close run can start one day earlier
      start_time: dealPrice === "close" && $("rl-start").value === DEFAULT_SPAN.start ? "2024-01-02" : $("rl-start").value || DEFAULT_SPAN.start,
      end_time: $("rl-end").value || DEFAULT_SPAN.end,
    };
    if (strat === "topk_rank_buffer") {
      payload.hold_rank_buffer = Number($("rl-hold-buffer")?.value || 24);
      payload.buy_rank_threshold = Number($("rl-buy-threshold")?.value || 12);
      payload.max_drop_per_rebalance = Number($("rl-max-drop")?.value || 3);
      payload.weight_drift_band = Number($("rl-drift-band")?.value ?? 0.025);
      payload.base_weighting = "topk_inv_vol";
    }
    return payload;
  }

  // The form as a full experiment configuration; null while raw YAML is used
  function formConfig() {
    const p = formToPayload();
    if (p.yaml_config !== undefined) return null;
    const take = (keys) => Object.fromEntries(keys.filter((k) => p[k] !== undefined).map((k) => [k, p[k]]));
    return {
      universe: p.universe, data_snapshot_id: p.data_snapshot_id,
      signal: take(["model_id", "signal_mode"]),
      strategy: { name: p.strategy, ...take(["top_k", "rebalance_period", "rebalance_offset", "max_single_weight", "max_sector_weight", "hold_rank_buffer", "buy_rank_threshold", "max_drop_per_rebalance", "weight_drift_band", "base_weighting"]) },
      backtest: take(["start_time", "end_time", "account", "deal_price", "open_cost_bps", "close_cost_bps", "slippage_bps", "signal_shift_days"]),
    };
  }

  // Put a recorded configuration into the form. What the form cannot express (a custom signal file) goes into the YAML box.
  function applyConfig(cfg, yaml) {
    const sc = cfg.strategy || {}, bc = cfg.backtest || {}, sig = cfg.signal || {};
    const custom = sig.predictions_file && !/[\\/]model_selection[\\/]test_predictions\.parquet$/.test(sig.predictions_file);
    const plain = !custom && !sc.custom_class && bc.open_cost_bps === bc.close_cost_bps;
    const set = (id, v) => {
      const el = $(id);
      if (!el || v == null) return;
      if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value !== "" && (o.value === String(v) || Number(o.value) === Number(v)))) el.add(new Option(String(v), String(v)));
      el.value = el.tagName === "SELECT" ? ([...el.options].find((o) => o.value === String(v)) || [...el.options].find((o) => o.value !== "" && Number(o.value) === Number(v))).value : v;
    };
    $("rl-use-yaml").checked = !plain;
    if (!plain) {
      if (yaml) $("rl-yaml-editor").value = yaml;
      document.querySelector(".rl-yaml-wrap").open = true;
      Ops.toast("These settings do not fit the form, so they were put into the YAML box.", "info");
      return;
    }
    set("rl-universe", cfg.universe); set("rl-model", sig.model_id); set("rl-signal-mode", sig.signal_mode);
    $("rl-snapshot").value = "";
    set("rl-strategy", sc.name); set("rl-topk", sc.top_k); set("rl-hold-buffer", sc.hold_rank_buffer); set("rl-buy-threshold", sc.buy_rank_threshold);
    set("rl-max-drop", sc.max_drop_per_rebalance); set("rl-drift-band", sc.weight_drift_band); set("rl-reb-period", sc.rebalance_period); set("rl-reb-offset", sc.rebalance_offset);
    set("rl-max-single", sc.max_single_weight); set("rl-max-sector", sc.max_sector_weight); set("rl-cost-bps", bc.open_cost_bps); set("rl-slippage-bps", bc.slippage_bps);
    set("rl-deal-price", bc.deal_price); set("rl-capital", bc.account);
    $("rl-start").value = bc.start_time < DEFAULT_SPAN.start ? DEFAULT_SPAN.start : bc.start_time; $("rl-end").value = bc.end_time;
    syncYamlFromForm();
    Ops.toast("Settings copied to the form.", "good");
  }

  function syncBufferControlVisibility() {
    const show = $("rl-strategy")?.value === "topk_rank_buffer";
    document.querySelectorAll(".rl-buf-ctl").forEach((el) => { el.style.display = show ? "" : "none"; });
  }

  function syncYamlFromForm() {
    syncBufferControlVisibility();
    const p = formToPayload();
    if (p.yaml_config) return;
    const bufLines = p.strategy === "topk_rank_buffer" ? [
      `  hold_rank_buffer: ${p.hold_rank_buffer}`,
      `  buy_rank_threshold: ${p.buy_rank_threshold}`,
      `  max_drop_per_rebalance: ${p.max_drop_per_rebalance}`,
      `  weight_drift_band: ${p.weight_drift_band}`,
      `  base_weighting: ${p.base_weighting}`,
    ] : [];
    const yamlStr = [
      `experiment_name: ${p.experiment_name}`,
      `run_name: ${p.universe}_${p.model_id.replace("|", "_")}_${p.strategy}_k${p.top_k}`,
      `universe: ${p.universe}`,
      p.data_snapshot_id ? `data_snapshot_id: "${p.data_snapshot_id}"` : `data_snapshot_id: null`,
      `signal:`,
      `  model_id: "${p.model_id}"`,
      `  signal_mode: ${p.signal_mode}`,
      `strategy:`,
      `  name: ${p.strategy}`,
      `  top_k: ${p.top_k}`,
      ...bufLines,
      `  rebalance_period: ${p.rebalance_period}`,
      `  rebalance_offset: ${p.rebalance_offset}`,
      `  max_single_weight: ${p.max_single_weight}`,
      `  max_sector_weight: ${p.max_sector_weight}`,
      `  target_exposure: 1.0`,
      `backtest:`,
      `  start_time: "${p.start_time}"`,
      `  end_time: "${p.end_time}"`,
      `  account: ${p.account}`,
      `  benchmark: SPY`,
      `  deal_price: ${p.deal_price}`,
      `  open_cost_bps: ${p.open_cost_bps}`,
      `  close_cost_bps: ${p.close_cost_bps}`,
      `  slippage_bps: ${p.slippage_bps}`,
      `  signal_shift_days: ${p.signal_shift_days}`,
    ].join("\n");
    $("rl-yaml-editor").value = yamlStr;
  }

  // Actions that need the engine are disabled while it is off, instead of failing after a click
  function setEngineButtons(on) {
    for (const id of ["rl-run-btn", "rl-sync-btn", "rl-select-8-btn"]) {
      const b = $(id);
      if (!b) continue;
      if (b.dataset.tip === undefined) b.dataset.tip = b.title || "";
      b.disabled = !on;
      b.title = on ? b.dataset.tip : "The Qlib engine is off";
    }
  }

  // ---------------------------------------------------------------- status & disclosure
  async function loadStatus() {
    const pill = $("rl-status-pill");
    const meta = $("rl-engine-meta");
    const disc = $("rl-disclosure");
    try {
      const s = await api("/research/status");
      rlState.status = s;
      const m = s.manifest || {};
      setEngineButtons(true);
      pill.textContent = `Qlib REG_US · ${m.data_version || "Ready"}`;
      pill.className = "pill up";
      meta.textContent = `· ${m.start_date || "?"} → ${m.end_date || "?"} (${m.trading_days || 0} trading days · ${m.equity_instruments || 99} stocks + SPY)`;
      // Populate dynamic PIT universe & snapshot selectors
      const uSel = $("rl-universe");
      if (uSel && Array.isArray(s.universes) && s.universes.length) {
        const prev = uSel.value;
        uSel.innerHTML = s.universes.map((u) => `<option value="${esc(u)}" ${u === prev ? "selected" : ""}>${esc(u)}</option>`).join("");
      }
      const snSel = $("rl-snapshot");
      if (snSel && Array.isArray(s.snapshots)) {
        const prev = snSel.value;
        snSel.innerHTML = `<option value="">Latest Snapshot</option>` + s.snapshots.map((sn) =>
          `<option value="${esc(sn.snapshot_id)}" ${sn.snapshot_id === prev ? "selected" : ""}>${esc(sn.snapshot_id)} (${esc(sn.dq_status || "–")})</option>`
        ).join("");
      }
      const sb = s.survivorship_bias || {};
      disc.innerHTML =
        `<b>Point-in-Time &amp; Survivorship Bias Disclosure:</b> ${esc(sb.pit_compliance || "Static 99-stock S&P 500 leaders universe carries survivorship bias.")} ` +
        `<span class="muted">Default execution: T-1 close signal → T open fill (10 bps fee + 5 bps slippage per side); hard caps retain cash without re-normalization.</span>`;
    } catch (err) {
      setEngineButtons(false);
      pill.textContent = "Qlib Engine Offline";
      pill.className = "pill down-bg";
      $("rl-about").open = true;
      disc.innerHTML = `<b>The Qlib engine is off.</b> Backtests, the run history and the benchmark tabs need it. The overview, the forward strategies and most studies use saved results and still work.
        <div class="gap-top">The app tried to start it. Retry, or see <code>data/qlib/logs/engine.log</code> for the reason.</div>
        <div class="gap-top"><button type="button" class="btn-ghost" id="rl-retry">Retry</button> <span class="muted small">${esc(err.message)}</span></div>`;
      $("rl-retry").addEventListener("click", () => window.ResearchLab.onEnter());
      for (const id of ["rl-nav-chart", "rl-dd-chart", "rl-cost-chart", "rl-sector-chart"]) {
        if ($(id) && !rlState.compareData) $(id).innerHTML = `<p class="muted small">Needs the Qlib engine, which is off.</p>`;
      }
      for (const id of ["rl-compare-table", "rl-holdings-table", "rl-trades-table"]) {
        if ($(id) && !rlState.compareData) $(id).innerHTML = `<tbody><tr><td class="muted small">Needs the Qlib engine, which is off.</td></tr></tbody>`;
      }
    }
  }

  // ---------------------------------------------------------------- history & selection
  async function loadHistory(autoOverlay = false) {
    const tbl = $("rl-history-table");
    const cnt = $("rl-history-count");
    if (!rlState.experiments.length) tbl.innerHTML = `<tbody><tr><td class="muted small">Loading. The Qlib engine needs about ten seconds when it has been off.</td></tr></tbody>`;
    try {
      const res = await api("/research/experiments?limit=100");
      rlState.experiments = res.experiments || [];
      cnt.textContent = `· ${rlState.experiments.length} recorded runs`;
      if (autoOverlay && rlState.selectedIds.size === 0 && rlState.experiments.length > 0) {
        selectAcceptance8Runs(false);
      }
      renderHistoryTable();
      if (rlState.section === "runs" && rlState.selectedIds.size > 0) await refreshComparison();
    } catch (err) {
      tbl.innerHTML = `<tr><td class="muted small">The run history needs the Qlib engine. ${esc(err.message)}</td></tr>`;
    }
  }

  function selectAcceptance8Runs(triggerCompare = true) {
    rlState.selectedIds.clear();
    // Prefer latest runs tagged acceptance_8groups, else fall back to most recent 6 runs
    const byName = new Map();
    for (const r of rlState.experiments) {
      if (r.experiment_name === "alphapulse_acceptance_8groups" && !byName.has(r.run_name)) {
        byName.set(r.run_name, r.run_id);
      }
    }
    if (byName.size > 0) {
      for (const rid of byName.values()) rlState.selectedIds.add(rid);
    } else {
      for (const r of rlState.experiments.slice(0, 6)) rlState.selectedIds.add(r.run_id);
    }
    renderHistoryTable();
    if (triggerCompare && rlState.selectedIds.size > 0) refreshComparison();
  }

  function renderHistoryTable() {
    const tbl = $("rl-history-table");
    if (!rlState.experiments.length) {
      tbl.innerHTML = `<thead><tr><th>No recorded runs yet. Start one on the Backtest page.</th></tr></thead>`;
      return;
    }
    const rows = rlState.experiments.map((r) => {
      const m = r.metrics || {};
      const checked = rlState.selectedIds.has(r.run_id) ? "checked" : "";
      const activeCls = rlState.activeDetail && rlState.activeDetail.run_id === r.run_id ? "selected" : "";
      return `<tr class="${activeCls}" data-rid="${esc(r.run_id)}">
        <td><input type="checkbox" class="rl-cmp-chk" data-rid="${esc(r.run_id)}" ${checked}></td>
        <td><a class="btn-link" href="#/research/backtest/${esc(r.run_id)}">${esc(r.run_name || r.run_id.slice(0, 8))}</a>
            <div class="muted small mono">${esc(r.universe || "sp500_leaders99")} · ${esc((r.data_snapshot_id || r.data_version || "").slice(0, 18))} ${r.dq_status ? `· DQ:${esc(r.dq_status)}` : ""}</div></td>
        <td>${esc(r.model_id)} <span class="muted small">(${esc(r.signal_mode)})</span></td>
        <td class="mono small">${esc(r.strategy)} · K=${r.top_k} · ${r.rebalance_period}d+${r.rebalance_offset}</td>
        <td class="mono small">${r.open_cost_bps}/${r.slippage_bps} bp · ${esc(r.deal_price)}</td>
        <td class="num mono ${cls(m.total_return)}">${pct(m.total_return)}</td>
        <td class="num mono ${cls(m.cagr)}">${pct(m.cagr)}</td>
        <td class="num mono">${num(m.sharpe, 2)}</td>
        <td class="num mono down">${pct(m.max_drawdown)}</td>
        <td class="num mono">${pctUnsigned(m.avg_rebalance_turnover)}</td>
        <td class="num mono">${money(m.total_friction_usd)}</td>
        <td>${r.evidence ? `<span class="pill ${(BacktestReport.STATUS[r.evidence] || BacktestReport.STATUS.error)[0]}">${(BacktestReport.STATUS[r.evidence] || BacktestReport.STATUS.error)[1]}</span>` : `<span class="muted small">Not checked</span>`}</td>
        <td><button type="button" class="btn-ghost small rl-repro-btn" data-rid="${esc(r.run_id)}">Repeat</button></td>
      </tr>`;
    }).join("");

    tbl.innerHTML = `<thead><tr>
      <th>Cmp</th><th>Run</th><th>Model &amp; Signal</th><th>Strategy</th><th>Fee/Slip · Fill</th>
      <th class="num">Total Ret</th><th class="num">CAGR</th><th class="num">Sharpe</th>
      <th class="num">MaxDD</th><th class="num">Reb TO</th><th class="num">Friction</th><th>Checks</th><th></th>
    </tr></thead><tbody>${rows}</tbody>`;

    tbl.querySelectorAll(".rl-cmp-chk").forEach((el) => {
      el.addEventListener("change", (ev) => {
        const rid = ev.target.dataset.rid;
        if (ev.target.checked) rlState.selectedIds.add(rid);
        else rlState.selectedIds.delete(rid);
        refreshComparison();
      });
    });
    tbl.querySelectorAll(".rl-repro-btn").forEach((el) => {
      el.addEventListener("click", () => triggerReproduce(el.dataset.rid));
    });
  }

  // ---------------------------------------------------------------- comparison & charts
  async function refreshComparison() {
    const ids = Array.from(rlState.selectedIds);
    $("rl-compare-sub").textContent = ids.length ? `${ids.length} runs` : "Tick runs above to compare them";
    if (!ids.length) {
      rlState.compareData = null;
      $("rl-kpi-tiles").innerHTML = "";
      $("rl-compare-table").innerHTML = "";
      return;
    }
    try {
      const data = await api("/research/experiments/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_ids: ids }),
      });
      rlState.compareData = data;
      renderComparison(data);
    } catch (err) {
      showError($("rl-kpi-tiles"), err);
    }
  }

  function renderComparison(data) {
    if (!data || !data.runs || !data.runs.length) return;
    const primary = data.runs[0];
    const pm = primary.metrics || {};

    $("rl-kpi-tiles").innerHTML = [
      { label: "Selected Primary", value: primary.run_name, hint: `${primary.model_id} · ${primary.strategy}` },
      { label: "Net Total Return", value: pct(pm.total_return), cls: cls(pm.total_return), hint: `Gross: ${pct(pm.gross_total_return)}` },
      { label: "Net CAGR", value: pct(pm.cagr), cls: cls(pm.cagr), hint: `vs SPY: ${pct(pm.excess_cagr_vs_spy)}` },
      { label: "Sharpe / Sortino", value: `${num(pm.sharpe, 2)} / ${num(pm.sortino, 2)}`, hint: `IR vs SPY: ${num(pm.ir_vs_spy, 2)}` },
      { label: "Max Drawdown", value: pct(pm.max_drawdown), cls: "down", hint: `Calmar: ${num(pm.calmar, 2)}` },
      { label: "Total Friction", value: money(pm.total_friction_usd), hint: `Fee ${money(pm.total_commission_usd)} + Slip ${money(pm.total_slippage_usd)}` },
      { label: "Turnover / Cash", value: `${pctUnsigned(pm.avg_rebalance_turnover)} / ${pctUnsigned(pm.avg_cash_weight)}`, hint: `Ann TO: ${num(pm.annualized_turnover, 1)}x` },
      { label: "Cap Audit (Target)", value: `${pctUnsigned(pm.target_max_single_weight)} / ${pctUnsigned(pm.target_max_sector_weight)}`, hint: `Max Single / Sector` },
    ].map((t) => `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value ${t.cls || ""}">${esc(t.value)}</div><div class="hint">${esc(t.hint)}</div></div>`).join("");

    // Comparison table
    const tRows = data.runs.map((r) => {
      const m = r.metrics || {};
      return `<tr>
        <td><b>${esc(r.run_name)}</b><div class="muted small">${esc(r.model_id)} · ${esc(r.strategy)}</div></td>
        <td class="num mono ${cls(m.total_return)}">${pct(m.total_return)}</td>
        <td class="num mono ${cls(m.cagr)}">${pct(m.cagr)}</td>
        <td class="num mono">${num(m.sharpe, 2)}</td>
        <td class="num mono down">${pct(m.max_drawdown)}</td>
        <td class="num mono ${cls(m.excess_return_vs_spy)}">${pct(m.excess_return_vs_spy)}</td>
        <td class="num mono">${pctUnsigned(m.avg_rebalance_turnover)}</td>
        <td class="num mono">${money(m.total_friction_usd)}</td>
      </tr>`;
    }).join("");
    $("rl-compare-table").innerHTML = `<thead><tr>
      <th>Experiment</th><th class="num">Total Ret</th><th class="num">CAGR</th><th class="num">Sharpe</th>
      <th class="num">MaxDD</th><th class="num">vs SPY</th><th class="num">Reb TO</th><th class="num">Cost+Slip</th>
    </tr></thead><tbody>${tRows}</tbody>`;

    renderComparisonCharts(data);
  }

  function renderComparisonCharts(data) {
    if (!data || !data.dates || !data.dates.length) return;
    const p = palette();
    const dates = data.dates;
    const navSeries = [];
    const ddSeries = [];

    let idx = 0;
    for (const r of data.runs) {
      const s = data.series[r.run_id];
      if (!s) continue;
      const color = RL_COLORS[idx % RL_COLORS.length];
      navSeries.push({ name: s.run_name, type: "line", data: s.nav, showSymbol: false, lineStyle: { width: 2, color }, itemStyle: { color } });
      ddSeries.push({ name: s.run_name, type: "line", data: s.drawdown.map((v) => (v == null ? null : +(v * 100).toFixed(2))), showSymbol: false, lineStyle: { width: 1.7, color }, itemStyle: { color } });
      idx++;
    }
    if (data.benchmarks && data.benchmarks.SPY) {
      navSeries.push({ name: "SPY (Ref)", type: "line", data: data.benchmarks.SPY.nav, showSymbol: false, lineStyle: { width: 1.5, type: "dashed", color: p.muted }, itemStyle: { color: p.muted } });
      ddSeries.push({ name: "SPY (Ref)", type: "line", data: data.benchmarks.SPY.drawdown.map((v) => (v == null ? null : +(v * 100).toFixed(2))), showSymbol: false, lineStyle: { width: 1.3, type: "dashed", color: p.muted }, itemStyle: { color: p.muted } });
    }

    rlChart("nav", $("rl-nav-chart")).setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "axis" },
      legend: { type: "scroll", top: 0, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 52, right: 16, top: 34, bottom: 26 },
      xAxis: { type: "category", data: dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
      yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) + "x" }), splitLine: { lineStyle: { color: p.line } } },
      series: navSeries,
    }, true);

    rlChart("dd", $("rl-dd-chart")).setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => (v == null ? "–" : v.toFixed(2) + "%") },
      legend: { type: "scroll", top: 0, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 52, right: 16, top: 34, bottom: 26 },
      xAxis: { type: "category", data: dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
      yAxis: { type: "value", max: 0, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(0) + "%" }), splitLine: { lineStyle: { color: p.line } } },
      series: ddSeries,
    }, true);

    // Primary run turnover + cumulative commission & slippage
    const first = data.runs[0];
    const fs = data.series[first.run_id];
    if (fs) {
      rlChart("cost", $("rl-cost-chart")).setOption({
        animation: false,
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 } },
        grid: { left: 56, right: 56, top: 34, bottom: 26 },
        xAxis: { type: "category", data: dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
        yAxis: [
          { type: "value", name: "Cum USD", nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p, { formatter: (v) => "$" + (v / 1000).toFixed(0) + "k" }), splitLine: { lineStyle: { color: p.line } } },
          { type: "value", name: "Turnover", nameTextStyle: { color: p.muted, fontSize: 10 }, axisLabel: axisLabel(p, { formatter: (v) => (v * 100).toFixed(0) + "%" }), splitLine: { show: false } },
        ],
        series: [
          { name: "Cum Commission ($)", type: "line", data: fs.cum_commission_usd, showSymbol: false, lineStyle: { width: 2, color: p.warn }, itemStyle: { color: p.warn } },
          { name: "Cum Slippage ($)", type: "line", data: fs.cum_slippage_usd, showSymbol: false, lineStyle: { width: 2, color: p.down }, itemStyle: { color: p.down } },
          { name: "Daily Turnover", type: "bar", yAxisIndex: 1, data: fs.turnover, itemStyle: { color: p.accentSoft } },
        ],
      }, true);
    }
    resizeRlCharts();
  }

  // ---------------------------------------------------------------- experiment drilldown (holdings & trades)
  async function loadExperimentDetail(runId) {
    try {
      const detail = await api(`/research/experiments/${encodeURIComponent(runId)}`);
      if (rlState.wantedRun && rlState.wantedRun !== runId) return;       // another run was opened in the meantime
      rlState.activeDetail = detail;
      document.querySelector(".br-detail").hidden = false;
      BacktestReport.render($("br-report"), detail, {
        load: (d) => applyConfig(d.config, d.yaml_config),
        repeat: (d) => triggerReproduce(d.run_id),
        compare: (d) => { rlState.selectedIds.add(d.run_id); location.hash = "#/research/runs"; },
      });
      renderDetailHoldings(detail);
      renderDetailTrades(detail);
    } catch (err) {
      document.querySelector(".br-detail").hidden = true;
      $("br-report").innerHTML = `<div class="card"><p class="error small">${esc(err.message)}</p></div>`;
    }
  }

  function renderDetailHoldings(detail) {
    const sel = $("rl-hold-date");
    const dates = detail.position_dates || [];
    sel.innerHTML = dates.slice().reverse().map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
    const renderDate = (dt) => {
      const rows = (detail.positions_by_date || {})[dt] || [];
      const capSingle = detail.config?.strategy?.max_single_weight ?? 0.10;
      const capSector = detail.config?.strategy?.max_sector_weight ?? 0.30;
      const secTotals = {};
      for (const r of rows) {
        secTotals[r.sector] = (secTotals[r.sector] || 0) + Number(r.weight || 0);
      }
      const cashW = rows.length ? Number(rows[0].cash_weight_day || 0) : 1.0;
      if (cashW > 0.001) secTotals["Cash"] = cashW;

      const p = palette();
      const secKeys = Object.keys(secTotals).sort((a, b) => secTotals[b] - secTotals[a]);
      rlChart("sector", $("rl-sector-chart")).setOption({
        animation: false,
        tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => v.toFixed(2) + "%" },
        grid: { left: 160, right: 24, top: 14, bottom: 24 },
        xAxis: { type: "value", max: Math.max(35, Math.ceil(capSector * 100) + 5), axisLabel: axisLabel(p, { formatter: (v) => v + "%" }), splitLine: { lineStyle: { color: p.line } } },
        yAxis: { type: "category", data: secKeys, inverse: true, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
        series: [{
          type: "bar",
          data: secKeys.map((k) => ({
            value: +(secTotals[k] * 100).toFixed(2),
            itemStyle: { color: k === "Cash" ? p.muted : (secTotals[k] > capSector + 0.01 ? p.down : p.accent) },
          })),
          markLine: { silent: true, symbol: "none", lineStyle: { type: "dashed", color: p.warn }, data: [{ xAxis: +(capSector * 100).toFixed(1), label: { formatter: `Cap ${(capSector * 100).toFixed(0)}%`, color: p.warn } }] },
        }],
      }, true);

      const hRows = rows.map((r) => `<tr>
        <td class="mono"><b>${esc(r.ticker)}</b></td>
        <td>${esc(r.sector)}</td>
        <td class="num mono">${num(r.adj_shares, 1)}</td>
        <td class="num mono">${money(r.market_value_usd)}</td>
        <td class="num mono ${r.weight > capSingle + 0.01 ? "warn-text" : ""}">${pctUnsigned(r.weight, 2)}</td>
      </tr>`).join("");
      $("rl-holdings-table").innerHTML = `<thead><tr><th>Ticker</th><th>GICS Sector</th><th class="num">Adj Shares</th><th class="num">Market Value</th><th class="num">Weight</th></tr></thead><tbody>${hRows || '<tr><td colspan="5" class="muted">100% Cash on this date</td></tr>'}</tbody>`;
    };
    sel.onchange = () => renderDate(sel.value);
    if (dates.length) renderDate(dates[dates.length - 1]);
  }

  function renderDetailTrades(detail) {
    const trades = (detail.trades || []).slice().reverse();
    const tRows = trades.slice(0, 250).map((t) => `<tr>
      <td class="mono small">${esc(t.signal_date)}</td>
      <td class="mono small">${esc(t.trade_date)}</td>
      <td class="mono small">${esc(t.settlement_date)}</td>
      <td class="mono"><b>${esc(t.ticker)}</b></td>
      <td><span class="pill ${t.side === "BUY" ? "side-buy" : "side-sell"}">${esc(t.side)}</span></td>
      <td class="num mono">${num(t.raw_shares, 0)}</td>
      <td class="num mono">${money(t.trade_value_usd)}</td>
      <td class="num mono">${money(t.commission_usd, 2)}</td>
      <td class="num mono">${money(t.slippage_usd, 2)}</td>
    </tr>`).join("");
    $("rl-trades-table").innerHTML = `<thead><tr>
      <th>Signal Date</th><th>Trade Date</th><th>Settle Date</th><th>Ticker</th><th>Side</th>
      <th class="num">Raw Shs</th><th class="num">Notional</th><th class="num">Fee</th><th class="num">Slippage</th>
    </tr></thead><tbody>${tRows || '<tr><td colspan="9" class="muted">No trades recorded.</td></tr>'}</tbody>`;
  }

  // ---------------------------------------------------------------- validation suites panel
  async function loadBenchmarks() {
    try {
      const b = await api("/research/benchmarks");
      rlState.benchmarks = b;
      if (b.legacy_cross_validation) rlState.crossVal = b.legacy_cross_validation;
      renderAuditPanel();
    } catch (err) {
      // These tabs have their own data; an offline Qlib engine must not wipe them
      if (!OWN_DATA_TABS.includes(rlState.activeAuditTab)) showError($("rl-audit-panel"), err);
    }
  }

  async function loadLowTurnover() {
    try {
      rlState.lowTurnover = await api("/research/low-turnover");
      if (rlState.activeAuditTab === "lowturnover") renderAuditPanel();
    } catch (err) {
      rlState.lowTurnover = { available: false, message: err.message };
    }
  }

  async function loadModelCompare() {
    try {
      rlState.modelCompare = await api("/research/model-comparison");
      if (rlState.activeAuditTab === "modelcompare") renderAuditPanel();
    } catch (err) {
      rlState.modelCompare = { available: false, message: err.message };
    }
  }

  async function loadEvents() {
    try {
      rlState.events = await api("/research/event-study");
      if (rlState.activeAuditTab === "events") renderAuditPanel();
    } catch (err) {
      rlState.events = { available: false, message: err.message };
    }
  }

  function renderEventsTab(el) {
    const ev = rlState.events;
    if (!ev || !ev.available) {
      el.innerHTML = `<p class="muted small">${esc(ev?.message || "Phase 5 event study not available yet.")}</p>`;
      return;
    }
    const tr = ev.training || {};
    const earn = tr.earnings || {};
    const timing = earn.timing_audit || {};
    const rev = earn.revisions || {};
    const diag = tr.signal_diagnostics || {};
    const bt = ev.backtest;
    const news = ev.news || {};
    const cov = news.coverage || {};
    const ec = news.event_class || {};
    const ret = ec.returns || {};
    const armLabel = { base32: "Ridge · Base32", base32_earnings: "Ridge · Base32 + Earnings" };

    const btRows = [];
    const deltaRows = [];
    if (bt) {
      for (const [split, sec] of Object.entries(bt.sections || {})) {
        for (const arm of ["base32", "base32_earnings"]) {
          const g = (sec.groups || {})[arm];
          if (!g) continue;
          const s = g.offset_5_summary || {};
          btRows.push(`<tr><td class="mono small">${esc(split)}</td><td><b>${esc(armLabel[arm])}</b></td>
            <td class="num mono">${_fmtRangePct(s.cagr)}</td><td class="num mono">${_fmtRangeNum(s.sharpe)}</td>
            <td class="num mono">${pct(s.max_drawdown?.median)}</td><td class="num mono">${pct(s.annualized_turnover?.median, 0)}</td>
            <td class="num mono">${pct(s.cost_drag_cagr?.median)}</td></tr>`);
        }
        const pd = sec.paired || {};
        const o = pd.offset_5_summary || {};
        deltaRows.push(`<tr><td class="mono small">${esc(split)}</td><td class="num mono">${_fmtDeltaPp(o.delta_cagr)}</td>
          <td class="num mono">${_fmtDeltaPp(o.delta_gross_cagr)}</td><td class="num mono">${_fmtDeltaPp(o.cost_savings_cagr)}</td>
          <td class="num mono">${num(o.delta_sharpe?.median, 3)}</td>
          <td class="mono small">${esc(pd.win_counts?.offsets_cagr_improved || "–")} CAGR · ${esc(pd.win_counts?.offsets_sharpe_improved || "–")} Sharpe</td></tr>`);
      }
    }
    const icRows = Object.entries(diag.paired_ic || {}).map(([w, v]) => {
      const b = diag.by_arm?.base32?.[w] || {};
      const e = diag.by_arm?.base32_earnings?.[w] || {};
      return `<tr><td class="mono small">${esc(w)}</td><td class="num mono">${num(b.rank_ic_mean, 4)}</td><td class="num mono">${num(e.rank_ic_mean, 4)}</td>
        <td class="num mono ${cls(v.mean_ic_diff)}">${num(v.mean_ic_diff, 4)}</td><td class="num mono">${num(v.nw_t, 2)}</td></tr>`;
    }).join("");
    const featRows = Object.entries(tr.earnings_feature_ic || {}).map(([f, v]) => `<tr><td class="mono small">${esc(f)}</td>
      <td class="num mono">${num(v.ic_2012_2021_mean, 4)}</td><td class="num mono">${num(v.ic_2012_2021_nw_t, 2)}</td>
      <td class="num mono">${num(v.ic_by_year?.["2024"], 4)}</td><td class="num mono">${num(v.ic_by_year?.["2025"], 4)}</td><td class="num mono">${num(v.ic_by_year?.["2026"], 4)}</td></tr>`).join("");
    const carRow = (k, label) => {
      const v = ret[k] || {};
      return `<tr><td>${esc(label)}</td><td class="num mono">${v.n ?? "–"}</td><td class="num mono ${cls(v.mean_bp)}">${v.mean_bp ?? "–"}</td>
        <td class="num mono">${v.t_stat ?? "–"}</td><td class="num mono">${v.t_stat_session_clustered ?? "–"}</td></tr>`;
    };

    el.innerHTML = `
      <p class="muted small">${esc(tr.label || "")}. Same universe, Ridge model, identical prediction cells, frozen P4 low-turnover rule, 10+5 bp/side costs, 5 start-date offsets. LLM spend ¥0.</p>
      <div class="grid2 gap-top">
        <div class="sub-card">
          <h4 class="subhead">Native Qlib · 5-Offset Median [min, max]</h4>
          ${bt ? `<div class="table-wrap"><table class="table"><thead><tr><th>Window</th><th>Arm</th><th class="num">Net CAGR</th><th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">Turnover</th><th class="num">Cost Drag</th></tr></thead><tbody>${btRows.join("")}</tbody></table></div>
          <h4 class="subhead gap-top">Paired Δ (Earnings − Base32)</h4>
          <div class="table-wrap"><table class="table"><thead><tr><th>Window</th><th class="num">ΔNet CAGR</th><th class="num">ΔGross</th><th class="num">Cost Save</th><th class="num">ΔSharpe</th><th>Offsets improved</th></tr></thead><tbody>${deltaRows.join("")}</tbody></table></div>`
          : `<p class="muted small">Qlib comparison not run yet: <code>.venv-qlib\\Scripts\\python -m qlib_engine.benchmarks.run_phase5_event_comparison</code></p>`}
        </div>
        <div class="sub-card">
          <h4 class="subhead">Signal Rank IC (5d) · Paired Daily Difference</h4>
          <div class="table-wrap"><table class="table"><thead><tr><th>Window</th><th class="num">Base32</th><th class="num">+Earnings</th><th class="num">Δ IC</th><th class="num">NW t</th></tr></thead><tbody>${icRows}</tbody></table></div>
          <h4 class="subhead gap-top">Earnings Features (standalone IC)</h4>
          <div class="table-wrap"><table class="table"><thead><tr><th>Feature</th><th class="num">IC 12–21</th><th class="num">NW t</th><th class="num">2024</th><th class="num">2025</th><th class="num">2026</th></tr></thead><tbody>${featRows}</tbody></table></div>
        </div>
      </div>
      <div class="grid2 gap-top">
        <div class="sub-card">
          <h4 class="subhead">SEC Earnings Data Audit</h4>
          <ul class="small">
            <li>Disclosure timing: ${timing.n_match_recomputed_nyse_session ?? "–"}/${timing.n_checked ?? "–"} filings match the NYSE session re-derived from the SEC acceptance time; ${timing.fact_rows_delayed_by_rule ?? 0} facts delayed by the max(stored, acceptance) rule; ${timing.n_without_acceptance_timestamp ?? "–"} filings use the after-close fallback.</li>
            <li>Revisions: ${rev.event_concept_restated_facts ?? "–"} restated facts kept; ${rev.revision_versions ?? "–"} stand-alone amendment versions of ${rev.feature_versions ?? "–"} feature versions (${rev.securities_with_events ?? "–"} securities).</li>
            <li>Consensus surprise: ${earn.consensus_available ? "available" : "not computed (no point-in-time consensus source)"}.</li>
          </ul>
        </div>
        <div class="sub-card">
          <h4 class="subhead">News Snapshot · Earnings-News Event Study</h4>
          <p class="small">${esc(cov.first_published || "")} → ${esc(cov.last_published || "")} · ${cov.n_items_clean ?? "–"} clean items · ${cov.n_securities ?? "–"} securities (${cov.sp500_pit_active_coverage_pct ?? "–"}% of active S&amp;P 500). ${ec.distinct_events ?? 0} SEC-verified earnings events (${num((ec.verification_rate || 0) * 100, 1)}% of candidate headlines verified).</p>
          <div class="table-wrap"><table class="table"><thead><tr><th>Abnormal return (open T+1 → T+1+h)</th><th class="num">n</th><th class="num">Mean bp</th><th class="num">t</th><th class="num">t (date-clustered)</th></tr></thead><tbody>
            ${carRow("all_5d_vs_spy", "5d vs SPY")}${carRow("all_5d_vs_peer_ew", "5d vs covered peers EW")}${carRow("placebo_5d_vs_peer_ew", "Placebo 5d (random sessions)")}${carRow("all_1d_vs_peer_ew", "1d vs covered peers EW")}
          </tbody></table></div>
          <p class="muted small">${esc(news.decision || "")}</p>
        </div>
      </div>
      ${bt ? `<div class="sub-card gap-top"><h4 class="subhead">Net Equity (Offset 0 · 2024–2026)</h4><p class="muted small">One of five start-date offsets, and the most favourable one for the earnings arm; use the paired 5-offset Δ above for the verdict.</p><div id="rl-ev-nav-chart" class="chart chart-mid"></div></div>` : ""}`;

    if (bt && bt.nav_curves_retro_o0) {
      const p = palette();
      const curves = bt.nav_curves_retro_o0;
      const ref = curves.base32 || curves.base32_earnings;
      if (ref) {
        const series = [
          ["base32", "Base32", p.muted || "#888", "dashed"],
          ["base32_earnings", "Base32 + Earnings", p.accent || "#4c8bf5", "solid"],
        ].filter(([k]) => curves[k]).map(([k, label, color, ltype]) => ({
          name: label, type: "line", data: curves[k].nav_net, showSymbol: false, lineStyle: { width: 1.8, type: ltype, color }, itemStyle: { color },
        }));
        if (ref.spy_nav) series.push({ name: "SPY", type: "line", data: ref.spy_nav, showSymbol: false, lineStyle: { width: 1.2, type: "dotted", color: p.lineStrong }, itemStyle: { color: p.lineStrong } });
        rlChart("evNav", $("rl-ev-nav-chart")).setOption({
          animation: false,
          tooltip: { ...tooltipBase(p), trigger: "axis" },
          legend: { top: 0, textStyle: { color: p.muted, fontSize: 10 } },
          grid: { left: 48, right: 14, top: 28, bottom: 26 },
          xAxis: { type: "category", data: ref.dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
          yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) + "x" }), splitLine: { lineStyle: { color: p.line } } },
          series,
        }, true);
      }
    }
    resizeRlCharts();
  }

  function _fmtRangePct(s, digits = 2) {
    if (!s) return "–";
    return `${pct(s.median, digits)} <span class="muted small">[${(s.min * 100).toFixed(1)}, ${(s.max * 100).toFixed(1)}%]</span>`;
  }

  function _fmtRangeNum(s, digits = 2) {
    if (!s) return "–";
    return `${num(s.median, digits)} <span class="muted small">[${num(s.min, digits)}, ${num(s.max, digits)}]</span>`;
  }

  function _fmtDeltaPp(s) {
    if (!s) return "–";
    const pp = s.median * 100;
    const sign = pp >= 0 ? "+" : "";
    return `<span class="${cls(s.median)}">${sign}${pp.toFixed(2)}pp</span> <span class="muted small">[${(s.min * 100).toFixed(2)}, ${(s.max * 100).toFixed(2)}]</span>`;
  }

  function renderLowTurnoverTab(el) {
    const lt = rlState.lowTurnover;
    if (!lt || !lt.available) {
      el.innerHTML = `<p class="muted small">${esc(lt?.message || "Phase 4 Step 1 Low-Turnover report not available yet. Run `.venv-qlib\\Scripts\\python -m qlib_engine.benchmarks.run_low_turnover_study`.")}</p>`;
      return;
    }
    const dev = lt.dev_selection || {};
    const retro = lt.retrospective_2024_2026 || {};
    const groups = retro.groups || {};
    const paired = retro.paired || {};
    const fw = lt.forward_shadow || {};
    const wp = dev.winner_params || {};

    const gOrder = ["base32_baseline", "base32_low_turnover", "deepseek_baseline", "deepseek_low_turnover"];
    const gRows = gOrder.filter((k) => groups[k]).map((k) => {
      const g = groups[k];
      const o = g.offset_5_summary || {};
      return `<tr>
        <td><b>${esc(g.label)}</b><div class="muted small mono">${g.n_runs} Qlib runs (5 seeds × 5 offsets)</div></td>
        <td class="num mono ${_fmtRangePct ? cls(o.cagr?.median) : ""}">${_fmtRangePct(o.cagr)}</td>
        <td class="num mono">${_fmtRangeNum(o.sharpe, 3)}</td>
        <td class="num mono down">${_fmtRangePct(o.max_drawdown)}</td>
        <td class="num mono">${pctUnsigned(o.annualized_turnover?.median, 1)} <span class="muted small">[${(o.annualized_turnover?.min * 100).toFixed(0)}–${(o.annualized_turnover?.max * 100).toFixed(0)}%]</span></td>
        <td class="num mono">${money(o.total_friction_usd?.median)} <span class="muted small">(${pctUnsigned(o.cost_drag_cagr?.median, 2)}/yr)</span></td>
        <td class="num mono">${num(o.avg_holdings?.median, 1)} <span class="muted small">[${g.global_min_holdings}–${g.global_max_holdings}]</span></td>
        <td class="num mono">${pctUnsigned(o.avg_cash_weight?.median, 1)} <span class="muted small">(max ${pctUnsigned(g.global_max_cash_weight, 1)})</span></td>
      </tr>`;
    }).join("");

    const pOrder = [
      "q1_base32_low_minus_base",
      "q1_deepseek_low_minus_base",
      "q2_deepseek_minus_base32_under_baseline",
      "q2_deepseek_minus_base32_under_low_turnover",
    ];
    const pRows = pOrder.filter((k) => paired[k]).map((k) => {
      const p = paired[k];
      const o = p.offset_5_summary || {};
      const wc = p.win_counts || {};
      return `<tr>
        <td><b>${esc(p.label)}</b><div class="muted small mono">Paired by (seed, offset) · Wilcoxon p(Sharpe)=${p.wilcoxon_p_sharpe == null ? "–" : num(p.wilcoxon_p_sharpe, 4)}</div></td>
        <td class="num mono">${_fmtDeltaPp(o.delta_cagr)}</td>
        <td class="num mono">${_fmtDeltaPp(o.delta_gross_cagr)}</td>
        <td class="num mono">${_fmtDeltaPp(o.cost_savings_cagr)}</td>
        <td class="num mono ${cls(o.delta_sharpe?.median)}">${o.delta_sharpe?.median >= 0 ? "+" : ""}${num(o.delta_sharpe?.median, 3)} <span class="muted small">[${num(o.delta_sharpe?.min, 3)}, ${num(o.delta_sharpe?.max, 3)}]</span></td>
        <td class="num mono">${num(o.turnover_reduction_pct?.median, 1)}%</td>
        <td class="num mono">${money(o.friction_savings_usd?.median)}</td>
        <td class="num mono small">${esc(wc.pairs_sharpe_improved || "–")} pairs · ${esc(wc.offsets_sharpe_improved || "–")} off</td>
      </tr>`;
    }).join("");

    const devRows = (dev.candidates || []).map((c) => {
      const isWin = c.id === dev.winner_id;
      return `<tr class="${isWin ? "selected" : ""}">
        <td><b>${esc(c.label)}</b> ${isWin ? '<span class="pill up">FROZEN WINNER</span>' : ""}</td>
        <td class="num mono ${cls(c.offset_5_cagr_median)}">${pct(c.offset_5_cagr_median)}</td>
        <td class="num mono">${num(c.offset_5_sharpe_median, 3)}</td>
        <td class="num mono down">${pct(c.offset_5_mdd_median)}</td>
        <td class="num mono">${pctUnsigned(c.offset_5_turnover_median, 1)} (${num(c.turnover_reduction_pct, 1)}% cut)</td>
        <td class="num mono">${num(c.avg_holdings_median, 1)} / ${pctUnsigned(c.avg_cash_median, 1)}</td>
      </tr>`;
    }).join("");

    el.innerHTML = `
      <div class="tiles">
        <div class="tile"><div class="label">Frozen Dev Winner (2022–2023)</div><div class="value">${esc(dev.winner_id || "–")}</div><div class="hint">Hold≤${wp.hold_rank_buffer} · Buy≤${wp.buy_rank_threshold} · Drop≤${wp.max_drop_per_rebalance} · Band=${((wp.weight_drift_band || 0) * 100).toFixed(1)}%</div></div>
        <div class="tile"><div class="label">Universe &amp; Execution</div><div class="value">sp500_pit · Qlib</div><div class="hint">T-1 Close → T Open · 10bp Fee + 5bp Slip/side · 10%/30% Caps</div></div>
        <div class="tile"><div class="label">LLM Spend / Live Model</div><div class="value up">¥0.00 · Untouched</div><div class="hint">Frozen YAML SHA: ${esc((dev.frozen_yaml_sha256 || "").slice(0, 12))}</div></div>
        <div class="tile"><div class="label">Forward Shadow (&gt;2026-12-14)</div><div class="value">${esc(fw.status || "READY")}</div><div class="hint">Latest Bar: ${esc(fw.latest_qlib_calendar_date || "2026-12-14")} · New Days: ${fw.post_freeze_trading_days_available ?? 0}</div></div>
      </div>

      <h4 class="subhead gap-top">Retrospective Validation (2024-01-03 → 2026-12-14 · Zero Tuning) — 5-Offset Median &amp; [Min, Max]</h4>
      <div class="table-wrap"><table class="table"><thead><tr>
        <th>Signal &amp; Strategy</th><th class="num">Net CAGR (5-Off)</th><th class="num">Net Sharpe</th>
        <th class="num">MaxDD</th><th class="num">Ann Turnover</th><th class="num">Trading Cost</th>
        <th class="num">Holdings [Min–Max]</th><th class="num">Avg Cash (Max)</th>
      </tr></thead><tbody>${gRows}</tbody></table></div>

      <h4 class="subhead gap-top">Exact Paired Comparison: ΔNet CAGR = ΔGross CAGR + Cost Savings CAGR</h4>
      <div class="table-wrap"><table class="table"><thead><tr>
        <th>Paired Contrast (LHS − RHS)</th><th class="num">ΔNet CAGR</th><th class="num">ΔGross CAGR</th>
        <th class="num">Cost Savings</th><th class="num">ΔNet Sharpe</th><th class="num">TO Cut</th>
        <th class="num">Fee+Slip Saved</th><th class="num">Sharpe Win Rate</th>
      </tr></thead><tbody>${pRows}</tbody></table></div>

      <div class="grid2 gap-top">
        <div class="sub-card">
          <h4 class="subhead">Gross Return Change vs Trading Cost Savings (pp/yr, 5-Offset Median)</h4>
          <div id="rl-lt-decomp-chart" class="chart chart-mid"></div>
        </div>
        <div class="sub-card">
          <h4 class="subhead">Representative Net Equity Curves (Seed 3001 · Offset 0 · 2024–2026)</h4>
          <div id="rl-lt-nav-chart" class="chart chart-mid"></div>
        </div>
      </div>

      <details class="gap-top">
        <summary class="small muted">Development-Only Parameter Selection Audit (2022-01-04 → 2023-12-29 · Base32 Only)</summary>
        <div class="table-wrap gap-top"><table class="table"><thead><tr>
          <th>Candidate</th><th class="num">Dev Net CAGR</th><th class="num">Dev Net Sharpe</th>
          <th class="num">Dev MaxDD</th><th class="num">Dev Ann Turnover</th><th class="num">Holdings / Cash</th>
        </tr></thead><tbody>${devRows}</tbody></table></div>
      </details>`;

    // Render ECharts visualizations for Low-Turnover tab
    const p = palette();
    const q1a = paired.q1_base32_low_minus_base?.offset_5_summary;
    const q1b = paired.q1_deepseek_low_minus_base?.offset_5_summary;
    const q2a = paired.q2_deepseek_minus_base32_under_baseline?.offset_5_summary;
    const q2b = paired.q2_deepseek_minus_base32_under_low_turnover?.offset_5_summary;
    if (q1a && q1b) {
      const cats = ["Base32\n(Low−Base)", "DeepSeek\n(Low−Base)", "DS−Base32\n(Baseline)", "DS−Base32\n(Low-TO)"];
      const items = [q1a, q1b, q2a, q2b];
      rlChart("ltDecomp", $("rl-lt-decomp-chart")).setOption({
        animation: false,
        tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => (v == null ? "–" : `${v >= 0 ? "+" : ""}${v.toFixed(2)} pp`) },
        legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 } },
        grid: { left: 48, right: 16, top: 32, bottom: 38 },
        xAxis: { type: "category", data: cats, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
        yAxis: { type: "value", axisLabel: axisLabel(p, { formatter: (v) => v + "pp" }), splitLine: { lineStyle: { color: p.line } } },
        series: [
          { name: "ΔGross CAGR", type: "bar", data: items.map((x) => +(x.delta_gross_cagr.median * 100).toFixed(2)), itemStyle: { color: "#3b82f6" } },
          { name: "Cost Savings", type: "bar", data: items.map((x) => +(x.cost_savings_cagr.median * 100).toFixed(2)), itemStyle: { color: "#10b981" } },
          { name: "ΔNet CAGR", type: "bar", data: items.map((x) => +(x.delta_cagr.median * 100).toFixed(2)), itemStyle: { color: "#f59e0b" } },
        ],
      }, true);
    }

    const curves = lt.representative_nav_curves_s3001_o0 || {};
    const refCurve = curves.base32_baseline || Object.values(curves)[0];
    if (refCurve && Array.isArray(refCurve.dates)) {
      const navSeries = [];
      const defs = [
        ["base32_baseline", "Base32 Baseline", "#94a3b8", "dashed"],
        ["base32_low_turnover", "Base32 Low-TO", "#3b82f6", "solid"],
        ["deepseek_baseline", "DeepSeek Baseline", "#f59e0b", "dashed"],
        ["deepseek_low_turnover", "DeepSeek Low-TO", "#10b981", "solid"],
      ];
      for (const [k, label, color, ltype] of defs) {
        if (curves[k]) {
          navSeries.push({ name: label, type: "line", data: curves[k].nav_net, showSymbol: false, lineStyle: { width: ltype === "solid" ? 2.2 : 1.5, type: ltype, color }, itemStyle: { color } });
        }
      }
      if (refCurve.spy_nav) {
        navSeries.push({ name: "SPY Ref", type: "line", data: refCurve.spy_nav, showSymbol: false, lineStyle: { width: 1.3, type: "dotted", color: p.muted }, itemStyle: { color: p.muted } });
      }
      rlChart("ltNav", $("rl-lt-nav-chart")).setOption({
        animation: false,
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        legend: { type: "scroll", top: 0, textStyle: { color: p.muted, fontSize: 10 } },
        grid: { left: 48, right: 14, top: 32, bottom: 26 },
        xAxis: { type: "category", data: refCurve.dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
        yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) + "x" }), splitLine: { lineStyle: { color: p.line } } },
        series: navSeries,
      }, true);
    }
    resizeRlCharts();
  }

  function renderModelCompareTab(el) {
    const mc = rlState.modelCompare;
    if (!mc || !mc.available) {
      el.innerHTML = `<p class="muted small">${esc(mc?.message || "Phase 4 Step 2 report not available yet. Run `.venv-qlib\\Scripts\\python -m qlib_engine.benchmarks.run_phase4_model_and_forward`.")}</p>`;
      return;
    }
    const retro = mc.retrospective_2024_2026 || {};
    const arms = retro.arms || {};
    const mCons = retro.paired_model_contrasts || {};
    const fCons = retro.paired_factor_contrasts || {};
    const fw = mc.forward_shadow || {};
    const tracked = fw.tracked_strategies || [];
    const commonCmp = fw.common_window_comparison || {};
    const first5d = fw.first_5d_holding_comparison || {};
    const schedInfo = fw.scheduler_status || {};
    const replayBox = fw.replay_archive_2026_12_15_to_16 || {};
    const replayStrats = replayBox.strategies || [];
    const auditBox = fw.timestamp_audit || {};
    const auditFindings = auditBox.findings || [];

    const armKeys = [
      "ridge__base32", "ridge__base32_deepseek_pareto",
      "lgbm_reg__base32", "lgbm_reg__base32_deepseek_pareto",
      "lgbm_ranker__base32", "lgbm_ranker__base32_deepseek_pareto",
      "ensemble__base32", "ensemble__base32_deepseek_pareto",
    ].filter((k) => arms[k]);

    const armRows = armKeys.map((k) => {
      const a = arms[k];
      const o = a.offset_5_summary || {};
      return `<tr>
        <td><b>${esc(a.model_label)}</b><div class="muted small">${esc(a.feature_label)}</div></td>
        <td class="num mono ${cls(o.cagr?.median)}">${_fmtRangePct(o.cagr)}</td>
        <td class="num mono">${_fmtRangeNum(o.sharpe, 3)}</td>
        <td class="num mono down">${_fmtRangePct(o.max_drawdown)}</td>
        <td class="num mono">${pctUnsigned(o.annualized_turnover?.median, 1)} <span class="muted small">(${pctUnsigned(o.avg_rebalance_turnover?.median, 1)}/reb)</span></td>
        <td class="num mono">${money(o.total_friction_usd?.median)} <span class="muted small">(${pctUnsigned(o.cost_drag_cagr?.median, 2)}/yr)</span></td>
        <td class="num mono">${num(o.mean_rank_ic?.median, 4)}</td>
        <td class="num mono">${num(o.avg_holdings?.median, 1)} / ${pctUnsigned(o.avg_cash_weight?.median, 1)}</td>
      </tr>`;
    }).join("");

    const mOrder = [
      "base32__lgbm_reg_minus_ridge",
      "base32__lgbm_ranker_minus_ridge",
      "base32__ensemble_minus_ridge",
      "base32__lgbm_ranker_minus_ensemble",
      "base32_deepseek_pareto__lgbm_reg_minus_ridge",
      "base32_deepseek_pareto__lgbm_ranker_minus_ridge",
      "base32_deepseek_pareto__ensemble_minus_ridge",
      "base32_deepseek_pareto__lgbm_ranker_minus_ensemble",
    ].filter((k) => mCons[k]);

    const _contrastRow = (c) => {
      const o = c.offset_5_summary || {};
      const wc = c.win_counts || {};
      return `<tr>
        <td><b>${esc(c.label)}</b></td>
        <td class="num mono">${_fmtDeltaPp(o.delta_cagr)}</td>
        <td class="num mono">${_fmtDeltaPp(o.delta_gross_cagr)}</td>
        <td class="num mono">${_fmtDeltaPp(o.cost_savings_cagr)}</td>
        <td class="num mono ${cls(o.delta_sharpe?.median)}">${o.delta_sharpe?.median >= 0 ? "+" : ""}${num(o.delta_sharpe?.median, 3)} <span class="muted small">[${num(o.delta_sharpe?.min, 3)}, ${num(o.delta_sharpe?.max, 3)}]</span></td>
        <td class="num mono small">${esc(wc.offsets_cagr_improved || "–")} CAGR · ${esc(wc.offsets_sharpe_improved || "–")} Sh</td>
      </tr>`;
    };

    const mRows = mOrder.map((k) => _contrastRow(mCons[k])).join("");
    const fRows = ["ridge", "lgbm_reg", "lgbm_ranker", "ensemble"]
      .map((m) => fCons[`${m}__deepseek_minus_base32`])
      .filter(Boolean)
      .map(_contrastRow)
      .join("");

    const liveRows = tracked.map((s) => {
      const prov = s.pretrade_provenance || {};
      const ls = s.live_scoring || null;
      const validExec = s.first_valid_exec_date
        ? `<span class="pill up">${esc(s.first_valid_exec_date)}</span>`
        : `<span class="pill neutral">Pending · Earliest ${esc(s.first_eligible_exec_date)} 09:30 ET</span>`;
      const leadHrs = isNum(prov.lead_minutes_before_open) ? `+${(prov.lead_minutes_before_open / 60).toFixed(1)}h pre-open` : "";
      const cashVal = ls ? ls.cash_weight : s.planned_cash_weight;
      const cashTag = ls ? "" : " (planned)";
      return `<tr>
        <td><b>${esc(s.short_label || s.strategy_id)}</b><div class="muted small mono">SHA: ${esc((s.config_sha256 || "").slice(0, 12))} · Frozen: ${esc(s.freeze_ts_et)}</div></td>
        <td>${validExec}<div class="muted small mono">Pre-trade disk: ${esc(prov.persisted_ts_et || "–")} (${esc(leadHrs)})</div></td>
        <td class="num mono ${ls ? cls(ls.accumulated_net_return) : "muted"}">${ls ? pct(ls.accumulated_net_return, 2) : "Pending (0d)"}</td>
        <td class="num mono ${ls ? cls(ls.basket_net_return) : "muted"}">${ls ? pct(ls.basket_net_return, 2) : "Pending"}</td>
        <td class="num mono ${ls ? cls(ls.spy_same_window_return) : "muted"}">${ls ? pct(ls.spy_same_window_return, 2) : "Pending"}</td>
        <td class="num mono">${pctUnsigned(cashVal, 1)}<span class="muted small">${cashTag}</span></td>
        <td class="num mono">${ls ? ls.holdings_count : s.planned_holdings_count}</td>
        <td class="num mono">${s.completed_holding_periods ?? 0} <span class="muted small">(${s.live_elapsed_trading_days ?? 0}d)</span></td>
      </tr>`;
    }).join("");

    const replayRows = replayStrats.map((r) => {
      const dc = r.decomposition || {};
      return `<tr>
        <td><b>${esc(r.short_label || r.strategy_id)}</b> <span class="pill down">REPLAY</span><div class="muted small mono">${esc((r.replay_window || []).join(" → "))} · ${r.elapsed_trading_days}d · 0 completed periods</div></td>
        <td class="num mono ${cls(r.portfolio_net_return)}">${pct(r.portfolio_net_return, 2)}</td>
        <td class="num mono ${cls(r.spy_net_return)}">${pct(r.spy_net_return, 2)}</td>
        <td class="num mono warn-text"><b>${pctUnsigned(r.cash_weight, 1)}</b> <span class="muted small">(Inv ${pctUnsigned(r.invested_weight, 1)})</span></td>
        <td class="num mono ${cls(dc.equity_sleeve_net_return)}">${pct(dc.equity_sleeve_net_return, 2)}</td>
        <td class="num mono ${cls(dc.cash_allocation_effect)}">${pct(dc.cash_allocation_effect, 2)}</td>
        <td class="num mono ${cls(dc.stock_selection_contribution)}">${pct(dc.stock_selection_contribution, 2)}</td>
        <td class="num mono ${cls(dc.total_excess_vs_spy)}"><b>${pct(dc.total_excess_vs_spy, 2)}</b></td>
      </tr>`;
    }).join("");

    const auditRows = auditFindings.map((f) => {
      const bad = f.classification === "REPLAY_NO_PRETRADE_PROOF";
      return `<tr>
        <td><b>${esc(f.label)}</b><div class="muted small mono">${esc(f.artifact)}</div></td>
        <td class="mono small">${esc(f.persisted_ts_et || "–")}</td>
        <td class="mono small">${esc(f.target_exec_open_et || "–")}</td>
        <td><span class="pill ${bad ? "down" : "up"}">${esc(f.classification)}</span></td>
        <td class="small">${esc(f.issue)}<div class="muted small"><b>Fix:</b> ${esc(f.remediation)}</div></td>
      </tr>`;
    }).join("");

    const commonStrats = commonCmp.strategies || {};
    const commonHtml = commonCmp.common_trading_days > 0
      ? `<p class="small muted">Common Live Window: <b>${esc(commonCmp.common_start_date)} → ${esc(commonCmp.common_end_date)}</b> (${commonCmp.common_trading_days} trading days)</p>` +
        `<div class="table-wrap"><table class="table"><thead><tr><th>Strategy</th><th class="num">Common Net Ret</th><th class="num">Common SPY</th><th class="num">Excess vs SPY</th><th class="num">Avg Cash</th><th class="num">Completed Periods</th></tr></thead><tbody>` +
        Object.entries(commonStrats).map(([k, v]) => `<tr><td><b>${esc(k)}</b></td><td class="num mono ${cls(v.common_net_return)}">${pct(v.common_net_return, 2)}</td><td class="num mono ${cls(v.common_spy_return)}">${pct(v.common_spy_return, 2)}</td><td class="num mono ${cls(v.common_excess_vs_spy)}">${pct(v.common_excess_vs_spy, 2)}</td><td class="num mono">${pctUnsigned(v.avg_cash_weight, 1)}</td><td class="num mono">${v.completed_holding_periods}</td></tr>`).join("") +
        `</tbody></table></div>`
      : `<p class="small muted"><b>Common Live Window Status:</b> <code>${esc(commonCmp.status || "AWAITING_COMMON_LIVE_DAYS")}</code> · 0 overlapping live days yet (earliest verified live open for all 3 strategies: <b>${esc(fw.first_eligible_live_open_et || "2026-12-18 09:30:00 EST")}</b>).</p>`;

    const first5dHtml = first5d.ready
      ? `<h4 class="subhead gap-top">First Completed 5-Trading-Day Holding Period Comparison (${esc((first5d.window || []).join(" → "))})</h4>
         <div class="table-wrap"><table class="table"><thead><tr>
           <th>Strategy</th><th class="num">Net Ret (Deducted)</th><th class="num">Equity Sleeve (Ex-Cash)</th>
           <th class="num">Avg Cash</th><th class="num">SPY Ret</th><th class="num">Excess vs SPY</th>
           <th class="num">Cash Effect</th><th class="num">Stock Selection</th><th class="num">Costs USD</th>
         </tr></thead><tbody>${(first5d.table_rows || []).map((r) => `<tr>
           <td><b>${esc(r.short_label || r.strategy_id)}</b></td>
           <td class="num mono ${cls(r.net_return)}">${pct(r.net_return, 2)}</td>
           <td class="num mono ${cls(r.equity_sleeve_net_return)}">${pct(r.equity_sleeve_net_return, 2)}</td>
           <td class="num mono">${pctUnsigned(r.avg_cash_weight, 1)}</td>
           <td class="num mono ${cls(r.spy_return)}">${pct(r.spy_return, 2)}</td>
           <td class="num mono ${cls(r.excess_vs_spy)}"><b>${pct(r.excess_vs_spy, 2)}</b></td>
           <td class="num mono ${cls(r.cash_allocation_effect)}">${pct(r.cash_allocation_effect, 2)}</td>
           <td class="num mono ${cls(r.stock_selection_contribution)}">${pct(r.stock_selection_contribution, 2)}</td>
           <td class="num mono">${money(r.cum_cost_usd)}</td>
         </tr>`).join("")}</tbody></table></div>`
      : `<div class="rl-banner small gap-top">
           <b>First 5-Trading-Day Holding Period Comparison:</b>
           <span class="pill neutral">${first5d.common_days_elapsed ?? 0} / ${first5d.target_holding_days ?? 5} common live days completed</span>
           · Status: <b>Pending First Holding Period Settlement</b>
           · Estimated First Comparison Date (Post-Close): <b class="mono">${esc(first5d.estimated_first_comparison_date || fw.estimated_first_comparison_date || "2026-12-24")}</b>
           <span class="muted">(Table renders automatically once all 3 strategies complete 5 overlapping live NYSE sessions.)</span>
         </div>`;

    const lastRun = schedInfo.last_run || null;
    const schedHtml = `<div class="rl-banner small gap-top">
      <b>Daily Automated Post-Close Scheduler:</b>
      Task <code>${esc(schedInfo.windows_task_name || "AlphaPulse_ForwardShadow_Daily")}</code> + Hook <code>${esc(schedInfo.live_update_hook || "live_update.py")}</code>
      · Schedule: <span class="mono">${esc(schedInfo.schedule_description || "Mon-Fri 17:15 EST")}</span>
      · Last Run: <b class="mono">${esc(lastRun?.finished_at_et || "Not run yet")}</b>
      ${lastRun ? `<span class="pill ${String(lastRun.status).startsWith("OK") ? "up" : "warn"}">${esc(lastRun.status)}</span>` : ""}
      <span class="muted">(Zero retraining · Zero LLM · Idempotent dedup)</span>
    </div>`;

    el.innerHTML = `
      <div class="tiles">
        <div class="tile"><div class="label">Live Forward Status</div><div class="value">${esc(fw.status || "–")}</div><div class="hint">Earliest Valid Open: ${esc(fw.first_eligible_live_open_et || "2026-12-18 09:30 EST")}</div></div>
        <div class="tile"><div class="label">First 5d Comparison</div><div class="value">${first5d.ready ? "READY" : `${first5d.common_days_elapsed ?? 0}/5 Days`}</div><div class="hint">Est. Date: ${esc(first5d.estimated_first_comparison_date || "2026-12-24")} (Post-Close)</div></div>
        <div class="tile"><div class="label">Strategy Rule (Frozen P4.1)</div><div class="value">buf_h30_b10_d2</div><div class="hint">Hold≤30 · Buy≤10 · Drop≤2 · Band=2.5% · 10/5bp · 10%/30% Caps</div></div>
        <div class="tile"><div class="label">LLM Spend / Live Model</div><div class="value up">¥0.00 · Untouched</div><div class="hint">Frozen Bundles Locked: ${fw.frozen_models_locked ? "YES (0 retrain)" : "Pending"}</div></div>
      </div>

      ${schedHtml}
      ${first5dHtml}

      <h4 class="subhead gap-top">Parallel Live Forward Ledger — 3 Frozen Strategies (Strict ET Pre-Open Provenance)</h4>
      <div class="table-wrap"><table class="table"><thead><tr>
        <th>Tracked Frozen Strategy</th><th>First Valid Exec Date &amp; Pre-Trade Lock (ET)</th>
        <th class="num">Live Net Ret</th><th class="num">Stock Basket</th><th class="num">Same-Window SPY</th>
        <th class="num">Cash Ratio</th><th class="num">Holdings</th><th class="num">Completed Periods</th>
      </tr></thead><tbody>${liveRows}</tbody></table></div>
      <div class="gap-top">${commonHtml}</div>

      <h4 class="subhead gap-top">Segregated Out-of-Sample Replay Archive (2026-12-15 → 2026-12-16 · ${esc(replayBox.badge || "REPLAY")}) — Cash (~60%) vs Stock-Selection Decomposition</h4>
      <p class="muted small card-note">${esc(replayBox.warning || "")} <b>Formula:</b> <code>Excess vs SPY = Cash Allocation Effect (−w_cash × SPY) + Stock Selection Contribution (w_inv × [EquitySleeve − SPY])</code>.</p>
      <div class="table-wrap"><table class="table"><thead><tr>
        <th>Strategy (Replay Only)</th><th class="num">Portfolio Net</th><th class="num">SPY Net</th>
        <th class="num">Cash Ratio (60% Cap)</th><th class="num">100% Equity Sleeve</th>
        <th class="num">Cash Effect</th><th class="num">Stock Selection</th><th class="num">Total Excess vs SPY</th>
      </tr></thead><tbody>${replayRows}</tbody></table></div>

      <details class="gap-top">
        <summary class="small muted">Forensic ET Timestamp Audit Log (${auditFindings.length} findings · Click to expand)</summary>
        <div class="table-wrap gap-top"><table class="table"><thead><tr>
          <th>Artifact</th><th>Persisted (ET)</th><th>Target Open (ET)</th><th>Verdict</th><th>Issue &amp; Remediation</th>
        </tr></thead><tbody>${auditRows}</tbody></table></div>
      </details>

      <h4 class="subhead gap-top">Round-1 Model Comparison under Identical Low-Turnover Rule (2024–2026 · 5-Offset Median &amp; [Min, Max])</h4>
      <div class="table-wrap"><table class="table"><thead><tr>
        <th>Model &amp; Feature Set</th><th class="num">Net CAGR</th><th class="num">Net Sharpe</th>
        <th class="num">MaxDD</th><th class="num">Ann Turnover</th><th class="num">Trading Cost</th>
        <th class="num">Rank IC</th><th class="num">Hold / Cash</th>
      </tr></thead><tbody>${armRows}</tbody></table></div>

      <div class="grid2 gap-top">
        <div class="sub-card">
          <h4 class="subhead">Q1: Fixed Factor Set, Change Model? (Paired by 5 Start-Date Offsets)</h4>
          <div class="table-wrap"><table class="table"><thead><tr>
            <th>Contrast</th><th class="num">ΔNet CAGR</th><th class="num">ΔGross</th><th class="num">CostSave</th><th class="num">ΔSharpe</th><th class="num">Wins</th>
          </tr></thead><tbody>${mRows}</tbody></table></div>
        </div>
        <div class="sub-card">
          <h4 class="subhead">Q2: Fixed Model, Add DeepSeek Pareto Factors? (Paired by 5 Offsets)</h4>
          <div class="table-wrap"><table class="table"><thead><tr>
            <th>Contrast</th><th class="num">ΔNet CAGR</th><th class="num">ΔGross</th><th class="num">CostSave</th><th class="num">ΔSharpe</th><th class="num">Wins</th>
          </tr></thead><tbody>${fRows}</tbody></table></div>
        </div>
      </div>

      <div class="grid2 gap-top">
        <div class="sub-card">
          <h4 class="subhead">5-Offset Median Net Sharpe: Base32 vs Base32 + DeepSeek Pareto</h4>
          <div id="rl-mc-bar-chart" class="chart chart-mid"></div>
        </div>
        <div class="sub-card">
          <h4 class="subhead">Representative Net Equity Curves (Offset 0 · 2024–2026)</h4>
          <div id="rl-mc-nav-chart" class="chart chart-mid"></div>
        </div>
      </div>`;

    const p = palette();
    const models = ["ridge", "lgbm_reg", "lgbm_ranker", "ensemble"];
    const mNames = ["Ridge", "LGBM Reg", "LGBM Ranker", "Ensemble"];
    rlChart("mcBar", $("rl-mc-bar-chart")).setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "axis" },
      legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 48, right: 16, top: 32, bottom: 28 },
      xAxis: { type: "category", data: mNames, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
      yAxis: { type: "value", axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) }), splitLine: { lineStyle: { color: p.line } } },
      series: [
        { name: "Base32 (32f)", type: "bar", data: models.map((m) => +(arms[`${m}__base32`]?.offset_5_summary?.sharpe?.median || 0).toFixed(3)), itemStyle: { color: "#64748b" } },
        { name: "Base32 + DeepSeek Pareto", type: "bar", data: models.map((m) => +(arms[`${m}__base32_deepseek_pareto`]?.offset_5_summary?.sharpe?.median || 0).toFixed(3)), itemStyle: { color: "#10b981" } },
      ],
    }, true);

    const curves = mc.representative_nav_curves_o0 || {};
    const refC = curves.ensemble__base32 || Object.values(curves)[0];
    if (refC && Array.isArray(refC.dates)) {
      const sDefs = [
        ["ridge__base32", "Ridge (B32)", "#94a3b8", "dashed"],
        ["ridge__base32_deepseek_pareto", "Ridge (DS)", "#3b82f6", "solid"],
        ["lgbm_reg__base32_deepseek_pareto", "LGBM Reg (DS)", "#f59e0b", "solid"],
        ["lgbm_ranker__base32_deepseek_pareto", "LGBM Ranker (DS)", "#a78bfa", "solid"],
        ["ensemble__base32", "Ensemble (B32)", "#cbd5e1", "dashed"],
        ["ensemble__base32_deepseek_pareto", "Ensemble (DS)", "#10b981", "solid"],
      ];
      const navS = [];
      for (const [k, label, color, ltype] of sDefs) {
        if (curves[k]) {
          navS.push({ name: label, type: "line", data: curves[k].nav_net, showSymbol: false, lineStyle: { width: ltype === "solid" ? 2.1 : 1.4, type: ltype, color }, itemStyle: { color } });
        }
      }
      if (refC.spy_nav) {
        navS.push({ name: "SPY Ref", type: "line", data: refC.spy_nav, showSymbol: false, lineStyle: { width: 1.3, type: "dotted", color: p.muted }, itemStyle: { color: p.muted } });
      }
      rlChart("mcNav", $("rl-mc-nav-chart")).setOption({
        animation: false,
        tooltip: { ...tooltipBase(p), trigger: "axis" },
        legend: { type: "scroll", top: 0, textStyle: { color: p.muted, fontSize: 10 } },
        grid: { left: 48, right: 14, top: 32, bottom: 26 },
        xAxis: { type: "category", data: refC.dates, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
        yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) + "x" }), splitLine: { lineStyle: { color: p.line } } },
        series: navS,
      }, true);
    }
    resizeRlCharts();
  }

  // ---------------------------------------------------------------- Phase 6: earnings comparison with SEC evidence
  const EC_KIND = { first: "First disclosed", revised: "Revised", refiled_unchanged: "Re-filed, unchanged", unusable: "Not usable" };
  let ecRequest = 0;

  async function loadEarningsCompare() {
    const ec = rlState.earnings;
    if (!ec.ticker.trim()) return;
    const id = ++ecRequest;
    ec.loading = true;
    ec.error = null;
    if (rlState.activeAuditTab === "earnings") renderAuditPanel();
    try {
      const q = new URLSearchParams({ ticker: ec.ticker.trim(), compare: ec.compare });
      if (ec.asOf) q.set("as_of", ec.asOf);
      const data = await api(`/research/earnings-compare?${q}`);
      if (id !== ecRequest) return;
      ec.data = data;
    } catch (err) {
      if (id !== ecRequest) return;
      ec.data = null;
      ec.error = err.message;
    }
    ec.loading = false;
    if (rlState.activeAuditTab === "earnings") renderAuditPanel();
  }

  const ecMoney = (v, ccy) => {
    if (!isNum(v)) return "–";
    const a = Math.abs(v);
    const [div, unit] = a >= 1e9 ? [1e9, "B"] : a >= 1e6 ? [1e6, "M"] : [1, ""];
    return `${v < 0 ? "−" : ""}${esc(ccy || "")} ${(a / div).toLocaleString("en-US", { maximumFractionDigits: unit ? 3 : 0 })}${unit}`;
  };
  const ecFull = (v) => (isNum(v) ? Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 }) : "–");
  const ecLink = (s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.form)} ${esc(s.accession_number)}</a>`;

  function ecValueCell(h) {
    if (!h) return `<td class="num"><span class="tag sev-medium">Missing</span></td>`;
    if (h.value == null) {
      return `<td class="num"><span class="tag sev-medium">Missing</span><div class="muted small ec-note">${esc(h.missing_reason || "")}</div></td>`;
    }
    const tags = [
      h.method === "derived" ? `<span class="tag" title="Year-to-date minus the previous year-to-date">Derived</span>` : "",
      h.revised ? `<span class="tag sev-medium">Revised</span>` : "",
      h.latest?.large_change ? `<span class="tag sev-high">Large revision, check filing</span>` : "",
    ].join("");
    const first = h.revised && h.first_disclosed ? `<div class="muted small">First: ${ecMoney(h.first_disclosed.value, h.first_disclosed.currency)}</div>` : "";
    return `<td class="num mono" title="${esc(h.currency)} ${ecFull(h.value)}"><b>${ecMoney(h.value, h.currency)}</b> ${tags}
      <div class="muted small">${esc(h.period_start)} → ${esc(h.period_end)}</div>${first}</td>`;
  }

  function ecEvidenceRows(m, period, h) {
    const head = `<b>${esc(m.label)}</b><div class="muted small">${esc(period.label)} · ${m.basis === "quarter" ? "single quarter" : "year to date"}</div>`;
    if (!h.versions.length) {
      return `<tr><td>${head}</td><td colspan="6"><span class="tag sev-medium">Missing</span> <span class="muted small">${esc(h.missing_reason || "")}</span></td></tr>`;
    }
    return h.versions.map((v, i) => {
      const derived = v.sources.length > 1;
      const src = v.sources.map((s, k) => `<div>${derived ? `<span class="muted">${k ? "− " : ""}${s.value < 0 ? `(${ecFull(s.value)})` : ecFull(s.value)}</span> ` : ""}${ecLink(s)}
        <span class="muted small">${esc(s.period_start)} → ${esc(s.period_end)} · ${esc(s.disclosed_at_et)}${s.disclosed_at_precision === "filing_date_only" ? " (date only)" : ""}</span></div>`).join("");
      const latest = i === h.versions.length - 1;
      return `<tr><td>${i ? "" : head}</td>
        <td>${esc(EC_KIND[v.kind] || v.kind)}${latest ? ` <span class="badge">Latest</span>` : ""}${v.large_change ? ` <span class="tag sev-high">Large change</span>` : ""}${v.tag_changed ? ` <span class="tag" title="${esc(v.sources[0].xbrl_tag)}">XBRL tag changed</span>` : ""}</td>
        <td class="num mono">${v.value == null ? `<span class="tag sev-medium">Missing</span><div class="muted small ec-note">${esc(v.missing_reason || "")}</div>` : ecFull(v.value)}</td>
        <td class="mono small">${esc(v.currency)}</td>
        <td class="num mono">${isNum(v.change_vs_previous) && v.kind !== "first" ? `${v.change_vs_previous > 0 ? "+" : ""}${ecFull(v.change_vs_previous)}<div class="muted small">${pct(v.change_vs_previous_pct)}</div>` : "–"}</td>
        <td class="mono small">${esc(v.usable_from)}</td>
        <td class="small">${src}</td></tr>`;
    }).join("");
  }

  function renderEarningsTab(el) {
    const ec = rlState.earnings;
    const d = ec.data;
    const examples = [["AAPL", "", "qoq", "Apple, latest"], ["AXON", "2024-11-07", "qoq", "Axon, before revision"], ["AXON", "2024-11-08", "qoq", "Axon, after revision"]];
    let body = "";
    if (ec.loading) body = `<p class="muted small gap-top">Loading SEC facts…</p>`;
    else if (ec.error) body = `<p class="small down gap-top">${esc(ec.error)}</p>`;
    else if (d && !d.available) body = `<p class="muted small gap-top">${esc(d.message)}</p>`;
    else if (d) {
      const cur = d.periods.current;
      const prv = d.periods.comparison;
      const prvTitle = d.compare === "yoy" ? "Same quarter last year" : "Previous quarter";
      const th = (title, p) => `<th class="num">${esc(title)}: ${p ? esc(p.label) : "not disclosed"}${p ? `<div class="muted small">disclosed ${esc(p.first_disclosed_at_et)}</div>` : ""}</th>`;
      const rows = d.metrics.map((m) => `<tr><td>${m.basis === "quarter" ? `<b>${esc(m.label)}</b>` : ""}</td>
        <td class="small">${m.basis === "quarter" ? "Single quarter" : "Year to date"}</td>${ecValueCell(m.current)}${ecValueCell(m.comparison)}
        <td class="num mono ${cls(m.change.absolute)}">${isNum(m.change.absolute) ? `${m.change.absolute > 0 ? "+" : ""}${ecMoney(m.change.absolute, m.current.currency)}` : "–"}</td>
        <td class="num mono ${cls(m.change.absolute)}">${pct(m.change.pct)}${m.change.note ? `<div class="muted small ec-note">${esc(m.change.note)}</div>` : ""}</td></tr>`).join("");
      const evidence = d.metrics.map((m) => ecEvidenceRows(m, cur, m.current) + (prv ? ecEvidenceRows(m, prv, m.comparison) : "")).join("");
      body = `<h4 class="subhead gap-top">${esc(d.security.company_name)} (${esc(d.security.ticker)}) · as known on ${esc(d.as_of)}</h4>
        ${d.as_of > d.sec_data_through ? `<p class="small warn-text">SEC facts in the lake run through ${esc(d.sec_data_through)}; later filings are not loaded.</p>` : ""}
        <div class="table-wrap"><table class="table" id="ec-compare-table"><thead><tr><th>Metric</th><th>Basis</th>${th("Latest", cur)}${th(prvTitle, prv)}<th class="num">Change</th><th class="num">Change %</th></tr></thead><tbody>${rows}</tbody></table></div>
        <h4 class="subhead gap-top">Revisions and SEC Evidence</h4>
        <p class="muted small">Each line applies from its "Usable from" date. Derived quarters list both year-to-date sources. Disclosure times are for 10-Q and 10-K filings; earlier 8-K press releases are not parsed.</p>
        <div class="table-wrap"><table class="table" id="ec-evidence-table"><thead><tr><th>Figure</th><th>Version</th><th class="num">Value</th><th>Currency</th><th class="num">Change vs previous</th><th>Usable from</th><th>SEC source (period · disclosed)</th></tr></thead><tbody>${evidence}</tbody></table></div>`;
    }
    el.innerHTML = `<form id="ec-form" class="inline-controls">
        <label class="ctl">Ticker <input type="text" id="ec-ticker" value="${esc(ec.ticker)}" maxlength="20" size="8" required></label>
        <label class="ctl">As of <input type="date" id="ec-asof" value="${esc(ec.asOf)}"></label>
        <label class="ctl">Compare with <select id="ec-mode"><option value="qoq">Previous quarter</option><option value="yoy">Same quarter last year</option></select></label>
        <button type="submit" class="btn-primary" id="ec-run">Compare</button>
        ${examples.map((x, i) => `<button type="button" class="btn-ghost" data-ec="${i}">${esc(x[3])}</button>`).join("")}
      </form>${body}`;
    $("ec-mode").value = ec.compare;
    $("ec-ticker").addEventListener("input", (e) => { ec.ticker = e.target.value; });
    $("ec-asof").addEventListener("input", (e) => { ec.asOf = e.target.value; });
    $("ec-mode").addEventListener("change", (e) => { ec.compare = e.target.value; loadEarningsCompare(); });
    $("ec-form").addEventListener("submit", (e) => { e.preventDefault(); loadEarningsCompare(); });
    el.querySelectorAll("[data-ec]").forEach((b) => b.addEventListener("click", () => {
      [ec.ticker, ec.asOf, ec.compare] = examples[Number(b.dataset.ec)];
      loadEarningsCompare();
    }));
    if (!d && !ec.error && !ec.loading) loadEarningsCompare();
  }

  // ---------------------------------------------------------------- return attribution (P7)
  async function loadAttribution(mode) {
    const at = rlState.attribution;
    at.error = null;
    try {
      at[mode] = await api(`/research/return-attribution?mode=${mode}`);
    } catch (err) {
      if (at.mode === mode) at.error = err.message;
    }
    if (rlState.activeAuditTab === "attribution" && at.mode === mode) renderAuditPanel();
  }

  const atPct = (v, d = 2) => {
    if (!isNum(v)) return "–";
    const t = (Math.abs(v) * 100).toFixed(d);
    return `${Number(t) === 0 ? "" : v > 0 ? "+" : "−"}${t}%`;
  };
  const atCost = (e) => e.commission + e.slippage;
  const AT_STATUS = { SETTLED: "Settled", PRICE_PENDING: "Price pending", CARRIED_CLOSE: "Last close used" };

  function atCompareTable(d) {
    const ss = d.strategies;
    const cell = (html, c = "") => `<td class="num mono ${c}">${html}</td>`;
    const row = (label, f, note = "") => `<tr><td>${label}${note ? `<div class="muted small">${note}</div>` : ""}</td>${ss.map((s) => f(s.result, s)).join("")}</tr>`;
    const head = (t) => `<tr><td colspan="${ss.length + 1}"><b>${t}</b></td></tr>`;
    const val = (label, get, note) => row(label, (r) => cell(atPct(get(r)), cls(get(r))), note);
    const wait = (r) => cell(`<span class="muted">Accumulating (${r.risk.days}/${r.risk.min_days} days)</span>`);
    return `<div class="table-wrap"><table class="table" id="at-compare-table"><thead><tr><th>${esc(d.common_window.start)} → ${esc(d.common_window.end)}</th>${ss.map((s) => `<th class="num">${esc(s.label)}</th>`).join("")}</tr></thead><tbody>
      ${val("Net return", (r) => r.net_return)}${val("SPY return", (r) => r.spy_return)}${val("<b>Excess over SPY</b>", (r) => r.excess_return)}
      ${head("Where the excess came from")}
      ${val("Cash position", (r) => r.effects.cash)}
      ${val("Sector allocation", (r) => r.effects.sector_allocation)}
      ${val("Stock selection within sectors", (r) => r.effects.stock_selection, "Includes the interaction term")}
      ${row("Trading cost", (r) => cell(`${atPct(atCost(r.effects))}<div class="muted small">fee ${atPct(r.effects.commission)} · slippage ${atPct(r.effects.slippage)}</div>`, cls(atCost(r.effects))))}
      ${val("Proxy benchmark minus SPY", (r) => r.effects.proxy_minus_spy, "Not a strategy result")}
      ${val("SPY entry cost in the ledger", (r) => r.effects.spy_entry_cost, "The ledger also charges SPY for buying in")}
      ${row("Unexplained difference", (r) => cell(`${(Math.abs(r.reconciliation_error) * 1e4).toFixed(4)} bps`))}
      ${head("Basic risk")}
      ${row("Average cash", (r) => cell(pctUnsigned(r.risk.avg_cash_weight)))}
      ${row("Largest sector weight", (r) => cell(`${pctUnsigned(r.risk.max_sector_weight)}<div class="muted small">${esc(r.risk.max_sector)}, ${esc(r.risk.max_sector_date)}</div>`))}
      ${row("Largest average sector deviation", (r) => cell(["largest_overweight", "largest_underweight"].map((k) => `<div>${atPct(r.risk[k].avg_deviation, 1)} <span class="muted small">${esc(r.risk[k].sector)}</span></div>`).join("")), "Versus the proxy benchmark")}
      ${row("Maximum drawdown", (r) => cell(atPct(r.risk.max_drawdown), cls(r.risk.max_drawdown)))}
      ${row("Turnover", (r) => cell(`${pctUnsigned(r.risk.entry_turnover + r.risk.rebalance_turnover)}<div class="muted small">entry ${pctUnsigned(r.risk.entry_turnover)} · rebalances ${pctUnsigned(r.risk.rebalance_turnover)}</div>`), "Bought plus sold value over net value")}
      ${row("Sharpe ratio", (r) => (r.risk.status === "READY" ? cell(num(r.risk.sharpe, 2)) : wait(r)), "Annualized, zero risk-free rate")}
      ${row("Tracking error", (r) => (r.risk.status === "READY" ? cell(pctUnsigned(r.risk.tracking_error)) : wait(r)), "Annualized, versus SPY")}
    </tbody></table></div>`;
  }

  function atSectorTable(d) {
    const ss = d.strategies;
    const rows = ss[0].result.sectors.map((x) => x.sector).sort().map((sec) => `<tr><td>${esc(sec)}</td>${ss.map((s) => {
      const x = s.result.sectors.find((y) => y.sector === sec) || {};
      return `<td class="num mono">${atPct(x.avg_deviation, 1)}</td><td class="num mono ${cls(x.sector_allocation)}">${atPct(x.sector_allocation)}</td><td class="num mono ${cls(x.stock_selection)}">${atPct(x.stock_selection)}</td>`;
    }).join("")}</tr>`).join("");
    return `<div class="table-wrap"><table class="table"><thead><tr><th rowspan="2">Sector</th>${ss.map((s) => `<th class="num" colspan="3">${esc(s.label)}</th>`).join("")}</tr>
      <tr>${ss.map(() => `<th class="num">Avg deviation</th><th class="num">Allocation</th><th class="num">Selection</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function atDailyTable(s) {
    const rows = s.daily.map((x) => `<tr><td class="mono">${esc(x.date)}</td><td class="small">${esc(AT_STATUS[x.valuation_status] || x.valuation_status)}</td>
      ${[x.net_return, x.spy_return, x.effects.cash, x.effects.sector_allocation, x.effects.stock_selection, atCost(x.effects), x.effects.proxy_minus_spy + x.effects.spy_entry_cost].map((v) => `<td class="num mono ${cls(v)}">${atPct(v)}</td>`).join("")}
      <td class="num mono">${(Math.abs(x.reconciliation_error) * 1e4).toFixed(4)}</td><td class="num mono ${cls(x.cumulative_excess)}">${atPct(x.cumulative_excess)}</td></tr>`).join("");
    return `<div class="table-wrap" style="max-height:420px;overflow-y:auto"><table class="table"><thead><tr><th>Date</th><th>Valuation</th><th class="num">Net</th><th class="num">SPY</th><th class="num">Cash</th><th class="num">Sector</th><th class="num">Selection</th><th class="num">Cost</th><th class="num">Benchmark items</th><th class="num">Unexplained, bps</th><th class="num">Excess to date</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  // Each frozen strategy next to its control: what was ordered, then what it earned
  function atPairs(d) {
    const byId = Object.fromEntries(d.strategies.map((s) => [s.strategy_id, s.result]));
    const orders = d.pairs.map((p) => `<tr><td><b>${esc(p.label)}</b></td><td class="small">${esc(p.orders.only_frozen.join(", ") || "–")}</td><td class="small">${esc(p.orders.only_control.join(", ") || "–")}</td>
      <td class="num mono">${p.orders.shared.length}</td><td class="num mono">${pctUnsigned(p.orders.weight_moved)}</td><td class="num mono">${pctUnsigned(p.orders.frozen_cash)} / ${pctUnsigned(p.orders.control_cash)}</td>
      <td class="small">${p.orders.both_before_open ? `Saved ${esc(p.orders.control_saved_et)}` : `<span class="down">Not saved before the open</span>`}</td></tr>`).join("");
    const results = d.pairs.filter((p) => p.difference).map((p) => {
      const a = byId[p.frozen];
      const b = byId[p.control];
      const x = p.difference;
      return `<tr><td><b>${esc(p.label)}</b></td>${[a.net_return, b.net_return, x.net_return, x.cash, x.sector_allocation, x.stock_selection, x.commission + x.slippage].map((v) => `<td class="num mono ${cls(v)}">${atPct(v)}</td>`).join("")}</tr>`;
    }).join("");
    return `<p class="small gap-top">Each control uses the same model files, factors and trading rule as its frozen strategy. Only market cap differs: corrected share counts, available for the signal day. The frozen strategies are not changed.</p>
      ${results ? `<div class="table-wrap"><table class="table" id="at-pair-results"><thead><tr><th>Pair</th><th class="num">Frozen, net</th><th class="num">Control, net</th><th class="num">Control minus frozen</th><th class="num">of which cash</th><th class="num">sector</th><th class="num">selection</th><th class="num">cost</th></tr></thead><tbody>${results}</tbody></table></div>` : ""}
      <h4 class="subhead gap-top">First orders, for the ${esc(d.first_window.entry_date)} open</h4>
      <div class="table-wrap"><table class="table" id="at-pair-orders"><thead><tr><th>Pair</th><th>Only in the frozen portfolio</th><th>Only in the control</th><th class="num">Shared names</th><th class="num">Weight moved</th><th class="num">Cash, frozen / control</th><th>Evidence</th></tr></thead><tbody>${orders}</tbody></table></div>${d.first_day_note ? `<p class="small muted">${esc(d.first_day_note)}</p>` : ""}`;
  }

  function renderAttributionTab(el) {
    const at = rlState.attribution;
    const d = at[at.mode];
    let body = "";
    if (at.error) body = `<p class="small down gap-top">${esc(at.error)}</p>`;
    else if (!d) body = `<p class="muted small gap-top">Loading attribution…</p>`;
    else if (!d.available) body = `<p class="muted small gap-top">${esc(d.message)}</p>`;
    else {
      const w = d.common_window;
      const fw = d.first_window;
      const pending = d.strategies.flatMap((s) => s.valuation.filter((v) => v.status === "PRICE_PENDING").map((v) => `${s.label} ${v.date}: ${v.names.join(", ")}`));
      const progress = fw ? `<p class="gap-top"><b>First five-day window: ${fw.completed_days} of ${fw.target_days} days verified.</b>
        ${fw.complete ? "" : `<span class="muted">Entry at the ${esc(fw.entry_date)} open; complete after the ${esc(fw.expected_complete_date)} close.${w.days ? " Results so far are below." : " No day has closed and been recorded yet, so there is no result to show."}</span>`}</p>` : "";
      const stop = w.stopped_at ? `<p class="small warn-text">Results stop before ${esc(w.stopped_at)}: ${esc(w.reason)}.</p>` : "";
      const b = d.benchmark;
      const src = b.filings.map((f) => `<li><a href="${esc(f.url)}" target="_blank" rel="noopener noreferrer">SPY holdings at ${esc(f.report_date)}</a>, public ${esc(f.accepted_et)}, used ${esc(f.first_day)} → ${esc(f.last_day)}; ${f.matched} of ${f.positions} positions matched, ${pctUnsigned(f.unmatched_weight)} of weight missing</li>`).join("");
      body = `${d.mode === "replay" ? `<p class="warn-text gap-top"><b>Historical replay, not forward results.</b> Frozen signals and rules run over past sessions; no order was saved before these opens.</p>` : ""}${progress}${stop}${d.pairs ? atPairs(d) : ""}
        ${pending.length ? `<p class="small warn-text">Price pending: ${esc(pending.join("; "))}</p>` : ""}
        ${w.days ? `<p class="muted small">${w.days} common trading days. Largest unexplained difference on any day or in total: ${(d.reconciliation.max_abs_error * 1e4).toFixed(4)} bps (limit ${(d.reconciliation.tolerance * 1e4).toFixed(2)}). ${d.reconciliation.ok ? "Reconciled." : `<b class="down">Not reconciled.</b>`}</p>
        ${atCompareTable(d)}
        <details class="gap-top"><summary>By sector</summary>${atSectorTable(d)}</details>
        ${d.strategies.map((s) => `<details class="gap-top"><summary>Daily: ${esc(s.label)}</summary>${atDailyTable(s)}</details>`).join("")}` : ""}
        ${(d.data_quality_notes || []).length ? `<h4 class="subhead gap-top">Data quality notes on the forward records</h4><ul class="small">${d.data_quality_notes.map((n) => `<li><b>${esc(n.title)}</b> <span class="muted">(${esc(n.applies_to)})</span><div class="muted">${esc(n.effect)} ${esc(n.handling)}</div></li>`).join("")}</ul>` : ""}
        <h4 class="subhead gap-top">Benchmark and method</h4>
        <ul class="small muted"><li>${esc(b.comparison)}</li><li>${esc(b.proxy)}</li>${src}<li>${esc(b.sector_labels)}</li>
        ${w.days ? `<li>Members added after the filing are weighted by PIT market cap, at most ${pctUnsigned(b.max_filled_weight)} of weight on any day: ${esc(b.filled_from_market_cap.join(", ") || "none")}. Left out on some day: ${esc(b.excluded.join(", ") || "none")}.</li>` : ""}
        ${["day", "selection", "costs", "linking"].map((k) => `<li>${esc(d.method[k])}</li>`).join("")}</ul>
        <p class="muted small">Generated ${esc(d.generated_at_et)}</p>`;
    }
    el.innerHTML = `<div class="seg" role="tablist">${[["live", "Forward ledger"], ["control", "Control group"], ["replay", "Historical replay"]].map(([m, t]) => `<button type="button" data-at="${m}" class="${at.mode === m ? "active" : ""}">${t}</button>`).join("")}</div>${body}`;
    el.querySelectorAll("[data-at]").forEach((x) => x.addEventListener("click", () => {
      at.mode = x.dataset.at;
      at.error = null;
      renderAuditPanel();
    }));
    if (!d && !at.error) loadAttribution(at.mode);
  }

  // ---------------------------------------------------------------- agent evaluation (P8)
  async function loadAgents() {
    try {
      rlState.agents = await api("/research/agent-evaluation");
    } catch (err) {
      rlState.agents = { available: false, message: err.message };
    }
    if (rlState.activeAuditTab === "agents") renderAuditPanel();
  }

  function renderAgentsTab(el) {
    const a = rlState.agents;
    if (!a) {
      el.innerHTML = `<p class="muted small">Loading…</p>`;
      loadAgents();
      return;
    }
    if (!a.available) {
      el.innerHTML = `<p class="muted small">${esc(a.message)}</p>`;
      return;
    }
    const sec = a.time_and_cost.measured_mean_seconds;
    const rows = ["+ filings", "+ news", "+ debate", "+ supervisor"].map((k) => {
      const s = a.stages[k];
      const time = k === "+ filings" ? `${sec["+ filings and news"]} <span class="muted small">with news</span>` : k === "+ news" ? "" : sec[k];
      return `<tr><td>${esc(k)}</td><td class="num mono">${s.claims}</td><td class="num mono">${s.figures - s.figures_unsupported} / ${s.figures}</td><td class="num mono">${pctUnsigned(s.claims_with_citation)}</td><td class="num mono">${s.bad_citations}</td><td class="num mono">${time}</td></tr>`;
    }).join("");
    const leak = a.leakage.supervisor_runs;
    const j = a.judge;
    const o = a.outcome;
    const lv = o.by_confidence_level.confidence;
    const cases = o.cases.map((c) => `<tr><td class="mono">${esc(c.case)}</td><td>${c.forecast_side > 0 ? "Above" : "Below"}</td><td class="num mono ${cls(c.relative_return)}">${pct(c.relative_return)}</td><td>${c.side_hit ? "Right" : "Wrong"}</td><td>${esc(c.evidence_view)}</td><td>${esc(c.ceiling)} → ${esc(c.risk_cap)} → ${esc(c.confidence)}</td></tr>`).join("");
    el.innerHTML = `<p class="muted small">${a.cases} stored cases, no new LLM call. All stages come from the same runs; separate runs without a stage were not made.</p>
      <div class="table-wrap"><table class="table"><thead><tr><th>Stage</th><th class="num">Statements</th><th class="num">Figures found in cited sources</th><th class="num">With a citation</th><th class="num">Citations that do not exist</th><th class="num">Seconds</th></tr></thead><tbody>
        <tr><td>Quant forecast</td><td class="num mono">–</td><td class="num small">parts add up to the forecast</td><td></td><td></td><td class="num mono">${sec.quant}</td></tr>${rows}</tbody></table></div>
      <ul class="small">
        <li><b>Time leakage:</b> ${leak.available_after_as_of} of ${leak.sources} sources were published after the forecast time.</li>
        <li><b>Citation support:</b> ${pctUnsigned(j.judge_yes_both)} of ${j.final_sentences} final sentences were fully supported according to both stored LLM judges; at least one judge rejected ${j.judge_no_either}.</li>
        <li><b>Debate:</b> lowered the confidence cap in ${a.debate_effect.caps_lowered} of ${a.cases} cases.</li>
        <li><b>Outcome:</b> the forecast side was right in ${o.forecast_side_hits} of ${a.cases} cases. Confidence did not help: medium ${lv.medium.side_hits} of ${lv.medium.cases} right, low ${lv.low.side_hits} of ${lv.low.cases}. ${esc(o.note)}.</li>
        <li><b>Cost:</b> ${esc(a.time_and_cost.token_usage)}.</li>
        <li class="muted"><b>Not measured:</b> ${esc(a.not_measured.join("; "))}.</li>
      </ul>
      <details class="gap-top"><summary>Cases</summary><div class="table-wrap"><table class="table"><thead><tr><th>Case</th><th>Forecast side of the median</th><th class="num">5-day return versus median</th><th>Result</th><th>Evidence view</th><th>Confidence: ceiling → after debate → final</th></tr></thead><tbody>${cases}</tbody></table></div></details>`;
  }

  function renderAuditPanel() {
    const el = $("rl-audit-panel");
    const tab = rlState.activeAuditTab;
    if (tab === "lowturnover") {
      renderLowTurnoverTab(el);
      return;
    }
    if (tab === "modelcompare") {
      renderModelCompareTab(el);
      return;
    }
    if (tab === "events") {
      renderEventsTab(el);
      return;
    }
    if (tab === "earnings") {
      renderEarningsTab(el);
      return;
    }
    if (tab === "attribution") {
      renderAttributionTab(el);
      return;
    }
    if (tab === "agents") {
      renderAgentsTab(el);
      return;
    }
    const b = rlState.benchmarks;
    if (!b || !b.available) {
      el.innerHTML = `<p class="muted small">Validation suite report not generated yet. Run <code>.venv-qlib\\Scripts\\python -m qlib_engine.workflow.batch_benchmark --suite all</code>.</p>`;
      return;
    }

    if (tab === "benchmarks8") {
      const rows = (b.acceptance_8groups || []).map((g) => {
        const m = g.metrics || {};
        return `<tr>
          <td><b>${esc(g.model_label)}</b><div class="muted small mono">${esc(g.run_name)}</div></td>
          <td class="mono small">${esc(g.strategy)}</td>
          <td class="num mono">${g.n_factors}</td>
          <td class="num mono ${cls(m.total_return)}">${pct(m.total_return)}</td>
          <td class="num mono ${cls(m.cagr)}">${pct(m.cagr)}</td>
          <td class="num mono">${num(m.sharpe, 2)}</td>
          <td class="num mono down">${pct(m.max_drawdown)}</td>
          <td class="num mono ${cls(m.excess_return_vs_spy)}">${pct(m.excess_return_vs_spy)}</td>
          <td class="num mono">${pctUnsigned(m.avg_rebalance_turnover)}</td>
          <td class="num mono">${money(m.total_friction_usd)}</td>
          <td class="num mono">${isNum(m.mean_rank_ic) ? num(m.mean_rank_ic, 4) : "–"}</td>
        </tr>`;
      }).join("");
      el.innerHTML = `<p class="muted small card-note">Real Qlib REG_US out-of-sample runs (2024-01-03 → 2026-11-18, T-1 close signal → T open fill, 10 bps fee + 5 bps slippage per side, 10% single / 30% sector hard caps).</p>
        <div class="table-wrap"><table class="table"><thead><tr>
          <th>Model / Benchmark</th><th>Strategy</th><th class="num">Factors</th><th class="num">Total Ret</th>
          <th class="num">CAGR</th><th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">vs SPY</th>
          <th class="num">Reb TO</th><th class="num">Fee+Slip</th><th class="num">Rank IC</th>
        </tr></thead><tbody>${rows}</tbody></table></div>`;
      return;
    }

    if (tab === "cost") {
      const rows = (b.cost_sensitivity || []).map((r) => `<tr>
        <td class="mono">${r.commission_bps_per_side} bps</td>
        <td class="mono">${r.slippage_bps_per_side} bps</td>
        <td class="num mono ${cls(r.total_return)}">${pct(r.total_return)}</td>
        <td class="num mono ${cls(r.cagr)}">${pct(r.cagr)}</td>
        <td class="num mono">${num(r.sharpe, 2)}</td>
        <td class="num mono down">${pct(r.max_drawdown)}</td>
        <td class="num mono ${cls(r.excess_return_vs_spy)}">${pct(r.excess_return_vs_spy)}</td>
        <td class="num mono">${money(r.total_commission_usd)}</td>
        <td class="num mono">${money(r.total_slippage_usd)}</td>
        <td class="num mono">${money(r.total_friction_usd)}</td>
      </tr>`).join("");
      el.innerHTML = `<p class="muted small card-note">Independent commission grid (0, 5, 10, 25, 50 bps/side) crossed with independent slippage control (0 bps vs 5 bps/side) on Ridge Enhanced (32 factors).</p>
        <div class="table-wrap"><table class="table"><thead><tr>
          <th>Fee / Side</th><th>Slippage / Side</th><th class="num">Total Ret</th><th class="num">CAGR</th>
          <th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">vs SPY</th>
          <th class="num">Total Fee</th><th class="num">Total Slip</th><th class="num">Total Friction</th>
        </tr></thead><tbody>${rows}</tbody></table></div>`;
      return;
    }

    if (tab === "offsets") {
      const off = b.start_date_offsets || {};
      const s = off.summary || {};
      const rows = (off.offsets || []).map((r) => `<tr>
        <td class="mono">Offset ${r.offset}</td>
        <td class="mono">${esc(r.first_rebalance_date)}</td>
        <td class="num mono ${cls(r.total_return)}">${pct(r.total_return)}</td>
        <td class="num mono ${cls(r.cagr)}">${pct(r.cagr)}</td>
        <td class="num mono">${num(r.sharpe, 2)}</td>
        <td class="num mono down">${pct(r.max_drawdown)}</td>
        <td class="num mono ${cls(r.excess_return_vs_spy)}">${pct(r.excess_return_vs_spy)}</td>
        <td class="num mono">${pctUnsigned(r.avg_rebalance_turnover)}</td>
      </tr>`).join("");
      el.innerHTML = `<div class="tiles">
        <div class="tile"><div class="label">Mean Total Return</div><div class="value ${cls(s.mean_total_return)}">${pct(s.mean_total_return)}</div><div class="hint">Std: ${pctUnsigned(s.std_total_return, 2)}</div></div>
        <div class="tile"><div class="label">Mean CAGR</div><div class="value ${cls(s.mean_cagr)}">${pct(s.mean_cagr)}</div><div class="hint">Std: ${pctUnsigned(s.std_cagr, 2)}</div></div>
        <div class="tile"><div class="label">Mean Sharpe</div><div class="value">${num(s.mean_sharpe, 2)}</div><div class="hint">Range: ${num(s.min_sharpe, 2)} – ${num(s.max_sharpe, 2)}</div></div>
      </div>
      <div class="table-wrap gap-top"><table class="table"><thead><tr>
        <th>Phase</th><th>First Trade Date</th><th class="num">Total Ret</th><th class="num">CAGR</th>
        <th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">vs SPY</th><th class="num">Reb TO</th>
      </tr></thead><tbody>${rows}</tbody></table></div>`;
      return;
    }

    if (tab === "capm") {
      const ca = b.dynamic_capm_audit || {};
      const sig = ca.signal_level_audit || {};
      const rows = (ca.backtest_comparison || []).map((r) => `<tr>
        <td class="mono">${esc(r.strategy)}</td>
        <td><b>${esc(r.signal_mode)}</b></td>
        <td class="num mono ${cls(r.total_return)}">${pct(r.total_return)}</td>
        <td class="num mono ${cls(r.cagr)}">${pct(r.cagr)}</td>
        <td class="num mono">${num(r.sharpe, 2)}</td>
        <td class="num mono down">${pct(r.max_drawdown)}</td>
        <td class="num mono">${num(r.mean_rank_ic, 4)}</td>
        <td class="num mono">${num(r.rmse_5d, 5)}</td>
        <td class="num mono">${pctUnsigned(r.avg_rebalance_turnover)}</td>
      </tr>`).join("");
      el.innerHTML = `<p class="muted small card-note">${esc(sig.diagnosis || "")}</p>
        <div class="tiles">
          <div class="tile"><div class="label">Top-K Overlap (Raw vs Alpha)</div><div class="value">${pctUnsigned(sig.topk_overlap_raw_vs_pure_alpha, 1)}</div></div>
          <div class="tile"><div class="label">Top-K Overlap (CAPM vs Alpha)</div><div class="value">${pctUnsigned(sig.topk_overlap_dynamic_capm_vs_pure_alpha, 1)}</div></div>
          <div class="tile"><div class="label">Mean Beta Shift (CAPM − Alpha)</div><div class="value">${num(sig.mean_beta_shift_dynamic_capm_minus_alpha, 3)}</div></div>
          <div class="tile"><div class="label">Mean |Market Drift|</div><div class="value">${num(sig.mean_abs_market_drift_bps, 1)} bp</div></div>
        </div>
        <div class="table-wrap gap-top"><table class="table"><thead><tr>
          <th>Strategy</th><th>Signal Mode</th><th class="num">Total Ret</th><th class="num">CAGR</th>
          <th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">Rank IC</th><th class="num">RMSE 5d</th><th class="num">Reb TO</th>
        </tr></thead><tbody>${rows}</tbody></table></div>`;
      return;
    }

    if (tab === "crossval") {
      const cv = rlState.crossVal || b.legacy_cross_validation;
      if (!cv) {
        el.innerHTML = `<p class="muted small">Click "Cross-Validate vs Legacy" to run matched comparison.</p>`;
        return;
      }
      const rows = (cv.comparison || []).map((r) => `<tr>
        <td><b>${esc(r.engine)}</b><div class="muted small">${esc(r.execution)}</div></td>
        <td class="num mono ${cls(r.total_return)}">${pct(r.total_return)}</td>
        <td class="num mono ${cls(r.cagr)}">${pct(r.cagr)}</td>
        <td class="num mono">${pctUnsigned(r.ann_vol, 2)}</td>
        <td class="num mono">${num(r.sharpe, 2)}</td>
        <td class="num mono down">${pct(r.max_drawdown)}</td>
        <td class="num mono">${pctUnsigned(r.avg_rebalance_turnover)}</td>
        <td class="num mono">${pctUnsigned(r.avg_cash_weight)}</td>
      </tr>`).join("");
      const exps = (cv.explanations || []).map((x) => `<li><b>${esc(x.factor)}</b> (${esc(x.impact)}): <span class="muted">${esc(x.detail)}</span></li>`).join("");
      el.innerHTML = `<p class="muted small card-note">Matched 5-day return correlation (Legacy vs Qlib Close-to-Close): <b class="mono">${num(cv.period_5d_return_correlation, 4)}</b></p>
        <div class="table-wrap"><table class="table"><thead><tr>
          <th>Engine &amp; Execution Assumption</th><th class="num">Total Ret</th><th class="num">CAGR</th>
          <th class="num">Ann Vol</th><th class="num">Sharpe</th><th class="num">MaxDD</th>
          <th class="num">Reb TO</th><th class="num">Avg Cash</th>
        </tr></thead><tbody>${rows}</tbody></table></div>
        <ul class="small gap-top" style="padding-left:18px;line-height:1.55">${exps}</ul>`;
    }
  }

  // ---------------------------------------------------------------- job runner & actions
  async function pollJob(jobId) {
    clearTimeout(rlState.pollTimer);
    const box = $("rl-job-status"), btn = $("rl-run-btn");
    try {
      const job = await api(`/research/jobs/${encodeURIComponent(jobId)}`);
      if (job.status === "completed") {
        btn.disabled = false;
        box.textContent = "";
        Ops.refresh();
        loadHistory(false);
        const open = `#/research/backtest/${job.run_id}`;
        if ($("br-report").offsetParent) location.hash = open;           // do not pull the user away from another page
        return;
      }
      if (job.status === "cancelled") { btn.disabled = false; box.textContent = "Stopped."; return; }
      if (job.status === "failed") {
        btn.disabled = false;
        box.innerHTML = `<span class="error">${esc(job.error || "Unknown error")}</span>`;
        return;
      }
      btn.disabled = true;
      box.innerHTML = `<span>${esc(job.message || job.logs?.at(-1)?.msg || "Waiting to start")}</span><div class="rl-progress"><div style="width:${Number(job.progress) || 0}%"></div></div>`;
      rlState.pollTimer = setTimeout(() => pollJob(jobId), 1200);
    } catch (err) {
      btn.disabled = false;
      showError(box, err);
    }
  }

  async function submitRun(path, payload) {
    const btn = $("rl-run-btn"), box = $("rl-job-status");
    btn.disabled = true;
    box.innerHTML = loading("Sending to the Qlib engine…");
    try {
      const res = await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload || {}) });
      Ops.refresh();
      pollJob(res.job_id);
    } catch (err) {
      btn.disabled = false;
      showError(box, err);
    }
  }

  const triggerRun = () => submitRun("/research/experiments/run", formToPayload());
  function triggerReproduce(runId) {
    if (rlState.section !== "backtest") location.hash = "#/research/backtest";
    submitRun(`/research/experiments/${encodeURIComponent(runId)}/reproduce`);
  }

  async function triggerSync() {
    const btn = $("rl-sync-btn");
    const box = $("rl-note");
    btn.disabled = true;
    box.innerHTML = loading("Copying new prices into the Qlib store…");
    try {
      const res = await api("/research/data/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_full: false }),
      });
      box.innerHTML = `<span class="up">Qlib data synced: <code>${esc(res.data_version)}</code> (${res.trading_days} trading days, mode: ${esc(res.last_sync_mode)}).</span>`;
      await loadStatus();
    } catch (err) {
      showError(box, err);
    } finally {
      btn.disabled = false;
    }
  }

  async function triggerCrossValidate() {
    const btn = $("rl-cv-btn");
    const box = $("rl-note");
    btn.disabled = true;
    box.innerHTML = loading("Running matched-assumption cross-validation against legacy portfolio/backtest.py…");
    try {
      const model = $("rl-model").value;
      const effModel = (model === "equal_weight" || model === "spy") ? "ridge|enhanced" : model;
      const topK = Number($("rl-topk").value) || 12;
      const fee = Number($("rl-cost-bps").value) || 10;
      const res = await api(`/research/cross-validate?model_id=${encodeURIComponent(effModel)}&top_k=${topK}&cost_bps=${fee}`);
      rlState.crossVal = res;
      showTab("crossval");
      box.innerHTML = `<span class="up">Cross-validation complete (5d return correlation: ${num(res.period_5d_return_correlation, 4)}).</span>`;
    } catch (err) {
      showError(box, err);
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------- init & wiring
  function bindEvents() {
    $("rl-run-btn").addEventListener("click", triggerRun);
    $("rl-sync-btn").addEventListener("click", triggerSync);
    $("rl-yaml-refresh").addEventListener("click", syncYamlFromForm);
    $("rl-refresh-history").addEventListener("click", () => loadHistory(false));
    $("rl-select-8-btn").addEventListener("click", () => selectAcceptance8Runs(true));
    $("rl-clear-cmp-btn").addEventListener("click", () => {
      rlState.selectedIds.clear();
      renderHistoryTable();
      refreshComparison();
    });
    document.querySelectorAll("#rl-audit-tabs button").forEach((b) => b.addEventListener("click", () => { location.hash = `#/research/${b.dataset.atab}`; }));
    $("rl-audit-panel").addEventListener("click", (e) => { if (e.target.id === "rl-cv-btn") triggerCrossValidate(); });
    // Keep YAML preview updated when form controls change (unless editing raw YAML)
    ["rl-universe", "rl-snapshot", "rl-model", "rl-signal-mode", "rl-strategy", "rl-topk",
     "rl-hold-buffer", "rl-buy-threshold", "rl-max-drop", "rl-drift-band",
     "rl-reb-period", "rl-reb-offset",
     "rl-start", "rl-end", "rl-max-single", "rl-max-sector", "rl-cost-bps", "rl-slippage-bps", "rl-deal-price", "rl-capital"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", () => { if (!$("rl-use-yaml").checked) syncYamlFromForm(); });
    });
  }

  // ---------------------------------------------------------------- sections and tabs
  function showTab(tab) {
    const btn = document.querySelector(`#rl-audit-tabs [data-atab="${CSS.escape(tab)}"]`);
    rlState.activeAuditTab = tab;
    rlState.tabOf[btn.dataset.group] = tab;
    document.querySelectorAll("#rl-audit-tabs button").forEach((x) => { x.classList.toggle("active", x === btn); x.hidden = x.dataset.group !== btn.dataset.group; });
    renderAuditPanel();
    if (tab === "crossval") $("rl-audit-panel").insertAdjacentHTML("afterbegin", `<p><button type="button" class="btn-ghost" id="rl-cv-btn">Run with the model and costs of the backtest form</button></p>`);
  }

  function showSection(sec) {
    const changed = rlState.section !== sec;
    rlState.section = sec;
    markNav("research", sec);
    document.querySelectorAll("#view-research .rsec").forEach((el) => { el.hidden = !el.dataset.rsec.split(" ").includes(sec); });
    $("rs-title").textContent = SECTIONS[sec][0];
    $("rs-sub").textContent = SECTIONS[sec][1];
    $("rl-sync-btn").hidden = $("rl-status-pill").hidden = $("rl-about").hidden = sec === "forward";
    if (changed) { $("rl-note").textContent = ""; window.scrollTo(0, 0); }
  }

  // Each section loads what it shows. Saved reports are read once per visit to the page.
  async function loadSection(sec, arg) {
    if (sec !== "forward") loadStatus();
    if (sec === "backtest") {
      let run = arg || rlState.activeDetail?.run_id;
      if (!run) {
        await loadHistory(false);
        run = rlState.experiments[0]?.run_id;
        if (!run) { document.querySelector(".br-detail").hidden = true; $("br-report").innerHTML = `<div class="card"><p class="small muted">No recorded run yet. Choose settings on the left and press Run backtest.</p></div>`; return; }
      }
      rlState.wantedRun = run;
      if (rlState.activeDetail?.run_id !== run) await loadExperimentDetail(run);
      else { BacktestReport.redraw(); BacktestReport.resize(); }
    } else if (sec === "robust") await RobustLab.enter(arg);
    else if (sec === "runs") await loadHistory(true);
    else if (sec === "studies") await Promise.all([loadBenchmarks(), loadLowTurnover(), loadEvents()]);
    else await loadModelCompare();
    resizeRlCharts();
  }

  window.ResearchLab = {
    formConfig, applyConfig,
    // "backtest/<run id>", "robust/<id>", "runs", "studies", "forward", or a tab: "attribution/replay", "events", "earnings/AAPL"
    open(path) {
      let [head, ...rest] = (path || "backtest").split("/");
      if (["studies", "forward"].includes(head)) { head = rest[0] || rlState.tabOf[head]; rest = rest.slice(1); }
      const btn = document.querySelector(`#rl-audit-tabs [data-atab="${CSS.escape(head)}"]`), arg = rest[0];
      const sec = btn ? btn.dataset.group : SECTIONS[head] ? head : "backtest";
      const same = rlState.section === sec;
      showSection(sec);
      if (btn) {
        if (head === "attribution" && ["live", "replay", "control"].includes(arg)) rlState.attribution.mode = arg;
        if (head === "earnings" && arg) Object.assign(rlState.earnings, { ticker: arg.toUpperCase(), data: null, error: null });
        showTab(head);
        if (same && rlState.loaded[sec]) return;
      }
      rlState.loaded[sec] = true;
      loadSection(sec, arg);
    },
    onEnter() {
      if (rlState.initialized) return;
      rlState.initialized = true;
      bindEvents();
      syncYamlFromForm();
    },
    redrawCharts() {
      if (rlState.compareData) renderComparisonCharts(rlState.compareData);
      if (rlState.activeDetail) { renderDetailHoldings(rlState.activeDetail); BacktestReport.redraw(); }
      if (rlState.activeAuditTab === "lowturnover" && rlState.lowTurnover?.available) renderAuditPanel();
      if (rlState.activeAuditTab === "modelcompare" && rlState.modelCompare?.available) renderAuditPanel();
      if (rlState.activeAuditTab === "events" && rlState.events?.available) renderAuditPanel();
      resizeRlCharts();
    },
  };
})();
