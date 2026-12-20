/* AlphaPulse AI — Point-in-Time Financial Data Center frontend controller.
   Zero-build vanilla JS + Apache ECharts 5.5.1, reusing global design tokens & helpers from app.js. */
"use strict";

(function () {
  const dcState = {
    initialized: false,
    overview: null,
    sources: null,
    snapshots: null,
    universes: null,
    activeUniverse: "sp500_pit",
    univHistory: null,
    dqLatest: null,
    dqIssues: [],
    comparison: null,
    timeline: null,
  };

  const dcCharts = { coverage: null, lifecycle: null };

  function dcChart(key, el) {
    let c = dcCharts[key];
    if (c && (c.isDisposed() || c.getDom() !== el)) {
      if (!c.isDisposed()) c.dispose();
      c = null;
    }
    if (!c) {
      el.innerHTML = "";
      c = dcCharts[key] = echarts.init(el);
    }
    return c;
  }

  function resizeDcCharts() {
    requestAnimationFrame(() => {
      for (const c of Object.values(dcCharts)) {
        if (c && !c.isDisposed() && isShown(c.getDom())) c.resize();
      }
    });
  }
  window.addEventListener("resize", resizeDcCharts);

  function dqPillClass(status) {
    const s = String(status || "").toUpperCase();
    if (s === "PASS") return "pill up";
    if (s === "WARN") return "pill warn";
    if (s === "FAIL") return "pill down";
    return "pill neutral";
  }

  function sevPill(sev) {
    const s = String(sev || "INFO").toUpperCase();
    const clsName = s === "CRITICAL" ? "down" : s === "WARNING" ? "warn" : "neutral";
    return `<span class="pill ${clsName}">${esc(s)}</span>`;
  }

  function fmtInt(n) {
    return (n == null || !isFinite(Number(n))) ? "–" : Number(n).toLocaleString("en-US");
  }

  // ------------------------------------------------------------------ Overview & KPIs
  async function loadOverview() {
    const pill = $("dc-dq-pill");
    const meta = $("dc-meta");
    try {
      const ov = await api("/data/overview");
      dcState.overview = ov;
      const snap = ov.latest_snapshot || {};
      const pr = ov.price_range || {};
      const bias = ov.survivorship_bias_analysis || {};
      const counts = ov.table_row_counts || {};

      pill.textContent = `DQ ${ov.dq_status || "UNKNOWN"}`;
      pill.className = dqPillClass(ov.dq_status);
      meta.textContent = `· ${ov.engine || "DuckDB + Parquet"} · Snapshot ${snap.snapshot_id || "none"}`;

      $("dc-kpi-tiles").innerHTML = [
        { label: "Permanent Securities", value: fmtInt(counts.security_master), hint: `${fmtInt(counts.symbol_map)} symbol_map spans` },
        { label: "Prices Daily Bars", value: fmtInt(counts.prices_daily), hint: `${pr.start_date || "?"} → ${pr.end_date || "?"} (${fmtInt(pr.unique_securities_with_prices)} secs)` },
        { label: "S&P 500 OOS Coverage", value: bias.avg_price_coverage_oos_2020_2026_pct != null ? `${Number(bias.avg_price_coverage_oos_2020_2026_pct).toFixed(1)}%` : "–", cls: "up", hint: `2010–2015: ${bias.avg_price_coverage_2010_2015_pct != null ? Number(bias.avg_price_coverage_2010_2015_pct).toFixed(1) + "%" : "–"}` },
        { label: "SEC Filings / Facts", value: `${fmtInt(counts.filings_pit)} / ${fmtInt(counts.fundamentals_pit)}`, hint: `${fmtInt(ov.restatement_count)} bi-temporal restatements` },
        { label: "PIT Market Cap / Macro", value: `${fmtInt(counts.pit_market_cap)} / ${fmtInt(counts.macro_pit)}`, hint: `ALFRED true vintages + split-adj shares` },
        { label: "Active Snapshot", value: (snap.snapshot_id || "–").replace("snap_", ""), hint: `Cutoff: ${snap.as_of_cutoff || "–"} · DQ: ${ov.dq_status || "–"}` },
        { label: "DQ Anomalies", value: `${ov.dq_counts?.critical ?? 0}C / ${ov.dq_counts?.warning ?? 0}W / ${ov.dq_counts?.info ?? 0}I`, cls: (ov.dq_counts?.critical || 0) > 0 ? "down" : "up", hint: `Leakage sentinels enforced` },
        { label: "Est. Residual Bias", value: bias.estimated_ew_severe_bps_per_yr != null ? `${Number(bias.estimated_ew_severe_bps_per_yr).toFixed(1)} bp/yr` : (bias.estimated_ew_overstatement_severe_bps_per_yr != null ? `${Number(bias.estimated_ew_overstatement_severe_bps_per_yr).toFixed(1)} bp/yr` : "–"), hint: `Severe stress upper bound` },
      ].map((t) => `<div class="tile"><div class="label">${esc(t.label)}</div><div class="value ${t.cls || ""}">${esc(t.value)}</div><div class="hint">${esc(t.hint)}</div></div>`).join("");

      const biasBox = $("dc-bias-banner");
      if (bias.honest_conclusion) {
        biasBox.innerHTML = `<b>Honest Coverage &amp; Survivorship Bias Audit:</b> ${esc(bias.honest_conclusion)}`;
      } else {
        biasBox.innerHTML = `<span class="muted">PIT Lakehouse coverage audit pending initial ingestion.</span>`;
      }

      renderLifecycleChart(ov.lifecycle_distribution || {});
    } catch (err) {
      pill.textContent = "Data API Error";
      pill.className = "pill down";
      $("dc-bias-banner").innerHTML = `<span class="error">${esc(err.message)}</span>`;
    }
  }

  function renderLifecycleChart(dist) {
    const el = $("dc-lifecycle-chart");
    if (!el) return;
    const entries = Object.entries(dist);
    if (!entries.length) return;
    const p = palette();
    const labels = {
      active: "Active S&P 500",
      index_removal: "Index Removal (Listed)",
      merger_cash: "M&A / Take-Private",
      merger_stock: "Stock Merger",
      bankruptcy: "Bankruptcy / FDIC",
      ticker_rename: "Ticker Rename",
      unknown_delist: "Unknown Delist",
    };
    const colors = {
      active: "#10b981",
      index_removal: "#3b82f6",
      merger_cash: "#f59e0b",
      merger_stock: "#06b6d4",
      bankruptcy: "#ef4444",
      ticker_rename: "#a78bfa",
      unknown_delist: "#64748b",
    };
    dcChart("lifecycle", el).setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "item", formatter: "{b}: {c} ({d}%)" },
      legend: { bottom: 0, type: "scroll", textStyle: { color: p.muted, fontSize: 11 } },
      series: [{
        type: "pie",
        radius: ["44%", "70%"],
        center: ["50%", "44%"],
        label: { color: p.text, fontSize: 11, formatter: "{b}\n{c}" },
        data: entries.map(([k, v]) => ({
          name: labels[k] || k,
          value: v,
          itemStyle: { color: colors[k] || "#6366f1" },
        })),
      }],
    }, true);
  }

  // ------------------------------------------------------------------ Universes & Coverage by Year
  async function loadUniverses() {
    try {
      const res = await api("/data/universes");
      dcState.universes = res.universes || [];
      const sel = $("dc-universe-select");
      if (sel && dcState.universes.length) {
        const cur = dcState.activeUniverse;
        sel.innerHTML = dcState.universes.map((u) =>
          `<option value="${esc(u.universe_id)}" ${u.universe_id === cur ? "selected" : ""}>${esc(u.universe_id)} (${u.unique_securities} secs)</option>`
        ).join("");
      }
      renderUniverseSummaryTable();
      await loadUniverseHistory(dcState.activeUniverse);
    } catch (err) {
      $("dc-universes-table").innerHTML = `<tr><td class="error">${esc(err.message)}</td></tr>`;
    }
  }

  function renderUniverseSummaryTable() {
    const tbl = $("dc-universes-table");
    const list = dcState.universes || [];
    if (!list.length) {
      tbl.innerHTML = `<thead><tr><th>No universes built yet.</th></tr></thead>`;
      return;
    }
    const rows = list.map((u) => `<tr>
      <td><b class="mono">${esc(u.universe_id)}</b><div class="muted small">${esc(u.description || "")}</div></td>
      <td>${u.has_survivorship_bias ? `<span class="pill warn">Biased Control</span>` : `<span class="pill up">Dynamic PIT</span>`}</td>
      <td class="num mono">${fmtInt(u.unique_securities)}</td>
      <td class="num mono">${fmtInt(u.membership_intervals)}</td>
      <td class="num mono">${fmtInt(u.active_members)}</td>
      <td class="num mono up">${fmtInt(u.covered_intervals)}</td>
      <td class="num mono ${u.missing_intervals > 0 ? "warn" : ""}">${fmtInt(u.missing_intervals)}</td>
    </tr>`).join("");
    tbl.innerHTML = `<thead><tr>
      <th>Universe ID &amp; Scope</th><th>PIT Status</th><th class="num">Unique Secs</th>
      <th class="num">Spans</th><th class="num">Active Now</th><th class="num">Covered</th><th class="num">Missing</th>
    </tr></thead><tbody>${rows}</tbody>`;
  }

  async function loadUniverseHistory(uid) {
    dcState.activeUniverse = uid;
    try {
      const h = await api(`/data/universes/${encodeURIComponent(uid)}/history?limit_changes=120`);
      dcState.univHistory = h;
      renderCoverageByYearChart(h.coverage_by_year || []);
      renderCoverageByYearTable(h.coverage_by_year || []);
      renderUniverseChangesTable(h.recent_removals || [], h.missing_stocks || []);
    } catch (err) {
      $("dc-changes-table").innerHTML = `<tr><td class="error">${esc(err.message)}</td></tr>`;
    }
  }

  function renderCoverageByYearChart(cov) {
    const el = $("dc-coverage-chart");
    if (!el || !cov.length) return;
    const p = palette();
    const years = cov.map((r) => String(r.year));
    dcChart("coverage", el).setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "axis" },
      legend: { type: "scroll", top: 0, textStyle: { color: p.muted, fontSize: 11 } },
      grid: { left: 48, right: 48, top: 58, bottom: 26 },
      xAxis: { type: "category", data: years, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } },
      yAxis: [
        { type: "value", name: "Coverage %", min: 0, max: 100, axisLabel: axisLabel(p, { formatter: "{value}%" }), splitLine: { lineStyle: { color: p.line } } },
        { type: "value", name: "Missing", min: 0, axisLabel: axisLabel(p), splitLine: { show: false } },
      ],
      series: [
        { name: "Price Coverage %", type: "line", data: cov.map((r) => r.price_coverage_pct), showSymbol: true, symbolSize: 5, lineStyle: { width: 2.2, color: "#10b981" }, itemStyle: { color: "#10b981" } },
        { name: "SEC XBRL Coverage %", type: "line", data: cov.map((r) => r.xbrl_coverage_pct), showSymbol: false, lineStyle: { width: 1.8, color: "#3b82f6" }, itemStyle: { color: "#3b82f6" } },
        { name: "PIT Market Cap %", type: "line", data: cov.map((r) => r.pit_mcap_coverage_pct), showSymbol: false, lineStyle: { width: 1.8, type: "dashed", color: "#a78bfa" }, itemStyle: { color: "#a78bfa" } },
        { name: "Missing Price Stocks", type: "bar", yAxisIndex: 1, barMaxWidth: 18, data: cov.map((r) => r.missing_price_count), itemStyle: { color: "rgba(239,68,68,0.45)" } },
      ],
    }, true);
  }

  function renderCoverageByYearTable(cov) {
    const tbl = $("dc-coverage-table");
    if (!tbl || !cov.length) return;
    const rows = cov.map((r) => {
      const mb = Object.entries(r.missing_by_lifecycle || {}).map(([k, v]) => `${k}:${v}`).join(", ") || "–";
      return `<tr>
        <td class="mono"><b>${r.year}</b></td>
        <td class="num mono">${r.sp500_unique_members}</td>
        <td class="num mono">${r.price_covered} (${r.price_coverage_pct.toFixed(1)}%)</td>
        <td class="num mono ${r.missing_price_count > 30 ? "warn" : ""}">${r.missing_price_count}</td>
        <td class="num mono">${r.xbrl_coverage_pct.toFixed(1)}%</td>
        <td class="num mono">${r.pit_mcap_coverage_pct.toFixed(1)}%</td>
        <td class="num mono">${r.sector_top9_pit_mcap_ranked_pct != null ? r.sector_top9_pit_mcap_ranked_pct.toFixed(1) + "%" : "–"}</td>
        <td class="small muted mono">${esc(mb)}</td>
      </tr>`;
    }).join("");
    tbl.innerHTML = `<thead><tr>
      <th>Year</th><th class="num">S&amp;P 500</th><th class="num">Price Cov</th><th class="num">Missing</th>
      <th class="num">XBRL %</th><th class="num">PIT Mcap %</th><th class="num">Top9 PIT-Mcap %</th><th>Missing Breakdown</th>
    </tr></thead><tbody>${rows}</tbody>`;
  }

  function renderUniverseChangesTable(removals, missingStocks) {
    const tbl = $("dc-changes-table");
    const mode = $("dc-changes-mode")?.value || "removals";
    const list = mode === "missing" ? missingStocks : removals;
    if (!list.length) {
      tbl.innerHTML = `<thead><tr><th>No records for selected filter.</th></tr></thead>`;
      return;
    }
    if (mode === "missing") {
      const rows = list.slice(0, 120).map((r) => `<tr>
        <td><button type="button" class="btn-link dc-sec-pick mono" data-q="${esc(r.ticker)}">${esc(r.ticker)}</button>
            <div class="muted small">${esc(r.company_name || "")}</div></td>
        <td class="mono small">${esc(r.security_id)}</td>
        <td class="mono small">${esc(r.effective_from)} → ${esc(r.effective_to || "present")}</td>
        <td><span class="pill ${r.lifecycle_status === "bankruptcy" ? "down" : "neutral"}">${esc(r.lifecycle_status)}</span></td>
        <td class="mono small">${esc(r.coverage_status)}</td>
        <td class="num mono">${(Number(r.tiingo_catalog_overlap || 0) * 100).toFixed(0)}%</td>
      </tr>`).join("");
      tbl.innerHTML = `<thead><tr>
        <th>Ticker &amp; Company</th><th>Security ID</th><th>S&amp;P 500 Span</th><th>Exit Type</th><th>Status</th><th class="num">Tiingo Cat</th>
      </tr></thead><tbody>${rows}</tbody>`;
    } else {
      const rows = list.slice(0, 120).map((r) => `<tr>
        <td><button type="button" class="btn-link dc-sec-pick mono" data-q="${esc(r.ticker_at_date)}">${esc(r.ticker_at_date)}</button></td>
        <td class="mono small">${esc(r.security_id)}</td>
        <td class="mono small">${esc(r.effective_from)} → ${esc(r.effective_to || "active")}</td>
        <td><span class="pill ${r.removal_reason === "bankruptcy" ? "down" : (r.removal_reason === "index_removal" ? "neutral" : "warn")}">${esc(r.removal_reason)}</span></td>
        <td class="small">${esc(r.sector_pit)} <span class="muted">(${esc(r.sector_source)})</span></td>
        <td class="mono small">${esc(r.price_coverage_status)}</td>
      </tr>`).join("");
      tbl.innerHTML = `<thead><tr>
        <th>Ticker</th><th>Security ID</th><th>Membership Span</th><th>Lifecycle Event</th><th>PIT Sector (Source)</th><th>Price Cov</th>
      </tr></thead><tbody>${rows}</tbody>`;
    }
    tbl.querySelectorAll(".dc-sec-pick").forEach((b) => {
      b.addEventListener("click", () => {
        $("dc-sec-query").value = b.dataset.q;
        loadSecurityTimeline();
      });
    });
  }

  // ------------------------------------------------------------------ Sources, Snapshots & DQ
  async function loadSourcesAndSnapshots() {
    try {
      const [srcRes, snapRes] = await Promise.all([api("/data/sources"), api("/data/snapshots")]);
      dcState.sources = srcRes;
      dcState.snapshots = snapRes.snapshots || [];

      const sRows = (srcRes.providers || []).map((pr) => `<tr>
        <td><b class="mono">${esc(pr.name)}</b><div class="muted small">${esc(pr.coverage_notes)}</div></td>
        <td class="mono small">${esc(pr.domain)}</td>
        <td><span class="pill ${pr.tier === "free" ? "up" : (pr.tier === "paid" ? "neutral" : "warn")}">${esc(pr.tier)}</span></td>
        <td class="small">${esc(pr.license)}</td>
        <td class="small muted">${esc(pr.rate_limit_desc)}</td>
        <td>${pr.is_configured ? (pr.is_implemented ? `<span class="pill up">Active</span>` : `<span class="pill neutral">Stub</span>`) : `<span class="pill neutral">Ext Slot</span>`}</td>
      </tr>`).join("");
      $("dc-sources-table").innerHTML = `<thead><tr>
        <th>Provider &amp; Coverage</th><th>Domain</th><th>Tier</th><th>License</th><th>Rate Limit</th><th>State</th>
      </tr></thead><tbody>${sRows}</tbody>`;

      const use = await ResearchTrail.snapshotUse();
      // The latest 20, plus every older snapshot that a saved result was computed on
      const snRows = dcState.snapshots.filter((s, i) => i < 20 || use[s.snapshot_id] || s.snapshot_id === dcState.wantedSnapshot).map((s) => {
        const uCnt = Object.entries(s.universe_versions || {}).map(([k, v]) => `${k}:${v.unique_securities}`).join(" · ");
        return `<tr data-snap="${esc(s.snapshot_id)}">
          <td class="mono"><b>${esc(s.snapshot_id)}</b></td>
          <td class="small">${ResearchTrail.links(use[s.snapshot_id] || []) || `<span class="muted">–</span>`}</td>
          <td class="mono small">${esc(s.as_of_cutoff)}</td>
          <td><span class="${dqPillClass(s.dq_status)}">${esc(s.dq_status)}</span></td>
          <td class="mono small">${esc(s.content_digest || "")}</td>
          <td class="small mono">${esc(uCnt)}</td>
          <td class="small muted">${esc((s.created_at || "").slice(0, 19).replace("T", " "))}</td>
        </tr>`;
      }).join("");
      $("dc-snapshots-table").innerHTML = `<thead><tr>
        <th>Snapshot ID</th><th>Results computed on it</th><th>As-Of Cutoff</th><th>DQ</th><th>Digest</th><th>Universes</th><th>Created UTC</th>
      </tr></thead><tbody>${snRows || "<tr><td colspan='7' class='muted'>No snapshots registered.</td></tr>"}</tbody>`;
    } catch (err) {
      $("dc-sources-table").innerHTML = `<tr><td class="error">${esc(err.message)}</td></tr>`;
    }
  }

  async function loadQuality() {
    try {
      const dq = await api("/data/quality/latest");
      dcState.dqLatest = dq;
      const checks = dq.checks || {};
      $("dc-dq-checks").innerHTML = Object.entries(checks).map(([k, v]) => {
        const st = v.status || "PASS";
        const detail = Object.entries(v).filter(([dk]) => dk !== "status").slice(0, 2).map(([dk, dv]) => `${dk}: ${typeof dv === "object" ? JSON.stringify(dv) : dv}`).join(" · ");
        return `<div class="tile">
          <div class="label">${esc(k.replaceAll("_", " "))}</div>
          <div class="value"><span class="${dqPillClass(st)}">${esc(st)}</span></div>
          <div class="hint">${esc(detail || "OK")}</div>
        </div>`;
      }).join("");
      await loadQualityIssues();
    } catch (err) {
      $("dc-dq-checks").innerHTML = `<div class="error">${esc(err.message)}</div>`;
    }
  }

  async function loadQualityIssues() {
    const sev = $("dc-dq-sev")?.value || "";
    const qs = sev ? `?severity=${encodeURIComponent(sev)}&limit=200` : "?limit=200";
    try {
      const res = await api(`/data/quality/issues${qs}`);
      dcState.dqIssues = res.issues || [];
      const rows = dcState.dqIssues.map((i) => `<tr>
        <td>${sevPill(i.severity)}</td>
        <td class="mono small">${esc(i.category)}</td>
        <td class="mono small">${esc(i.table_name)}</td>
        <td class="mono small">${esc(i.entity)}</td>
        <td class="mono small">${esc(i.sample_date || "–")}</td>
        <td class="small">${esc(i.message)}</td>
      </tr>`).join("");
      $("dc-dq-issues-table").innerHTML = `<thead><tr>
        <th>Severity</th><th>Category</th><th>Table</th><th>Entity</th><th>Date</th><th>Finding</th>
      </tr></thead><tbody>${rows || "<tr><td colspan='6' class='muted'>No issues matching filter.</td></tr>"}</tbody>`;
    } catch (err) {
      $("dc-dq-issues-table").innerHTML = `<tr><td class="error">${esc(err.message)}</td></tr>`;
    }
  }

  // ------------------------------------------------------------------ 3-Universe Comparison Report
  async function loadComparisonReport() {
    const el = $("dc-comparison-panel");
    if (!el) return;
    try {
      const res = await api("/data/comparison-report");
      dcState.comparison = res;
      if (!res.ready) {
        el.innerHTML = `<p class="muted small">${esc(res.message || "Comparison report not generated yet.")}</p>`;
        return;
      }
      const rows = (res.summary_rows || []).map((r) => `<tr>
        <td><b class="mono">${esc(r.universe_id)}</b></td>
        <td class="mono small">${esc(r.model_id)}</td>
        <td class="num mono">${num(r.mean_rank_ic, 4)}</td>
        <td class="num mono ${cls(r.total_return)}">${pct(r.total_return)}</td>
        <td class="num mono ${cls(r.cagr)}">${pct(r.cagr)}</td>
        <td class="num mono">${num(r.sharpe, 2)}</td>
        <td class="num mono down">${pct(r.max_drawdown)}</td>
        <td class="num mono">${pctUnsigned(r.avg_rebalance_turnover)}</td>
        <td class="num mono">${money(r.total_friction_usd)}</td>
      </tr>`).join("");
      el.innerHTML = `<p class="muted small card-note">${esc(res.summary_note || "")}</p>
        <div class="table-wrap"><table class="table"><thead><tr>
          <th>Universe (Independently Retrained)</th><th>Model</th><th class="num">OOS Rank IC</th>
          <th class="num">Total Ret</th><th class="num">CAGR</th><th class="num">Sharpe</th>
          <th class="num">MaxDD</th><th class="num">Reb TO</th><th class="num">Friction</th>
        </tr></thead><tbody>${rows}</tbody></table></div>`;
    } catch (err) {
      el.innerHTML = `<p class="muted small">${esc(err.message)}</p>`;
    }
  }

  // ------------------------------------------------------------------ Security Time-Travel Inspector
  async function loadSecurityTimeline() {
    const q = ($("dc-sec-query")?.value || "").trim();
    const asOf = ($("dc-sec-asof")?.value || "").trim();
    const out = $("dc-sec-result");
    if (!q) return;
    out.innerHTML = loading(`Inspecting PIT timeline for ${q}…`);
    try {
      const qs = asOf ? `?as_of=${encodeURIComponent(asOf)}` : "";
      const res = await api(`/data/security/${encodeURIComponent(q)}/timeline${qs}`);
      dcState.timeline = res;
      const s = res.security || {};
      const ps = res.price_summary || {};
      const symRows = (res.symbol_history || []).map((m) =>
        `<span class="pill neutral mono">${esc(m.ticker)}: ${esc(m.valid_from)} → ${esc(m.valid_to || "present")} (${esc(m.change_reason)})</span>`
      ).join(" ");
      const revRows = (res.fundamental_revisions || []).slice(0, 25).map((r) => `<tr>
        <td class="mono small">${esc(r.concept)}</td>
        <td class="mono small">${esc(r.period_end)}</td>
        <td class="mono small">${esc(r.form)} ${r.is_restatement ? `<span class="pill warn">Rev #${r.revision_seq}</span>` : `<span class="pill neutral">Orig</span>`}</td>
        <td class="num mono">${num(r.value, 0)}</td>
        <td class="num mono ${r.revision_delta_pct != null ? cls(r.revision_delta_pct) : ""}">${r.revision_delta_pct != null ? Number(r.revision_delta_pct).toFixed(2) + "%" : "–"}</td>
        <td class="mono small">${esc(String(r.published_at || "").slice(0, 19).replace("T", " "))}</td>
        <td class="mono small">${esc(r.available_trade_date || "")}</td>
      </tr>`).join("");

      out.innerHTML = `
        <div class="tiles gap-top">
          <div class="tile"><div class="label">Permanent Security ID</div><div class="value mono">${esc(s.security_id)}</div><div class="hint">${esc(s.company_name)}</div></div>
          <div class="tile"><div class="label">CIK / Composite FIGI</div><div class="value mono">${esc(s.cik || "–")} / ${esc(s.composite_figi || "–")}</div><div class="hint">SIC: ${esc(s.primary_sic || "–")} · Exch: ${esc(s.exchange || "–")}</div></div>
          <div class="tile"><div class="label">Lifecycle Status</div><div class="value">${esc(s.delist_reason)}</div><div class="hint">IPO: ${esc(s.ipo_date || "?")} · Delist: ${esc(s.delist_date || "Active")}</div></div>
          <div class="tile"><div class="label">Price Coverage</div><div class="value mono">${fmtInt(ps.n_bars)} bars</div><div class="hint">${esc((ps.first_date || "?").slice(0, 10))} → ${esc((ps.last_date || "?").slice(0, 10))}</div></div>
        </div>
        <div class="gap-top small"><b>LEAN Symbol Map History:</b> ${symRows || "<span class='muted'>None</span>"}</div>
        <div class="table-wrap gap-top" style="max-height:320px;overflow-y:auto"><table class="table">
          <thead><tr><th>Concept</th><th>Period End</th><th>Form / Rev</th><th class="num">Value</th><th class="num">Rev Delta</th><th>SEC Acceptance UTC</th><th>Avail Trade Date</th></tr></thead>
          <tbody>${revRows || "<tr><td colspan='7' class='muted'>No SEC XBRL facts known as of selected date.</td></tr>"}</tbody>
        </table></div>`;
    } catch (err) {
      out.innerHTML = `<div class="error">${esc(err.message)}</div>`;
    }
  }

  async function triggerDqScan() {
    const btn = $("dc-dq-run-btn");
    btn.disabled = true;
    try {
      await api("/data/quality/run", { method: "POST" });
      await Promise.all([loadOverview(), loadQuality()]);
    } finally {
      btn.disabled = false;
    }
  }

  async function triggerSync() {
    const btn = $("dc-sync-btn");
    btn.disabled = true;
    try {
      const res = await api("/data/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "incremental", tiingo_max_calls: 20 }),
      });
      $("dc-bias-banner").innerHTML = `<span class="up">Incremental PIT sync ${res.accepted ? "started" : "already running"} (${esc(res.mode || "incremental")}).</span>`;
    } catch (err) {
      $("dc-bias-banner").innerHTML = `<span class="error">${esc(err.message)}</span>`;
    } finally {
      btn.disabled = false;
    }
  }

  function bindEvents() {
    $("dc-universe-select")?.addEventListener("change", (ev) => loadUniverseHistory(ev.target.value));
    $("dc-changes-mode")?.addEventListener("change", () => {
      if (dcState.univHistory) {
        renderUniverseChangesTable(dcState.univHistory.recent_removals || [], dcState.univHistory.missing_stocks || []);
      }
    });
    $("dc-dq-sev")?.addEventListener("change", loadQualityIssues);
    $("dc-dq-run-btn")?.addEventListener("click", triggerDqScan);
    $("dc-sync-btn")?.addEventListener("click", triggerSync);
    $("dc-sec-go")?.addEventListener("click", loadSecurityTimeline);
    $("dc-sec-query")?.addEventListener("keydown", (ev) => { if (ev.key === "Enter") loadSecurityTimeline(); });
  }

  function showSnapshot() {
    const row = dcState.wantedSnapshot && document.querySelector(`#dc-snapshots-table tr[data-snap="${CSS.escape(dcState.wantedSnapshot)}"]`);
    document.querySelectorAll("#dc-snapshots-table tr.row-selected").forEach((r) => r.classList.remove("row-selected"));
    if (!row) return;
    row.classList.add("row-selected");
    // The coverage tables above keep loading and push the row down: follow it until the layout is quiet
    const center = () => row.scrollIntoView({ block: "center" });
    const watch = new ResizeObserver(center);
    watch.observe($("view-datacenter"));
    const stop = () => { watch.disconnect(); dcState.wantedSnapshot = null; };
    setTimeout(stop, 4000);
    window.addEventListener("wheel", stop, { once: true, passive: true });
    center();
  }

  window.DataCenter = {
    open(snapshotId) {
      dcState.wantedSnapshot = snapshotId;
      showSnapshot();
    },
    async onEnter() {
      if (!dcState.initialized) {
        dcState.initialized = true;
        bindEvents();
      }
      await Promise.all([loadOverview(), loadUniverses(), loadSourcesAndSnapshots(), loadQuality(), loadComparisonReport()]);
      showSnapshot();
      resizeDcCharts();
    },
    redrawCharts() {
      if (dcState.overview) renderLifecycleChart(dcState.overview.lifecycle_distribution || {});
      if (dcState.univHistory) renderCoverageByYearChart(dcState.univHistory.coverage_by_year || []);
      resizeDcCharts();
    },
  };
})();
