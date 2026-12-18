/* One backtest: result, curve, what became of its signals, and the checks behind it. */
"use strict";

window.BacktestReport = (function () {
  const charts = { main: null };
  let current = null;
  const STATUS = {
    passed: ["up-bg", "No problem found"], failed: ["down-bg", "Problem found"], unstable: ["warn-bg", "Not repeatable"],
    insufficient: ["neutral", "Too little to check"], error: ["warn-bg", "Check did not run"],
  };
  const PART = { prices: "Prices", signals: "Signals", universe: "Stock universe", settings: "Settings", code: "Program code" };
  const count = (n) => Number(n || 0).toLocaleString("en-US");

  function tiles(m) {
    const t = (label, value, hint, c = "") => `<div class="tile"><div class="label">${label}</div><div class="value ${c}">${value}</div><div class="hint">${hint}</div></div>`;
    return `<div class="tiles">${[
      t("Net return", pct(m.total_return), `${pct(m.cagr)} a year`, cls(m.total_return)),
      t("Versus SPY", pct(m.excess_return_vs_spy), `SPY ${pct(m.spy_total_return)}`, cls(m.excess_return_vs_spy)),
      t("Sharpe ratio", num(m.sharpe, 2), `SPY ${num(m.spy_sharpe, 2)}`),
      t("Largest loss", pct(m.max_drawdown), `SPY ${pct(m.spy_max_drawdown)}`, "down"),
      t("Costs", money(m.total_friction_usd), `${pctUnsigned(m.annualized_cost_pct, 2)} of capital a year`),
      t("Turnover", `${num(m.annualized_turnover, 1)}x`, "a year, one way"),
      t("Average cash", pctUnsigned(m.avg_cash_weight), `${num(m.avg_holdings, 1)} stocks on average`),
      t("Orders", count(m.trade_count), `on ${count(m.rebalance_days)} trading days`),
    ].join("")}</div>`;
  }

  function funnelHtml(f) {
    if (!f) return "";
    const steps = [["Stocks with a signal", f.scored], ["Portfolio slots", f.slots], ["Target positions", f.targets], ["Positions held", f.held]].filter((s) => s[1] != null);
    const top = steps[0][1] || 1;
    const bars = steps.map(([label, n], i) => {
      const prev = i ? steps[i - 1][1] : null;
      return `<div class="fn-step"><span>${label}</span><div class="fn-bar"><div style="width:${Math.max(0.6, 100 * n / top)}%"></div></div><span class="num">${count(n)}</span><span class="num muted">${prev ? pctUnsigned(n / prev) : ""}</span></div>`;
    }).join("");
    const notes = f.reasons.map((r) => `<li><b class="mono">${count(r.count)}</b> ${esc(r.reason)}.</li>`);
    const caps = [];
    if (f.caps.single.rebalances) caps.push(`the ${pctUnsigned(f.caps.single.limit, 0)} limit per stock on ${f.caps.single.rebalances}`);
    if (f.caps.sector.rebalances) caps.push(`the ${pctUnsigned(f.caps.sector.limit, 0)} limit per sector on ${f.caps.sector.rebalances}`);
    if (caps.length) notes.push(`<li>Weights were cut by ${caps.join(" and by ")} of ${f.rebalances} rebalance days.${f.avg_target_cash > 0.0005 ? ` On average ${pctUnsigned(f.avg_target_cash)} stayed in cash.` : ""}</li>`);
    return `<div class="card gap-top"><div class="card-title"><span>From signal to position <span class="muted">summed over ${f.rebalances} rebalance days</span></span></div>${bars}
      <p class="small muted">${count(f.buys)} buy and ${count(f.sells)} sell orders. Positions that stayed within the rule needed no order.</p>${notes.length ? `<ul class="small fn-notes">${notes.join("")}</ul>` : ""}</div>`;
  }

  function evidenceHtml(d) {
    const ev = d.evidence;
    if (!ev) return `<div class="card gap-top"><div class="card-title"><span>Checks</span></div><p class="small muted">This run was recorded before the checks existed. Press Repeat to run it again with them.</p></div>`;
    const [c, label] = STATUS[ev.status] || STATUS.error;
    if (ev.error) return `<div class="card gap-top"><div class="card-title"><span>Checks</span><span class="pill ${c}">${label}</span></div><p class="small down">${esc(ev.error)}</p></div>`;
    const ca = ev.causality;
    const causeText = {
      passed: "Earlier decisions stayed the same when all later prices and signals were replaced by noise.",
      failed: "Earlier decisions changed when later data changed. The strategy sees the future somewhere; do not trust this result.",
      unstable: "The same input gave a different result, so the check cannot tell.", insufficient: esc(ca.note || "Not enough rebalance days."), error: "The check could not run.",
    }[ca.status];
    const ex = (list) => (list.length ? `<ul class="small fn-notes">${list.map((x) => `<li class="mono">${esc(typeof x === "string" ? x : `${x.where}, ${x.field}: ${x.before ?? "none"} → ${x.after ?? "none"}`)}</li>`).join("")}</ul>` : "");
    const rows = ca.checks.map((k) => `<tr><td>Decisions up to ${esc(fmtDate(k.cutoff))} without the later data</td><td class="num">${count(k.compared_values)} values</td><td class="num ${k.differences ? "down" : ""}">${k.status === "error" ? esc(k.error) : `${count(k.differences)} differ`}${ex(k.examples)}</td></tr>`)
      .concat(ev.trades.rows.map((r) => `<tr><td>${esc(r.title)}</td><td class="num">${count(r.checked)} orders</td><td class="num ${r.violations ? "down" : ""}">${count(r.violations)} wrong${ex(r.examples)}</td></tr>`)).join("");
    const rep = ev.reproduction;
    const repText = !rep ? "" : rep.same == null ? `<p class="small muted">Repeat of run ${esc(rep.of.slice(0, 8))}, which has no fingerprints to compare with.</p>`
      : rep.same ? `<p class="small up">Repeat of run ${esc(rep.of.slice(0, 8))}: prices, signals, universe, settings and code are identical.</p>`
        : `<p class="small warn-text">Repeat of run ${esc(rep.of.slice(0, 8))}. Changed since then: ${esc(rep.changed.map((k) => PART[k] || k).join(", ").toLowerCase())}${rep.changed_code_files.length ? ` (${rep.changed_code_files.map(esc).join(", ")})` : ""}.</p>`;
    const fp = ev.fingerprints, dt = fp.detail;
    const prints = Object.entries(PART).map(([k, t]) => `<tr><td>${t}</td><td class="mono small fp">${esc(fp.sha256[k] || "not used")}</td></tr>`).join("");
    return `<div class="card gap-top"><div class="card-title"><span>Checks</span><span class="pill ${c}">${label}</span></div>
      <p class="small">${causeText}</p>${repText}
      <div class="table-wrap"><table class="table"><tbody>${rows}</tbody></table></div>
      <p class="small muted">Not covered: ${ev.not_covered.map((x) => esc(x.charAt(0).toLowerCase() + x.slice(1))).join("; ")}.</p>
      <details><summary class="small">Fingerprints of the input</summary><div class="table-wrap"><table class="table"><tbody>${prints}</tbody></table></div>
        <p class="small muted">Prices ${esc(dt.prices.start)} to ${esc(dt.prices.end)}, ${count(dt.prices.tickers)} tickers, version ${esc(dt.prices.data_version)}.${dt.signals ? ` Signals ${esc(dt.signals.start)} to ${esc(dt.signals.end)} from ${esc(dt.signals.file)}.` : ""} ${Object.entries(dt.versions).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(", ")}.</p></details></div>`;
  }

  function drawChart() {
    const el = $("br-chart"), nav = current?.nav;
    if (!el || !nav?.length) return;
    if (charts.main && (charts.main.isDisposed() || charts.main.getDom() !== el)) { if (!charts.main.isDisposed()) charts.main.dispose(); charts.main = null; }
    charts.main = charts.main || echarts.init(el);
    const p = palette(), x = nav.map((r) => r.date);
    const line = (name, key, color, extra = {}) => ({ name, type: "line", showSymbol: false, data: nav.map((r) => r[key]), lineStyle: { width: 1.8, color }, itemStyle: { color }, ...extra });
    const held = nav.map((r) => (r.account_usd ? +(100 * r.stock_value_usd / r.account_usd).toFixed(1) : null));
    charts.main.setOption({
      animation: false,
      tooltip: { ...tooltipBase(p), trigger: "axis",
        formatter: (ps) => { const i = ps[0].dataIndex, r = nav[i]; return `<b>${esc(r.date)}</b><br>Strategy ${pct(r.nav_net - 1)}<br>SPY ${pct(r.spy_nav - 1)}<br>Loss from peak ${pct(r.drawdown_net)}<br>In stocks ${held[i]}%`; } },
      legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 }, data: ["Strategy", "SPY", "In stocks"] },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [{ left: 48, right: 44, top: 30, height: "54%" }, { left: 48, right: 44, top: "73%", bottom: 46 }],
      dataZoom: [{ type: "inside", xAxisIndex: [0, 1], zoomOnMouseWheel: "ctrl" }, { type: "slider", xAxisIndex: [0, 1], height: 16, bottom: 4, borderColor: p.line, textStyle: { color: p.muted, fontSize: 10 } }],
      xAxis: [{ type: "category", data: x, axisLabel: { show: false }, axisTick: { show: false }, axisLine: { lineStyle: { color: p.lineStrong } } },
        { type: "category", gridIndex: 1, data: x, axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } } }],
      yAxis: [{ type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => `${((v - 1) * 100).toFixed(0)}%` }), splitLine: { lineStyle: { color: p.line } } },
        { type: "value", gridIndex: 1, max: 0, splitNumber: 2, axisLabel: axisLabel(p, { formatter: (v) => `${(v * 100).toFixed(0)}%` }), splitLine: { lineStyle: { color: p.line } } },
        { type: "value", min: 0, max: 100, position: "right", axisLabel: axisLabel(p, { formatter: "{value}%" }), splitLine: { show: false } }],
      series: [
        { name: "In stocks", type: "line", step: "end", showSymbol: false, yAxisIndex: 2, data: held, lineStyle: { width: 1, color: p.warn, opacity: 0.55 }, itemStyle: { color: p.warn } },
        line("Strategy", "nav_net", p.accent), line("SPY", "spy_nav", p.muted, { lineStyle: { width: 1.4, type: "dashed", color: p.muted } }),
        line("Loss from peak", "drawdown_net", p.down, { xAxisIndex: 1, yAxisIndex: 1, lineStyle: { width: 1.2, color: p.down }, areaStyle: { color: p.down, opacity: 0.14 } }),
      ],
    }, true);
  }

  function render(el, detail, actions) {
    current = detail;
    const sc = detail.config?.strategy || {}, bc = detail.config?.backtest || {};
    el.innerHTML = `<div class="card">
      <div class="card-title"><span>${esc(detail.run_name)} <span class="muted">${esc((detail.period || []).join(" to "))}</span></span>
        <div class="inline-controls"><button type="button" class="btn-ghost" data-br="load">Copy settings to the form</button><button type="button" class="btn-ghost" data-br="repeat">Repeat</button><button type="button" class="btn-ghost" data-br="compare">Compare with other runs</button></div></div>
      <p class="small muted">${esc(detail.model_label || detail.model_id)} on ${esc(detail.universe)}. ${esc(sc.name)}, ${esc(sc.top_k)} stocks, every ${esc(sc.rebalance_period)} trading days. Fee ${esc(bc.open_cost_bps)} bp and slippage ${esc(bc.slippage_bps)} bp per side.</p>
      ${tiles(detail.metrics || {})}<div id="br-chart" class="chart chart-tall gap-top"></div></div>
      ${funnelHtml(detail.evidence?.funnel)}${evidenceHtml(detail)}`;
    el.querySelectorAll("[data-br]").forEach((b) => b.addEventListener("click", () => actions[b.dataset.br]?.(detail)));
    drawChart();
  }

  function resize() {
    requestAnimationFrame(() => { const c = charts.main; if (c && !c.isDisposed() && isShown(c.getDom())) c.resize(); });
  }
  window.addEventListener("resize", resize);
  return { render, redraw: drawChart, resize, STATUS };
})();
