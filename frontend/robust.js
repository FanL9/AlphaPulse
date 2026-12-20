/* Choose strategy settings by how they hold up in several separate periods. */
"use strict";

window.RobustLab = (function () {
  const AXES = [
    ["top_k", "Stocks held", "10, 12, 15, 20"], ["rebalance_period", "Days between rebalances", "5, 10"], ["hold_rank_buffer", "Keep while ranked at least", "24, 30, 36"],
    ["buy_rank_threshold", "Buy when ranked at least", "8, 10, 12"], ["max_drop_per_rebalance", "Most sales per rebalance", "2, 3"], ["weight_drift_band", "Weight change to ignore", "0.02, 0.03"],
    ["max_single_weight", "Limit per stock", "0.08, 0.1"], ["max_sector_weight", "Limit per sector", "0.25, 0.3"],
  ];
  const BUFFER = ["hold_rank_buffer", "buy_rank_threshold", "max_drop_per_rebalance", "weight_drift_band"];
  const NAME = Object.fromEntries(AXES.map(([k, t]) => [k, t]));
  const OBJ = { sharpe: "Sharpe ratio", sortino: "Sortino ratio", ir_vs_spy: "Information ratio versus SPY", cagr: "Net yearly return" };
  const MAX = 60;
  const ACTIVE = ["queued", "waiting_memory", "running"];
  const st = { ready: false, config: null, report: null, runs: [], timer: null, following: null };
  const score = (o, v) => (v == null ? "–" : o === "cagr" ? pct(v) : num(v, 2));
  const setText = (s) => Object.entries(s).map(([k, v]) => `${NAME[k] || k} ${/weight|band/.test(k) ? pctUnsigned(v, 1) : v}`).join(", ");

  function build() {
    $("rb-root").innerHTML = `<div class="br-layout"><div class="card br-form">
        <h4 class="subhead">Start from</h4><p class="small" id="rb-start"></p>
        <h4 class="subhead">Settings to try</h4><p class="small muted">Up to four. Separate values with commas.</p>
        <div id="rb-axes">${AXES.map(([k, t, v]) => `<div class="rb-axis" data-axis="${k}"><label class="chk small"><input type="checkbox" ${k === "top_k" ? "checked" : ""}> ${t}</label><input type="text" class="mono" value="${v}" aria-label="Values for ${t}"></div>`).join("")}</div>
        <h4 class="subhead">How to judge</h4>
        <div class="br-fields">
          <label>Score <select id="rb-objective">${Object.entries(OBJ).map(([k, t]) => `<option value="${k}">${t}</option>`).join("")}</select></label>
          <label>Separate periods <select id="rb-periods"><option>3</option><option selected>4</option><option>5</option><option>6</option></select></label>
          <label>Kept for the final check <select id="rb-holdout"><option value="0.15">15%</option><option value="0.2" selected>20%</option><option value="0.3">30%</option></select></label>
          <label>Orders needed per period <input id="rb-trades" type="number" value="20" min="0" max="500"></label>
        </div>
        <p class="small" id="rb-plan"></p>
        <button type="button" class="btn-primary br-run" id="rb-run">Start</button>
        <div id="rb-status" class="rl-job-status small muted"></div></div>
      <div class="br-main"><div id="rb-report"></div><div class="card gap-top"><div class="card-title"><span>Earlier selections</span></div><div id="rb-history"></div></div></div></div>`;
    $("rb-root").addEventListener("input", planText);
    $("rb-run").addEventListener("click", start);
    st.ready = true;
  }

  function grid() {
    const g = {};
    document.querySelectorAll("#rb-axes .rb-axis").forEach((row) => {
      if (row.hidden || !row.querySelector("[type=checkbox]").checked) return;
      const vals = row.querySelector("[type=text]").value.split(/[,\s]+/).filter(Boolean).map(Number);
      if (!vals.length || vals.some((v) => !Number.isFinite(v))) throw new Error(`${NAME[row.dataset.axis]}: write numbers separated by commas.`);
      g[row.dataset.axis] = [...new Set(vals)];
    });
    return g;
  }

  function planText() {
    const el = $("rb-plan"), btn = $("rb-run");
    try {
      const g = grid(), keys = Object.keys(g), combos = keys.reduce((n, k) => n * g[k].length, 1);
      if (!keys.length || combos < 2) throw new Error("Choose at least one setting with two values.");
      if (keys.length > 4) throw new Error("Choose at most four settings.");
      if (combos > MAX) throw new Error(`${combos} combinations. The limit is ${MAX}; more tries also make a lucky winner more likely.`);
      const runs = combos * Number($("rb-periods").value) + 2, secs = runs * (st.config?.universe === "sp500_pit" ? 5.5 : 1.5);
      el.className = "small muted";
      el.textContent = `${combos} combinations, about ${runs} backtests, roughly ${secs < 90 ? "one minute" : `${Math.round(secs / 60)} minutes`}.`;
      btn.disabled = !st.config || !!st.following;
    } catch (err) { el.className = "small warn-text"; el.textContent = err.message; btn.disabled = true; }
  }

  function showStart() {
    const c = window.ResearchLab.formConfig();
    const ok = c && c.strategy.name.startsWith("topk") && !["equal_weight", "spy"].includes(c.signal.model_id);
    st.config = ok ? c : null;
    $("rb-start").innerHTML = (!c ? "The backtest form is set to raw YAML. Untick that to choose settings here."
      : !ok ? "The strategy in the backtest form has no settings to choose. Pick a Top-K strategy there."
        : `${esc(c.signal.model_id)} on ${esc(c.universe)}, ${esc(c.strategy.name)}, ${esc(c.backtest.start_time)} to ${esc(c.backtest.end_time)}.`)
      + ` <a class="btn-link" href="#/research/backtest">Change on the backtest page</a>`;
    document.querySelectorAll("#rb-axes .rb-axis").forEach((row) => { row.hidden = BUFFER.includes(row.dataset.axis) && c?.strategy?.name !== "topk_rank_buffer"; });
    planText();
  }

  async function start() {
    const box = $("rb-status");
    $("rb-run").disabled = true;
    try {
      const body = { config: st.config, grid: grid(), objective: $("rb-objective").value, periods: Number($("rb-periods").value), holdout: Number($("rb-holdout").value), min_trades: Number($("rb-trades").value) };
      const res = await api("/research/robust/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      Ops.refresh();
      follow(res.job_id);
    } catch (err) { showError(box, err); planText(); }
  }

  async function follow(jobId) {
    clearTimeout(st.timer);
    st.following = jobId;
    const box = $("rb-status");
    const stop = (html) => { st.following = null; box.innerHTML = html; planText(); };
    try {
      const j = await api(`/research/jobs/${encodeURIComponent(jobId)}`);
      if (j.status === "completed") {
        stop("");
        await loadHistory();
        if ($("rb-root").offsetParent) location.hash = `#/research/robust/${j.result_id}`;       // do not pull the user away from another page
        return;
      }
      if (j.status === "cancelled") { stop("Stopped."); return; }
      if (j.status === "failed") { stop(`<span class="error">${esc(j.error || "Unknown error")}</span>`); return; }
      box.innerHTML = `<span>${esc(j.message || "Waiting to start")}</span><div class="rl-progress"><div style="width:${Number(j.progress) || 0}%"></div></div>${j.can_cancel ? `<button type="button" class="btn-ghost small" data-cancel="${esc(j.job_id)}">Stop</button>` : ""}`;
      $("rb-run").disabled = true;
      st.timer = setTimeout(() => follow(jobId), 1500);
    } catch (err) { stop(`<span class="error">${esc(err.message)}</span>`); }
  }

  function renderReport() {
    const el = $("rb-report"), r = st.report;
    if (!r) {
      el.innerHTML = `<div class="card"><div class="card-title"><span>What this does</span></div><p class="small">Every combination is run in several periods that do not overlap. It scores well only when it does well in most of them and not badly in any: 60% of the score is the median period, 40% the worst one. The last part of the range is not used for choosing. The best combination and the starting settings are run there once.</p><p class="small muted">The result is a suggestion. It changes nothing by itself, and the frozen forward strategies are never touched.</p></div>`;
      return;
    }
    const o = r.objective, win = r.rows.find((x) => x.index === r.winner), base = r.rows.find((x) => x.index === r.start);
    const all = r.rows.flatMap((x) => x.by_period.filter((v) => v != null)), lo = Math.min(...all), hi = Math.max(...all);
    const cell = (v) => `<td class="num" style="background:color-mix(in srgb, var(--accent) ${v == null ? 0 : Math.round(34 * (v - lo) / (hi - lo || 1))}%, transparent)">${score(o, v)}</td>`;
    const rows = r.rows.map((x) => `<tr class="${x.index === r.winner ? "row-selected" : ""} ${x.eligible ? "" : "muted"}"><td class="num">${x.rank}</td><td class="rb-set">${esc(setText(x.settings))}${x.index === r.start ? ' <span class="pill neutral">Start</span>' : ""}${x.eligible ? "" : `<div class="small">Left out: ${esc(x.reason)}</div>`}</td>${x.by_period.map(cell).join("")}<td class="num">${score(o, x.median)}</td><td class="num">${score(o, x.worst)}</td><td class="num"><b>${score(o, x.robust)}</b></td></tr>`).join("");
    const h = r.holdout_result, f = r.plateau;
    const hrow = (t, k, fmt) => `<tr><td>${t}</td><td class="num">${fmt(h.winner[k])}</td><td class="num">${fmt(h.start[k])}</td></tr>`;
    const P = { plateau: "also beat the starting settings", spike: "do not beat the starting settings", unknown: "could not be judged" };
    el.innerHTML = `<div class="card"><div class="card-title"><span>${r.verdict.change ? "A change is worth testing" : "Keep the starting settings"}</span><span class="muted small">${esc(String(r.created_at).slice(0, 16).replace("T", " "))} UTC</span></div>
        <ul class="small fn-notes">${r.verdict.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        ${win ? `<p class="small">Best score: <b>${esc(setText(win.settings))}</b>. Starting settings: ${esc(setText(base.settings))}.</p>
        ${f && f.neighbours && win.index !== base.index ? `<p class="small">Settings one step away from the best (${f.neighbours}) ${P[f.status]}.</p>` : ""}
        <button type="button" class="btn-ghost" id="rb-use">Copy the best settings to the backtest form</button>` : ""}</div>
      ${h ? `<div class="card gap-top"><div class="card-title"><span>Final check <span class="muted">${esc(r.holdout.join(" to "))}, not used for choosing here, but seen in earlier research</span></span></div>
        <div class="table-wrap"><table class="table"><thead><tr><th></th><th class="num">Best score</th><th class="num">Starting settings</th></tr></thead><tbody>${o === "sharpe" ? "" : hrow(OBJ[o], o, (v) => score(o, v))}${hrow("Sharpe ratio", "sharpe", (v) => num(v, 2))}${hrow("Net return", "total_return", pct)}${hrow("Versus SPY", "excess_return_vs_spy", pct)}${hrow("Largest loss", "max_drawdown", pct)}${hrow("Turnover a year", "annualized_turnover", (v) => `${num(v, 1)}x`)}</tbody></table></div></div>` : ""}
      <div class="card gap-top"><div class="card-title"><span>${esc(r.objective_label)} by period</span></div>
        <div class="table-wrap"><table class="table"><thead><tr><th class="num">Rank</th><th>Settings</th>${r.periods.map(([a, b]) => `<th class="num" title="${esc(a)} to ${esc(b)}">${esc(fmtQuarter(a))} to ${esc(fmtQuarter(b))}</th>`).join("")}<th class="num">Median</th><th class="num">Worst</th><th class="num">Robust score</th></tr></thead><tbody>${rows}</tbody></table></div>
        ${r.notes.map((x) => `<p class="small muted">${esc(x)}</p>`).join("")}</div>`;
    $("rb-use")?.addEventListener("click", () => {
      window.ResearchLab.applyConfig({ ...r.config, strategy: { ...r.config.strategy, ...win.settings } });
      location.hash = "#/research/backtest";
    });
  }

  async function loadHistory() {
    try {
      st.runs = (await api("/research/robust")).runs;
      $("rb-history").innerHTML = st.runs.length ? `<div class="table-wrap"><table class="table"><thead><tr><th>Date (UTC)</th><th>Signal</th><th>Strategy</th><th class="num">Tried</th><th>Result</th></tr></thead><tbody>${st.runs.map((x) => `<tr><td><a class="btn-link" href="#/research/robust/${esc(x.id)}">${esc(x.created_at.slice(0, 16).replace("T", " "))}</a></td><td>${esc(x.model_id)} on ${esc(x.universe)}</td><td>${esc(x.strategy)}</td><td class="num">${x.tried}</td><td>${x.change ? "Change worth testing" : "Keep the start"}</td></tr>`).join("")}</tbody></table></div>` : `<p class="small muted">None yet.</p>`;
    } catch (err) { showError($("rb-history"), err); }
  }

  async function enter(id) {
    if (!st.ready) build();
    showStart();
    if (id) {
      try { st.report = await api(`/research/robust/${encodeURIComponent(id)}`); } catch (err) { st.report = null; showError($("rb-status"), err); }
    }
    renderReport();
    await loadHistory();
    if (st.following) return;
    // a selection started earlier, perhaps in another window
    const run = (await api("/ops/summary").catch(() => null))?.jobs.find((j) => j.kind === "robust_selection" && ACTIVE.includes(j.status));
    if (run) follow(run.id);
  }

  return { enter };
})();
