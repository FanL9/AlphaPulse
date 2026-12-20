/* Overview page, background tasks and alerts. */
"use strict";

window.Ops = (function () {
  const FAST_MS = 4000, SLOW_MS = 20000, HIDDEN_MS = 90000;
  const st = { summary: null, overview: null, tab: "alerts", seen: null, jobStatus: null, timer: null, error: null };
  const ACTIVE = ["queued", "waiting_memory", "running"];
  const JOB = {
    queued: ["neutral", "Queued"], waiting_memory: ["warn-bg", "Waiting for memory"], running: ["", "Running"], done: ["up-bg", "Done"],
    failed: ["down-bg", "Failed"], cancelled: ["neutral", "Stopped"], interrupted: ["warn-bg", "Interrupted"],
  };
  const NOTIFY_KEY = "alphapulse-notify";

  const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "–");
  const span = (s) => (s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
  const link = (href, text) => (/^#/.test(href || "") ? `<a class="btn-link" href="${esc(href)}">${text}</a>` : "");

  // ---------------------------------------------------------------- toasts and browser notifications
  function toast(text, kind = "info", href = "") {
    const el = document.createElement("div");
    el.className = `toast toast-${kind}`;
    el.innerHTML = `<span>${esc(text)}</span>${link(href, "Open")}<button type="button" class="icon-btn" aria-label="Dismiss">&#10005;</button>`;
    el.querySelector("button").addEventListener("click", () => el.remove());
    $("toasts").append(el);
    setTimeout(() => el.remove(), kind === "error" ? 15000 : 7000);
  }

  function notifyOn() {
    try { return "Notification" in window && Notification.permission === "granted" && localStorage.getItem(NOTIFY_KEY) === "on"; } catch { return false; }
  }

  function announce(text, kind, href) {
    toast(text, kind, href);
    if (document.hidden && notifyOn()) {
      const n = new Notification("AlphaPulse", { body: text, tag: text });
      n.onclick = () => { window.focus(); if (href) location.hash = href; n.close(); };
    }
  }

  async function toggleNotify() {
    try {
      if (notifyOn()) localStorage.setItem(NOTIFY_KEY, "off");
      else if ((await Notification.requestPermission()) === "granted") localStorage.setItem(NOTIFY_KEY, "on");
      else toast("The browser blocks notifications for this page.", "warn");
    } catch { toast("This browser does not support notifications.", "warn"); }
    renderPanel();
  }

  // ---------------------------------------------------------------- data
  async function refresh() {
    clearTimeout(st.timer);
    try {
      st.summary = await api("/ops/summary");
      st.error = null;
      compare();
    } catch (err) {
      st.error = err.message;
    }
    render();
    clearTimeout(st.timer);
    st.timer = setTimeout(refresh, document.hidden ? HIDDEN_MS : st.summary?.active_jobs > 0 ? FAST_MS : SLOW_MS);
  }

  // Say what is new since the last look; the first look only fills the badges
  function compare() {
    const s = st.summary;
    if (st.seen) for (const a of s.alerts.open) if (!st.seen.has(a.id) && !a.acked) announce(a.title, a.severity === "error" ? "error" : "warn", a.link);
    st.seen = new Set(s.alerts.open.map((a) => a.id));
    if (st.jobStatus) {
      for (const j of s.jobs) {
        if (!ACTIVE.includes(st.jobStatus.get(j.id))) continue;
        const here = !document.hidden && j.link && location.hash.startsWith(j.link);      // the page shows it anyway
        if (j.status === "done" && !here) announce(`${j.label}: finished`, "good", j.link);
        if (j.status === "failed" && j.kind === "agent_analysis") announce(`${j.label}: failed`, "error", j.link);
      }
    }
    st.jobStatus = new Map(s.jobs.map((j) => [j.id, j.status]));
  }

  async function act(path, body = {}) {
    try { await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); } catch (err) { toast(err.message, "error"); }
    refresh();
  }

  // ---------------------------------------------------------------- lists (shared by the panel and the overview)
  function alertsHtml(limit = 50, withPast = false) {
    if (st.error) return `<p class="small down">Alerts could not be loaded: ${esc(st.error)}</p>`;
    if (!st.summary) return loading("Loading…");
    const { open, resolved } = st.summary.alerts;
    const row = (a, past) => `<div class="ops-row ${past || a.acked ? "is-read" : ""}">
      <span class="pill ${past ? "neutral" : a.severity === "error" ? "down-bg" : "warn-bg"}">${past ? "Solved" : a.severity === "error" ? "Error" : "Warning"}</span>
      <div class="ops-main"><b>${esc(a.title)}</b><p class="small muted">${esc(a.detail)}</p>${past ? "" : `<p class="small">${esc(a.hint)}</p>`}
        <p class="small muted">${past ? `Solved ${when(a.resolved)}` : `Since ${when(a.first_seen)}`}</p></div>
      ${past ? "" : `<div class="ops-act">${link(a.link, "Open")}<button type="button" class="btn-ghost small" data-ack="${a.id}" data-to="${a.acked ? "0" : "1"}">${a.acked ? "Mark unread" : "Mark read"}</button></div>`}</div>`;
    const past = withPast && resolved.length ? `<h4 class="subhead gap-top">Solved</h4>${resolved.slice(0, 15).map((a) => row(a, true)).join("")}` : "";
    return (open.length ? open.slice(0, limit).map((a) => row(a, false)).join("") : `<p class="small muted">${st.summary.checked_at ? "No open alerts." : "The first check runs about a minute after the app starts."}</p>`) + past;
  }

  function jobsHtml(limit = 40) {
    if (st.error) return `<p class="small down">Tasks could not be loaded: ${esc(st.error)}</p>`;
    if (!st.summary) return loading("Loading…");
    const jobs = st.summary.jobs.slice(0, limit);
    if (!jobs.length) return `<p class="small muted">No tasks yet. Backtests, factor mining, data updates and the daily forward run show up here.</p>`;
    return jobs.map((j) => {
      const [c, label] = JOB[j.status] || ["neutral", j.status], on = ACTIVE.includes(j.status);
      const note = j.error || (on ? j.message : "");
      return `<div class="ops-row"><div class="ops-main">
        <div class="ops-title"><b>${esc(j.label)}</b><span class="pill ${c}">${esc(label)}</span></div>
        ${note ? `<p class="small ${j.status === "failed" ? "down" : "muted"}">${esc(note)}</p>` : ""}
        ${j.status === "running" && j.progress > 0 ? `<div class="rl-progress"><div style="width:${Number(j.progress)}%"></div></div>` : ""}
        <p class="small muted">${when(j.created)} · ${span(j.elapsed_s)}${j.peak_gb ? ` · up to ${num(j.peak_gb, 1)} GB` : ""}</p></div>
        <div class="ops-act">${link(j.link, "Open")}${j.can_cancel ? `<button type="button" class="btn-ghost small" data-cancel="${esc(j.id)}">Stop</button>` : ""}</div></div>`;
    }).join("");
  }

  function setBadge(id, n, title) {
    const b = $(id);
    b.hidden = !n;
    b.textContent = n > 99 ? "99+" : n;
    b.parentElement.setAttribute("aria-label", title);
  }

  // Redraw only on change, so a button does not vanish under the pointer and an opened list stays open
  function put(el, html) {
    if (el && el._html !== html) { el._html = html; el.innerHTML = html; }
  }

  function renderPanel() {
    if ($("ops-panel").hidden) return;
    document.querySelectorAll("#ops-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.otab === st.tab));
    put($("ops-body"), st.tab === "alerts" ? alertsHtml(50, true) : jobsHtml());
    const m = st.summary?.memory;
    put($("ops-foot"), st.tab === "alerts"
      ? `<button type="button" class="btn-ghost small" id="ops-notify">${notifyOn() ? "Turn off browser notifications" : "Turn on browser notifications"}</button> <span class="muted">Shown while this page is open in the background.</span>`
      : m ? `<span class="muted">${num(m.free_gb, 1)} of ${num(m.total_gb, 0)} GB memory free${m.promised_gb >= 0.1 ? `, ${num(m.promised_gb, 1)} GB promised to running tasks` : ""}. Large tasks wait until theirs fits.</span>` : "");
  }

  function openPanel(tab) {
    const p = $("ops-panel");
    if (!p.hidden && st.tab === tab) { p.hidden = true; return; }
    st.tab = tab;
    p.hidden = false;
    renderPanel();
    refresh();
  }

  // ---------------------------------------------------------------- overview page
  const shown = () => $("view-overview").classList.contains("active");
  const clock = (iso, tz) => new Date(iso).toLocaleString("en-GB", { timeZone: tz, weekday: "short", hour: "2-digit", minute: "2-digit" });

  function ordersCell(g) {
    const p = g.preopen;
    if (!p) return `<span class="muted">–</span>`;
    if (!p.due) return `<span class="muted">No rebalance. Next on ${esc(fmtShort(p.next_rebalance))}</span>`;
    const t = p.saved_at ? new Date(p.saved_at * 1000).toLocaleString("en-GB", { timeZone: "America/New_York", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "";
    if (p.in_time) return `<span class="up">Saved before the open</span> <span class="muted small">${t} NY</span>`;
    return st.overview.preopen?.opened ? `<span class="down">Missing. This rebalance is skipped</span>` : `<span class="warn-text">Not saved yet</span>`;
  }

  function targetsHtml(s) {
    const a = s.frozen.orders, b = s.control.orders;
    if (!a && !b) return "";
    const names = [...new Set([...(a?.targets || []), ...(b?.targets || [])].map((x) => x.ticker))];
    const w = (o, t) => o?.targets.find((x) => x.ticker === t)?.weight;
    const rows = names.map((t) => `<tr><td class="mono"><b>${esc(t)}</b></td><td class="num">${pctUnsigned(w(a, t))}</td><td class="num">${pctUnsigned(w(b, t))}</td></tr>`).join("");
    return `<details class="ov-orders"><summary class="small">Target weights for ${esc(fmtShort((a || b).for_session))}</summary>
      <div class="table-wrap"><table class="table"><thead><tr><th>Stock</th><th class="num">Frozen</th><th class="num">Control</th></tr></thead><tbody>${rows}
      <tr><td class="muted">Cash</td><td class="num">${pctUnsigned(a?.cash)}</td><td class="num">${pctUnsigned(b?.cash)}</td></tr></tbody></table></div></details>`;
  }

  function renderOverview() {
    if (!shown()) return;
    const o = st.overview, s = st.summary;
    if (s || st.error) {
      put($("ov-alerts"), alertsHtml(6));
      put($("ov-tasks"), jobsHtml(6));
    }
    if (s) $("ov-checked").textContent = s.checked_at ? `Checked ${when(s.checked_at)}` : "First check pending";
    if (!o) return;
    const due = (o.preopen?.strategies || []).filter((x) => x.due), bad = due.filter((x) => !x.in_time);
    const win = o.window, data = state.status;
    const tile = (label, value, hint, c = "") => `<div class="tile"><div class="label">${label}</div><div class="value ${c}">${value}</div><div class="hint">${hint}</div></div>`;
    const errors = s ? s.alerts.open.filter((a) => a.severity === "error").length : 0;
    put($("ov-tiles"), [
      s ? tile("Open alerts", s.alerts.open.length, !s.checked_at ? "First check pending" : errors ? `${errors} need action` : s.alerts.open.length ? "Warnings only" : "Nothing to do", errors ? "down" : s.alerts.open.length ? "warn-text" : s.checked_at ? "up" : "") : "",
      o.preopen ? tile(`Session ${esc(fmtShort(o.preopen.session))}`, due.length ? `${due.length - bad.length} / ${due.length}` : "None due", due.length ? "portfolios saved their orders before the open" : "No rebalance on this day", bad.length ? (o.preopen.opened ? "down" : "warn-text") : "") : "",
      win ? tile("First five-day window", `${win.completed_days} / ${win.target_days}`, `Complete after the ${esc(fmtShort(win.expected_complete_date))} close`) : "",
      data ? tile("Prices through", esc(fmtShort(data.data_through)), data.behind ? "Behind schedule" : data.next?.daily_update ? `Next update ${esc(fmtMarket(data.next.daily_update))}` : "Up to date", data.behind ? "warn-text" : "") : "",
      s ? tile("Tasks running", s.active_jobs, s.active_jobs ? "See the list below" : "Idle") : "",
      s ? tile("Free memory", `${num(s.memory.free_gb, 1)} GB`, `of ${num(s.memory.total_gb, 0)} GB; a lake rebuild needs about 5.5 GB`, s.memory.free_gb < 2 ? "warn-text" : "") : "",
    ].join(""));
    const ret = (g) => (g.days ? `<span class="${cls(g.net_return)}">${pct(g.net_return)}</span>` : `<span class="muted">No day yet</span>`);
    put($("ov-strategies"), `<div class="table-wrap"><table class="table"><thead><tr><th>Strategy</th><th>Version</th><th class="num">Days</th><th class="num">Net return</th><th class="num">Versus SPY</th><th>Orders${o.preopen ? ` for ${esc(fmtShort(o.preopen.session))}` : ""}</th></tr></thead><tbody>${o.strategies.map((x) =>
      [["frozen", "Frozen"], ["control", "Control, corrected market cap"]].map(([k, label], i) => `<tr>${i ? "" : `<td rowspan="2"><b>${esc(x.label)}</b>${targetsHtml(x)}</td>`}<td>${label}</td><td class="num">${x[k].days}</td><td class="num">${ret(x[k])}</td><td class="num ${x[k].days ? cls(x[k].excess_return) : ""}">${x[k].days ? pct(x[k].excess_return) : "–"}</td><td>${ordersCell(x[k])}</td></tr>`).join("")).join("")}</tbody></table></div>
      ${o.preopen ? `<p class="small muted">${o.preopen.opened ? "Opened" : "Opens"} ${clock(o.preopen.open_at, "America/New_York")} New York time, ${clock(o.preopen.open_at)} your time. The file time on disk decides whether an order counts.</p>` : ""}`);
    const H = { OK: ["up-bg", "OK"], WARN: ["warn-bg", "Check"], FAIL: ["down-bg", "Problem"] };
    put($("ov-health"), o.health.length ? `<div class="ov-health">${o.health.map((h) => `<div class="ov-check"><span class="pill ${H[h.status][0]}">${H[h.status][1]}</span><div><b>${esc(h.check)}</b><p class="small muted">${esc(h.detail)}</p></div></div>`).join("")}</div>` : `<p class="small muted">The first check runs about a minute after the app starts.</p>`);
  }

  async function loadOverview() {
    try { st.overview = await api("/ops/overview"); } catch (err) { if (!st.overview) showError($("ov-strategies"), err); }
    renderOverview();
  }

  function render() {
    const s = st.summary;
    if (s) {
      setBadge("alerts-count", s.unread, `${s.unread} unread alerts`);
      setBadge("tasks-count", s.active_jobs, `${s.active_jobs} running tasks`);
      $("alerts-count").classList.toggle("badge-soft", !s.alerts.open.some((a) => !a.acked && a.severity === "error"));
    }
    renderPanel();
    if (shown() && s && st.overview && s.checked_at !== st.overview.checked_at) loadOverview();
    else renderOverview();
  }

  // ---------------------------------------------------------------- wiring
  $("alerts-btn").addEventListener("click", () => openPanel("alerts"));
  $("tasks-btn").addEventListener("click", () => openPanel("tasks"));
  $("ops-close").addEventListener("click", () => { $("ops-panel").hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("ops-panel").hidden = true; });
  document.addEventListener("click", (e) => {
    const b = e.target.closest?.("[data-otab], [data-ack], [data-cancel], #ops-notify, #ops-panel a");
    if (!b) return;
    if (b.dataset.otab) { st.tab = b.dataset.otab; renderPanel(); }
    else if (b.dataset.ack) act(`/ops/alerts/${b.dataset.ack}/ack`, { acked: b.dataset.to === "1" });
    else if (b.dataset.cancel) act(`/ops/jobs/${encodeURIComponent(b.dataset.cancel)}/cancel`);
    else if (b.id === "ops-notify") toggleNotify();
    else if (b.tagName === "A") $("ops-panel").hidden = true;
  });
  $("ov-check").addEventListener("click", async () => {
    $("ov-check").disabled = true;
    try { st.summary = await api("/ops/check", { method: "POST" }); compare(); await loadOverview(); } catch (err) { toast(err.message, "error"); }
    $("ov-check").disabled = false;
    render();
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  refresh();

  return {
    onEnter() { loadOverview(); refresh(); if (window.ResearchTrail) ResearchTrail.render($("rl-trail")); },
    refresh, toast, renderOverview,
  };
})();
