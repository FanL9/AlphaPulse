/* AlphaPulse AI — front end of the SWE402 multi-factor forecaster, FinRAG/XBRL and multi-agent risk/portfolio terminal.
   Zero-build vanilla JS + Apache ECharts 5.5.1. Views: Workspace (3-pane), Portfolio Lab, Market Map & Ranking,
   Forward Test and Methodology. */
"use strict";

const state = {
  status: null,
  universe: [],
  forecasts: null,
  fcMap: {},            // ticker -> row of /api/forecasts (alpha, bands, rank)
  quotes: {},
  ticker: null,
  fc: null,
  chartData: null,      // { px, f } of the main price chart
  risk: null,
  catalysts: null,
  xbrlData: null,
  xbrlDirty: false,
  optData: null,
  btData: null,
  fundData: null,
  ftData: null,
  ftProgress: null,
  runs: [],
  activeSource: null,
  sortMode: "sector",
  scope: "sp500",       // "sp500": every member of the index, "model": the 99 stocks with a forecast
  drawerTab: "factors",
  copilotMode: "agents",
  tmMetric: "stock_alpha_5d",
  tmDirty: true,
};

// every ECharts instance lives here so theme switches, tab switches and window resizes can reach all of them
const charts = { main: null, xbrl: null, treemap: null, optSector: null, optHold: null, bt: null, ft: null, fundNav: null, fundAlloc: null };

// ------------------------------------------------------------------ helpers
async function api(path, options) {
  const r = await fetch("/api" + path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || r.statusText);
    throw new Error(detail);
  }
  return body;
}
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isNum = (x) => x != null && Number.isFinite(Number(x));
const pct = (x, d = 2) => (!isNum(x) ? "–" : (x >= 0 ? "+" : "") + (100 * x).toFixed(d) + "%");
const pctUnsigned = (x, d = 1) => (!isNum(x) ? "–" : (100 * x).toFixed(d) + "%");
const bp = (x, d = 0) => (!isNum(x) ? "–" : (x >= 0 ? "+" : "") + (1e4 * x).toFixed(d) + " bp");
const num = (x, d = 3) => (!isNum(x) ? "–" : Number(x).toFixed(d));
const usd = (v) => {
  if (!isNum(v)) return "–";
  const av = Math.abs(v), sign = v < 0 ? "-" : "";
  if (av >= 1e12) return `${sign}$${(av / 1e12).toFixed(2)}T`;
  if (av >= 1e9) return `${sign}$${(av / 1e9).toFixed(2)}B`;
  if (av >= 1e6) return `${sign}$${(av / 1e6).toFixed(1)}M`;
  return `${sign}$${av.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
};
const money = (v, d = 0) => (!isNum(v) ? "–" : "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const cls = (x) => (!isNum(x) ? "" : x >= 0 ? "up" : "down");
const fmtDate = (s) => (s ? new Date(String(s).slice(0, 10) + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "–");
const fmtShort = (s) => (s ? new Date(String(s).slice(0, 10) + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : "–");
const fmtQuarter = (s) => (s ? new Date(String(s).slice(0, 10) + "T00:00:00").toLocaleDateString("en-GB", { month: "short", year: "2-digit" }) : "–");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const titleCase = (s) => String(s || "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

function showError(el, err) {
  if (el) el.innerHTML = `<p class="error small">${esc(err?.message || err)}</p>`;
}
const loading = (text) => `<p class="muted small">${esc(text)}</p>`;

// ------------------------------------------------------------------ chart plumbing (theme-aware, resize-safe)
const MONO = '"JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace';
const SANS = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

function palette() {
  return {
    up: css("--up"), down: css("--down"), accent: css("--accent"), warn: css("--warn"),
    muted: css("--muted"), text: css("--text"), line: css("--line"), lineStrong: css("--line-strong"),
    card: css("--card"), card2: css("--card-2"), neutral: css("--neutral"), accentSoft: css("--accent-soft"),
    band80: css("--band80"), band95: css("--band95"), ma20: css("--ma20"), ma60: css("--ma60"),
  };
}
function tooltipBase(p) {
  return {
    backgroundColor: p.card, borderColor: p.lineStrong, borderWidth: 1, padding: [6, 9],
    textStyle: { color: p.text, fontSize: 11.5, fontFamily: SANS },
    extraCssText: "box-shadow: var(--shadow); border-radius: 6px;",
  };
}
const axisLabel = (p, extra = {}) => ({ color: p.muted, fontFamily: MONO, fontSize: 10.5, ...extra });

function chartInstance(name, el) {
  let c = charts[name];
  if (c && (c.isDisposed() || c.getDom() !== el)) { if (!c.isDisposed()) c.dispose(); c = null; }
  if (!c) { el.innerHTML = ""; c = charts[name] = echarts.init(el); }
  return c;
}
function dropChart(name) {
  const c = charts[name];
  if (c && !c.isDisposed()) c.dispose();
  charts[name] = null;
}
const isShown = (el) => !!el && el.offsetParent !== null;

let resizeQueued = false;
function resizeCharts() {
  if (resizeQueued) return;
  resizeQueued = true;
  requestAnimationFrame(() => {
    resizeQueued = false;
    for (const c of Object.values(charts)) {
      if (c && !c.isDisposed() && isShown(c.getDom())) c.resize();
    }
  });
}
window.addEventListener("resize", resizeCharts);

// redraws every chart from its stored data with the current palette; never reloads the stock or touches the Copilot
function redrawCharts() {
  redrawMainChart();
  if (state.xbrlData) renderXbrlChart(state.xbrlData);
  if (state.optData) renderOptCharts(state.optData);
  if (state.btData) renderBacktestChart(state.btData);
  if (state.fundData) renderFundCharts(state.fundData);
  if (state.ftData) renderFtChart(state.ftData);
  if (state.forecasts) renderTreemap();
  if (window.ResearchLab && window.ResearchLab.redrawCharts) window.ResearchLab.redrawCharts();
  if (window.DataCenter && window.DataCenter.redrawCharts) window.DataCenter.redrawCharts();
  if (window.FactorLab && window.FactorLab.redrawCharts) window.FactorLab.redrawCharts();
  resizeCharts();
}

// ------------------------------------------------------------------ theme (dark default, persisted)
const THEME_KEY = "alphapulse-theme";
const currentTheme = () => (document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark");
function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  try { localStorage.setItem(THEME_KEY, theme); } catch { /* storage blocked */ }
  redrawCharts();
}
$("theme-toggle").addEventListener("click", () => setTheme(currentTheme() === "dark" ? "light" : "dark"));

// ------------------------------------------------------------------ views
function setView(view, keepHash = false) {
  if (!keepHash) history.replaceState(null, "", view === "stock" ? "#" + (state.ticker || "") : "#/" + view);
  if (!$("view-" + view).classList.contains("active")) window.scrollTo(0, 0);
  markNav(view);
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
  if (view === "overview" && window.Ops) window.Ops.onEnter();
  if (view === "forward") loadForwardTest();
  if (view === "ranking") { renderRanking(); renderTreemap(); }
  if (view === "portfolio") loadPortfolioLab();
  if (view === "research" && window.ResearchLab) window.ResearchLab.onEnter();
  if (view === "factors" && window.FactorLab) window.FactorLab.onEnter();
  if (view === "datacenter" && window.DataCenter) window.DataCenter.onEnter();
  if (view === "fund") loadPaperFund();
  if (view === "stock" && state.drawerTab === "xbrl" && state.xbrlDirty && state.xbrlData) renderXbrlChart(state.xbrlData);
  resizeCharts();
}
// The research page has several menu entries: it reports which section is open
function markNav(view, sec) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view && (!b.dataset.sec || b.dataset.sec === sec)));
  document.body.classList.remove("nav-open");
}

// Menu: full or icons only (remembered); a drawer on narrow screens
const NAV_KEY = "alphapulse-nav";
const narrowScreen = () => window.matchMedia("(max-width: 900px)").matches;
(function initNav() {
  let saved = null;
  try { saved = localStorage.getItem(NAV_KEY); } catch { /* storage blocked */ }
  document.body.classList.toggle("nav-small", saved ? saved === "small" : window.innerWidth < 1440);
  $("nav-toggle").addEventListener("click", () => {
    if (narrowScreen()) { document.body.classList.toggle("nav-open"); return; }
    const small = document.body.classList.toggle("nav-small");
    try { localStorage.setItem(NAV_KEY, small ? "small" : "full"); } catch { /* storage blocked */ }
    window.dispatchEvent(new Event("resize"));
  });
  $("nav-shade").addEventListener("click", () => document.body.classList.remove("nav-open"));
})();

// Deep links: #/research/backtest/<run id>, #/research/attribution/replay, #/factors/fv_size, #/datacenter/<snapshot id>;
// #TICKER opens the Workspace, no hash opens the Overview
const LABS = { research: () => window.ResearchLab, factors: () => window.FactorLab, datacenter: () => window.DataCenter };
function openHash() {
  const m = location.hash.match(/^#\/([a-z]+)(?:\/(.+))?$/);
  if (!m || !$("view-" + m[1])) return false;
  setView(m[1], m[1] !== "stock");
  if (m[2] || m[1] === "research") LABS[m[1]]?.()?.open?.(decodeURIComponent(m[2] || ""));
  return true;
}
window.addEventListener("hashchange", () => {
  if (openHash()) return;
  const t = location.hash.slice(1).toUpperCase();
  if (state.universe?.some((u) => u.ticker === t)) openInWorkspace(t);
});
document.addEventListener("DOMContentLoaded", () => {              // every lab script is loaded by then
  if (openHash()) return;
  if (/^#[A-Za-z.\-]{1,8}$/.test(location.hash)) setView("stock", true);
  else setView("overview");
});

function openInWorkspace(ticker) {
  setView("stock");
  selectStock(ticker);
}

// ------------------------------------------------------------------ status bar & market regime pill
const fmtStamp = (s) => (s ? new Date(s + (String(s).endsWith("Z") ? "" : "Z")).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "never");
const fmtMarket = (s) => new Date(s + "Z").toLocaleString("en-GB", { timeZone: "America/New_York", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) + " NY";
const fmtClock = (s) => new Date(s + "Z").toLocaleTimeString("en-GB", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit" }) + " ET";

function renderStatus() {
  const s = state.status;
  if (!s) return;
  const upd = s.last_update || {};
  const okRun = upd.status === "ok" && !s.behind;
  const model = s.model ? `${s.model.candidate || s.model.model} · ${s.model.n_inputs} inputs` : "no model";
  const el = $("status");
  el.querySelector(".dot").className = "dot" + (okRun ? "" : " warn");
  el.querySelector(".status-text").textContent = `Close ${fmtShort(s.data_through)}`;
  el.title = [
    `Data through ${fmtDate(s.data_through)}${s.behind ? " (behind schedule)" : ""}`,
    s.quotes_at ? `Quotes ${fmtMarket(s.quotes_at)}` : null,
    `Model ${model}`,
    `Last update ${fmtStamp(upd.finished_at)} (${upd.status || "unknown"})`,
    s.next?.daily_update ? `Next daily update ${fmtMarket(s.next.daily_update)}` : null,
    s.forecasts_logged === false ? "Snapshot / live preview (forecasts not logged)" : null,
  ].filter(Boolean).join("\n");
  renderRegime(s.regime);
}

const REGIME = { normal: ["Normal", "regime-normal"], cautious: ["Cautious", "regime-cautious"], high_stress: ["Stress", "regime-stress"] };
function renderRegime(reg) {
  const pill = $("regime-pill");
  const [label, klass] = REGIME[reg?.regime] || ["Regime n/a", "neutral"];
  let mult = "";
  if (isNum(reg?.exposure_multiplier)) {
    mult = String(+Number(reg.exposure_multiplier).toFixed(2));
    if (!mult.includes(".")) mult += ".0";
    mult += "x";
  }
  pill.className = `pill regime-pill ${klass}`;
  pill.textContent = `${label} ${mult}`.trim();
  pill.title = !reg ? "Market regime unavailable" : [
    `Market regime ${fmtDate(reg.as_of)}: ${titleCase(reg.regime)} (exposure multiplier ${mult || "–"})`,
    ...(reg.reasons || []),
    `SPY 20d vol ${pctUnsigned(reg.spy_vol_20d_ann)} · 60d vol ${pctUnsigned(reg.spy_vol_60d_ann)} · 60d drawdown ${pct(reg.spy_drawdown_60d, 1)}`,
    `Breadth above MA60 ${pctUnsigned(reg.breadth_above_ma60, 0)} · 5d dispersion ${pctUnsigned(reg.cs_dispersion_5d, 2)}`,
    `Signal health: ${reg.signal_ic_state || "–"}${isNum(reg.recent_rank_ic) ? ` (recent rank IC ${num(reg.recent_rank_ic, 3)})` : ""}`,
  ].join("\n");
}

// ------------------------------------------------------------------ automatic refresh
const REFRESH_MS = 60 * 1000;     // the updater stores new quotes of the 99 every 80 s while the market is open, of the others every 5 min

async function loadQuotes() {
  try {
    const q = await api("/quotes");
    state.quotes = Object.fromEntries((q.quotes || []).map((r) => [r.ticker, r]));
  } catch { state.quotes = state.quotes || {}; }
}

function setForecasts(fc) {
  state.forecasts = fc;
  state.fcMap = fc ? Object.fromEntries(fc.forecasts.map((r) => [r.ticker, r])) : {};
  state.tmDirty = true;
}

async function refreshData() {
  let s;
  try { s = await api("/status"); } catch { return; }
  const old = state.status || {};
  if (!s.regime) s.regime = await api("/regime").catch(() => null);
  state.status = s;
  renderStatus();
  const newClose = s.data_through !== old.data_through || s.forecast_date !== old.forecast_date;
  const newQuotes = s.quotes_at !== old.quotes_at;
  if (newQuotes) await loadQuotes();
  if ((newQuotes || newClose) && $("view-fund").classList.contains("active")) loadPaperFund();
  if (newClose) {
    try { state.universe = await api("/universe?scope=sp500"); } catch { /* keep the old list */ }
    try { setForecasts(await api("/forecasts")); } catch { /* keep the old forecasts */ }
    renderStockList();
    if ($("view-ranking").classList.contains("active")) { renderRanking(); renderTreemap(); }
  }
  if (!state.ticker) return;
  const busy = hasForecast(state.ticker) && $("agent-out").innerHTML.trim() || $("ask-out").innerHTML.trim() || $("agent-stream").innerHTML.trim();
  if (newClose && !busy) selectStock(state.ticker);
  else if (state.fc) renderHead(state.ticker, state.fc);
  else if (!hasForecast(state.ticker)) renderMemberHead(state.ticker);
}
setInterval(refreshData, REFRESH_MS);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshData(); });

// ------------------------------------------------------------------ watchlist (left pane)
const alphaBp = (a) => {
  if (!isNum(a)) return "–";
  const v = Math.round(1e4 * a);
  return v === 0 ? "0" : (v > 0 ? "+" : "") + v;   // never "-0"
};
const hasForecast = (ticker) => state.universe.find((u) => u.ticker === ticker)?.has_forecast !== false;
function renderStockList() {
  const f = $("search").value.trim().toLowerCase();
  const wide = state.scope === "sp500" || !!f;        // a search looks at every stock
  let rows = state.universe.filter((u) => (wide || u.has_forecast) && (!f || u.ticker.toLowerCase().includes(f) || (u.name || "").toLowerCase().includes(f)));
  if (f) rows = rows.slice().sort((a, b) => (b.ticker.toLowerCase() === f) - (a.ticker.toLowerCase() === f));   // Enter opens the exact ticker
  const alpha = (t) => state.fcMap[t]?.stock_alpha_5d;
  // the two scores are never mixed: alpha orders the stocks with a forecast, the rank of the S&P 500 model all of them
  const key = wide ? (u) => (isNum(u.sp500_rank) ? -u.sp500_rank : null) : (u) => alpha(u.ticker);
  $("wl-cols").textContent = wide ? "5D fcst · S&P rank" : "5D fcst · alpha";
  if (state.sortMode !== "sector") {
    const sign = state.sortMode === "top" ? -1 : 1;
    rows = rows.slice().sort((a, b) => {
      const x = key(a), y = key(b);
      if (!isNum(x)) return 1;
      if (!isNum(y)) return -1;
      return sign * (x - y);
    });
  }
  let html = "", sector = null;
  rows.forEach((u, i) => {
    if (state.sortMode === "sector" && !f && u.sector !== sector) { sector = u.sector; html += `<div class="wl-sector">${esc(sector)}</div>`; }
    const a = alpha(u.ticker);
    const rankTag = state.sortMode !== "sector" ? `<span class="wl-rank">${i + 1}</span>` : "";
    html += `<div class="wl-row ${u.ticker === state.ticker ? "active" : ""}" data-t="${esc(u.ticker)}" title="${esc(u.name)} · ${esc(u.sector)}">` +
      `<div class="wl-main"><span><span class="wl-tk">${esc(u.ticker)}</span>${rankTag}</span>${isNum(u.pred_ret_5d) ? `<span class="fpill ${cls(u.pred_ret_5d)}">${pct(u.pred_ret_5d)}</span>` : `<span class="fpill none" title="Not covered by the 5-day model">–</span>`}</div>` +
      `<div class="wl-sub"><span class="wl-name">${esc(u.name)}</span>` +
      (wide ? `<span class="wl-alpha" title="Rank among ${esc(u.sp500_n ?? "–")} stocks in the S&amp;P 500 model Ensemble + DeepSeek">#${esc(u.sp500_rank ?? "–")}</span>` : `<span class="wl-alpha ${cls(a)}">&alpha; ${alphaBp(a)}</span>`) + `</div></div>`;
  });
  $("stock-list").innerHTML = html || `<p class="muted small" style="padding:8px 10px">No match.</p>`;
  $("wl-count").textContent = `${rows.length} of ${wide ? state.universe.length : state.universe.filter((u) => u.has_forecast).length}`;
}
function scrollActiveRowIntoView() {
  const list = $("stock-list");
  const row = list.querySelector(".wl-row.active");
  if (!row || list.scrollHeight <= list.clientHeight) return;
  const top = row.offsetTop, bottom = top + row.offsetHeight;   // .stock-list is position: relative
  if (top < list.scrollTop + 24 || bottom > list.scrollTop + list.clientHeight) list.scrollTop = top - list.clientHeight / 3;
}
$("search").addEventListener("input", renderStockList);
$("search").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    const first = $("stock-list").querySelector(".wl-row");
    if (first) { selectStock(first.dataset.t); $("search").blur(); }
  } else if (e.key === "Escape") {
    $("search").value = "";
    renderStockList();
    $("search").blur();
  }
});
$("stock-list").addEventListener("click", (e) => {
  const item = e.target.closest(".wl-row");
  if (item) selectStock(item.dataset.t);
});
$("wl-scope").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-scope]");
  if (!b) return;
  state.scope = b.dataset.scope;
  document.querySelectorAll("#wl-scope button").forEach((x) => x.classList.toggle("active", x === b));
  renderStockList();
  scrollActiveRowIntoView();
});
$("wl-sort").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-sort]");
  if (!b) return;
  state.sortMode = b.dataset.sort;
  document.querySelectorAll("#wl-sort button").forEach((x) => x.classList.toggle("active", x === b));
  renderStockList();
  $("stock-list").scrollTop = 0;
});

// Ctrl+K / Cmd+K (or "/") focuses the ticker search from anywhere
function focusSearch() {
  if (!$("view-stock").classList.contains("active")) setView("stock");
  const s = $("search");
  s.focus();
  s.select();
}
$("search-trigger").addEventListener("click", focusSearch);
document.addEventListener("keydown", (e) => {
  const typing = e.target.closest?.("input, textarea, select, [contenteditable]");
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); focusSearch(); }
  else if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); focusSearch(); }
});

// ------------------------------------------------------------------ one stock
async function selectStock(ticker) {
  if (state.activeSource) { state.activeSource.close(); state.activeSource = null; }
  state.ticker = ticker;
  state.fc = null;
  state.memberPx = null;
  state.risk = null;
  const covered = hasForecast(ticker);
  $("view-stock").classList.toggle("no-forecast", !covered);
  $("chart-title").textContent = covered ? "Price & 5-Day Forecast Fan" : "Price";
  $("contrib-title").textContent = covered ? "Why This Forecast · Factor Decomposition" : "Rank in the S&P 500 Models";
  state.catalysts = null;
  if ($("view-stock").classList.contains("active")) history.replaceState(null, "", "#" + ticker);
  renderStockList();
  scrollActiveRowIntoView();
  $("ask-ticker").textContent = ticker;
  $("copilot-ticker").textContent = ticker;
  $("agent-stream").innerHTML = "";
  $("agent-out").innerHTML = "";
  $("ask-out").innerHTML = "";
  $("analyze-btn").disabled = !covered;
  $("ask-btn").disabled = !covered && $("ask-this").checked;
  if (!covered) $("agent-out").innerHTML = `<div class="empty-state">The agents and FinRAG work on the 99 stocks with a forecast. ${esc(ticker)} is not one of them.</div>`;
  renderPipeline([], {});
  renderHeroPlaceholders(ticker);
  $("contrib").innerHTML = loading("Computing factor decomposition…");
  $("risk-card").innerHTML = loading("Computing VaR, stop-loss & position sizing…");
  $("xbrl-box").innerHTML = loading("Loading SEC XBRL CompanyFacts…");
  $("filings").innerHTML = loading("Loading SEC EDGAR filings…");
  $("catalyst-box").innerHTML = loading(`Checking live news & catalysts for ${ticker}…`);
  $("agent-history").innerHTML = loading("Loading saved agent runs…");
  $("ticker-orders").innerHTML = "";

  loadCatalysts(ticker, true);
  loadXbrlCard(ticker);
  if (!covered) return selectMember(ticker);
  loadAnalyses(ticker);
  loadRiskCard(ticker);
  loadTickerOrders(ticker);

  const [fc, px, fl, sp] = await Promise.allSettled([api(`/forecast/${ticker}`), api(`/prices/${ticker}`), api(`/filings/${ticker}`), api(`/sp500/${ticker}`)]);
  if (ticker !== state.ticker) return;
  state.fc = fc.value || null;
  renderHead(ticker, fc.value, fc.reason);
  renderChart(px.value, fc.value);
  if (fc.value) renderContrib(fc.value); else showError($("contrib"), fc.reason);
  if (sp.value?.models.length) $("contrib").insertAdjacentHTML("beforeend", `<p class="muted small rank-note">In the S&amp;P 500 models: ${sp.value.models.map((m) => `${esc(m.label)} #${m.rank}`).join(" · ")} of ${sp.value.models[0].n}.</p>`);
  if (fl.value) renderFilings(fl.value.filings); else showError($("filings"), fl.reason);
}

// an S&P 500 stock outside the served model: prices, filings, financials, news and its ranks, no return forecast
async function selectMember(ticker) {
  $("agent-history").innerHTML = `<div class="empty-state">Agent runs need a 5-day forecast, which ${esc(ticker)} does not have.</div>`;
  $("risk-card").innerHTML = `<p class="muted small">Position sizing starts from the 5-day forecast. The served model does not cover ${esc(ticker)}.</p>`;
  const [px, fl, sp] = await Promise.allSettled([api(`/prices/${ticker}`), api(`/filings/${ticker}`), api(`/sp500/${ticker}`)]);
  if (ticker !== state.ticker) return;
  state.memberPx = px.value || null;
  state.memberRanks = sp.value || null;
  renderMemberHead(ticker, px.reason);
  if (px.value) renderChart(px.value, null);
  const rows = (sp.value?.models || []).map((m) => `<tr><td>${esc(m.label)}</td><td class="num">#${m.rank}</td><td class="num">${pctUnsigned(m.rank / m.n, 0)}</td></tr>`).join("");
  $("contrib").innerHTML = rows
    ? `<div class="table-wrap"><table class="table"><thead><tr><th>S&amp;P 500 model</th><th class="num">Rank of ${sp.value.models[0].n}</th><th class="num">Top</th></tr></thead><tbody>${rows}</tbody></table></div>` +
      `<p class="muted small rank-note">Scores of the control group after the ${esc(fmtDate(sp.value.models[0].date))} close. #1 is the best score. A rank orders the stocks; it is not an expected return.</p>`
    : `<p class="muted small">No model rank for ${esc(ticker)} yet.</p>`;
  if (fl.value) renderFilings(fl.value.filings); else showError($("filings"), fl.reason);
}

function renderMemberHead(ticker, err) {
  $("hero-id").innerHTML = heroIdentity(ticker);
  const last = state.memberPx?.bars?.at(-1), prev = state.memberPx?.bars?.at(-2), q = (state.quotes || {})[ticker];
  $("hero-close").innerHTML = !last
    ? cell("Last Close", err ? `<span class="error small">${esc(err.message)}</span>` : "…")
    : q && q.session_date > last.date
      ? cell(`Delayed · ${esc(fmtClock(q.quote_time))}`, money(q.price, 2), `<span class="${cls(q.change)}">${pct(q.change)}</span> · close ${money(last.close, 2)} ${esc(fmtShort(last.date))}`)
      : cell("Last Close", money(last.close, 2), `${prev ? `<span class="${cls(last.close / prev.close - 1)}">${pct(last.close / prev.close - 1)}</span> · ` : ""}${esc(fmtShort(last.date))}`);
  const top = state.memberRanks?.models.find((m) => m.model === state.memberRanks.headline);
  $("hero-fc").innerHTML = cell("5D Expected", "–", "no forecast");
  $("hero-fc").title = "The served 5-day model covers 99 stocks";
  $("hero-alpha").innerHTML = cell("S&amp;P 500 Rank", top ? `#${top.rank}` : "–", top ? `of ${top.n}` : "");
  $("hero-alpha").title = `Rank in the S&P 500 model ${top?.label || ""} of the control group; #1 is the best score`;
  $("hero-risk").innerHTML = cell("Risk Firewall", "–", "needs a forecast");
  $("hero-risk").title = "";
}

// ------------------------------------------------------------------ hero decision strip
const cell = (k, v, s = "", vClass = "") =>
  `<div class="h-k">${k}</div><div class="h-v ${vClass}">${v}</div>${s ? `<div class="h-s">${s}</div>` : ""}`;

function heroIdentity(ticker) {
  const u = state.universe.find((x) => x.ticker === ticker) || {};
  return `<div class="hero-ticker"><span class="tk">${esc(ticker)}</span>${u.sector ? `<span class="sector-badge">${esc(u.sector)}</span>` : ""}</div>` +
    `<div class="hero-name" title="${esc(u.sub_industry || "")}">${esc(u.name || "")}${u.sub_industry ? ` · ${esc(u.sub_industry)}` : ""}</div>`;
}
function renderHeroPlaceholders(ticker) {
  $("hero-id").innerHTML = heroIdentity(ticker);
  $("hero-close").innerHTML = cell("Last Close", "…");
  $("hero-fc").innerHTML = cell("5D Expected", "…");
  $("hero-alpha").innerHTML = cell("Alpha · Rank", "…");
  $("hero-risk").innerHTML = cell("Risk Firewall", "…");
  $("hero-cat").innerHTML = cell("Catalyst", "…");
}

function renderHead(ticker, f, err) {
  $("hero-id").innerHTML = heroIdentity(ticker);
  if (!f) {
    $("hero-close").innerHTML = cell("Forecast", `<span class="error small">${esc(err?.message || "No forecast")}</span>`);
    ["hero-fc", "hero-alpha"].forEach((id) => { $(id).innerHTML = ""; });
    return;
  }
  const q = (state.quotes || {})[ticker];
  $("hero-close").innerHTML = q && q.session_date > f.as_of
    ? cell(`Latest · ${esc(fmtClock(q.quote_time))}`, money(q.price, 2), `<span class="${cls(q.change)}">${pct(q.change)}</span> · close ${money(f.close, 2)} ${esc(fmtShort(f.as_of))}`)
    : cell("Last Close", money(f.close, 2), esc(fmtDate(f.as_of)));
  $("hero-fc").innerHTML = cell("5D Expected", pct(f.pred_ret_5d),
    `80% ${pct(f.band80[0], 1)}/${pct(f.band80[1], 1)}`, `big ${cls(f.pred_ret_5d)}`);
  $("hero-fc").title = `Expected return from the ${fmtDate(f.as_of)} close to ${fmtDate(f.target_date)}; calibrated 80% band ${pct(f.band80[0], 1)} to ${pct(f.band80[1], 1)}, 95% band ${pct(f.band95[0], 1)} to ${pct(f.band95[1], 1)}`;
  $("hero-alpha").innerHTML = cell("Alpha · Rank", bp(f.stock_part, 1),
    `rank #${f.rank} of ${f.n_stocks}`, cls(f.stock_part));
  const betaInfo = isNum(f.beta_60d) ? `β=${num(f.beta_60d, 2)} × SPY ${bp(f.spy_drift_5d, 1)} = ${bp(f.market_part, 1)}` : bp(f.market_part, 1);
  $("hero-alpha").title = `Pure stock alpha = forecast minus dynamic CAPM market component (${betaInfo}); cross-sectional rank ${f.rank} of ${f.n_stocks} (ranked strictly by pure alpha)`;
}

const actionInfo = (action) => {
  const a = String(action || "");
  const word = a.split("/")[0].trim() || "–";
  const kind = a.startsWith("LONG") ? "long" : a.startsWith("SHORT") ? "short" : a.startsWith("HALT") ? "halt" : "flat";
  return { word, kind, html: `<span class="act-badge act-${kind}" title="${esc(a)}">${esc(word)}</span>` };
};

function renderHeroRisk(r) {
  const sz = r?.sizing || {};
  if (!r) { $("hero-risk").innerHTML = cell("Risk Firewall", "–"); return; }
  const act = actionInfo(sz.action);
  const sh = isNum(sz.target_shares) ? `<span class="small muted"> ${sz.target_shares > 0 ? "+" : ""}${sz.target_shares} sh</span>` : "";
  $("hero-risk").innerHTML = cell("Risk Firewall", act.html + sh,
    `stop ${money(sz.stop_loss_price, 2)}`);
  $("hero-risk").title = `${sz.action || ""}: target weight ${pct(sz.target_weight)}, ${sz.target_shares ?? "–"} shares, ATR stop-loss ${money(sz.stop_loss_price, 2)} (${r.risk_profile || ""} profile, ${money(r.capital)})`;
}

function renderHeroCatalyst(c) {
  if (!c) { $("hero-cat").innerHTML = cell("Catalyst Alert", "–"); return; }
  const lvl = c.alert_level || "normal";
  const klass = lvl === "high" ? "high" : lvl === "elevated" ? "elevated" : "neutral";
  const n7 = c.news_count_7d ?? c.counts?.last_7d ?? 0;
  const win = c.window_days ?? (n7 > 0 ? 7 : ((c.counts?.last_30d ?? 0) > 0 ? 30 : 0));
  const effTone = c.effective_sentiment ?? (n7 > 0 ? c.sentiment_7d : c.sentiment_30d);
  const sub = n7 > 0
    ? `7d tone ${effTone >= 0 ? "+" : ""}${num(effTone, 2)} · ${n7} news`
    : win === 30
      ? `30d tone ${effTone >= 0 ? "+" : ""}${num(effTone, 2)} (0 in 7d)`
      : "No recent news (30d)";
  $("hero-cat").innerHTML = cell("Catalyst", `<span class="pill ${klass}">${esc(titleCase(lvl))}</span>`, sub);
  $("hero-cat").title = `Live catalyst alert: ${lvl}. 7d articles: ${n7} (tone ${num(c.sentiment_7d, 2)}), 30d articles: ${c.counts?.last_30d ?? 0} (tone ${num(c.sentiment_30d, 2)}), buzz ratio ${num(c.buzz_ratio, 1)}x`;
}

// ------------------------------------------------------------------ tabbed detail drawer
function setDrawerTab(tab) {
  state.drawerTab = tab;
  document.querySelectorAll("#drawer-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".drawer-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tab));
  if (tab === "xbrl" && state.xbrlDirty && state.xbrlData) renderXbrlChart(state.xbrlData);
  resizeCharts();
}
$("drawer-tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]");
  if (b) setDrawerTab(b.dataset.tab);
});

// ------------------------------------------------------------------ live catalysts & sentiment
async function loadCatalysts(ticker, forceRefresh = false) {
  try {
    const c = await api(`/catalysts/${ticker}?refresh=${forceRefresh ? "true" : "false"}`);
    if (ticker !== state.ticker) return;
    state.catalysts = c;
    renderHeroCatalyst(c);
    renderCatalysts(c);
  } catch (err) {
    if (ticker !== state.ticker) return;
    renderHeroCatalyst(null);
    $("catalyst-box").innerHTML = `<p class="muted small">Live news pulse unavailable (${esc(err.message)}).</p>` +
      `<button type="button" class="js-refresh-news">&#8635; Retry live news</button>`;
  }
}

function renderCatalysts(c) {
  const lvl = c.alert_level || "normal";
  const alertCls = lvl === "high" ? "high" : lvl === "elevated" ? "elevated" : "neutral";
  const counts = c.counts || {};
  const n7 = c.news_count_7d ?? counts.last_7d ?? 0;
  const win = c.window_days ?? (n7 > 0 ? 7 : ((counts.last_30d ?? 0) > 0 ? 30 : 0));
  const effTone = c.effective_sentiment ?? (n7 > 0 ? c.sentiment_7d : c.sentiment_30d);
  const toneCls = effTone > 0.08 ? "up-bg" : effTone < -0.08 ? "down-bg" : "neutral";
  const toneBadge = n7 > 0
    ? `7d tone ${effTone >= 0 ? "+" : ""}${num(effTone, 2)}`
    : win === 30
      ? `30d tone ${effTone >= 0 ? "+" : ""}${num(effTone, 2)} (0 in 7d)`
      : "No recent news";
  const tile = (l, v, h = "") => `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div>${h ? `<div class="hint">${h}</div>` : ""}</div>`;
  const themes = (c.dominant_catalysts || []).map((t) => `<span class="pill">${esc(t)}</span>`).join(" ");
  const items = (c.items || []).map((it) => {
    const tags = (it.catalysts || []).map((k) => k.label || k).join(" · ");
    const head = it.url ? `<a href="${esc(it.url)}" target="_blank" rel="noopener">${esc(it.headline)}</a>` : esc(it.headline);
    return `<li class="news-item"><span class="date">${esc(fmtShort(it.date))}</span>` +
      `<span class="stance ${esc(it.stance)}">${esc(it.stance || "–")}</span>` +
      `<span>${head}<span class="tags">${esc(it.source || "")}${tags ? " · " + esc(tags) : ""}</span></span></li>`;
  }).join("");
  $("catalyst-box").innerHTML =
    `<div class="cat-head">` +
    `<span class="pill ${alertCls}">Alert: ${esc(lvl.toUpperCase())}</span>` +
    `<span class="pill ${toneCls}">${esc(toneBadge)}</span>` +
    themes + `<span class="spacer"></span>` +
    `<span class="muted small">${c.is_live ? "Live" : "Cached"} · ${esc(fmtStamp(c.as_of))}${c.refresh?.refreshed ? ` · +${c.refresh.added || 0} new` : ""}</span>` +
    `<button type="button" class="js-refresh-news" title="Fetch the latest company news (cached for 15 minutes)">&#8635; Refresh news</button>` +
    `</div>` +
    `<div class="cat-metrics">` +
    tile("News 24h / 7d", `${counts.last_24h ?? 0} / ${n7}`, `${counts.last_30d ?? 0} in 30 days`) +
    tile(n7 > 0 ? "7d Sentiment" : "30d Fallback Tone", `<span class="${cls(effTone)}">${effTone >= 0 ? "+" : ""}${num(effTone, 2)}</span>`, n7 > 0 ? `30d ${num(c.sentiment_30d, 2)}` : "0 articles in 7d") +
    tile("Sentiment Impulse", `<span class="${cls(c.sentiment_impulse)}">${c.sentiment_impulse >= 0 ? "+" : ""}${num(c.sentiment_impulse, 2)}</span>`, "7d minus 30d tone") +
    tile("Buzz Ratio", `${num(c.buzz_ratio, 1)}x`, "7d news rate vs 30d") +
    `</div>` +
    (items ? `<h4 class="subhead">Tagged headline feed</h4><ul class="news-list">${items}</ul>` : `<p class="muted small">No recent headlines.</p>`) +
    `<p class="muted small foot-note">News is refreshed on demand with a 15-minute cache and persisted locally; tone is a lexicon score in [-1, 1].</p>`;
}
$("catalyst-box").addEventListener("click", async (e) => {
  const btn = e.target.closest(".js-refresh-news");
  if (!btn || !state.ticker) return;
  btn.disabled = true;
  btn.textContent = "Refreshing…";
  await loadCatalysts(state.ticker, true);
});

// ------------------------------------------------------------------ quantitative risk firewall & position sizer
async function loadRiskCard(ticker) {
  const prof = $("risk-profile").value;
  const cap = Math.max(1000, Number($("risk-capital").value) || 100000);
  try {
    const r = await api(`/risk/${ticker}?capital=${cap}&risk_profile=${prof}`);
    if (ticker !== state.ticker) return;
    renderRiskBox(r);
  } catch (err) {
    if (ticker !== state.ticker) return;
    showError($("risk-card"), err);
    renderHeroRisk(null);
  }
}
function updateSizingNote() {
  const prof = $("risk-profile").selectedOptions[0]?.textContent.split(" (")[0] || "Moderate";
  const cap = Math.max(1000, Number($("risk-capital").value) || 100000);
  $("agent-sizing-note").textContent = `Sizing: ${prof} · ${money(cap)}`;
  $("agent-sizing-note").title = "Profile and capital are set in the Factors & Risk tab";
}
$("ask-this").addEventListener("change", () => { $("ask-btn").disabled = $("ask-this").checked && !!state.ticker && !hasForecast(state.ticker); });
["risk-profile", "risk-capital"].forEach((id) => $(id).addEventListener("change", () => {
  updateSizingNote();
  if (state.ticker && hasForecast(state.ticker)) loadRiskCard(state.ticker);
}));

function renderRiskBox(r) {
  state.risk = r;
  renderHeroRisk(r);
  const sz = r.sizing || {}, rm = r.risk_metrics || {}, mult = sz.multipliers || {};
  const act = actionInfo(sz.action);
  const rules = (r.firewall_rules || []).map((x) =>
    `<li><span>${x.triggered ? `<span class="rule-tag hit">HIT</span>` : `<span class="rule-tag pass">PASS</span>`}${esc(x.detail)}</span><span class="muted mono">${esc(x.effect)}</span></li>`
  ).join("");
  const m = (k, v) => `<div class="risk-metric"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  $("risk-card").innerHTML =
    `<div class="risk-grid">` +
    m("Target Action", `${act.html} <span class="small muted">${esc(String(sz.action || "").split("/")[1] || "")}</span>`) +
    m("Fractional Kelly Wt", `<span class="${cls(sz.target_weight)}">${pct(sz.target_weight)}</span> <span class="small muted">cap ${pctUnsigned(sz.max_allowed_weight, 1)}</span>`) +
    m("Allocation / Shares", `${money(sz.dollar_allocation)} <span class="small muted">${sz.target_shares ?? "–"} sh</span>`) +
    m("ATR Stop-Loss", `<span class="down">${money(sz.stop_loss_price, 2)}</span> <span class="small muted">${pctUnsigned(sz.stop_distance_pct, 1)}</span>`) +
    m("5d VaR95 / CVaR95", `${pctUnsigned(rm.var95_5d_pct, 2)} / ${pctUnsigned(rm.cvar95_5d_pct, 2)}`) +
    m("Ann. Vol · 20/60", `${pctUnsigned(rm.ann_volatility, 1)} <span class="small muted">${num(rm.vol_ratio_20_60, 2)}x</span>`) +
    `</div>` +
    `<div class="scaling">Weight = Kelly on alpha &times; confidence <b>${esc(sz.confidence_used)}</b> (${mult.confidence ?? "–"}x) &times; firewall (${mult.risk_firewall ?? "–"}x) &times; regime (${mult.market_regime ?? "–"}x) · position VaR95 <b>${money(sz.position_var95_5d_usd)}</b> · 5d target ${money(sz.target_price_5d, 2)}</div>` +
    (rules ? `<ul class="rule-list">${rules}</ul>` : "");
}

// ------------------------------------------------------------------ SEC XBRL financials (tiles + 4-quarter mini chart)
async function loadXbrlCard(ticker) {
  state.xbrlData = null;
  dropChart("xbrl");   // never show the previous stock's quarters while the new ones load
  try {
    const x = await api(`/xbrl/${ticker}`);
    if (ticker !== state.ticker) return;
    if (!x.available) {
      $("xbrl-box").innerHTML = `<p class="muted small">No point-in-time XBRL data available.</p>`;
      renderXbrlChart(null);
      return;
    }
    const ttm = x.ttm || {}, bs = x.balance_sheet || {}, rt = x.ratios || {};
    const m = (k, v) => `<div class="risk-metric"><div class="k">${k}</div><div class="v">${v}</div></div>`;
    const qRows = (x.quarterly || []).slice().reverse().map((q) =>
      `<tr><td>${fmtDate(q.period_end)}</td><td class="muted">${fmtDate(q.filed)}</td><td class="num">${usd(q.revenue)}</td>` +
      `<td class="num">${usd(q.operating_income)}</td><td class="num">${usd(q.net_income)}</td><td class="num">${usd(q.cfo)}</td></tr>`).join("");
    $("xbrl-box").innerHTML =
      `<div class="kv-grid">` +
      m("TTM Revenue", `${usd(ttm.revenue)} <span class="small ${cls(rt.revenue_ttm_yoy)}">${pct(rt.revenue_ttm_yoy, 1)}</span>`) +
      m("Gross / Net Margin", `${pctUnsigned(rt.gross_margin)} / ${pctUnsigned(rt.net_margin)}`) +
      m("TTM Free Cash Flow", `${usd(ttm.free_cash_flow)} <span class="small muted">${pctUnsigned(rt.fcf_yield)} yld</span>`) +
      m("P/E (TTM)", rt.pe_ttm ? num(rt.pe_ttm, 1) + "x" : "–") +
      m("Market Cap", usd(x.market_cap)) +
      m("ROE · Cash / LT Debt", `${pctUnsigned(rt.roe)} <span class="small muted">${usd(bs.cash)} / ${usd(bs.long_term_debt)}</span>`) +
      `</div>` +
      (qRows ? `<details class="agent-sec"><summary>Quarterly values (table)</summary><div class="table-wrap"><table class="table"><thead><tr><th>Quarter End</th><th>Filed</th><th class="num">Revenue</th><th class="num">Op. Income</th><th class="num">Net Income</th><th class="num">Operating CF</th></tr></thead><tbody>${qRows}</tbody></table></div></details>` : "") +
      `<p class="muted small foot-note">Latest period ${fmtDate(x.latest_period_end)}, filed ${fmtDate(x.latest_filed)} · ${esc(x.source || "SEC EDGAR XBRL")}</p>`;
    renderXbrlChart(x);
  } catch (err) {
    if (ticker !== state.ticker) return;
    showError($("xbrl-box"), err);
    renderXbrlChart(null);
  }
}

function renderXbrlChart(x) {
  state.xbrlData = x;
  const el = $("xbrl-chart");
  const q = (x?.quarterly || []).filter((r) => isNum(r.revenue));
  if (!q.length) { dropChart("xbrl"); el.style.display = "none"; state.xbrlDirty = false; return; }
  el.style.display = "";
  if (!isShown(el)) { state.xbrlDirty = true; return; }   // drawn when its tab is opened (avoids a 0px canvas)
  state.xbrlDirty = false;
  const p = palette();
  const cats = q.map((r) => fmtQuarter(r.period_end));
  const margin = (a) => q.map((r) => (isNum(r[a]) && r.revenue ? +((r[a] / r.revenue) * 100).toFixed(2) : "-"));
  const c = chartInstance("xbrl", el);
  c.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    legend: { top: 0, right: 0, itemWidth: 14, itemHeight: 8, textStyle: { color: p.muted, fontSize: 10.5 },
      data: ["Revenue", "Operating margin", "Net margin"] },
    tooltip: {
      ...tooltipBase(p), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: p.accentSoft } },
      formatter: (ps) => {
        const r = q[ps[0].dataIndex];
        const row = (k, v) => `<tr><td style="color:var(--muted);padding-right:10px">${k}</td><td style="text-align:right;font-family:var(--mono)">${v}</td></tr>`;
        return `<b>Quarter ending ${fmtDate(r.period_end)}</b><table>` + row("Revenue", usd(r.revenue)) + row("Operating income", usd(r.operating_income)) +
          row("Net income", usd(r.net_income)) + row("Operating cash flow", usd(r.cfo)) +
          row("Operating margin", r.operating_income != null ? pctUnsigned(r.operating_income / r.revenue) : "–") +
          row("Net margin", r.net_income != null ? pctUnsigned(r.net_income / r.revenue) : "–") + row("Filed", fmtDate(r.filed)) + "</table>";
      },
    },
    axisPointer: { link: [{ xAxisIndex: "all" }] },
    grid: [{ left: 6, right: 6, top: 22, height: "46%", containLabel: true }, { left: 6, right: 6, top: "72%", bottom: 4, containLabel: true }],
    xAxis: [
      { type: "category", data: cats, axisLabel: { show: false }, axisTick: { show: false }, axisLine: { lineStyle: { color: p.lineStrong } } },
      { type: "category", data: cats, gridIndex: 1, axisLabel: axisLabel(p), axisTick: { show: false }, axisLine: { lineStyle: { color: p.lineStrong } } },
    ],
    yAxis: [
      { type: "value", splitNumber: 2, axisLabel: axisLabel(p, { formatter: (v) => usd(v) }), splitLine: { lineStyle: { color: p.line } } },
      { type: "value", gridIndex: 1, splitNumber: 2, axisLabel: axisLabel(p, { formatter: (v) => v + "%" }), splitLine: { lineStyle: { color: p.line } } },
    ],
    series: [
      { name: "Revenue", type: "bar", data: q.map((r) => r.revenue), barMaxWidth: 34, itemStyle: { color: p.accent, borderRadius: [4, 4, 0, 0] } },
      { name: "Operating margin", type: "line", xAxisIndex: 1, yAxisIndex: 1, data: margin("operating_income"), symbolSize: 8,
        lineStyle: { width: 2, color: p.ma60 }, itemStyle: { color: p.ma60, borderColor: p.card, borderWidth: 2 } },
      { name: "Net margin", type: "line", xAxisIndex: 1, yAxisIndex: 1, data: margin("net_income"), symbolSize: 8,
        lineStyle: { width: 2, color: p.ma20 }, itemStyle: { color: p.ma20, borderColor: p.card, borderWidth: 2 } },
    ],
  }, true);
}

// ------------------------------------------------------------------ price chart (ECharts, log-axis band fix kept)
const chartState = { range: 63, ma: true, log: false, seed: 0 };
const PAD_SLOTS = 4;

function movingAverage(values, n) {
  const out = new Array(values.length).fill("-");
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= n) sum -= values[i - n];
    if (i >= n - 1) out[i] = +(sum / n).toFixed(4);
  }
  return out;
}

function chartModel(px, f) {
  const bars = px.bars;
  const dates = bars.map((b) => b.date);
  const nHist = dates.length;
  const path = f && f.path ? f.path : [];
  const futureDates = path.map((p) => p.date).filter((d) => d > dates[nHist - 1]);
  const pads = Array.from({ length: PAD_SLOTS }, (_, i) => " ".repeat(i + 1));
  const all = dates.concat(futureDates, pads);
  const nReal = all.length - PAD_SLOTS;
  const at = new Map(all.map((d, i) => [d, i]));
  const anchor = f ? at.get(f.as_of) : undefined;
  return { bars, path, all, nHist, nReal, at, anchor };
}

function rng32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function bandQuantile(f, u) {
  const p = f.path[f.path.length - 1], r = (v) => v / f.close - 1;
  const pts = [[0.025, r(p.lo95)], [0.10, r(p.lo80)], [0.5, f.pred_ret_5d], [0.90, r(p.hi80)], [0.975, r(p.hi95)]];
  u = Math.min(0.995, Math.max(0.005, u));
  let j = 1;
  while (j < pts.length - 1 && u > pts[j][0]) j++;
  const [u0, v0] = pts[j - 1], [u1, v1] = pts[j];
  return v0 + ((u - u0) / (u1 - u0)) * (v1 - v0);
}

function scenarioCandles(px, f, seed) {
  const H = f.path.length;
  const b = px.bars.slice(-505);
  const days = [];
  for (let i = 1; i < b.length; i++) {
    const pc = b[i - 1].close, o = b[i].open, c = b[i].close;
    days.push({ date: b[i].date, gap: o / pc - 1, r: Math.log(c / pc), up: b[i].high / Math.max(o, c) - 1, dn: 1 - b[i].low / Math.min(o, c) });
  }
  if (days.length < H + 20) return null;
  const starts = days.slice(0, days.length - H + 1).map((_, s) => s);
  let start, target;
  if (!seed) {
    target = f.pred_ret_5d;
    const goal = Math.log(1 + target);
    const vol = (s) => days.slice(s, s + H).reduce((a, x) => a + x.r * x.r, 0);
    const byVol = starts.map((s) => [s, vol(s)]).sort((x, y) => x[1] - y[1]);
    const mid = byVol.slice(Math.floor(byVol.length * 0.4), Math.ceil(byVol.length * 0.6)).map((x) => x[0]);
    const dist = (s) => {
      const blk = days.slice(s, s + H), shift = (goal - blk.reduce((a, x) => a + x.r, 0)) / H;
      let cum = 0, d = 0;
      blk.forEach((x, k) => { cum += x.r + shift; d += Math.abs(cum - (goal * (k + 1)) / H) + Math.abs(x.gap); });
      return d;
    };
    start = mid.reduce((best, s) => (dist(s) < dist(best) ? s : best), mid[0]);
  } else {
    const rnd = rng32(seed);
    start = starts[Math.floor(rnd() * starts.length)];
    target = bandQuantile(f, rnd());
  }
  const blk = days.slice(start, start + H);
  const shift = (Math.log(1 + target) - blk.reduce((a, x) => a + x.r, 0)) / H;
  let prev = f.close;
  const candles = blk.map((x) => {
    const o = prev * (1 + x.gap), c = prev * Math.exp(x.r + shift);
    const k = [o, c, Math.min(o, c) * (1 - x.dn), Math.max(o, c) * (1 + x.up)];
    prev = c;
    return k;
  });
  return { candles, target, from: blk[0].date, to: blk[H - 1].date };
}

function chartOption(px, f) {
  const p = palette();
  const { up, down, accent, muted, line: grid } = p;
  const m = chartModel(px, f);
  const N = m.all.length;
  const blank = () => new Array(N).fill("-");
  const hist = blank(), vol = blank(), fcCandles = blank();
  m.bars.forEach((b, i) => {
    hist[i] = [b.open, b.close, b.low, b.high];
    vol[i] = { value: b.volume, itemStyle: { color: (b.close >= b.open ? up : down) + "59" } };
  });
  const closes = m.bars.map((b) => b.close);
  const pad = new Array(N - m.nHist).fill("-");
  const ma20 = movingAverage(closes, 20).concat(pad);
  const ma60 = movingAverage(closes, 60).concat(pad);

  const lo95 = blank(), hi95 = blank(), w95 = blank(), lo80 = blank(), hi80 = blank(), w80 = blank(), mid = blank();
  const hasFc = m.anchor !== undefined && m.path.length > 0;
  const scen = hasFc ? scenarioCandles(px, f, chartState.seed) : null;
  m.scen = scen;
  $("scenario-info").textContent = scen ? `scenario 5d ${pct(scen.target)}` : "";
  if (hasFc) {
    const a = m.anchor;
    lo95[a] = f.close; hi95[a] = f.close; w95[a] = 0;
    lo80[a] = f.close; hi80[a] = f.close; w80[a] = 0;
    mid[a] = f.close;
    m.path.forEach((pt, k) => {
      const i = m.at.get(pt.date);
      if (i === undefined) return;
      if (pt.lo95 != null) { lo95[i] = pt.lo95; hi95[i] = pt.hi95; w95[i] = pt.hi95 - pt.lo95; }
      if (pt.lo80 != null) { lo80[i] = pt.lo80; hi80[i] = pt.hi80; w80[i] = pt.hi80 - pt.lo80; }
      mid[i] = pt.forecast;
      if (i >= m.nHist && scen) fcCandles[i] = scen.candles[k];
    });
  }
  const fanBase = { type: "line", smooth: 0.35, symbol: "none", silent: true, lineStyle: { width: 0 }, z: 1 };
  // On a logarithmic axis, linear stacked differences (`w95 = 0`) are invalid (log(0) is undefined): draw the true boundary curves instead.
  const bandSeries = chartState.log
    ? [
        { ...fanBase, name: "hi95 edge", data: hi95, lineStyle: { width: 1, type: "dotted", color: accent, opacity: 0.5 } },
        { ...fanBase, name: "lo95 edge", data: lo95, lineStyle: { width: 1, type: "dotted", color: accent, opacity: 0.5 } },
        { ...fanBase, name: "hi80 edge", data: hi80, lineStyle: { width: 1.2, type: "dashed", color: accent, opacity: 0.8 } },
        { ...fanBase, name: "lo80 edge", data: lo80, lineStyle: { width: 1.2, type: "dashed", color: accent, opacity: 0.8 } },
      ]
    : [
        { ...fanBase, name: "lo95", stack: "b95", data: lo95 },
        { ...fanBase, name: "95% band", stack: "b95", data: w95, areaStyle: { color: p.band95, opacity: 1 } },
        { ...fanBase, name: "lo80", stack: "b80", data: lo80 },
        { ...fanBase, name: "80% band", stack: "b80", data: w80, areaStyle: { color: p.band80, opacity: 0.6 } },
        { ...fanBase, name: "hi80 edge", data: hi80, lineStyle: { width: 1, color: accent, opacity: 0.6 } },
        { ...fanBase, name: "lo80 edge", data: lo80, lineStyle: { width: 1, color: accent, opacity: 0.6 } },
      ];

  const series = [
    { name: "Price", type: "candlestick", data: hist, z: 3, large: false, barWidth: "75%", barMaxWidth: 40,
      itemStyle: { color: up, color0: down, borderColor: up, borderColor0: down } },
    ...bandSeries,
    { name: "Expected path", type: "line", data: mid, smooth: 0.35, symbol: "circle", symbolSize: 5, z: 4,
      lineStyle: { color: accent, width: 2, type: "dashed" }, itemStyle: { color: accent },
      markArea: hasFc ? { silent: true, itemStyle: { color: p.accentSoft },
        label: { show: true, position: "insideTop", color: muted, fontSize: 10.5, fontFamily: SANS, formatter: "5-day forecast" },
        data: [[{ xAxis: m.all[m.anchor] }, { xAxis: m.all[m.nReal - 1] }]] } : undefined },
    { name: "Scenario candles", type: "candlestick", data: fcCandles, z: 5, large: false, barWidth: "75%", barMaxWidth: 40,
      itemStyle: { color: up + "88", color0: down + "88", borderColor: up, borderColor0: down, borderWidth: 1.5 } },
    { name: "MA20", type: "line", data: ma20, symbol: "none", smooth: true, z: 2, silent: true,
      lineStyle: { width: 1.2, color: p.ma20, opacity: chartState.ma ? 0.9 : 0 } },
    { name: "MA60", type: "line", data: ma60, symbol: "none", smooth: true, z: 2, silent: true,
      lineStyle: { width: 1.2, color: p.ma60, opacity: chartState.ma ? 0.9 : 0 } },
    { name: "Volume", type: "bar", xAxisIndex: 1, yAxisIndex: 1, data: vol, barWidth: "75%", barMaxWidth: 40 },
  ];
  const axisCommon = { axisLine: { lineStyle: { color: p.lineStrong } }, axisTick: { show: false } };
  return {
    animation: false,
    textStyle: { fontFamily: SANS },
    grid: [{ left: 8, right: 62, top: 10, height: "67%" }, { left: 8, right: 62, top: "78%", height: "10%" }],
    xAxis: [
      { type: "category", data: m.all, boundaryGap: true, ...axisCommon, axisLabel: axisLabel(p, { hideOverlap: true }) },
      { type: "category", data: m.all, gridIndex: 1, boundaryGap: true, ...axisCommon, axisLabel: { show: false } },
    ],
    yAxis: [
      { type: chartState.log ? "log" : "value", scale: true, position: "right", ...axisCommon,
        splitLine: { lineStyle: { color: grid } },
        axisLabel: axisLabel(p, { formatter: (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(2)) }) },
      { gridIndex: 1, scale: true, position: "right", ...axisCommon, splitLine: { show: false }, splitNumber: 2,
        axisLabel: axisLabel(p, { formatter: (v) => (v >= 1e6 ? (v / 1e6).toFixed(0) + "M" : v) }) },
    ],
    dataZoom: [
      { type: "inside", xAxisIndex: [0, 1], minValueSpan: 15 },
      { type: "slider", xAxisIndex: [0, 1], bottom: 4, height: 18, borderColor: p.line, textStyle: { color: muted, fontFamily: MONO, fontSize: 10 },
        fillerColor: p.accentSoft, handleStyle: { color: p.card, borderColor: p.lineStrong }, moveHandleStyle: { color: p.lineStrong },
        dataBackground: { lineStyle: { color: p.lineStrong }, areaStyle: { color: p.line } },
        selectedDataBackground: { lineStyle: { color: accent }, areaStyle: { color: p.accentSoft } } },
    ],
    axisPointer: { link: [{ xAxisIndex: "all" }] },
    tooltip: {
      ...tooltipBase(p),
      trigger: "axis", axisPointer: { type: "cross", lineStyle: { color: muted }, crossStyle: { color: muted }, label: { backgroundColor: p.lineStrong, color: p.text, fontFamily: MONO } },
      formatter: (params) => chartTooltip(params, m, f),
    },
    series,
  };
}

function chartTooltip(params, m, f) {
  const i = params[0].dataIndex;
  const d = m.all[i];
  const row = (k, v) => `<tr><td style="color:var(--muted);padding-right:10px">${k}</td><td style="text-align:right;font-family:var(--mono)">${v}</td></tr>`;
  if (i < m.nHist) {
    const b = m.bars[i], prev = i > 0 ? m.bars[i - 1].close : null;
    const chg = prev ? b.close / prev - 1 : null;
    let html = `<b>${fmtDate(d)}</b><table>` + row("Open", num(b.open, 2)) + row("High", num(b.high, 2)) +
      row("Low", num(b.low, 2)) + row("Close", num(b.close, 2)) +
      row("Change", `<span class="${cls(chg)}">${pct(chg)}</span>`) + row("Volume", Math.round(b.volume).toLocaleString("en-US"));
    if (f && d === f.as_of) html += row("5-day forecast", `<span class="${cls(f.pred_ret_5d)}">${pct(f.pred_ret_5d)}</span>`);
    return html + "</table>";
  }
  const pt = m.path.find((x) => x.date === d);
  if (!pt) return i < m.nReal ? fmtDate(d) : "";
  const k = m.path.indexOf(pt) + 1;
  const r = (v) => v / f.close - 1;
  return `<b>${fmtDate(d)}</b> · forecast day ${k} of ${m.path.length}<table>` +
    row("Expected close", `${num(pt.forecast, 2)} (<span class="${cls(r(pt.forecast))}">${pct(r(pt.forecast))}</span>)`) +
    row("80% band", `${num(pt.lo80, 2)} – ${num(pt.hi80, 2)} (${pct(r(pt.lo80), 1)} to ${pct(r(pt.hi80), 1)})`) +
    row("95% band", `${num(pt.lo95, 2)} – ${num(pt.hi95, 2)} (${pct(r(pt.lo95), 1)} to ${pct(r(pt.hi95), 1)})`) +
    (m.scen ? row("Scenario O / H / L / C", [0, 3, 2, 1].map((j) => num(m.scen.candles[k - 1][j], 2)).join(" / ")) +
      row("Scenario shape from", `${fmtDate(m.scen.from)} – ${fmtDate(m.scen.to)}`) : "") + "</table>";
}

function applyRange() {
  const c = charts.main;
  if (!c || c.isDisposed() || !state.chartData) return;
  const N = chartModel(state.chartData.px, state.chartData.f).all.length;
  const r = chartState.range;
  c.dispatchAction({ type: "dataZoom", startValue: r ? Math.max(0, N - r - 6) : 0, endValue: N - 1 });
  document.querySelectorAll("#range-btns button").forEach((b) => b.classList.toggle("active", +b.dataset.r === r));
}

function renderChart(px, f) {
  const el = $("chart");
  dropChart("main");
  state.chartData = px ? { px, f } : null;
  if (!px) { el.innerHTML = `<p class="error small">No prices available.</p>`; $("chart-span").textContent = ""; return; }
  el.innerHTML = "";
  charts.main = echarts.init(el);
  charts.main.setOption(chartOption(px, f));
  applyRange();
  $("chart-span").textContent = `${fmtDate(px.bars[0].date)} – ${fmtDate(px.bars[px.bars.length - 1].date)} · ${px.bars.length.toLocaleString("en-US")} days`;
}

function redrawMainChart() {
  const c = charts.main;
  if (!c || c.isDisposed() || !state.chartData) return;
  const z = (c.getOption().dataZoom || [])[0];
  c.setOption(chartOption(state.chartData.px, state.chartData.f), true);
  if (z) c.dispatchAction({ type: "dataZoom", startValue: z.startValue, endValue: z.endValue });
}

$("range-btns").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  chartState.range = +b.dataset.r;
  applyRange();
});
$("scenario-btns").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  chartState.seed = b.dataset.s === "random" ? 1 + Math.floor(Math.random() * 1e9) : 0;
  document.querySelectorAll("#scenario-btns button").forEach((x) => x.classList.toggle("active", x === b));
  redrawMainChart();
});
$("chart-opts").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  chartState[b.dataset.opt] = !chartState[b.dataset.opt];
  b.classList.toggle("active", chartState[b.dataset.opt]);
  redrawMainChart();
});

// ------------------------------------------------------------------ factor decomposition & filings
function renderContrib(f) {
  const rows = f.contributions || [];
  const max = Math.max(...rows.map((r) => Math.abs(r.contribution)), 1e-9);
  const bars = rows.map((r) => {
    const w = (50 * Math.abs(r.contribution)) / max;
    const tip = r.formula ? `${r.label}\n${r.formula}` : r.label;
    return `<div class="factor-label" title="${esc(tip)}">${esc(r.label)}</div>` +
      `<div class="bar-track"><span class="bar ${r.contribution >= 0 ? "pos" : "neg"}" style="width:${w}%"></span></div>` +
      `<div class="bar-value ${cls(r.contribution)}">${bp(r.contribution, 1)}</div>`;
  }).join("");
  const betaTag = isNum(f.beta_60d) ? ` (&beta;=${num(f.beta_60d, 2)})` : "";
  const mktTip = isNum(f.beta_60d) && isNum(f.spy_drift_5d)
    ? `Dynamic CAPM market component: 60d beta (${num(f.beta_60d, 2)}) × SPY 5d EWMA drift (${bp(f.spy_drift_5d, 1)})`
    : "Dynamic CAPM market component";
  $("contrib").innerHTML =
    `<div class="decomp"><span class="chip-kv" title="${esc(mktTip)}">Market${betaTag} <b class="${cls(f.market_part)}">${bp(f.market_part, 1)}</b></span>` +
    `<span class="chip-kv">Stock alpha <b class="${cls(f.stock_part)}">${bp(f.stock_part, 1)}</b></span>` +
    `<span class="chip-kv">Total 5d <b class="${cls(f.pred_ret_5d)}">${bp(f.pred_ret_5d, 1)}</b></span></div>` +
    `<div class="bars">${bars}</div>` +
    `<p class="muted small foot-note">Marginal effect of the ${rows.length} largest inputs on pure stock alpha when each is set to the day's cross-sectional mean (remaining inputs: ${bp(f.other_contribution, 1)}).</p>`;
}

function renderFilings(items) {
  if (!items || !items.length) { $("filings").innerHTML = `<p class="muted small">No filings found.</p>`; return; }
  $("filings").innerHTML = items.map((x) => {
    const tone = x.net_tone == null ? "" : ` · <span class="mono ${cls(x.net_tone)}">LM ${(100 * x.net_tone).toFixed(2)}%</span>`;
    const what = String(x.form || "").startsWith("8-K") ? (x.items ? `Items ${esc(x.items)}` : "Current report") : esc(x.primaryDocDescription || "Periodic report");
    return `<div class="filing"><span class="badge">${esc(x.form)}</span><span class="date">${fmtDate(x.filingDate)}</span>` +
      `<span><a href="${esc(x.url)}" target="_blank" rel="noopener">${what}</a><span class="muted">${tone}</span></span></div>`;
  }).join("");
}

// ------------------------------------------------------------------ citations (clickable [n] badges)
// external evidence (MACRO / SECTOR_* news, related-company news) gets a small badge; company evidence has none
function scopeBadge(scope, relation) {
  const s = String(scope || "company");
  if (s === "company") return "";
  const label = s === "supply_chain" ? `Peer${relation ? " · " + relation : ""}` : s === "macro" ? "Macro" : s === "sector" ? "Sector" : s;
  return `<span class="scope-badge scope-${esc(s)}" title="External evidence (${esc(s.replace("_", " "))}), not company-specific">${esc(label)}</span> `;
}

const citeHtml = (s) => esc(s).replace(/\[(\d+(?:\s*[,;]\s*\d+)*)\]/g, (_, g) => {
  const ns = g.split(/[,;]/).map((x) => x.trim()).join(",");
  return `<button type="button" class="cite" data-n="${ns}" title="Show source ${ns}">[${g}]</button>`;
});
function onCiteClick(e) {
  const b = e.target.closest(".cite");
  if (!b) return;
  const root = e.currentTarget;
  root.querySelectorAll("details.src-sec").forEach((d) => { d.open = true; });
  let first = null;
  for (const n of (b.dataset.n || "").split(",")) {
    const li = root.querySelector(`.sources li[data-n="${CSS.escape(n)}"]`);
    if (!li) continue;
    li.classList.remove("flash");
    void li.offsetWidth;   // restart the highlight animation
    li.classList.add("flash");
    first = first || li;
  }
  if (first) first.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
$("agent-out").addEventListener("click", onCiteClick);
$("ask-out").addEventListener("click", onCiteClick);

// ------------------------------------------------------------------ Copilot mode switch
function setCopilotMode(mode) {
  state.copilotMode = mode;
  document.querySelectorAll("#copilot-mode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("mode-agents").classList.toggle("active", mode === "agents");
  $("mode-ask").classList.toggle("active", mode === "ask");
}
$("copilot-mode").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-mode]");
  if (b) setCopilotMode(b.dataset.mode);
});

// ------------------------------------------------------------------ Mode B: fast FinRAG Q&A (SEC filings + XBRL + live news)
$("ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("ask-q").value.trim();
  if (q.length < 3) return;
  const btn = $("ask-btn");
  btn.disabled = true;
  $("ask-out").innerHTML = loading("Retrieving SEC filings, XBRL CompanyFacts & live news…");
  try {
    const body = { question: q, ticker: $("ask-this").checked ? state.ticker : null };
    const r = await api("/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const byN = Object.fromEntries((r.passages || []).map((pg) => [String(pg.n), pg]));
    const src = (r.citations || []).map((c) => {
      const pg = byN[String(c.n)] || {};
      const snip = (pg.text || "").trim();
      const docType = c.doc_type || pg.doc_type;
      return `<li value="${Number(c.n) || 0}" data-n="${esc(c.n)}">${scopeBadge(c.evidence_scope || pg.evidence_scope)}<b>${esc(c.ticker)}</b> ${esc(docType === "news" ? "News" : c.form || "")} ${fmtDate(c.date)} · ${esc(c.section || "")} ` +
        `${c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">source</a>` : ""}` +
        (snip ? `<span class="snippet">${esc(snip.slice(0, 320))}${snip.length > 320 ? "…" : ""}</span>` : "") + `</li>`;
    }).join("");
    $("ask-out").innerHTML =
      `<div class="exec"><div class="exec-k">Answer</div><div class="answer">${citeHtml(r.answer)}</div></div>` +
      (src ? `<details class="agent-sec src-sec" open><summary>Sources (${r.citations.length})</summary><ol class="sources">${src}</ol></details>` : "") +
      (r.citations_valid === false ? `<p class="error small">Some citations could not be verified.</p>` : "") +
      `<p class="muted small foot-note">Point-in-time cutoff ${fmtDate((r.as_of || "").slice(0, 10))}. ${esc(r.disclaimer || "")}</p>`;
  } catch (err) {
    showError($("ask-out"), err);
  } finally {
    btn.disabled = false;
  }
});

// ------------------------------------------------------------------ Mode A: multi-agent research (LangGraph + live SSE)
const fmtTime = (s) => (s ? new Date(s + (String(s).endsWith("Z") ? "" : "Z")).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" }) : "–");
const VIEW_TEXT = {
  supports: "Evidence supports the forecast direction", mixed: "Evidence is mixed",
  contradicts: "Evidence contradicts the forecast direction", insufficient: "Insufficient filing/news evidence",
};
const BASIS = { model: "model", evidence: "evidence", track_record: "track record" };
const STEP = { filings_news: "FinRAG + Live News + XBRL Search", debate: "Bull vs. Bear Debate Round", finish: "Synthesize & Run Risk Firewall" };
const LOWERING = {
  event_in_window: "Scheduled event inside 5-day window", evidence_against: "Evidence against forecast direction",
  notable_filing: "Material 8-K filing", data_problem: "Data coverage warning",
};
const stanceHtml = (s) => `<span class="${s === "positive" ? "up" : s === "negative" ? "down" : "muted"}">${esc(s)}</span>`;

// The six pipeline steps in the order the Supervisor graph actually runs them; each SSE event `stage` maps onto one.
const PIPE = [
  { label: "Forecast", stages: ["prediction", "prediction_done"] },
  { label: "FinRAG / XBRL", stages: ["filings_news", "filings_news_done"] },
  { label: "Debate", stages: ["debate", "debate_done"] },
  { label: "Guardrails", stages: ["final", "check_repair"] },
  { label: "Risk", stages: ["risk_sizing"] },
  { label: "Action", stages: ["actions", "done"] },
];
const stepOf = (stage) => PIPE.findIndex((p) => p.stages.includes(stage));

function pipelineState(events, { running = false, failed = false, elapsed = 0 } = {}) {
  const st = PIPE.map(() => ({ status: "pending", dur: 0, live: false }));
  let cur = -1, t0 = 0;
  for (const ev of events) {
    const k = stepOf(ev.stage);              // -1: Supervisor planning between steps
    const t = Number(ev.elapsed_s) || 0;
    if (k === cur) continue;
    if (cur >= 0) { st[cur].dur += Math.max(0, t - t0); st[cur].status = "done"; }
    cur = k; t0 = t;
    if (k >= 0) st[k].status = "active";
  }
  if (cur >= 0) {
    if (failed) st[cur].status = "failed";
    else if (running) { st[cur].dur += Math.max(0, elapsed - t0); st[cur].live = true; }
    else { st[cur].dur += Math.max(0, elapsed - t0); st[cur].status = "done"; }
  }
  return { st, cur };
}

function renderPipeline(events, opts = {}) {
  const { st } = pipelineState(events, opts);
  $("pipeline").innerHTML = PIPE.map((p, i) => {
    const s = st[i];
    const time = s.status === "pending" ? "" : `${s.dur.toFixed(1)}s`;
    return `<li class="pl-step ${s.status}" title="${esc(p.label)}: ${esc(s.status)}">` +
      `<span class="pl-node">${s.status === "done" ? "&#10003;" : s.status === "failed" ? "!" : i + 1}</span>` +
      `<span class="pl-label">${esc(p.label)}</span><span class="pl-time">${time}</span></li>`;
  }).join("");
  return st;
}

function renderStreamEvents(ticker, events, elapsed, running = true, failed = false) {
  const st = renderPipeline(events, { running, failed, elapsed });
  const box = $("agent-stream");
  const wasOpen = !!box.querySelector("details.ev-log")?.open;
  const last = events[events.length - 1];
  const done = st.filter((s) => s.status === "done").length + (st.some((s) => s.status === "active") ? 0.5 : 0);
  const rows = events.map((ev) =>
    `<li><span class="stream-time">${num(ev.elapsed_s, 1)}s</span><span><b>${esc(ev.title)}</b>${ev.detail ? ` <span class="muted">— ${esc(ev.detail)}</span>` : ""}</span></li>`
  ).join("");
  box.innerHTML =
    (running
      ? `<div class="now-line"><span>${last ? esc(last.title) : `Starting multi-agent workflow on <b>${esc(ticker)}</b>`}…</span><span class="mono">${Math.round(elapsed)}s</span></div>` +
        `<div class="progress"><span style="width:${Math.min(97, (100 * done) / PIPE.length)}%"></span></div>`
      : "") +
    (rows ? `<details class="ev-log"${wasOpen ? " open" : ""}><summary>Event log (${events.length} SSE events)</summary><ul class="stream-list">${rows}</ul></details>` : "");
}

$("agent-presets").addEventListener("click", (e) => {
  const b = e.target.closest("button.chip");
  if (!b) return;
  $("agent-req").value = b.dataset.q;
  $("agent-req").focus();
});
$("analyze-btn").addEventListener("click", () => { if (state.ticker) runAgents(state.ticker); });

function showAgentResult(ticker, result) {
  if (ticker !== state.ticker || !result) return;
  $("agent-out").innerHTML = renderAnalysis(result);
  if (result.risk_sizing) renderRiskBox(result.risk_sizing);
  loadAnalyses(ticker);
  loadTickerOrders(ticker);
}

async function runAgents(ticker) {
  const btn = $("analyze-btn");
  btn.disabled = true;
  setCopilotMode("agents");
  $("agent-out").innerHTML = "";
  renderStreamEvents(ticker, [], 0, true);
  const userReq = $("agent-req").value.trim();
  const cap = Math.max(1000, Number($("risk-capital").value) || 100000);
  const prof = $("risk-profile").value;

  try {
    const job = await api(`/analyze/${ticker}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_request: userReq || null, capital: cap, risk_profile: prof }),
    });

    if (job.status === "done" && job.result) {
      if (ticker === state.ticker) renderStreamEvents(ticker, job.events || [], job.elapsed_s, false);
      showAgentResult(ticker, job.result);
      return;
    }

    // Stream real-time node transitions over Server-Sent Events (SSE), falling back to polling if the stream drops
    await new Promise((resolve, reject) => {
      const evList = [...(job.events || [])];
      renderStreamEvents(ticker, evList, job.elapsed_s || 0, true);
      const es = new EventSource(`/api/analyze/jobs/${job.job_id}/stream`);
      state.activeSource = es;
      const seen = new Set(evList.map((ev) => `${ev.stage}|${ev.elapsed_s}|${ev.title}`));

      es.addEventListener("step", (e) => {
        if (ticker !== state.ticker) { es.close(); resolve(); return; }
        const data = JSON.parse(e.data);
        const key = `${data.stage}|${data.elapsed_s}|${data.title}`;
        if (!seen.has(key)) { seen.add(key); evList.push(data); }
        renderStreamEvents(ticker, evList, data.elapsed_s || 0, true);
      });
      es.addEventListener("heartbeat", (e) => {
        if (ticker !== state.ticker) { es.close(); resolve(); return; }
        const data = JSON.parse(e.data);
        renderStreamEvents(ticker, evList, data.elapsed_s || 0, true);
      });
      es.addEventListener("done", (e) => {
        es.close(); state.activeSource = null;
        if (ticker !== state.ticker) { resolve(); return; }
        const data = JSON.parse(e.data);
        renderStreamEvents(ticker, evList, data.elapsed_s || 0, false);
        showAgentResult(ticker, data.result);
        resolve();
      });
      es.addEventListener("failed", (e) => {
        es.close(); state.activeSource = null;
        const data = JSON.parse(e.data || "{}");
        if (ticker === state.ticker) renderStreamEvents(ticker, evList, data.elapsed_s || 0, false, true);
        reject(new Error(data.error || "Agent analysis failed."));
      });
      es.onerror = async () => {
        if (es.readyState === EventSource.CLOSED && state.activeSource !== es) return;
        es.close(); state.activeSource = null;
        try {
          let cur = await api(`/analyze/jobs/${job.job_id}`);
          while (cur.status === "running") {
            if (ticker !== state.ticker) { resolve(); return; }
            renderStreamEvents(ticker, cur.events || [], cur.elapsed_s, true);
            await sleep(2000);
            cur = await api(`/analyze/jobs/${job.job_id}`);
          }
          if (cur.status === "failed") {
            if (ticker === state.ticker) renderStreamEvents(ticker, cur.events || [], cur.elapsed_s, false, true);
            reject(new Error(cur.error || "Analysis failed."));
          } else {
            if (ticker === state.ticker) renderStreamEvents(ticker, cur.events || [], cur.elapsed_s, false);
            showAgentResult(ticker, cur.result);
            resolve();
          }
        } catch (err) { reject(err); }
      };
    });
  } catch (err) {
    if (ticker === state.ticker) showError($("agent-out"), err);
  } finally {
    if (ticker === state.ticker) btn.disabled = false;
  }
}

function verdictHead(confidence, sz, view, inSample) {
  const act = sz?.action ? actionInfo(sz.action) : null;
  return `<div class="verdict-head">` +
    (confidence ? `<span class="conf conf-${esc(confidence)}" title="Verified confidence: minimum of model ceiling, Risk-agent cap and Supervisor view">${esc(confidence)} · verified</span>` : "") +
    (act ? `${act.html}<span class="mono small">${pct(sz.target_weight)} · ${sz.target_shares ?? "–"} sh</span>` : "") +
    (inSample ? `<span class="tag sev-high">in-sample date</span>` : "") +
    `</div>` + (view ? `<div class="view-text">${esc(VIEW_TEXT[view] || view)}</div>` : "");
}

function renderAnalysis(r) {
  const ev = r.evidence || {}, fc = r.forecast || {}, rule = r.confidence_rule, sz = (r.risk_sizing || {}).sizing || {};
  const list = (items) => (items || []).map((x) => `<li>${citeHtml(x)}</li>`).join("");
  const memoId = r.record?.analysis_id || r.memo?.analysis_id;

  const head = verdictHead(r.confidence, sz, r.evidence_view, fc.model?.in_sample) +
    (r.user_request ? `<p class="small muted" style="margin:6px 0 0"><b>Request:</b> ${esc(r.user_request)}</p>` : "") +
    (r.explanation ? `<div class="exec"><div class="exec-k">Executive Answer</div><div class="answer">${citeHtml(r.explanation)}</div></div>` : "") +
    (r.confidence_reason ? `<p class="muted small">${citeHtml(r.confidence_reason)}` +
      (rule ? ` (confidence = min of ceiling <b>${esc(rule.ceiling)}</b>, Risk cap <b>${esc(rule.risk_cap)}</b>, Supervisor <b>${esc(rule.supervisor)}</b>).` : "") + `</p>` : "") +
    (memoId ? `<div class="memo-bar"><a class="btn-link" href="/api/memos/${esc(memoId)}" download>&#8681; Download .md Memo</a>` +
      `<span class="muted small">Request &amp; paper order logged (${esc(String(memoId).slice(0, 8))})</span></div>` : "");

  const cols = (r.key_drivers?.length || r.key_risks?.length)
    ? `<div class="agent-cols">` +
      (r.key_drivers?.length ? `<div><h4>Supporting Drivers</h4><ul>${list(r.key_drivers)}</ul></div>` : "") +
      (r.key_risks?.length ? `<div><h4>Principal Risks</h4><ul>${list(r.key_risks)}</ul></div>` : "") + `</div>`
    : "";

  const sources = (ev.sources || []).map((s) =>
    `<li value="${Number(s.n) || 0}" data-n="${esc(s.n)}">${scopeBadge(s.evidence_scope, s.relation)}` +
    `${s.evidence_scope && s.evidence_scope !== "company" ? `<b>${esc(s.ticker || "")}</b> ` : ""}` +
    `<b>${esc(s.doc_type === "news" ? "News" : s.form || "")}</b> ${fmtDate((s.date || "").slice(0, 10))} · ${esc(s.heading || s.section || "")} ` +
    `${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">source</a>` : ""}` +
    (s.text ? `<span class="snippet">${esc(String(s.text).slice(0, 260))}${String(s.text).length > 260 ? "…" : ""}</span>` : "") + `</li>`).join("");

  const rounds = Math.max(0, ...(r.debate || []).map((d) => d.round || 0));
  const debate = (r.debate || []).map((d) => {
    const bear = d.agent === "risk";
    const pts = (d.points || []).map((pt) => `<li><span class="tag">${esc(BASIS[pt.basis] || pt.basis)}</span>` +
      (pt.severity ? `<span class="tag sev-${esc(pt.severity)}">${esc(pt.severity)}</span>` : "") + `${citeHtml(pt.text)}</li>`).join("");
    const lower = (d.lowerings || []).map((l) => `<li class="${l.accepted ? "" : "rejected"}">` +
      `<span class="claim"><b>${esc(LOWERING[l.reason] || l.reason)}</b>${l.detail ? `: ${citeHtml(l.detail)}` : ""}</span>` +
      (l.accepted ? ` <span class="tag sev-high">accepted (-1 level)</span>` : ` <span class="small">(rejected by code${l.why ? `: ${esc(l.why)}` : ""})</span>`) + `</li>`).join("");
    const body = (pts ? `<ul>${pts}</ul>` : "") +
      (lower ? `<p class="small"><b>Proposed confidence lowerings</b></p><ul class="lowerings">${lower}</ul>` : "");
    return `<details class="turn ${bear ? "bear" : "bull"}">` +
      `<summary><div class="turn-head"><span class="side">${bear ? "Bear" : "Bull"}</span>Round ${d.round} · ${bear ? "Risk Agent (against)" : "Explanation Agent (for)"}` +
      (d.confidence_cap ? `<span class="tag" style="margin-left:auto">cap ${esc(d.confidence_cap)}</span>` : "") + `</div>` +
      `<p>${citeHtml(d.summary)}</p></summary>` + body +
      (d.confidence_cap ? `<p class="muted small">Verified risk cap: <b>${esc(d.confidence_cap)}</b> (${esc(d.cap_reason || "")})</p>` : "") + `</details>`;
  }).join("");

  const tools = (r.tool_summary || []).map((t) => `<li><code>${esc(t.tool)}</code> — <span class="muted">${esc(t.detail)}</span></li>`).join("");
  const findings = (ev.findings || []).map((f) => `<li>${stanceHtml(f.stance)} · ${esc(f.importance)} · ${citeHtml(f.claim)}</li>`).join("");
  const steps = (r.steps || []).map((s) => `<li>${s.by === "code" ? `<span class="tag">rule</span>` : ""}` +
    `<b>${esc(STEP[s.action] || s.action)}</b>${s.instruction ? `: ${esc(s.instruction)}` : ""}` +
    `${s.reason ? ` <span class="muted">(${esc(s.reason)})</span>` : ""}</li>`).join("");

  return head + cols +
    (debate ? `<details class="agent-sec" open><summary>Bull vs. Bear Debate (${rounds} round${rounds === 1 ? "" : "s"})</summary><div class="debate">${debate}</div></details>` : "") +
    (sources ? `<details class="agent-sec src-sec"><summary>Cited Sources (${ev.sources.length})</summary><ol class="sources">${sources}</ol></details>` : "") +
    (tools ? `<details class="agent-sec"><summary>Tool Call Trace (${r.tool_summary.length})</summary><ul>${tools}</ul></details>` : "") +
    (findings ? `<details class="agent-sec"><summary>Evidence Findings (${ev.findings.length})</summary><ul>${findings}</ul></details>` : "") +
    (steps ? `<details class="agent-sec"><summary>Supervisor Decisions (${r.steps.length})</summary><ol>${steps}</ol></details>` : "") +
    `<p class="muted small agent-notes">Completed in ${Math.round(r.timings?.total || 0)}s. ${esc(r.disclaimer || "")}</p>`;
}

// ------------------------------------------------------------------ saved runs & paper orders (drawer tab)
async function loadAnalyses(ticker) {
  try {
    const r = await api(`/analyses/${ticker}?limit=8`);
    if (ticker !== state.ticker) return;
    state.runs = r.analyses || [];
    $("agent-history").innerHTML = !state.runs.length
      ? `<div class="empty-state">No saved agent runs for ${esc(ticker)} yet. Run the multi-agent workflow in the Copilot to create one.</div>`
      : state.runs.map((a, i) => {
        const sz = a.risk_sizing?.sizing;
        const act = sz?.action ? actionInfo(sz.action).html : "";
        const dl = a.analysis_id ? `<a href="/api/memos/${esc(a.analysis_id)}" download>memo.md</a>` : "";
        return `<div class="run" data-i="${i}" title="Click to load this run into the Copilot">` +
          `<div class="run-head"><span class="mono">${esc(fmtTime(a.created_at))}</span>` +
          `<span>fcst ${esc(fmtShort(a.forecast_date))} <span class="mono ${cls(a.pred_ret_5d)}">${pct(a.pred_ret_5d)}</span></span>` +
          (a.confidence ? `<span class="conf conf-${esc(a.confidence)}">${esc(a.confidence)}</span>` : "") + act +
          `<span style="margin-left:auto">${dl}</span></div>` +
          (a.user_request ? `<div class="small muted">Request: ${esc(a.user_request)}</div>` : "") +
          `<p>${esc(a.explanation || "")}</p></div>`;
      }).join("");
  } catch {
    if (ticker === state.ticker) $("agent-history").innerHTML = `<div class="empty-state">Saved runs are unavailable.</div>`;
  }
}
$("agent-history").addEventListener("click", (e) => {
  if (e.target.closest("a")) return;
  const card = e.target.closest(".run");
  if (!card) return;
  const a = state.runs[+card.dataset.i];
  if (a) loadRunIntoCopilot(a);
});

function loadRunIntoCopilot(a) {
  setCopilotMode("agents");
  if (state.activeSource) { state.activeSource.close(); state.activeSource = null; }
  $("analyze-btn").disabled = false;
  $("agent-stream").innerHTML = "";
  $("pipeline").innerHTML = PIPE.map((p) => `<li class="pl-step done"><span class="pl-node">&#10003;</span><span class="pl-label">${esc(p.label)}</span><span class="pl-time"></span></li>`).join("");
  const sz = a.risk_sizing?.sizing || {};
  $("agent-out").innerHTML =
    `<div class="empty-state" style="margin-bottom:8px">Saved run from ${esc(fmtTime(a.created_at))} (forecast of ${esc(fmtDate(a.forecast_date))}). Sources and debate are in the memo.</div>` +
    verdictHead(a.confidence, sz, a.evidence_view, false) +
    (a.user_request ? `<p class="small muted" style="margin:6px 0 0"><b>Request:</b> ${esc(a.user_request)}</p>` : "") +
    `<div class="exec"><div class="exec-k">Executive Answer</div><div class="answer">${citeHtml(a.explanation || "")}</div></div>` +
    (a.analysis_id ? `<div class="memo-bar"><a class="btn-link" href="/api/memos/${esc(a.analysis_id)}" download>&#8681; Download .md Memo</a></div>` : "");
}

async function loadTickerOrders(ticker) {
  try {
    const r = await api("/orders?limit=100");
    if (ticker !== state.ticker) return;
    const rows = (r.orders || []).filter((o) => o.ticker === ticker);
    $("ticker-orders").innerHTML = !rows.length
      ? `<tbody><tr><td class="muted">No simulated paper orders for ${esc(ticker)} yet.</td></tr></tbody>`
      : `<thead><tr><th>Created</th><th>Action</th><th class="num">Weight</th><th class="num">Shares</th><th class="num">Stop</th><th>Memo</th></tr></thead><tbody>` +
        rows.map((o) => `<tr><td>${esc(fmtTime(o.created_at))}</td><td>${actionInfo(o.action).html}</td>` +
          `<td class="num ${cls(o.target_weight)}">${pct(o.target_weight)}</td><td class="num">${o.target_shares ?? "–"}</td>` +
          `<td class="num">${money(o.stop_loss_price, 2)}</td><td>${o.analysis_id ? `<a href="/api/memos/${esc(o.analysis_id)}" download>.md</a>` : "–"}</td></tr>`).join("") + `</tbody>`;
  } catch (err) {
    if (ticker === state.ticker) showError($("ticker-orders"), err);
  }
}

// ------------------------------------------------------------------ Portfolio & Risk Lab view
async function loadPortfolioLab() {
  await Promise.all([runOptimizer(), loadBacktest(), loadPaperOrders()]);
}

const tileHtml = (l, v, h = "") => `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div><div class="hint">${h}</div></div>`;

async function runOptimizer() {
  const qs = new URLSearchParams({
    method: $("opt-method").value,
    mode: $("opt-mode").value,
    top_k: $("opt-topk").value,
    capital: String(Math.max(10000, Number($("opt-capital").value) || 100000)),
    max_single_weight: $("opt-max-single").value,
    max_sector_weight: $("opt-max-sector").value,
    apply_regime_gate: String($("opt-regime").checked),
  });
  const btn = $("opt-run-btn");
  btn.disabled = true;
  try {
    const p = await api(`/portfolio/optimize?${qs}`);
    state.optData = p;
    const s = p.summary || {};
    $("opt-summary").innerHTML =
      tileHtml("Holdings", `${s.n_holdings}`, `Effective N = ${num(s.effective_n, 1)}`) +
      tileHtml("Gross / Net", `${pctUnsigned(s.gross_exposure, 0)} / ${pct(s.net_exposure, 0)}`, `Cash buffer ${pctUnsigned(s.cash_buffer, 0)}`) +
      tileHtml("Expected 5d Alpha", `<span class="${cls(s.expected_alpha_5d)}">${bp(s.expected_alpha_5d, 1)}</span>`, `Total 5d ${pct(s.expected_return_5d)}`) +
      tileHtml("Ex-Ante Ann. Vol", pctUnsigned(s.ex_ante_ann_vol, 1), `5d sigma ${pctUnsigned(s.ex_ante_sigma_5d, 2)}`) +
      tileHtml("5d VaR95", money(s.var95_5d_usd), `${pctUnsigned(s.var95_5d_pct, 2)} of capital`) +
      tileHtml("5d CVaR95", money(s.cvar95_5d_usd), `${pctUnsigned(s.cvar95_5d_pct, 2)} expected shortfall`);

    $("opt-holdings").innerHTML =
      `<thead><tr><th>Ticker</th><th>Side</th><th>Sector</th><th class="num">Weight</th><th class="num">USD</th><th class="num">Shares</th><th class="num">5d Alpha</th><th class="num">Risk %</th></tr></thead><tbody>` +
      (p.holdings || []).map((h) =>
        `<tr class="clickable" data-t="${esc(h.ticker)}"><td><b class="mono">${esc(h.ticker)}</b></td>` +
        `<td>${actionInfo(h.side).html}</td><td class="muted">${esc(h.sector)}</td>` +
        `<td class="num ${cls(h.weight)}">${pct(h.weight)}</td><td class="num">${money(h.dollar_value)}</td>` +
        `<td class="num">${h.shares}</td><td class="num ${cls(h.alpha_5d)}">${bp(h.alpha_5d, 1)}</td>` +
        `<td class="num">${pctUnsigned(h.risk_contrib_pct, 1)}</td></tr>`
      ).join("") + `</tbody>`;

    $("opt-sectors").innerHTML =
      `<thead><tr><th>GICS Sector</th><th class="num">Stocks</th><th class="num">Gross Wt</th><th class="num">Net Wt</th><th class="num">Risk Share</th></tr></thead><tbody>` +
      (p.sectors || []).map((sec) =>
        `<tr><td>${esc(sec.sector)}</td><td class="num">${sec.n_positions}</td><td class="num">${pctUnsigned(sec.gross_weight, 1)}</td>` +
        `<td class="num ${cls(sec.net_weight)}">${pct(sec.net_weight, 1)}</td><td class="num">${pctUnsigned(sec.risk_contrib, 1)}</td></tr>`
      ).join("") + `</tbody>`;
    renderOptCharts(p);
  } catch (err) {
    showError($("opt-summary"), err);
  } finally {
    btn.disabled = false;
  }
}
$("opt-run-btn").addEventListener("click", runOptimizer);
["opt-method", "opt-mode", "opt-topk", "opt-max-single", "opt-max-sector", "opt-regime"].forEach((id) => $(id).addEventListener("change", runOptimizer));
$("opt-capital").addEventListener("change", runOptimizer);
$("opt-holdings").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.clickable");
  if (tr) openInWorkspace(tr.dataset.t);
});

function renderOptCharts(pf) {
  const p = palette();
  const secEl = $("opt-sector-chart"), holdEl = $("opt-hold-chart");
  if (!isShown(secEl)) return;   // drawn when the Portfolio Lab is opened
  const sectors = (pf.sectors || []).slice().sort((a, b) => a.gross_weight - b.gross_weight);
  const pctAxis = axisLabel(p, { formatter: (v) => Math.round(v * 100) + "%" });
  const cs = chartInstance("optSector", secEl);
  cs.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    legend: { top: 0, itemWidth: 14, itemHeight: 8, textStyle: { color: p.muted, fontSize: 10.5 } },
    tooltip: {
      ...tooltipBase(p), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: p.accentSoft } },
      formatter: (ps) => {
        const s = sectors[ps[0].dataIndex];
        return `<b>${esc(s.sector)}</b> · ${s.n_positions} position${s.n_positions === 1 ? "" : "s"}<br>` +
          ps.map((x) => `${x.marker}${x.seriesName}: <b style="font-family:var(--mono)">${pctUnsigned(x.value, 1)}</b>`).join("<br>") +
          `<br><span style="color:var(--muted)">Net weight ${pct(s.net_weight, 1)}</span>`;
      },
    },
    grid: { left: 4, right: 14, top: 26, bottom: 4, containLabel: true },
    xAxis: { type: "value", axisLabel: pctAxis, splitLine: { lineStyle: { color: p.line } } },
    yAxis: { type: "category", data: sectors.map((s) => s.sector), axisTick: { show: false },
      axisLine: { lineStyle: { color: p.lineStrong } }, axisLabel: { color: p.muted, fontSize: 10.5, width: 120, overflow: "truncate" } },
    series: [
      { name: "Gross weight", type: "bar", data: sectors.map((s) => s.gross_weight), barGap: "15%", barMaxWidth: 12,
        itemStyle: { color: p.accent, borderRadius: [0, 4, 4, 0] } },
      { name: "Risk contribution (MCTR share)", type: "bar", data: sectors.map((s) => s.risk_contrib), barMaxWidth: 12,
        itemStyle: { color: p.ma60, borderRadius: [0, 4, 4, 0] } },
    ],
  }, true);

  const hold = (pf.holdings || []).slice().sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, 12).reverse();
  const ch = chartInstance("optHold", holdEl);
  ch.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    tooltip: {
      ...tooltipBase(p), trigger: "item",
      formatter: (x) => {
        const h = hold[x.dataIndex];
        return `<b>${esc(h.ticker)}</b> · ${esc(h.name || "")}<br><span style="color:var(--muted)">${esc(h.sector)}</span><br>` +
          `Weight <b style="font-family:var(--mono)">${pct(h.weight)}</b> (${money(h.dollar_value)}, ${h.shares} sh)<br>` +
          `5d alpha ${bp(h.alpha_5d, 1)} · risk share ${pctUnsigned(h.risk_contrib_pct, 1)}<br><span style="color:var(--muted)">Click to open in Workspace</span>`;
      },
    },
    grid: { left: 4, right: 52, top: 6, bottom: 4, containLabel: true },
    xAxis: { type: "value", axisLabel: pctAxis, splitLine: { lineStyle: { color: p.line } } },
    yAxis: { type: "category", data: hold.map((h) => h.ticker), axisTick: { show: false },
      axisLine: { lineStyle: { color: p.lineStrong } }, axisLabel: axisLabel(p, { color: p.text }) },
    series: [{
      name: "Weight", type: "bar", barMaxWidth: 14, cursor: "pointer",
      data: hold.map((h) => ({ value: h.weight, itemStyle: { color: h.weight >= 0 ? p.up : p.down, borderRadius: h.weight >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4] } })),
      label: { show: true, position: "right", color: p.muted, fontFamily: MONO, fontSize: 10, formatter: (x) => pct(x.value, 1) },
    }],
  }, true);
  ch.off("click");
  ch.on("click", (x) => { const h = hold[x.dataIndex]; if (h) openInWorkspace(h.ticker); });
}

async function loadBacktest() {
  try {
    const bt = await api(`/portfolio/backtest?top_k=${$("bt-topk").value}&cost_bps=${$("bt-cost").value}`);
    state.btData = bt;
    const m = bt.metrics || {}, lo = m.long_only_net || {}, ls = m.long_short_net || {}, spy = m.spy_benchmark || {};
    $("bt-tiles").innerHTML =
      tileHtml("Long-Only Net CAGR", `<span class="${cls(lo.cagr)}">${pct(lo.cagr, 1)}</span>`, `Total ${pct(lo.total_return, 1)} vs SPY ${pct(spy.total_return, 1)}`) +
      tileHtml("Long-Only Sharpe / Sortino", `${num(lo.sharpe, 2)} / ${num(lo.sortino, 2)}`, `SPY Sharpe ${num(spy.sharpe, 2)}`) +
      tileHtml("Long-Only Max DD", `<span class="down">${pct(lo.max_drawdown, 1)}</span>`, `Calmar ${num(lo.calmar, 2)}`) +
      tileHtml("Long-Short Net Sharpe", `<span class="${cls(ls.sharpe)}">${num(ls.sharpe, 2)}</span>`, `CAGR ${pct(ls.cagr, 1)} (market-neutral)`) +
      tileHtml("Long-Short Max DD", `<span class="down">${pct(ls.max_drawdown, 1)}</span>`, `Win rate ${pctUnsigned(ls.win_rate, 0)}`) +
      tileHtml("Mean 5d Turnover", `${pctUnsigned(bt.mean_turnover_long_only, 0)} / ${pctUnsigned(bt.mean_turnover_long_short, 0)}`, `Cost ${bt.cost_bps} bps one-way`);
    renderBacktestChart(bt);
  } catch (err) {
    showError($("bt-tiles"), err);
  }
}
$("bt-cost").addEventListener("change", loadBacktest);
$("bt-topk").addEventListener("change", loadBacktest);

function renderBacktestChart(bt) {
  const el = $("bt-chart");
  if (!bt.curve?.length) { dropChart("bt"); el.innerHTML = `<p class="muted small">No backtest curve.</p>`; return; }
  if (!isShown(el)) return;
  const p = palette();
  const c = chartInstance("bt", el);
  c.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => (isNum(v) ? Number(v).toFixed(3) + "x" : "–") },
    legend: { top: 0, itemWidth: 16, itemHeight: 8, textStyle: { color: p.muted, fontSize: 11 } },
    grid: { left: 6, right: 18, top: 30, bottom: 6, containLabel: true },
    xAxis: { type: "category", data: bt.curve.map((r) => r.date), axisLabel: axisLabel(p, { hideOverlap: true }), axisLine: { lineStyle: { color: p.lineStrong } }, axisTick: { show: false } },
    yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => v.toFixed(2) + "x" }), splitLine: { lineStyle: { color: p.line } } },
    series: [
      { name: "Active Long-Only (Net)", type: "line", symbol: "none", data: bt.curve.map((r) => r.lo_net_nav), lineStyle: { width: 2.2, color: p.accent }, itemStyle: { color: p.accent } },
      { name: "SPY Benchmark", type: "line", symbol: "none", data: bt.curve.map((r) => r.spy_nav), lineStyle: { width: 1.6, type: "dashed", color: p.muted }, itemStyle: { color: p.muted } },
      { name: "Equal-Weight 99", type: "line", symbol: "none", data: bt.curve.map((r) => r.ew_nav), lineStyle: { width: 1.5, color: p.ma20 }, itemStyle: { color: p.ma20 } },
      { name: "Dollar-Neutral Long-Short (Net)", type: "line", symbol: "none", data: bt.curve.map((r) => r.ls_net_nav), lineStyle: { width: 2, color: p.ma60 }, itemStyle: { color: p.ma60 } },
    ],
  }, true);
}

async function loadPaperOrders() {
  try {
    const r = await api("/orders?limit=15");
    if (!r.orders.length) {
      $("orders-table").innerHTML = `<tbody><tr><td class="muted">No simulated paper orders yet. Run the multi-agent workflow on any stock to log an order.</td></tr></tbody>`;
      return;
    }
    $("orders-table").innerHTML =
      `<thead><tr><th>Created</th><th>Ticker</th><th>Action</th><th class="num">Weight</th><th class="num">Shares</th><th class="num">USD</th><th class="num">Ref Price</th><th class="num">Stop-Loss</th><th>Confidence</th><th>Memo</th></tr></thead><tbody>` +
      r.orders.map((o) =>
        `<tr class="clickable" data-t="${esc(o.ticker)}"><td>${esc(fmtTime(o.created_at))}</td><td><b class="mono">${esc(o.ticker)}</b></td>` +
        `<td>${actionInfo(o.action).html}</td>` +
        `<td class="num ${cls(o.target_weight)}">${pct(o.target_weight)}</td><td class="num">${o.target_shares ?? "–"}</td>` +
        `<td class="num">${money(o.dollar_allocation)}</td>` +
        `<td class="num">${money(o.entry_ref_price, 2)}</td><td class="num down">${money(o.stop_loss_price, 2)}</td>` +
        `<td>${esc(o.confidence)}</td><td>${o.analysis_id ? `<a href="/api/memos/${esc(o.analysis_id)}" download>.md</a>` : "–"}</td></tr>`
      ).join("") + `</tbody>`;
  } catch (err) {
    showError($("orders-table"), err);
  }
}
$("orders-table").addEventListener("click", (e) => {
  if (e.target.closest("a")) return;
  const tr = e.target.closest("tr.clickable");
  if (tr) openInWorkspace(tr.dataset.t);
});

// ------------------------------------------------------------------ Market Map: GICS sector alpha treemap
function hexToRgb(h) {
  let s = String(h).replace("#", "").trim();
  if (s.length === 3) s = s.split("").map((c) => c + c).join("");
  const n = parseInt(s.slice(0, 6), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const mixColor = (a, b, t) => {
  const A = hexToRgb(a), B = hexToRgb(b);
  return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",")})`;
};
function divergingScale(values) {
  const abs = values.filter(isNum).map((v) => Math.abs(v)).sort((a, b) => a - b);
  if (!abs.length) return 1e-4;
  return Math.max(abs[Math.floor(0.95 * (abs.length - 1))], 1e-5);   // clip at the 95th percentile of |value|
}

function renderTreemap() {
  const el = $("treemap");
  const fc = state.forecasts;
  if (!fc) { dropChart("treemap"); el.innerHTML = `<p class="muted small">No forecasts yet.</p>`; return; }
  if (!isShown(el)) { state.tmDirty = true; return; }
  state.tmDirty = false;
  const p = palette();
  const key = state.tmMetric;
  const isAlpha = key === "stock_alpha_5d";
  const lim = divergingScale(fc.forecasts.map((r) => r[key]));
  const fmtV = (v) => (isAlpha ? bp(v, 0) : pct(v, 2));
  const bySector = new Map();
  for (const r of fc.forecasts) {
    const v = r[key];
    const t = isNum(v) ? Math.min(1, Math.abs(v) / lim) : 0;
    const color = !isNum(v) ? p.neutral : mixColor(p.neutral, v >= 0 ? p.up : p.down, t);
    const labelColor = t > 0.5 ? "#ffffff" : p.text;
    if (!bySector.has(r.sector)) bySector.set(r.sector, []);
    bySector.get(r.sector).push({
      name: r.ticker, value: 1, row: r,
      itemStyle: { color },
      label: { color: labelColor },
    });
  }
  const data = [...bySector.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([sector, kids]) => {
    const vals = kids.map((k) => k.row[key]).filter(isNum);
    const avg = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    return { name: sector, avg, children: kids.sort((a, b) => (b.row[key] ?? 0) - (a.row[key] ?? 0)) };
  });
  $("tm-sub").textContent = `· ${fc.n_stocks} stocks · forecasts of ${fmtDate(fc.date)}`;
  $("tm-legend").innerHTML =
    `<span>${fmtV(-lim)}</span><span class="ramp" style="background:linear-gradient(90deg, ${p.down}, ${p.neutral}, ${p.up})"></span><span>${fmtV(lim)}</span>` +
    `<span class="muted" style="font-family:var(--sans)">· colour: ${isAlpha ? "pure stock alpha (bp, 5d)" : "expected 5-day return"}, clipped at the 95th percentile · click a tile to open it</span>`;

  const c = chartInstance("treemap", el);
  c.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    tooltip: {
      ...tooltipBase(p),
      formatter: (x) => {
        const r = x.data?.row;
        if (!r) {
          const avg = x.data?.avg;
          return `<b>${esc(x.name)}</b><br>Mean ${isAlpha ? "alpha" : "forecast"}: <b style="font-family:var(--mono)">${fmtV(avg)}</b>`;
        }
        const row = (k, v) => `<tr><td style="color:var(--muted);padding-right:10px">${k}</td><td style="text-align:right;font-family:var(--mono)">${v}</td></tr>`;
        const mktLbl = isNum(r.beta_60d) ? `Market (&beta;=${num(r.beta_60d, 2)})` : "Market";
        return `<b>${esc(r.ticker)}</b> · ${esc(r.name)}<br><span style="color:var(--muted)">${esc(r.sector)}</span><table>` +
          row("5d expected", `<span class="${cls(r.pred_ret_5d)}">${pct(r.pred_ret_5d)}</span>`) +
          (isNum(r.market_drift) ? row(mktLbl, `<span class="${cls(r.market_drift)}">${bp(r.market_drift, 1)}</span>`) : "") +
          row("Stock alpha", `<span class="${cls(r.stock_alpha_5d)}">${bp(r.stock_alpha_5d, 1)}</span>`) +
          row("80% band", `${pct(r.lo80, 1)} to ${pct(r.hi80, 1)}`) +
          row("Rank", `#${r.rank} / ${fc.n_stocks}`) + row("Close", money(r.close, 2)) + `</table>`;
      },
    },
    series: [{
      type: "treemap",
      left: 0, right: 0, top: 0, bottom: 0,
      roam: false,
      nodeClick: false,
      breadcrumb: { show: false },
      squareRatio: 0.9,
      label: {
        show: true, fontFamily: MONO, fontSize: 11, lineHeight: 14,
        formatter: (x) => (x.data?.row ? `{t|${x.name}}\n${fmtV(x.data.row[key])}` : x.name),
        rich: { t: { fontFamily: MONO, fontWeight: 700, fontSize: 12 } },
      },
      upperLabel: { show: false },
      levels: [
        { itemStyle: { borderWidth: 0, gapWidth: 4, borderColor: p.card } },
        { itemStyle: { borderColor: p.card2, borderWidth: 2, gapWidth: 2 },
          upperLabel: { show: true, height: 18, color: p.muted, fontSize: 10.5, fontWeight: 600, fontFamily: SANS, padding: [0, 4] } },
        { itemStyle: { borderColor: p.card2, borderWidth: 0, gapWidth: 0 }, emphasis: { itemStyle: { borderColor: p.text, borderWidth: 1 } } },
      ],
      data,
    }],
  }, true);
  c.off("click");
  c.on("click", (x) => { const t = x.data?.row?.ticker; if (t) openInWorkspace(t); });
}
$("tm-metric").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-m]");
  if (!b) return;
  state.tmMetric = b.dataset.m;
  document.querySelectorAll("#tm-metric button").forEach((x) => x.classList.toggle("active", x === b));
  renderTreemap();
});

// ------------------------------------------------------------------ ranking table
function renderRanking() {
  const fc = state.forecasts;
  if (!fc) { $("rank-table").innerHTML = `<tbody><tr><td class="muted">No forecasts yet.</td></tr></tbody>`; return; }
  $("rank-title").textContent = `Forecasts of All ${fc.n_stocks} Stocks for ${fc.horizon_days} Trading Days After ${fmtDate(fc.date)}`;
  const sector = $("sector-filter").value;
  const rows = fc.forecasts.filter((r) => !sector || r.sector === sector);
  const lo = Math.min(...fc.forecasts.map((r) => r.lo80)), hi = Math.max(...fc.forecasts.map((r) => r.hi80));
  const x = (v) => (100 * (v - lo)) / (hi - lo);
  $("rank-table").innerHTML =
    `<thead><tr><th class="num">Rank</th><th>Ticker</th><th>Company</th><th>Sector</th><th class="num">Expected 5d</th><th class="num">Stock Alpha</th>` +
    `<th class="num">80% Band</th><th>Forecast &amp; Band</th></tr></thead><tbody>` +
    rows.map((r) => `<tr class="clickable" data-t="${esc(r.ticker)}"><td class="num">${r.rank}</td><td><b class="mono">${esc(r.ticker)}</b></td>` +
      `<td>${esc(r.name)}</td><td class="muted">${esc(r.sector)}</td><td class="num ${cls(r.pred_ret_5d)}">${pct(r.pred_ret_5d)}</td>` +
      `<td class="num ${cls(r.stock_alpha_5d)}">${bp(r.stock_alpha_5d, 1)}</td>` +
      `<td class="num muted">${pct(r.lo80, 1)} to ${pct(r.hi80, 1)}</td>` +
      `<td><div class="rank-bar"><span style="left:${x(r.lo80)}%;width:${x(r.hi80) - x(r.lo80)}%;background:var(--accent-soft)"></span>` +
      `<span style="left:${x(r.pred_ret_5d) - 0.8}%;width:3px;background:var(--accent)"></span></div></td></tr>`).join("") + "</tbody>";
}
$("sector-filter").addEventListener("change", renderRanking);
$("rank-table").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.clickable");
  if (tr) openInWorkspace(tr.dataset.t);
});

// ------------------------------------------------------------------ forward test
async function loadForwardTest() {
  try {
    const ft = await api("/forward-test");
    state.ftData = ft;
    renderForwardTest(ft);
  } catch (err) {
    showError($("ft-tiles"), err);
  }
  try {
    state.ftProgress = await api("/forward-test/progress");
    renderProgress(state.ftProgress);
  } catch (err) {
    showError($("fp-cohorts"), err);
  }
  renderTestReference();
}

function renderProgress(fp, day) {
  const share = (v) => (v == null ? "–" : Math.round(100 * v) + "%");
  $("fp-intro").textContent =
    `A 5-day forecast is settled at day 5. Until then, open cohorts are compared against linear path progress (forecast × k/5) and √(k/5) shrunk 80% bands.` +
    (fp.as_of ? ` Prices up to ${fmtDate(fp.as_of)}.` : "");
  if (!fp.cohorts.length) {
    $("fp-cohorts").innerHTML = `<tbody><tr><td class="muted">No open forecasts logged yet.</td></tr></tbody>`;
    $("fp-stocks").innerHTML = ""; $("fp-stock-title").textContent = "";
    return;
  }
  day = day || fp.cohorts.find((c) => c.day_k > 0)?.date || fp.cohorts[0].date;
  $("fp-cohorts").innerHTML =
    `<thead><tr><th>Forecast Day</th><th class="num">Day</th><th class="num">Avg Forecast</th><th class="num">Due So Far</th>` +
    `<th class="num">Realised So Far</th><th class="num">SPY So Far</th><th class="num">Direction Hit</th><th class="num">In 80% Band</th><th class="num">Rank IC</th></tr></thead><tbody>` +
    fp.cohorts.map((c) => `<tr class="clickable${c.date === day ? " selected" : ""}" data-d="${c.date}">` +
      `<td>${fmtDate(c.date)}</td><td class="num">${c.day_k} / ${fp.horizon_days}</td>` +
      `<td class="num">${pct(c.mean_forecast)}</td><td class="num">${pct(c.mean_due)}</td>` +
      `<td class="num ${cls(c.mean_realised)}">${c.mean_realised == null ? "–" : pct(c.mean_realised)}</td>` +
      `<td class="num">${c.spy_so_far == null ? "–" : pct(c.spy_so_far)}</td>` +
      `<td class="num">${share(c.direction_hit)}</td><td class="num">${share(c.in_band80)}</td>` +
      `<td class="num ${cls(c.rank_ic)}">${c.rank_ic == null ? "–" : num(c.rank_ic, 3)}</td></tr>`).join("") + "</tbody>";
  const rows = fp.rows.filter((r) => r.date === day);
  const c = fp.cohorts.find((x) => x.date === day);
  $("fp-stock-title").textContent = `Cohort of ${fmtDate(day)} (day ${c.day_k} of ${fp.horizon_days}).`;
  $("fp-stocks").innerHTML =
    `<thead><tr><th>Stock</th><th class="num">5d Forecast</th><th class="num">Due So Far</th><th class="num">Realised</th><th class="num">Gap</th><th class="num">80% Band</th></tr></thead><tbody>` +
    rows.slice(0, 30).map((r) => `<tr class="clickable" data-t="${esc(r.ticker)}"><td><b class="mono">${esc(r.ticker)}</b></td><td class="num">${pct(r.pred_ret_5d)}</td>` +
      `<td class="num">${pct(r.due_so_far)}</td><td class="num ${cls(r.realised_so_far)}">${c.day_k === 0 ? "–" : pct(r.realised_so_far)}</td>` +
      `<td class="num ${cls(r.gap)}">${c.day_k === 0 ? "–" : pct(r.gap)}</td>` +
      `<td class="num">${c.day_k === 0 ? "–" : pct(r.lo80_so_far) + " to " + pct(r.hi80_so_far)}</td></tr>`).join("") + "</tbody>";
}
$("fp-cohorts").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.clickable");
  if (tr && state.ftProgress) renderProgress(state.ftProgress, tr.dataset.d);
});
$("fp-stocks").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.clickable");
  if (tr) openInWorkspace(tr.dataset.t);
});

function renderFtChart(ft) {
  const el = $("ft-chart");
  if (!ft.daily?.length) {
    dropChart("ft");
    el.style.height = "auto";
    el.innerHTML = `<p class="muted small">No settled forward-test days yet.</p>`;
    return;
  }
  el.style.height = "";
  if (!isShown(el)) return;
  const p = palette();
  const c = chartInstance("ft", el);
  c.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    grid: { left: 6, right: 16, top: 14, bottom: 6, containLabel: true },
    xAxis: { type: "category", data: ft.daily.map((d) => d.date), axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } }, axisTick: { show: false } },
    yAxis: { type: "value", name: "Rank IC", nameTextStyle: { color: p.muted, fontSize: 10.5 }, axisLabel: axisLabel(p), splitLine: { lineStyle: { color: p.line } } },
    tooltip: { ...tooltipBase(p), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: p.accentSoft } }, valueFormatter: (v) => num(v, 3) },
    series: [{
      name: "Rank IC", type: "bar", barMaxWidth: 28,
      data: ft.daily.map((d) => ({ value: +Number(d.rank_ic).toFixed(4), itemStyle: { color: d.rank_ic >= 0 ? p.up : p.down, borderRadius: d.rank_ic >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4] } })),
    }],
  }, true);
}

function renderForwardTest(ft) {
  const s = ft.summary;
  $("ft-intro").textContent =
    `Model ${ft.model_id || "–"} · Logged days: ${ft.logged_days}, settled days: ${ft.settled_days}, open forecasts: ${ft.open_forecasts ?? 0}.`;
  $("ft-tiles").innerHTML = !s
    ? tileHtml("Settled days", "0", "outcomes settle 5 trading days after logging")
    : tileHtml("Settled days", s.days) +
      tileHtml("Mean Rank IC", `<span class="${cls(s.mean_rank_ic)}">${num(s.mean_rank_ic, 3)}</span>`) +
      tileHtml("Days IC > 0", Math.round(100 * s.share_ic_positive) + "%") +
      tileHtml("Direction Hit Rate", (100 * s.hit_rate).toFixed(1) + "%") +
      tileHtml("Top − Bottom Decile", `<span class="${cls(s.long_short_bp)}">${s.long_short_bp.toFixed(0)} bp</span>`, "per 5 days") +
      tileHtml("80% Band Coverage", (100 * s.coverage80).toFixed(1) + "%") +
      tileHtml("95% Band Coverage", (100 * s.coverage95).toFixed(1) + "%");
  renderFtChart(ft);
  $("ft-table").innerHTML = !ft.daily.length ? "" :
    `<thead><tr><th>Forecast Day</th><th>Outcome Day</th><th class="num">Stocks</th><th class="num">Rank IC</th><th class="num">Hit Rate</th><th class="num">Top − Bottom</th><th class="num">SPY 5d</th><th class="num">80% Cov.</th></tr></thead><tbody>` +
    ft.daily.slice().reverse().map((d) => `<tr><td>${fmtDate(d.date)}</td><td>${fmtDate(d.outcome_date)}</td><td class="num">${d.n}</td>` +
      `<td class="num ${cls(d.rank_ic)}">${num(d.rank_ic, 3)}</td><td class="num">${(100 * d.hit_rate).toFixed(0)}%</td>` +
      `<td class="num ${cls(d.long_short_bp)}">${d.long_short_bp.toFixed(0)} bp</td><td class="num">${pct(d.spy_5d)}</td>` +
      `<td class="num">${(100 * d.coverage80).toFixed(0)}%</td></tr>`).join("") + "</tbody>";
}

function renderTestReference() {
  const t = state.status && state.status.test;
  if (!t) { $("test-ref").innerHTML = `<p class="muted small">No test results.</p>`; return; }
  const years = t.years.map((y, i) => `${y.replace("wf_", "")}: ${num(t.rank_ic_by_year[i], 3)}`).join(" · ");
  $("test-ref").innerHTML =
    `<p class="small" style="margin-top:0">Walk-forward evaluation ${fmtDate(t.period[0])} to ${fmtDate(t.period[1])}, retrained yearly.</p>` +
    `<div class="tiles">` +
    tileHtml("Rank IC (pooled)", num(t.pooled.rank_IC, 3), years) +
    tileHtml("R² vs Zero Forecast", pct(t.pooled.R2_oos)) +
    tileHtml("Direction Hit Rate", (100 * t.pooled.hit_rate).toFixed(1) + "%") +
    tileHtml("Top − Bottom Decile", t.pooled.long_short_bp.toFixed(1) + " bp", "per 5 trading days") + `</div>`;
}

// ------------------------------------------------------------------ $1,000,000 AI Paper-Trading Fund
async function loadPaperFund() {
  const stEl = $("fund-status");
  if (!state.fundData && stEl) stEl.textContent = "Loading $1,000,000 paper fund ledger…";
  try {
    const d = await api("/fund");
    state.fundData = d;
    renderPaperFund(d);
    if (stEl) stEl.textContent = d.last_rebalance_at
      ? `Last AI rebalance ${fmtStamp(d.last_rebalance_at)} · Marked to market through ${fmtDate(d.as_of)}.`
      : `Initialized at $1,000,000 cash on ${fmtDate(d.inception_date)}. Click "Run AI Rebalance" to deploy capital with DeepSeek.`;
  } catch (err) {
    showError(stEl, err);
  }
}

function renderPaperFund(d) {
  const s = d.summary || {}, cfg = d.config || {}, mgr = d.manager || {};
  $("fund-meta").textContent = `· Inception ${fmtDate(d.inception_date)} · Mark ${fmtDate(d.as_of)}`;
  const pill = $("fund-mgr-pill");
  pill.className = `pill ${mgr.ready ? "up-bg" : "warn-bg"}`;
  pill.textContent = mgr.ready ? `${titleCase(mgr.provider)} · ${mgr.model}` : `${titleCase(mgr.provider || "LLM")} not configured`;
  pill.title = mgr.env_hint || "";
  $("fund-cash-floor").textContent = `Regime Cash Floor: ${pctUnsigned(cfg.regime_cash_floor, 0)} (${titleCase(d.market_regime?.regime || "normal")})`;

  $("fund-tiles").innerHTML =
    tileHtml("Total Equity", `<span class="mono">${money(s.equity, 2)}</span>`, `P&L <span class="mono ${cls(s.total_pnl)}">${s.total_pnl >= 0 ? "+" : "-"}${money(Math.abs(s.total_pnl), 2)}</span>`) +
    tileHtml("Total Return", `<span class="mono ${cls(s.total_return)}">${pct(s.total_return)}</span>`, `SPY ${pct(s.spy_return)} · HRP ${pct(s.hrp_return)}`) +
    tileHtml("Alpha vs. SPY", `<span class="mono ${cls(s.alpha_vs_spy)}">${pct(s.alpha_vs_spy)}</span>`, `vs. HRP <span class="mono ${cls(s.alpha_vs_hrp)}">${pct(s.alpha_vs_hrp)}</span>`) +
    tileHtml("Cash / Invested", `<span class="mono">${pctUnsigned(s.cash_pct, 1)}</span>`, `${money(s.cash, 0)} cash · ${s.n_positions} stocks`) +
    tileHtml("Unrealized P&L", `<span class="mono ${cls(s.unrealized_pnl)}">${s.unrealized_pnl >= 0 ? "+" : "-"}${money(Math.abs(s.unrealized_pnl), 0)}</span>`, `Realized ${s.realized_pnl >= 0 ? "+" : "-"}${money(Math.abs(s.realized_pnl), 0)}`) +
    tileHtml("Sharpe / Max DD", `<span class="mono">${s.sharpe != null ? num(s.sharpe, 2) : "–"}</span>`, `Max DD ${pct(s.max_drawdown, 2)}`) +
    tileHtml("Commissions Paid", `<span class="mono">${money(s.total_commission, 2)}</span>`, `${cfg.cost_bps} bps one-way`) +
    tileHtml("Rebalances / Trades", `<span class="mono">${s.n_decisions} / ${s.n_trades}</span>`, "logged in store");

  renderFundCharts(d);

  const holds = d.holdings || [];
  $("fund-hold-count").textContent = `(${holds.length} open)`;
  $("fund-holdings").innerHTML = !holds.length
    ? `<tbody><tr><td class="muted">100% cash ($1,000,000). Click <b>Run AI Rebalance</b> above to let DeepSeek construct the initial portfolio.</td></tr></tbody>`
    : `<thead><tr><th>Ticker</th><th>Sector</th><th class="num">Shares</th><th class="num">Avg Cost</th><th class="num">Last</th><th class="num">Value</th><th class="num">Weight</th><th class="num">Unreal. P&amp;L</th><th class="num">ATR Stop</th><th class="num">Rank</th><th>AI Thesis</th></tr></thead><tbody>` +
      holds.map((h) => `<tr class="clickable" data-t="${esc(h.ticker)}">` +
        `<td><b class="mono">${esc(h.ticker)}</b> <span class="tag">${esc(h.conviction)}</span></td>` +
        `<td class="muted">${esc(h.sector)}</td>` +
        `<td class="num mono">${Number(h.shares).toLocaleString("en-US")}</td>` +
        `<td class="num mono">${money(h.avg_cost, 2)}</td>` +
        `<td class="num mono">${money(h.last_price, 2)}</td>` +
        `<td class="num mono">${money(h.market_value, 0)}</td>` +
        `<td class="num mono">${pctUnsigned(h.weight, 1)}</td>` +
        `<td class="num mono ${cls(h.unrealized_pnl)}">${h.unrealized_pnl >= 0 ? "+" : "-"}${money(Math.abs(h.unrealized_pnl), 0)} (${pct(h.unrealized_pct, 1)})</td>` +
        `<td class="num mono">${money(h.stop_loss, 2)}${isNum(h.stop_buffer_pct) ? ` <span class="muted">(${pctUnsigned(h.stop_buffer_pct, 1)})</span>` : ""}</td>` +
        `<td class="num mono">${h.model_rank != null ? "#" + h.model_rank : "–"}</td>` +
        `<td class="thesis-cell">${esc(h.thesis || "")}</td></tr>`).join("") + `</tbody>`;

  const decs = d.decisions || [];
  $("fund-decisions").innerHTML = !decs.length
    ? `<div class="empty-state">No AI rebalance decisions recorded yet.</div>`
    : decs.map((dec) => {
      const gr = (dec.guardrail_adjustments || []).map((g) => `<li>${esc(g)}</li>`).join("");
      return `<div class="fund-dec">` +
        `<div class="fund-dec-head"><b class="mono">${esc(fmtDate(dec.date))}</b>` +
        `<span class="pill neutral">${esc(dec.provider)} · ${esc(dec.model)}</span>` +
        `<span class="mono small muted">${dec.n_trades} trades · turnover ${pctUnsigned(dec.turnover_pct, 1)} · cash ${pctUnsigned(dec.cash_pct_after, 1)}</span></div>` +
        (dec.instruction ? `<p class="small muted"><b>Directive:</b> ${esc(dec.instruction)}</p>` : "") +
        (dec.market_view ? `<p><b>Market View:</b> ${esc(dec.market_view)}</p>` : "") +
        (dec.risk_notes ? `<p class="muted"><b>Risk Notes:</b> ${esc(dec.risk_notes)}</p>` : "") +
        (gr ? `<ul class="fund-guardrails">${gr}</ul>` : "") + `</div>`;
    }).join("");

  const trades = d.trades || [];
  $("fund-trades").innerHTML = !trades.length
    ? `<tbody><tr><td class="muted">No executed trades yet.</td></tr></tbody>`
    : `<thead><tr><th>Date</th><th>Ticker</th><th>Side</th><th class="num">Shares</th><th class="num">Price</th><th class="num">Notional</th><th class="num">Cost</th><th class="num">Realized</th></tr></thead><tbody>` +
      trades.map((t) => {
        const sc = t.side === "BUY" ? "side-buy" : (t.side === "STOP_LOSS" || t.side === "TRAIL_STOP") ? "side-stop" : "side-sell";
        return `<tr><td class="mono">${esc(fmtShort(t.date))}</td><td><b class="mono">${esc(t.ticker)}</b></td>` +
          `<td><span class="pill ${sc}">${esc(t.side)}</span></td>` +
          `<td class="num mono">${Number(t.shares).toLocaleString("en-US")}</td>` +
          `<td class="num mono">${money(t.price, 2)}</td>` +
          `<td class="num mono">${money(t.notional_usd, 0)}</td>` +
          `<td class="num mono muted">${money(t.commission_usd, 2)}</td>` +
          `<td class="num mono ${cls(t.realized_pnl_usd)}">${t.realized_pnl_usd ? (t.realized_pnl_usd > 0 ? "+" : "-") + money(Math.abs(t.realized_pnl_usd), 0) : "–"}</td></tr>`;
      }).join("") + `</tbody>`;
}

function renderFundCharts(d) {
  const navEl = $("fund-nav-chart"), allocEl = $("fund-alloc-chart");
  if (!isShown(navEl)) return;
  const p = palette();
  const nav = d.nav_curve || [];
  const c1 = chartInstance("fundNav", navEl);
  c1.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 } },
    grid: { left: 10, right: 16, top: 30, bottom: 8, containLabel: true },
    xAxis: { type: "category", data: nav.map((r) => r.date), axisLabel: axisLabel(p), axisLine: { lineStyle: { color: p.lineStrong } }, axisTick: { show: false } },
    yAxis: { type: "value", scale: true, axisLabel: axisLabel(p, { formatter: (v) => usd(v) }), splitLine: { lineStyle: { color: p.line } } },
    tooltip: { ...tooltipBase(p), trigger: "axis", valueFormatter: (v) => money(v, 2) },
    series: [
      { name: "AI Paper Fund ($1M)", type: "line", data: nav.map((r) => r.equity), showSymbol: nav.length <= 5, symbolSize: 6, lineStyle: { width: 2.6, color: p.accent }, itemStyle: { color: p.accent } },
      { name: "SPY Benchmark", type: "line", data: nav.map((r) => r.spy_nav), showSymbol: nav.length <= 5, symbolSize: 5, lineStyle: { width: 1.8, type: "dashed", color: p.muted }, itemStyle: { color: p.muted } },
      { name: "Pure-Quant HRP", type: "line", data: nav.map((r) => r.hrp_nav), showSymbol: nav.length <= 5, symbolSize: 5, lineStyle: { width: 1.8, color: p.up }, itemStyle: { color: p.up } },
    ],
  }, true);

  if (!isShown(allocEl)) return;
  const secs = (d.sectors || []).filter((s) => s.weight > 0.001);
  const c2 = chartInstance("fundAlloc", allocEl);
  const cols = [p.accent, p.up, p.warn, p.ma60, "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#64748b"];
  c2.setOption({
    animation: false,
    textStyle: { fontFamily: SANS },
    tooltip: { ...tooltipBase(p), trigger: "item", formatter: (it) => `<b>${esc(it.name)}</b>: ${pctUnsigned(it.value, 1)}` },
    series: [{
      type: "pie", radius: ["44%", "74%"], center: ["50%", "52%"],
      label: { color: p.text, fontSize: 11, formatter: (it) => `${it.name}\n${(100 * it.value).toFixed(1)}%` },
      labelLine: { lineStyle: { color: p.lineStrong } },
      data: secs.map((s, i) => ({
        name: s.sector, value: s.weight,
        itemStyle: { color: s.sector === "Cash Reserve" ? p.neutral : cols[i % cols.length] },
      })),
    }],
  }, true);
}

$("fund-holdings").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.clickable");
  if (tr) openInWorkspace(tr.dataset.t);
});
$("fund-mtm-btn").addEventListener("click", async () => {
  const btn = $("fund-mtm-btn"); btn.disabled = true;
  try {
    const d = await api("/fund/mark-to-market", { method: "POST" });
    state.fundData = d; renderPaperFund(d);
    $("fund-status").textContent = `Marked to market through ${fmtDate(d.as_of)} (ATR stop-losses verified).`;
  } catch (err) { showError($("fund-status"), err); }
  finally { btn.disabled = false; }
});
$("fund-rebalance-btn").addEventListener("click", async () => {
  const btn = $("fund-rebalance-btn"); btn.disabled = true;
  const tier = $("fund-tier").value;
  const instruction = $("fund-instruction").value.trim();
  $("fund-status").textContent = `Consulting DeepSeek (${tier} tier) over 99-stock forecasts, Risk Firewall, XBRL & live news… (15–45s)`;
  try {
    const res = await api("/fund/rebalance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction: instruction || null, tier, refresh_news: true }),
    });
    state.fundData = res.dashboard;
    renderPaperFund(res.dashboard);
    const grN = (res.decision?.guardrail_adjustments || []).length;
    $("fund-status").textContent = `Rebalance executed (${res.decision.model}): ${res.trades.length} orders filled at 10 bps cost, turnover ${pctUnsigned(res.decision.turnover_pct, 1)}` +
      (grN ? ` (${grN} risk guardrail adjustment${grN === 1 ? "" : "s"} applied).` : ".");
  } catch (err) { showError($("fund-status"), err); }
  finally { btn.disabled = false; }
});
$("fund-reset-btn").addEventListener("click", async () => {
  if (!confirm("Reset the AI Paper-Trading Fund back to $1,000,000 cash and clear its NAV/trade history?")) return;
  const btn = $("fund-reset-btn"); btn.disabled = true;
  try {
    const d = await api("/fund/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm: true, initial_capital: 1000000 }),
    });
    state.fundData = d; renderPaperFund(d);
    $("fund-status").textContent = "Fund reset to $1,000,000 cash.";
  } catch (err) { showError($("fund-status"), err); }
  finally { btn.disabled = false; }
});

// ------------------------------------------------------------------ methodology / about
function renderAbout() {
  const s = state.status, m = s.model;
  $("about").innerHTML = `
    <h2>System Architecture &amp; Quantitative Design</h2>
    <p>AlphaPulse AI forecasts 5-trading-day returns across 99 S&amp;P 500 sector leaders (9 largest companies across all 11 GICS sectors), separates market-wide drift from pure cross-sectional stock alpha, constructs risk-budgeted portfolios, and runs a LangGraph multi-agent research &amp; risk committee grounded in point-in-time SEC EDGAR filings, XBRL CompanyFacts, and live news.</p>
    <h2>1. Multi-Factor Model (version ${m ? (m.version || 1) : "–"})</h2>
    <p>${!m ? "Model loading." : (m.version || 1) >= 3
      ? `Active production model: <code>${esc(m.candidate || m.model)}</code> (${m.n_inputs} point-in-time inputs: 24 price/volume/LM-tone factors + 8 DSL factors discovered by the Factor Research Agent + Barra-neutralized PEAD, revenue surprise, FCF yield &amp; industry-relative reversal factors), trained on ${fmtDate(m.trained_on[0])} to ${fmtDate(m.trained_on[1])} using cross-sectionally demeaned excess returns.`
      : `Active production model: <code>${esc(m.candidate || m.model)}</code>, a Ridge regression on ${m.n_inputs} point-in-time inputs (24 price/volume/LM-tone factors + 8 formula factors discovered by the Factor Research Agent), chosen by the Model Selection Agent's fixed cross-validation rule and trained on ${fmtDate(m.trained_on[0])} to ${fmtDate(m.trained_on[1])}. Its walk-forward test Rank IC (2024 to Nov 2026) is ${s.test?.pooled?.rank_IC != null ? s.test.pooled.rank_IC.toFixed(4) : "–"}; later versions with more factors scored higher in cross-validation but not on the test period, so this simpler model is served.`}</p>
    <p>Calibrated 80% and 95% uncertainty fans scale 60-day volatility by out-of-fold residual quantiles (empirical test coverage: ${m?.band?.test_coverage ? (100 * m.band.test_coverage["80"]).toFixed(1) + "% / " + (100 * m.band.test_coverage["95"]).toFixed(1) + "%" : "–"}).</p>
    <h2>2. Point-in-Time Hybrid FinRAG, Live News &amp; SEC XBRL</h2>
    <p>Combines dense embeddings (<code>BAAI/bge-small-en-v1.5</code>) and BM25 via Reciprocal Rank Fusion over 10-K/10-Q sections and company news, augmented by 15-minute on-demand single-ticker news refresh and deterministic SEC XBRL financial verification.</p>
    <h2>3. Dual-Layer Risk Firewall &amp; Portfolio Construction</h2>
    <p>Combines a quantitative risk firewall (historical 5d VaR95/CVaR95, 20d/60d volatility spike circuit breaker, ATR stop-loss, earnings blackout &amp; 8-K halt rules) with Hierarchical Risk Parity (HRP) and Ledoit-Wolf Mean-Variance portfolio optimization, plus net-of-cost walk-forward simulation.</p>
    <p class="muted small">${esc(s.disclaimer)}</p>`;
}

// ------------------------------------------------------------------ start
async function init() {
  renderPipeline([], {});
  updateSizingNote();
  const quotesReady = loadQuotes();
  try {
    state.status = await api("/status");
    if (!state.status.regime) state.status.regime = await api("/regime").catch(() => null);
    renderStatus();
    renderAbout();
  } catch (err) {
    $("status").querySelector(".dot").className = "dot err";
    $("status").querySelector(".status-text").textContent = "Back end offline";
    $("status").title = "Back end not reachable: " + err.message;
    $("hero-id").innerHTML = `<span class="error small">Back end not reachable: ${esc(err.message)}</span>`;
    return;
  }
  try {
    state.universe = await api("/universe?scope=sp500");
  } catch (err) {
    showError($("stock-list"), err);
    return;
  }
  try { setForecasts(await api("/forecasts")); } catch { setForecasts(null); }
  const sectors = [...new Set(state.universe.map((u) => u.sector))].sort();
  $("sector-filter").innerHTML += sectors.map((s) => `<option>${esc(s)}</option>`).join("");
  const fromHash = location.hash.slice(1).toUpperCase();
  const first = state.universe.find((u) => u.ticker === fromHash) ||
    (state.forecasts ? state.universe.find((u) => u.ticker === state.forecasts.forecasts[0].ticker) : state.universe[0]);
  renderStockList();
  await quotesReady;
  selectStock(first.ticker);
}
init();
