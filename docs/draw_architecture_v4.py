r"""Generate the current AlphaPulse AI diagrams (Phases 1-10). Same style and helpers as draw_architecture_v3.py.

Run:
  D:\DataMining\.venv\Scripts\python.exe docs\draw_architecture_v4.py

Outputs (docs/):
  - figure1_research_pipeline_v4.png / .pdf      data -> factors -> models -> events -> forward shadow -> review
  - figure2_system_architecture_v4.png / .pdf    services, modules, storage and scheduled jobs

The v3 figures stay as the detailed view of the Phase 3 factor platform.
"""
from __future__ import annotations

from matplotlib.patches import FancyBboxPatch

from draw_architecture_v3 import (
    INK, OUT, SUB, arrow, box, box_h, canvas, group, label, legend, path, save, titles,
)

GREEN, ORANGE, RED, BLUE, TEAL, PURPLE = "#2e8b57", "#c9711a", "#c0392b", "#1d4ed8", "#0f766e", "#6b4fbb"


def bar(ax, x, y, w, h, title, line, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="#f4f6f8", ec=edge, lw=1.5))
    ax.text(x + w / 2, y + h - 2.5, title, ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + 2.4, line, ha="center", va="center", fontsize=8.6, color=SUB, parse_math=False)


def figure1_research_pipeline():
    b2, gap = box_h(2), 3.6
    legend_y, uy, uh = 3.6, 7.6, 8.0
    vy = uy + uh + 4.6                                   # review band
    vh = 2.4 + b2 + 4.8
    fy = vy + vh + 5.0                                   # forward band
    fh = 2.4 + b2 + 4.8
    gy = fy + fh + 6.4                                   # three research columns
    ys = [gy + 2.6 + (4 - i) * (b2 + gap) for i in range(5)]
    gtop = ys[0] + b2 + 4.8
    sy0 = gtop + 5.4                                     # inputs
    sh = 2.2 + b2 + 4.8
    W, H = 194, sy0 + sh + 9.0

    fig, ax = canvas(W, H, 19.4)
    titles(ax, W, H, "Figure 1. AlphaPulse AI Research Pipeline (Phases 2–10)",
           "Point-in-time data → factor mining → model and turnover selection → event test → frozen forward shadow → review")

    group(ax, 2.5, sy0, W - 5, sh, "Phase 2 · Point-in-Time Inputs", "pit_data/")
    sw = 43.5
    sx = [5.0 + i * (sw + 3.33) for i in range(4)]
    for x, (t, s, k) in zip(sx, [
        ("Prices, Market Cap & Universe", ["Dynamic S&P 500 · splits and dividends counted once", "Share counts verified, else left missing"], "pit"),
        ("SEC Filings & XBRL", ["883k facts with every revision kept", "Usable from disclosure time + NYSE calendar"], "data"),
        ("Macro Vintages & News", ["ALFRED vintages · high-vol / bear regimes", "News only since Aug 2026"], "rag"),
        ("Time Split", ["Mining 2011–21 · Dev 2022–23", "Retrospective 2024–26 · Forward after Dec 14"], "risk"),
    ]):
        box(ax, x, sy0 + 2.2, sw, b2, t, s, k)

    cw, cg = 59.0, 6.0
    cx = [2.5 + i * (cw + cg) for i in range(3)]
    cols = [
        ("Phase 3 · Factor Platform", "factor_platform/", GREEN, [
            ("Factor Library", ["Safe DSL with unit checks · 635 factors", "Base set (Base32) · Alpha158/360 · AI-mined"], "mining"),
            ("Factor Evaluation", ["Rank IC, deciles, turnover, neutralization", "Newey-West · bootstrap · FDR"], "model"),
            ("Multi-Objective Mining", ["NSGA-II Pareto search · UCB1 scheduling", "Deterministic, or DeepSeek proposals"], "agent"),
            ("Phase 3C Robustness", ["30 random seeds · 5 independent DeepSeek seeds", "Historical gain; forward value still unproven"], "risk"),
            ("Frozen Factor Sets", ["Base32", "Base32 + DeepSeek Pareto (5 groups of 8)"], "pit"),
        ]),
        ("Phase 4 · Model & Turnover", "factor_platform/ · qlib_engine/", BLUE, [
            ("Low-Turnover Rank Buffer (frozen)", ["Top 12 · buy rank ≤10 · hold ≤30 · max 2 drops", "Base32 turnover 3428% → 978% a year"], "action"),
            ("Walk-Forward Training", ["Expanding annual refits · 5-day purge gap", "Settings chosen on 2022–23 only"], "model"),
            ("Model Comparison", ["Ridge · LightGBM · Ranker · Ensemble", "Each with both frozen factor sets"], "model"),
            ("Native Qlib Backtest", ["Signal at close → fill at next open", "10 bp fee + 5 bp slippage · 5 start dates"], "qlib"),
            ("Best Retrospective Arm", ["Ensemble + DeepSeek: median net CAGR +24.5%", "Range over 5 start dates: +6.1% to +28.1%"], "action"),
        ]),
        ("Phase 5 · Earnings & News Events", "event_features · news_events", PURPLE, [
            ("Availability & Revision Audit", ["Later of stored date and SEC acceptance session", "Restatements apply only from their own date"], "pit"),
            ("News Event Study", ["132 earnings events matched to SEC filings", "99 stocks, 4 months: too short for a backtest"], "rag"),
            ("Earnings Event Features", ["Earnings YoY · revenue acceleration · cash flow", "No consensus data, so no surprise vs estimates"], "data"),
            ("Paired Qlib Test", ["Base32 vs Base32 + earnings, same Ridge", "Same samples, trading rule, costs, 5 start dates"], "qlib"),
            ("Result: Not Promoted", ["Median change in net CAGR: −2.1 pp (2022–23),", "−1.7 pp (2024–26) · Base32 stays unchanged"], "agent"),
        ]),
    ]
    for x, (t, note, accent, steps) in zip(cx, cols):
        group(ax, x, gy, cw, gtop - gy, t, note, accent=accent)
        arrow(ax, (x + cw / 2, sy0), (x + cw / 2, gtop))
        for i, (bt, s, k) in enumerate(steps):
            box(ax, x + 2, ys[i], cw - 4, b2, bt, s, k)
            if i:
                arrow(ax, (x + cw / 2, ys[i - 1]), (x + cw / 2, ys[i] + b2))
    # the frozen factor sets feed the model comparison; the frozen rule feeds the paired event test
    xg = cx[0] + cw + cg / 2
    path(ax, [cx[0] + cw - 2, xg, xg, cx[1] + 2], [ys[4] + b2 / 2, ys[4] + b2 / 2, ys[1] + b2 / 2, ys[1] + b2 / 2], color=GREEN)
    xg = cx[1] + cw + cg / 2
    path(ax, [cx[1] + cw - 2, xg, xg, cx[2] + 2], [ys[0] + b2 / 2, ys[0] + b2 / 2, ys[3] + b2 / 2, ys[3] + b2 / 2], color=BLUE)

    fx, fw = 11.0, W - 22.0
    group(ax, fx, fy, fw, fh, "Frozen Forward Shadow · runs daily", "Windows task AlphaPulse_ForwardShadow_Daily · no retraining · no LLM calls", accent=TEAL)
    bw = 31.2
    bg = (fw - 4 - 5 * bw) / 4
    bx = [fx + 2 + i * (bw + bg) for i in range(5)]
    for i, (t, s, k) in enumerate([
        ("3 Frozen Strategies", ["Base32 · Base32 + DeepSeek", "Ensemble + DeepSeek"], "action"),
        ("Append Closed Bars", ["Closed NYSE sessions only", "Skips if coverage < 95%"], "pit"),
        ("Frozen Inference", ["Model hashes verified", "Predict only, never refit"], "model"),
        ("Pre-Open Lock", ["Orders saved before 09:30 ET", "Otherwise marked as replay"], "risk"),
        ("Forward Ledger", ["Append-only · 3 paired controls", "First 5-day result: ~Dec 24"], "qlib"),
    ]):
        box(ax, bx[i], fy + 2.4, bw, b2, t, s, k)
        if i:
            arrow(ax, (bx[i - 1] + bw, fy + 2.4 + b2 / 2), (bx[i], fy + 2.4 + b2 / 2))
    mid = cx[1] + cw / 2
    arrow(ax, (mid, gy), (mid, fy + fh), color=TEAL)
    label(ax, mid, (gy + fy + fh) / 2, "freeze 3 strategies")

    group(ax, fx, vy, fw, vh, "Review · what the results mean", "read-only: no order, model or ledger is changed", accent=ORANGE)
    vw = 39.6
    vg = (fw - 4 - 4 * vw) / 3
    for i, (t, s, k) in enumerate([
        ("Return Attribution (P7)", ["Cash · sector · selection · cost, versus SPY", "Reconciled daily and in total"], "qlib"),
        ("Data Quality Notes", ["Problems that touch recorded signals", "Original records are kept"], "risk"),
        ("Quarter Comparison (P6)", ["First and revised SEC figures", "Linked to the original filing"], "data"),
        ("Agent Evaluation (P8)", ["Figures, citations, time leakage, outcome", "12 stored cases · no new LLM calls"], "agent"),
    ]):
        box(ax, fx + 2 + i * (vw + vg), vy + 2.4, vw, b2, t, s, k)
    arrow(ax, (mid, fy), (mid, vy + vh), color=TEAL)

    bar(ax, 2.5, uy, W - 5, uh, "Research Workbench (web UI): Data Center → Factor Lab → Checked backtests → Forward strategies",
        "The Research Trail links a data snapshot to its factors, experiments and conclusions. The live model is never replaced automatically.", BLUE)
    for x in (6.5, W - 6.5):
        arrow(ax, (x, gy), (x, uy + uh))
    arrow(ax, (mid, vy), (mid, uy + uh))

    legend(ax, 12, legend_y, [("PIT data", "pit"), ("Factors", "mining"), ("Models", "model"),
                              ("Qlib", "qlib"), ("Portfolio / strategy", "action"), ("Controls", "risk")], 30.0)
    save(fig, "figure1_research_pipeline_v4")


def figure2_system_architecture():
    b2, b3 = box_h(2), box_h(3)
    jy = 2.5                                             # scheduled jobs
    jh = 2.2 + b2 + 4.8
    dy = jy + jh + 4.4                                   # storage
    dh = 2.2 + b3 + 4.8
    ay = dy + dh + 6.4                                   # api / qlib-engine
    r3 = ay + 2.4
    r2 = r3 + b3 + 3.8
    r1 = r2 + b3 + 3.8
    atop = r1 + b2 + 4.8
    fy = atop + 5.6                                      # frontend
    ftop = fy + 2.4 + b2 + 4.8
    ty = ftop + 4.6
    W, H = 202, ty + b2 + 9.0

    fig, ax = canvas(W, H, 20.2)
    titles(ax, W, H, "Figure 2. AlphaPulse AI System Architecture (Phases 1–10)",
           "Web terminal · FastAPI back end · isolated Qlib engine · PIT lakehouse · daily forward shadow")

    box(ax, 3, ty, 56, b2, "Docker Compose (6 Services)",
        ["frontend · api · qlib-engine · mongo · rag-init · updater", "Can also run on the host with .venv and .venv-qlib"], "infra")
    box(ax, 70, ty, 62, b2, "Browser · Web App", ["http://localhost:8000", "API docs at /docs"], "infra")
    box(ax, 143, ty, 56, b2, "External APIs", ["Tiingo · yfinance · SEC EDGAR · ALFRED · OpenFIGI", "Finnhub · DeepSeek (budget-capped)"], "infra")

    group(ax, 3, fy, W - 6, ftop - fy, "Container 1: frontend", "Nginx :8000 · ECharts · proxies /api/* and SSE")
    tw, tg = 36.4, 2.5
    for i, (t, s, k) in enumerate([
        ("Overview · Workspace", ["Strategies · alerts · tasks", "Forecasts · agent analysis"], "agent"),
        ("Factor Lab", ["Library · tearsheets · mining", "Shows where a factor is used"], "mining"),
        ("Data Center", ["Coverage · data quality", "Snapshots and results built on them"], "pit"),
        ("Research Lab", ["Checked backtests · robust settings", "Studies · attribution · control group"], "qlib"),
        ("Portfolio · Fund · Map · Forward", ["HRP/MVO · $1M paper fund", "Market map · live forecast log"], "risk"),
    ]):
        box(ax, 6 + i * (tw + tg), fy + 2.4, tw, b2, t, s, k)
    arrow(ax, (101, ty), (101, ftop), both=True)
    path(ax, [31, 31], [ty, ftop], dashed=True)
    label(ax, 31, (ty + ftop) / 2, "orchestrates")

    group(ax, 3, ay, 120, atop - ay, "Container 2: api", "FastAPI · Python 3.12 · .venv · ops/: tasks, memory admission, alerts")
    kw, kg = 26.8, 2.2
    kx = [6 + i * (kw + kg) for i in range(4)]
    kc = [x + kw / 2 for x in kx]
    rows = [
        (r1, b2, [
            ("Forecast, RAG & Fund API", ["/api/forecast* · /ask", "/analyze/* (SSE) · /fund/*"], "agent"),
            ("Factor Lab API", ["/api/factors/library · /custom", "/mining/* · /handoff-qlib"], "mining"),
            ("Data Center API", ["/api/data/overview · /quality", "/universes · /security"], "pit"),
            ("Research API", ["/api/research/experiments*", "/robust · /compare · /jobs"], "qlib"),
        ]),
        (r2, b3, [
            ("Agents, RAG & Fund", ["LangGraph committee", "BM25 + embeddings · XBRL check", "Stage evaluation · paper fund"], "rag"),
            ("Factor Platform (P3)", ["Safe DSL · 635 factors", "Evaluation · Pareto mining", "Robustness · lifecycle"], "mining"),
            ("PIT Store (P2)", ["store · catalog · quality", "market_cap (verified counts)", "NYSE calendar · snapshots"], "pit"),
            ("Qlib Client", ["research_client.py", "qlib_bridge.py", "Experiments and factor signals"], "qlib"),
        ]),
        (r3, b3, [
            ("Live Forecast Model", ["models/final_model.joblib", "Serves the online forecasts", "Never replaced by research"], "model"),
            ("Models & Events (P4–P5)", ["phase4_models", "phase4_frozen_inference", "event_features · event study"], "model"),
            ("Ingestion (P2–P7)", ["Price, SEC, macro, news", "sync_forward_bars (write lock)", "spy_holdings (SEC N-PORT)"], "pit"),
            ("Saved Results API (P4–P10)", ["/trail · /return-attribution", "/agent-evaluation · /forward", "/earnings-compare · P4–P5"], "qlib"),
        ]),
    ]
    for y, h, items in rows:
        for x, (t, s, k) in zip(kx, items):
            box(ax, x, y, kw, h, t, s, k)
    for c in kc[:3]:
        arrow(ax, (c, r1), (c, r2 + b3), both=True)
        arrow(ax, (c, r2), (c, r3 + b3), both=True)
    arrow(ax, (kc[3], r1), (kc[3], r2 + b3), both=True)
    arrow(ax, (63, fy), (63, atop), both=True)
    label(ax, 63, (fy + atop) / 2, "HTTP + SSE")

    qx, qw = 130, 69
    group(ax, qx, ay, qw, atop - ay, "Container 3: qlib-engine", "pyqlib 0.9.7 · :8001 in Docker, :8002 local", accent=BLUE)
    box(ax, qx + 3, r1, qw - 6, b2, "Internal API (qlib_engine/server.py)",
        ["/internal/experiments/run · /robust/run · /jobs", "/internal/data/sync · /status · /benchmarks"], "qlib")
    hw = 29.0
    xl, xr = qx + 3, qx + 37
    box(ax, xl, r2, hw, b3, "Workflow & Recorder", ["Robust settings over periods", "qlib.workflow + MLflow", "Input hashes, future-data check"], "qlib")
    box(ax, xr, r2, hw, b3, "Data & Signals", ["Lakehouse → Qlib binaries", "Reads data/lake (read-only)", "Dynamic PIT universes"], "pit")
    box(ax, xl, r3, hw, b3, "Phase 4–7 Studies (CLI)", ["Turnover · models · events", "Forward shadow engine", "Attribution · reconciliation"], "action")
    box(ax, xr, r3, hw, b3, "Backtest & Strategies", ["Next-open fill · 10 + 5 bp costs", "TopK · HRP · MVO · rank buffer", "10% stock / 30% sector caps"], "qlib")
    for x in (xl + hw / 2, xr + hw / 2):
        arrow(ax, (x, r1), (x, r2 + b3), both=True)
    arrow(ax, (xr + hw / 2, r2), (xr + hw / 2, r3 + b3))
    arrow(ax, (xl + hw / 2, r3 + b3), (xl + hw / 2, r2))
    arrow(ax, (xr, r3 + b3 / 2), (xl + hw, r3 + b3 / 2), both=True)
    path(ax, [kx[3] + kw, 126.5, 126.5, xl], [r2 + b3 / 2, r2 + b3 / 2, r1 + b2 / 2, r1 + b2 / 2], color=BLUE)
    label(ax, 126.5, (r2 + b3 / 2 + r1 + b2 / 2) / 2, "HTTP")

    by = dy + 2.2
    group(ax, 3, dy, 30.4, dh, "Containers 4–5: mongo")
    box(ax, 5.2, by, 26, b3, "MongoDB Atlas Local", ["Live prices, forecasts, fund", "RAG vector + BM25 index", "Loaded once by rag-init"], "data")
    group(ax, 35.4, dy, 55.6, dh, "PIT + Factor Lakehouse", "data/lake/", accent=TEAL)
    box(ax, 37.4, by, 25, b3, "Features", ["Factor registry and values", "Model signals", "Earnings event versions (P5)"], "mining")
    box(ax, 64.4, by, 24.6, b3, "Cleaned PIT Tables", ["Parquet tables · DuckDB", "Market cap v2, v1 for frozen", "Hashed snapshots"], "pit")
    group(ax, 93, dy, 30, dh, "Reports", accent=BLUE)
    box(ax, 95, by, 26, b3, "data/qlib/", ["phase4_* to phase7_* reports", "forward_shadow/ · forward_control/", "3 frozen model bundles"], "action")
    group(ax, qx, dy, qw, dh, "Qlib Storage", "data/qlib/ or volume qlib-data", accent=BLUE)
    box(ax, xl, by, hw, b3, "Experiment Store", ["mlflow.db · mlruns/", "NAV, positions, trades", "Config of each run"], "qlib")
    box(ax, xr, by, hw, b3, "us_data", ["Qlib REG_US binaries", "PIT universe files", "Manifest hash"], "data")

    arrow(ax, (28, r3), (28, by + b3), both=True)
    arrow(ax, (58.5, r3), (58.5, by + b3), both=True, color=TEAL)
    arrow(ax, (kc[2], r3), (kc[2], by + b3), both=True, color=TEAL)
    arrow(ax, (kc[3], by + b3), (kc[3], r3), color=BLUE)
    ym = (ay + dy + dh) / 2
    path(ax, [xl + 5, xl + 5, 117, 117], [r3, ym, ym, by + b3], color=BLUE)
    label(ax, 127, ym, "reports, ledger")
    arrow(ax, (xl + hw / 2 + 4, r3), (xl + hw / 2 + 4, by + b3), both=True, color=BLUE)
    arrow(ax, (xr + hw / 2, by + b3), (xr + hw / 2, r3), color=BLUE)

    box(ax, 3, jy + 1.2, 72, b2 + 2.4, "Container 6: updater (live_update.py --schedule)",
        ["Daily 18:30 ET, plus hourly and quote refreshes: prices, filings, forecasts, RAG, fund",
         "Then PIT increment and snapshot → Qlib sync → forward shadow hook"], "data")
    box(ax, 79, jy + 1.2, 120, b2 + 2.4, "Host Task: AlphaPulse_ForwardShadow_Daily (Tue–Sat 06:15 Beijing time)",
        ["Append closed bars → 95% coverage check → Qlib sync → frozen inference → pre-open orders → ledger → attribution",
         "3 frozen strategies, then 3 paired controls with complete market cap · no retraining · no LLM calls · safe to rerun"], "action")
    jt = jy + 1.2 + b2 + 2.4
    for x, c in ((18.2, None), (69.5, TEAL), (84, TEAL), (108, BLUE), (xr + hw / 2, BLUE)):
        arrow(ax, (x, jt), (x, by), color=c or "#7b8794")
    save(fig, "figure2_system_architecture_v4")


if __name__ == "__main__":
    figure1_research_pipeline()
    figure2_system_architecture()
    print(f"Generated v4 diagrams in {OUT}")
