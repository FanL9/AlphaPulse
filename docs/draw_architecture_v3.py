r"""Generate upgraded AlphaPulse AI (Phase 3: AI Factor Research Platform + PIT Lakehouse + Qlib) diagrams.

Styled identically to the existing AlphaPulse figures (clean white canvas, pastel fills with
crisp borders, unified grid, zero-crossing orthogonal connectors, Segoe UI typography,
200 DPI PNG + vector PDF).

Outputs (written strictly inside D:\DataMining\docs\, NEVER modifying D:\SWE402_extras):
  - docs/figure1_factor_platform_pipeline.png / .pdf
  - docs/figure2_system_architecture_v3.png / .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
INK, SUB, LINE, GROUP = "#1f2933", "#52606d", "#7b8794", "#9aa5b1"
PALETTE = {
    "data":   ("#e8f1fb", "#2f6fb3"),
    "pit":    ("#e6f4f1", "#0f766e"),
    "mining": ("#eaf6ef", "#2e8b57"),
    "model":  ("#fdf1e3", "#c9711a"),
    "agent":  ("#fdeaea", "#c0392b"),
    "rag":    ("#f1ecfa", "#6b4fbb"),
    "risk":   ("#e6f5f6", "#1f8a99"),
    "action": ("#e9f7ee", "#2f9e5b"),
    "qlib":   ("#e7f2ff", "#1d4ed8"),
    "infra":  ("#eef1f4", "#52606d"),
}
LS = 1.75


def box_h(n_lines: int) -> float:
    return 4.6 + LS * n_lines


def box(ax, x, y, w, h, title, lines, kind, tag=None):
    fill, edge = PALETTE[kind]
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                       fc=fill, ec=edge, lw=1.5, zorder=2)
    )
    n = len(lines)
    block = 2.4 + LS * n
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top - 1.0, title, ha="center", va="center", fontsize=10.3,
            fontweight="bold", color=INK, zorder=3, parse_math=False)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - 3.0 - i * LS, s, ha="center", va="center", fontsize=8.4,
                color=SUB, zorder=3, parse_math=False)
    if tag:
        ax.text(x + w - 0.8, y + h - 0.7, tag, ha="right", va="top", fontsize=7.2,
                color=edge, fontweight="bold", zorder=3, parse_math=False)


def group(ax, x, y, w, h, label_txt, note=None, right=False, accent=None):
    ec = accent or GROUP
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                       fc="none", ec=ec, lw=1.4 if accent else 1.2, ls=(0, (5, 4)), zorder=1)
    )
    ax.text(x + w - 1.6 if right else x + 1.6, y + h - 2.0, label_txt,
            ha="right" if right else "left", va="center", fontsize=11.4,
            fontweight="bold", color=INK, zorder=3)
    if note:
        ax.text(x + w - 1.6 if not right else x + 1.6, y + h - 2.0, note,
                ha="right" if not right else "left", va="center", fontsize=8.4,
                style="italic", color=SUB, zorder=3)


def arrow(ax, p, q, both=False, dashed=False, color=LINE):
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=13,
                        lw=1.4, color=color, shrinkA=0, shrinkB=0, zorder=2,
                        ls=(0, (4, 3)) if dashed else "-")
    )


def path(ax, xs, ys, end_arrow=True, dashed=False, color=LINE):
    ls = (0, (4, 3)) if dashed else "-"
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4, ls=ls, solid_capstyle="butt", zorder=2)
    if end_arrow:
        arrow(ax, (xs[-2], ys[-2]), (xs[-1], ys[-1]), dashed=dashed, color=color)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=1.4, ls=ls, zorder=2)


def label(ax, x, y, s):
    ax.text(x, y, s, ha="center", va="center", fontsize=8.1, color=SUB, zorder=4,
            bbox=dict(fc="white", ec="none", pad=1.2))


def canvas(w, h, inches_w):
    fig = plt.figure(figsize=(inches_w, inches_w * h / w), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def titles(ax, W, H, title, subtitle):
    ax.text(W / 2, H - 2.9, title, ha="center", va="center", fontsize=14.6, fontweight="bold", color=INK)
    ax.text(W / 2, H - 6.0, subtitle, ha="center", va="center", fontsize=9.8, style="italic", color=SUB)


def legend(ax, x, y, items, step):
    for i, (s, kind) in enumerate(items):
        fill, edge = PALETTE[kind]
        xx = x + i * step
        ax.add_patch(FancyBboxPatch((xx, y - 0.95), 2.8, 1.9, boxstyle="round,pad=0,rounding_size=0.5", fc=fill, ec=edge, lw=1.3))
        ax.text(xx + 3.8, y, s, ha="left", va="center", fontsize=9.1, color=INK)


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def figure1_factor_platform_pipeline():
    step_h, gap = box_h(2), 4.4
    legend_y, ey, eh = 4.2, 8.6, 8.8
    gy = ey + eh + 5.0
    ys = [gy + 2.8 + (4 - i) * (step_h + gap) for i in range(5)]
    gtop = ys[0] + step_h + 4.8
    src_y = gtop + 6.0
    sy, sh = src_y + 2.0, box_h(2)
    src_top = sy + sh + 4.5
    W, H = 194, src_top + 9.2

    fig, ax = canvas(W, H, 19.4)
    titles(
        ax, W, H,
        "Figure 1. AlphaPulse AI Phase 3: AI Factor Research Platform & Pareto Multi-Objective Mining Pipeline",
        "PIT Lakehouse Wide Panel (sp500_pit) → Unified 635-Factor Library → Alphalens+ Evaluator → DeepSeek + Pareto 4D Miner → Qlib Verification",
    )

    cw = 41.5
    cx = [5.0, 52.5, 100.0, 147.5]
    centre = [x + cw / 2 for x in cx]

    group(ax, 2.5, src_y, W - 5.0, src_top - src_y, "Phase 2 PIT Lakehouse Inputs & Nested Temporal Isolation Governance (Zero Leakage)")
    sources = [
        ("PIT Wide Panel (sp500_pit)", ["4,263 days × 705 secs · Active mask", "2D PIT GICS sectors · Zero zombie fill"], "pit", "Phase 2"),
        ("Bi-Temporal XBRL & Filings", ["18 TTM/Q concepts · 124k SEC filings", "Coverage-parity gate (blocks core99 bias)"], "data", "Parity"),
        ("ALFRED Macro & Regimes", ["VIXCLS · T10Y2Y · BAMLH0A0HYM2", "Causal high-vol & bear regime masks"], "rag", "Vintages"),
        ("Strict Nested Split Barrier", ["Mining: 2011–21 · Outer: 2022–23", "Retro: 2024–26 · Forward: >2026-12-14"], "risk", "No Leak"),
    ]
    for x, (t, s, k, tag) in zip(cx, sources):
        box(ax, x, sy, cw, sh, t, s, k, tag)

    cols = [
        ("1. Unified Factor Library", "factor_platform/{dsl,registry,builtin}", [
            ("Dimensional Safe AST DSL", ["Unit algebra (blocks high+vix / raw $)", "2D sector_neutral · Active-masked rank"], "mining"),
            ("Core-Gene Deduplication", ["Canonical AST + subtree Jaccard ≤ 0.75", "Core-gene kernel cap ≤ 2 (fixes v5 bug)"], "mining"),
            ("9-Category Library (635)", ["275 active (38 BH-FDR) · 54 AI-mined", "Val · Quality · Event · Regime · Custom"], "pit"),
            ("Qlib Alpha158 & Alpha360", ["Alpha158 (158) precomputed & cached", "Alpha360 (360) lazy on-demand Parquet"], "qlib"),
            ("Snapshot-Linked Cache", ["factor_values/{univ}/{snap}/*.parquet", "Auto invalidation on PIT data refresh"], "data"),
        ]),
        ("2. Alphalens+ Eval Engine", "factor_platform/evaluator.py", [
            ("Multi-Horizon IC & Decay", ["1/5/10/20/60D T+1 open exec returns", "Rank IC · ICIR · 60/252D Rolling IC"], "model"),
            ("Quantiles & Tail Selection", ["10-decile monotonicity · L-S spread", "Top-12/15/20 excess · Crash Tail AUC"], "model"),
            ("Barra Style Neutralization", ["Daily OLS vs 2D GICS + Beta/Size/Vol", "Pre vs Post IC & Top-K Sharpe retention"], "risk"),
            ("Economic Friction & Offsets", ["10bp fee + 5bp slip/side · Turnover", "5 rebalance start-date phase offsets"], "action"),
            ("Statistical & Parity Gates", ["Newey-West HAC · Block Bootstrap CI", "BH-FDR q-values · Core99 bias audit"], "risk"),
        ]),
        ("3. DeepSeek + Pareto Miner", "factor_platform/{multi_obj,agent}", [
            ("6-Objective Space (J1–J6)", ["Default 4D: J2 TopK · J3 Tail · J4 NetSh", "J5 Pool Synergy (+ J1 IC · J6 Regime)"], "agent"),
            ("NSGA-II & Fixed-Bounds HV", ["Non-dominated fronts + crowding dist", "Monotonic 4D HV (0.1189) · Zero weights"], "agent"),
            ("RD-Agent Isolated Memory", ["Success/failure taxonomy · Gene bans", "Strict max_data_date ≤ 2021-12-31"], "rag"),
            ("Fixed UCB1 + AlphaGen Pool", ["UCB family bandit (verified 2.5× split)", "Zero-copy Ridge CV marginal judge"], "mining"),
            ("DeepSeek + Zero-LLM Dual", ["Reasoner + Chat 1-step repair (¥2.40)", "Pause/Resume · Deterministic $0 mode"], "action"),
        ]),
        ("4. Lifecycle, Qlib & Audits", "lifecycle · qlib_bridge · llm_benchmark", [
            ("6-State Lifecycle Monitor", ["Candidate→Evaluating→Validated→", "Monitoring→Degraded→Retired audit"], "risk"),
            ("Continuous Health Alerts", ["Rolling IC decay · Turnover spike", "Corr drift · Stress-regime failure"], "risk"),
            ("6-Way DeepSeek & A–G Suite", ["LLM Pareto vs Single-IC vs Det vs Rand", "45.5% yield · +9.04% Outer · +71.45% +B32"], "action"),
            ("Native Qlib Backtest Bridge", ["One-click Factor Lab → Qlib :8001", "Top-12 ctrl + Top-15/20 hard caps"], "qlib"),
            ("Forward Shadow Isolation", ["Post-2026-12-14 shadow signal ledger", "Live serving model NEVER auto-replaced"], "pit"),
        ]),
    ]

    for x, (glabel, note, steps) in zip(cx, cols):
        accent = "#2e8b57" if "Library" in glabel else ("#c0392b" if "Pareto" in glabel else ("#1d4ed8" if "Qlib" in glabel else "#c9711a"))
        group(ax, x - 2.0, gy, cw + 4.0, gtop - gy, glabel, note, accent=accent)
        for i, (t, s, k) in enumerate(steps):
            box(ax, x, ys[i], cw, step_h, t, s, k)
            if i:
                arrow(ax, (x + cw / 2, ys[i - 1]), (x + cw / 2, ys[i] + step_h))

    for i in range(4):
        arrow(ax, (centre[i], sy), (centre[i], gtop))
    y_mid = ys[2] + step_h / 2
    arrow(ax, (cx[0] + cw + 2.0, y_mid), (cx[1] - 2.0, y_mid), color="#2e8b57")
    arrow(ax, (cx[1] + cw + 2.0, y_mid), (cx[2] - 2.0, y_mid), color="#c0392b")
    arrow(ax, (cx[2] + cw + 2.0, y_mid), (cx[3] - 2.0, y_mid), color="#1d4ed8")

    ax.add_patch(FancyBboxPatch((2.5, ey), W - 5.0, eh, boxstyle="round,pad=0,rounding_size=1.2", fc="#f4f6f8", ec="#2e8b57", lw=1.5))
    ax.text(W / 2, ey + eh - 2.6, "Persistent Factor Lakehouse, Pareto Checkpoints & 6-Way Benchmark Reports (Served to Factor Lab & Research Lab UI)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK)
    ax.text(
        W / 2, ey + 2.6,
        "factor_meta/{factor_registry,evaluations,correlations,lifecycle_events,mining_runs,research_memory}.parquet   ·   "
        "factor_values/{univ}/{snap}/*.parquet   ·   phase3_{experiment,deepseek_comparison}_report.json",
        ha="center", va="center", fontsize=8.4, color=SUB,
    )
    for c in centre:
        arrow(ax, (c, gy), (c, ey + eh))

    legend(ax, 8, legend_y, [
        ("AST DSL / Library", "mining"),
        ("Alphalens+ Eval", "model"),
        ("Pareto AI Miner", "agent"),
        ("PIT Lakehouse", "pit"),
        ("Microsoft Qlib", "qlib"),
        ("Risk / Lifecycle", "risk"),
    ], 30.0)
    save(fig, "figure1_factor_platform_pipeline")


def figure2_system_architecture_v3():
    b2, b3 = box_h(2), box_h(3)
    dy = 4.2
    dh = 2.0 + b3 + 4.8
    ay = dy + dh + 5.2
    ky = ay + 2.4
    bus = ky + b3 + 3.0
    sy, sh = bus + 3.2, b3
    eyy = sy + sh + 4.4
    atop = eyy + b2 + 4.8
    fy = atop + 5.8
    ftop = fy + 2.4 + b2 + 4.8
    ty = ftop + 4.8
    W, H = 202, ty + b2 + 9.2

    fig, ax = canvas(W, H, 20.2)
    titles(
        ax, W, H,
        "Figure 2. AlphaPulse AI v3 Full-Stack Architecture: PIT Lakehouse + AI Factor Platform + Qlib Engine (6 Docker Services)",
        "9-Tab Quantitative Terminal (Workspace · Portfolio · Research Lab · Factor Lab · Data Center · AI Fund) · DuckDB + Parquet · MongoDB · Qlib",
    )

    box(ax, 4, ty, 52, b2, "Docker Compose (6 Services)",
        ["frontend · api · qlib-engine · mongo · rag-init · updater",
         "Shared ./data/lake volume · Zero-LLM default · .env secrets"], "infra")
    box(ax, 68, ty, 62, b2, "User Browser · 9-Tab Quantitative Terminal",
        ["http://localhost:8000  (OpenAPI /docs)",
         "Workspace · Portfolio · Research Lab · Factor Lab (NEW) · Data Center"], "infra")
    box(ax, 142, ty, 56, b2, "Free-First Data Vendors & DeepSeek LLM API",
        ["Tiingo · yfinance · SEC EDGAR · ALFRED · OpenFIGI · fja05680",
         "Finnhub · DeepSeek Reasoner/Chat (budget-capped, 403-guarded)"], "infra")

    # Container 1: frontend (9 tabs)
    group(ax, 3, fy, W - 6, ftop - fy, "Container 1: frontend",
          "Nginx :8000 · 9-Tab Dark/Light Apache ECharts 5.5.1 Terminal · Proxies /api/* & SSE")
    tw, tg = 36.4, 2.5
    tx = [6 + i * (tw + tg) for i in range(5)]
    tabs = [
        ("Workspace & Copilot", ["Watchlist · Forecast fan · XBRL", "LangGraph Debate · Cited .md"], "agent"),
        ("Factor Lab (Phase 3)", ["635-Factor Lib · Tearsheet · Heatmap", "Dimensional DSL · DeepSeek/Pareto"], "mining"),
        ("Research Lab (Qlib)", ["Select PIT Univ · One-Click Handoff", "YAML · Qlib NAV/DD · MLflow"], "qlib"),
        ("Data Center (Phase 2)", ["Coverage 2010–26 · 10-Check DQ", "Snapshots · PIT Time-Travel UI"], "pit"),
        ("Portfolio · Fund · Map", ["HRP/MVO · $1M AI Paper Fund", "Market Map · Forward Test"], "risk"),
    ]
    for x, (t, s, k) in zip(tx, tabs):
        box(ax, x, fy + 2.4, tw, b2, t, s, k)
    arrow(ax, (99, ty), (99, ftop), both=True)
    path(ax, [30, 30], [ty, ftop], dashed=True)
    label(ax, 30, (ty + ftop) / 2, "orchestrates")

    # Container 2: api (left 120)
    api_w = 120
    group(ax, 3, ay, api_w, atop - ay, "Container 2: api (Python 3.12)",
          "FastAPI :8000 · DuckDB 2.0 · statsmodels · factor_platform · pit_data · FinRAG/Agents")
    ew, eg = 26.8, 2.2
    ex = [6 + i * (ew + eg) for i in range(4)]
    endpoints = [
        ("Factor Lab API (NEW)", ["/api/factors/{library,report}", "/custom · /mining/* · /handoff"], "mining"),
        ("Data Center API", ["/api/data/{overview,sources}", "/universes · /quality · /security"], "pit"),
        ("FinRAG & Fund API", ["/api/forecast*, /ask, /fund/*", "/api/analyze/*/stream (SSE)"], "agent"),
        ("Research BFF API", ["/api/research/experiments*", "/status · /compare · /cross-val"], "qlib"),
    ]
    for x, (t, s, k) in zip(ex, endpoints):
        box(ax, x, eyy, ew, b2, t, s, k)

    hx = ex[1] + ew / 2
    arrow(ax, (hx, fy), (hx, eyy + b2), both=True)
    label(ax, hx, (fy + atop) / 2, "HTTP + SSE")

    box(ax, 6, sy, 42, sh, "AI Factor Platform (factor_platform/)",
        ["Dimensional AST DSL · 635-Factor Lib (Alpha158/360)",
         "Alphalens+ Eval (NW-HAC · BH-FDR · Barra · 38 FDR)",
         "DeepSeek + Pareto 4D · Fixed-HV UCB1 · Memory"], "mining")
    box(ax, 51, sy, 39, sh, "PITDataStore & DQ Engine",
        ["pit_data/{store,catalog,quality}.py",
         "Lock-free DuckDB ASOF over Parquet",
         "Coverage Parity · Snapshots · XNYS"], "pit")
    box(ax, 93, sy, 27, sh, "Qlib Bridge & FinRAG",
        ["qlib_bridge.py + research_client",
         "LangGraph Agents · BM25+bge",
         "Isolated Live Serving Model"], "qlib")
    for x in ex:
        arrow(ax, (x + ew / 2, eyy), (x + ew / 2, sy + sh), both=True)

    kw, kg = 26.8, 2.2
    kx = [6 + i * (kw + kg) for i in range(4)]
    tools = [
        ("DeepSeek & Pareto Engine", ["NSGA-II + Fixed 4D HV + UCB1", "6-Way DeepSeek vs Det vs Rand", "Reasoner+Chat 1-Step Repair"], "mining"),
        ("OpenBB PIT Providers", ["TET Fetchers + TokenBucket", "Tiingo · yf · edgartools", "ALFRED · OpenFIGI · fja05680"], "pit"),
        ("Prediction & Risk", ["Ridge/LGB/Ensemble (Isolated)", "VaR95 · Kelly · 2×ATR stop", "Never auto-replaced by miners"], "model"),
        ("Shadow Forward Ledger", ["Post-2026-12-14 daily log", "Factor lifecycle state audit", "Zero lookahead verification"], "risk"),
    ]
    for x, (t, s, k) in zip(kx, tools):
        box(ax, x, ky, kw, b3, t, s, k)
    ax.plot([kx[0] + kw / 2, kx[3] + kw / 2], [bus, bus], color="#2e8b57", lw=1.4, zorder=2)
    ax.plot([27.0, 27.0], [sy, bus], color="#2e8b57", lw=1.4, zorder=2)
    for x in kx:
        arrow(ax, (x + kw / 2, bus), (x + kw / 2, ky + b3), color="#2e8b57")

    # Container 3: qlib-engine (right 69)
    qx, qw = 130, 69
    group(ax, qx, ay, qw, atop - ay, "Container 3: qlib-engine",
          "Python 3.11 · pyqlib 0.9.7 · DuckDB · MLflow · :8001", accent="#1d4ed8")
    box(ax, qx + 3, eyy, qw - 6, b2, "Qlib Internal FastAPI Service (qlib_engine/server.py)",
        ["/internal/experiments/run (accepts Factor Lab signal Parquets)",
         "/internal/status · /data/sync · /compare · /jobs/{id}"], "qlib")
    box(ax, qx + 3, sy, 30.5, sh, "Qlib Workflow & Recorder",
        ["YAML schema + snapshot_id", "qlib.workflow.R + MLflow", "Phase 3 A–G & factor runs"], "qlib")
    box(ax, qx + 35.5, sy, 30.5, sh, "PIT Universe & Signals",
        ["LakehousePITUniverseProvider", "Factor Lab single/set signals", "pure_alpha vs dynamic_capm"], "pit")
    box(ax, qx + 3, ky, 30.5, b3, "Native Qlib Backtest",
        ["AuditingSimulatorExecutor", "T-1 close → T open fill", "10bp fee + 5bp slip/side"], "qlib")
    box(ax, qx + 35.5, ky, 30.5, b3, "Top-12/15/20 Strategies",
        ["EW · InvVol · HRP · MVO · TopK", "Hard 10%/30% caps (cash)", "Multi-offset robustness"], "action")

    arrow(ax, (qx + 18, eyy), (qx + 18, sy + sh), both=True)
    arrow(ax, (qx + 51, eyy), (qx + 51, sy + sh), both=True)
    arrow(ax, (qx + 18, sy), (qx + 18, ky + b3), both=True)
    arrow(ax, (qx + 51, sy), (qx + 51, ky + b3), both=True)
    arrow(ax, (123, sy + sh / 2), (qx + 3, sy + sh / 2), both=True, color="#1d4ed8")
    label(ax, 126.5, sy + sh / 2 + 3.0, "HTTP\n:8001")

    # Bottom storage row
    by = dy + 2.0
    group(ax, 3, dy, 48, dh, "Containers 4–5: mongo + rag-init")
    box(ax, 5.5, by, 20.5, b3, "Online App Store",
        ["live prices & quotes", "forecasts & $1M fund", "analyses & forward-test"], "data")
    box(ax, 27.5, by, 21.0, b3, "FinRAG Atlas Index",
        ["86k SEC + live news", "384-d vector + BM25", "DST-exact as_of"], "rag")

    group(ax, 54, dy, 66, dh, "Shared Volume: PIT + Factor Lakehouse", accent="#0f766e")
    box(ax, 56.5, by, 29.5, b3, "PIT Parquet + DuckDB",
        ["raw/ · cleaned/ (14 tbls)", "catalog.duckdb · dq_latest", "706 secs · 883k XBRL"], "pit")
    box(ax, 88.0, by, 29.5, b3, "Factor Lakehouse (Phase 3)",
        ["factor_meta/ (8 tbls · 17 runs)", "factor_values/ (275 cached)", "signals/ & 6-way LLM reports"], "mining")

    group(ax, 123, dy, 43, dh, "Volume: qlib-data", right=True, accent="#1d4ed8")
    box(ax, 125.5, by, 18.5, b3, "us_data (.bin)",
        ["694 PIT codes", "4 dynamic txts", "manifest hash"], "data")
    box(ax, 145.5, by, 18.0, b3, "mlruns & artifacts",
        ["mlflow.db", "nav/pos/trades", "YAML configs"], "qlib")

    group(ax, 169, dy, 30, dh, "Container 6: updater")
    box(ax, 171.5, by, 25, b3, "Daily / Hourly Sync",
        ["18:30 ET prices & SEC", "PIT incr + DQ + snap", "Shadow forward log"], "data")

    arrow(ax, (kx[0] + kw / 2, ky), (kx[0] + kw / 2, by + b3), both=True)
    arrow(ax, (kx[1] + kw / 2, ky), (kx[1] + kw / 2, by + b3), both=True, color="#0f766e")
    arrow(ax, (kx[3] + kw / 2, ky), (kx[3] + kw / 2, by + b3), both=True, color="#2e8b57")

    y_bus_low = dy + dh + 2.4
    path(ax, [117.5, 117.5, qx + 42, qx + 42], [by + b3, y_bus_low + 1.0, y_bus_low + 1.0, ky], dashed=True, color="#0f766e")
    label(ax, 127.0, y_bus_low + 1.0, "ro signals")
    arrow(ax, (134.5, by + b3), (134.5, ky), both=True, color="#1d4ed8")
    arrow(ax, (147.5, by + b3), (147.5, ky), both=True, color="#1d4ed8")
    arrow(ax, (184.0, by + b3), (184.0, ky), both=False, dashed=True, color="#1d4ed8")
    label(ax, 191.5, y_bus_low, "daily sync")

    path(ax, [184, 184, 15.5, 15.5], [by, 1.5, 1.5, by])
    path(ax, [86, 86], [1.5, by], end_arrow=True, color="#0f766e")
    label(ax, 100, 1.5, "updater syncs live MongoDB, incremental PIT Lakehouse snapshots & independent forward shadow ledger")

    save(fig, "figure2_system_architecture_v3")


if __name__ == "__main__":
    figure1_factor_platform_pipeline()
    figure2_system_architecture_v3()
    print(f"Generated Phase 3 architecture diagrams in {OUT}")
