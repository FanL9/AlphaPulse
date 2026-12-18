"""The research trail: from a data snapshot to factors, experiments, forward results and conclusions. Reads saved reports only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from pit_data.catalog import LakehouseCatalog

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "qlib" / "benchmarks"
AGENT_EVAL = ROOT / "data" / "processed" / "agents" / "eval" / "stage_eval.json"
STRATEGIES = {"orig_base32": ("Original Base32", "base32"), "orig_deepseek_pareto": ("Original DeepSeek-enhanced", "base32_deepseek_pareto"), "challenger_ensemble_deepseek": ("Ensemble + DeepSeek", "base32_deepseek_pareto")}


class Missing(Exception):
    """A report this step needs has not been generated."""


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise Missing(path.name)
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{100 * x:+.{digits}f}%"


def _factors_by_strategy() -> dict[str, list[str]]:
    sets = _read(BENCH / "phase4_model_training_manifest.json")["frozen_factor_sets"]
    base = [f["factor_id"] for f in sets["base32"]["factors"]]
    extra = sorted({f["factor_id"] for g in sets["base32_deepseek_pareto"]["groups_by_seed"].values() for f in g})
    return {sid: base + (extra if kind != "base32" else []) for sid, (_, kind) in STRATEGIES.items()}


def snapshot_use() -> dict[str, list[dict[str, str]]]:
    """Which saved results were computed on which lake snapshot."""
    sources: list[tuple[str, str, Callable[[], str | None]]] = [
        ("Low-turnover rule (P4.1)", "#/research/lowturnover", lambda: _read(BENCH / "phase4_low_turnover_report.json")["protocol"]["data_snapshot_id"]),
        ("Model comparison and frozen models (P4.2)", "#/research/modelcompare", lambda: _read(BENCH / "phase4_model_training_manifest.json")["training_protocol"]["lakehouse_snapshot_id"]),
        ("Earnings events (P5)", "#/research/events", lambda: _read(BENCH / "phase5_event_comparison_report.json")["protocol"]["lakehouse_snapshot_id"]),
        ("Universe comparison (P2)", "#/datacenter", lambda: _read(BENCH / "universe_comparison_report.json")["snapshot_id"]),
    ]
    out: dict[str, list[dict[str, str]]] = {}
    for label, href, get in sources:
        try:
            out.setdefault(str(get()), []).append({"label": label, "href": href})
        except (Missing, KeyError):
            continue
    return out


def factor_use() -> dict[str, dict[str, Any]]:
    """factor -> frozen strategies that use it, and what the corrected market cap changed."""
    try:
        effect = _read(BENCH / "market_cap_impact.json")["factors"]
    except Missing:
        effect = {}
    out: dict[str, dict[str, Any]] = {}
    for sid, fids in _factors_by_strategy().items():
        for f in fids:
            out.setdefault(f, {"strategies": []})["strategies"].append(STRATEGIES[sid][0])
    for f, e in effect.items():
        out.setdefault(f, {"strategies": []})["market_cap"] = {k: e[k] for k in ("median_daily_rank_corr", "rank_ic_v1", "rank_ic_v2", "coverage_v1", "coverage_v2")}
    return out


def step_data() -> dict[str, Any]:
    snap = LakehouseCatalog().get_snapshot("latest")
    if not snap:
        raise Missing("data snapshot")
    audit = ROOT / "data" / "lake" / "reports" / "market_cap_v2_audit.json"
    lines = [f"Prices through {snap['as_of_cutoff']}. Data quality: {snap['dq_status']}."]
    if audit.exists():
        s = _read(audit)["summary"]
        wrong = s["old_too_small_100x"]["securities"] + s["old_too_large_100x"]["securities"]
        lines.append(f"Market cap was corrected: {wrong} securities had caps more than 100 times too small or too large on some days. The frozen strategies keep the old version.")
    return {"headline": snap["snapshot_id"], "lines": lines, "status": "ok" if snap["dq_status"] == "PASS" else "warn", "links": [{"label": "Open snapshot", "href": f"#/datacenter/{snap['snapshot_id']}"}]}


def step_factors() -> dict[str, Any]:
    by = _factors_by_strategy()
    lines = [f"{STRATEGIES[s][0]}: {len(f)} factors" for s, f in by.items()]
    links = [{"label": "Book-to-market", "href": "#/factors/fv_book_to_market"}, {"label": "Earnings yield", "href": "#/factors/fv_earnings_yield"}]
    try:
        affected = [e for e in _read(BENCH / "market_cap_impact.json")["factors"].values() if not e["set"].startswith("not")]
        lines.append(f"{len(affected)} of them read market cap. With corrected share counts their median daily rank correlation is {min(e['median_daily_rank_corr'] for e in affected):.2f} or more.")
    except Missing:
        pass
    return {"headline": f"{len(set().union(*by.values()))} frozen factors", "lines": lines, "status": "ok", "links": links}


def step_experiments() -> dict[str, Any]:
    low, models, events = _read(BENCH / "phase4_low_turnover_report.json"), _read(BENCH / "phase4_model_comparison_report.json"), _read(BENCH / "phase5_event_comparison_report.json")
    groups = low["retrospective_2024_2026"]["groups"]
    turn = lambda g: groups[g]["offset_5_summary"]["annualized_turnover"]["median"]
    arms = models["retrospective_2024_2026"]["arms"]
    best = max(arms.values(), key=lambda a: a["offset_5_summary"]["sharpe"]["median"])
    paired = events["sections"]["retro_2024_2026"]["paired"]
    delta = paired["offset_5_summary"]["delta_cagr"]
    return {"headline": "Rule, models and events tested in Qlib", "status": "ok", "lines": [
        f"Low-turnover rule: yearly turnover {turn('base32_baseline'):.0f}x to {turn('base32_low_turnover'):.0f}x (2024–2026).",
        f"Highest median Sharpe of {len(arms)} model arms: {best['model_label']}, {best['feature_label']}, {best['offset_5_summary']['sharpe']['median']:.2f}.",
        f"Earnings events: net yearly return changed by {100 * delta['median']:+.2f} points (range {100 * delta['min']:+.2f} to {100 * delta['max']:+.2f}); not promoted."],
        "links": [{"label": "Turnover rule", "href": "#/research/lowturnover"}, {"label": "Models", "href": "#/research/modelcompare"}, {"label": "Earnings events", "href": "#/research/events"}, {"label": "Compare quarters", "href": "#/research/earnings"}]}


def step_forward() -> dict[str, Any]:
    fwd, att = _read(BENCH / "phase4_forward_shadow.json"), _read(BENCH / "phase7_attribution_live.json")
    n, w = att["common_window"]["days"], att["first_window"]
    notes = len(fwd.get("data_quality_notes") or [])
    lines = [f"First five-day window: {w['completed_days']} of {w['target_days']} days verified, complete after the {w['expected_complete_date']} close."]
    if n:
        lines += [f"{s['label']}: {pct(s['result']['excess_return'])} versus SPY" for s in att["strategies"]]
    if notes:
        lines.append(f"{notes} data quality notes apply to these records.")
    if (BENCH / "phase7_attribution_control.json").exists():
        lines.append("A control group with complete market cap runs next to the three frozen strategies.")
    return {"headline": f"{n} verified forward days", "lines": lines, "status": "warn" if notes or not n else "ok",
            "links": [{"label": "Forward attribution", "href": "#/research/attribution/live"}, {"label": "Control group", "href": "#/research/attribution/control"}, {"label": "Orders and ledger", "href": "#/research/modelcompare"}]}


def step_conclusion() -> dict[str, Any]:
    rep = _read(BENCH / "phase7_attribution_replay.json")
    w = rep["common_window"]
    lines = [f"Replay {w['start']} to {w['end']}, not forward results. " + "; ".join(f"{s['label']} {pct(s['result']['excess_return'])}" for s in rep["strategies"]) + " versus SPY."]
    selection = [s["result"]["effects"]["stock_selection"] for s in rep["strategies"]]
    cash = [s["result"]["effects"]["cash"] for s in rep["strategies"]]
    lines.append(f"Stock selection {pct(max(selection))} to {pct(min(selection))}, cash position {pct(min(cash))} to {pct(max(cash))}.")
    behind = sum(s["result"]["excess_return"] < 0 for s in rep["strategies"])
    live_days = _read(BENCH / "phase7_attribution_live.json")["common_window"]["days"]
    links = [{"label": "Replay attribution", "href": "#/research/attribution/replay"}]
    if AGENT_EVAL.exists():
        a = _read(AGENT_EVAL)
        lines.append(f"Research agents: {a['leakage']['supervisor_runs']['available_after_as_of']} late sources in {a['leakage']['supervisor_runs']['sources']}; the forecast side was right in {a['outcome']['forecast_side_hits']} of {a['cases']} cases.")
        links.append({"label": "Agent evaluation", "href": "#/research/agents"})
    return {"headline": f"{behind} of {len(rep['strategies'])} strategies trailed SPY in the replay; {live_days} forward days so far", "lines": lines, "status": "warn", "links": links}


def build_trail() -> dict[str, Any]:
    steps = []
    for sid, title, fn in (("data", "1. Data snapshot", step_data), ("factors", "2. Factors", step_factors), ("experiments", "3. Experiments", step_experiments), ("forward", "4. Forward simulation", step_forward), ("conclusion", "5. Attribution and conclusion", step_conclusion)):
        try:
            steps.append({"id": sid, "title": title, **fn()})
        except (Missing, KeyError, ValueError, StopIteration) as exc:          # one missing report must not hide the others
            steps.append({"id": sid, "title": title, "status": "missing", "headline": "Not available", "lines": [f"Missing or incomplete: {exc}. See README, 'Rerun the research'."], "links": []})
    try:
        factors = factor_use()
    except (Missing, KeyError):
        factors = {}
    return {"steps": steps, "snapshot_use": snapshot_use(), "factor_use": factors}
