"""Choose strategy settings by how they hold up in several separate periods, not by one good backtest.

1. The last part of the range is put aside (the holdout) and is not used for any choice.
2. The rest is cut into periods that do not overlap. Every setting is run in every period from cash.
3. Robust score = 0.6 x median + 0.4 x worst period. The best score among settings that pass the gates wins;
   the settings next to it on the grid show whether it is a plateau or a lucky spike.
4. Only the winner and the starting settings are run on the holdout, once.

The result is a suggestion. Nothing is written to a configuration file, and the frozen strategies are not touched.
Saved to data/qlib/robust/<id>.json.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from qlib.data import D

from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import _load_qlib_price_matrices, _resolve_predictions_file, _resolve_universe_provider, ensure_qlib_initialized, run_qlib_backtest
from qlib_engine.signals.loader import load_signal_panel
from qlib_engine.workflow.schema import ExperimentConfig, check_inputs

ROBUST_DIR = C.QLIB_DATA_ROOT / "robust"
TUNABLE: dict[str, tuple[float, float]] = {
    "top_k": (5, 50), "rebalance_period": (1, 63), "hold_rank_buffer": (1, 200), "buy_rank_threshold": (1, 200),
    "max_drop_per_rebalance": (1, 50), "weight_drift_band": (0, 0.2), "max_single_weight": (0.02, 1), "max_sector_weight": (0.05, 1)}
BUFFER_ONLY = {"hold_rank_buffer", "buy_rank_threshold", "max_drop_per_rebalance", "weight_drift_band"}
OBJECTIVES = {"sharpe": "Sharpe ratio", "sortino": "Sortino ratio", "ir_vs_spy": "Information ratio versus SPY", "cagr": "Net yearly return"}
MAX_SETTINGS = 60
MIN_PERIOD_DAYS = 60
MEDIAN_WEIGHT = 0.6
TOP_ROWS = 5


class RobustRequest(BaseModel):
    config: dict[str, Any] = Field(..., description="ExperimentConfig to start from")
    grid: dict[str, list[float]] = Field(..., min_length=1, max_length=4)
    objective: str = "sharpe"
    periods: int = Field(4, ge=3, le=8)
    holdout: float = Field(0.2, ge=0.1, le=0.4, description="Share of the range kept for one final run")
    min_trades: int = Field(20, ge=0, description="Orders needed in every period")

    @field_validator("grid")
    @classmethod
    def _grid(cls, g: dict[str, list[float]]) -> dict[str, list[float]]:
        for k, vals in g.items():
            if k not in TUNABLE:
                raise ValueError(f"'{k}' cannot be tuned. Choose from: {', '.join(TUNABLE)}")
            lo, hi = TUNABLE[k]
            if not vals or any(not lo <= v <= hi for v in vals):
                raise ValueError(f"Values of '{k}' must be between {lo:g} and {hi:g}.")
        return {k: sorted(set(v)) for k, v in g.items()}

    @field_validator("objective")
    @classmethod
    def _objective(cls, v: str) -> str:
        if v not in OBJECTIVES:
            raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
        return v


# ---------------------------------------------------------------- pure functions
def split_periods(days: pd.DatetimeIndex, k: int, holdout: float) -> tuple[list[tuple[pd.Timestamp, pd.Timestamp]], tuple[pd.Timestamp, pd.Timestamp]]:
    """k equal periods one after the other, then the holdout. No day belongs to two of them."""
    cut = int(round(len(days) * (1 - holdout)))
    work, last = days[:cut], days[cut:]
    if len(work) < k * MIN_PERIOD_DAYS or len(last) < MIN_PERIOD_DAYS:
        raise ValueError(f"The range is too short: each of the {k} periods and the holdout needs {MIN_PERIOD_DAYS} trading days, the range has {len(days)}.")
    parts = np.array_split(np.arange(len(work)), k)
    return [(work[p[0]], work[p[-1]]) for p in parts], (last[0], last[-1])


def robust_score(values: list[float]) -> float:
    return MEDIAN_WEIGHT * float(np.median(values)) + (1 - MEDIAN_WEIGHT) * float(np.min(values))


def expand_grid(grid: dict[str, list[float]], base: dict[str, Any]) -> list[dict[str, Any]]:
    """All combinations that make sense, plus the starting settings."""
    ints = {k for k in TUNABLE if k not in ("weight_drift_band", "max_single_weight", "max_sector_weight")}
    out = []
    for combo in itertools.product(*grid.values()):
        s = {k: int(v) if k in ints else float(v) for k, v in zip(grid, combo)}
        full = {**base, **s}
        if full["name"] == "topk_rank_buffer" and not full["buy_rank_threshold"] <= full["hold_rank_buffer"]:
            continue                    # a stock would be bought and dropped by the same rule
        if full["max_single_weight"] > full["max_sector_weight"]:
            continue
        out.append(s)
    start = {k: base[k] for k in grid}
    if start not in out:
        out.insert(0, start)
    return out


def neighbours(s: dict[str, Any], settings: list[dict[str, Any]], grid: dict[str, list[float]]) -> list[int]:
    """Settings one grid step away on exactly one axis. The starting settings may lie between two grid values."""
    def steps(k: str, a: float, b: float) -> int:
        return 0 if a == b else 1 + sum(min(a, b) < v < max(a, b) for v in grid[k])

    return [i for i, o in enumerate(settings) if sum(steps(k, o[k], s[k]) for k in s) == 1]


def rank_settings(settings: list[dict[str, Any]], scores: list[list[float]], trades: list[list[int]], min_trades: int) -> list[dict[str, Any]]:
    rows = []
    for i, (s, v, t) in enumerate(zip(settings, scores, trades)):
        why = []
        if any(not math.isfinite(x) for x in v):
            why.append("a period has no result")
        if min(t, default=0) < min_trades:
            why.append(f"a period has only {min(t, default=0)} orders")
        ok = not why
        rows.append({"index": i, "settings": s, "by_period": [round(x, 4) if math.isfinite(x) else None for x in v], "orders": t,
                     "robust": round(robust_score(v), 4) if math.isfinite(sum(v)) else None, "median": round(float(np.median(v)), 4) if math.isfinite(sum(v)) else None,
                     "worst": round(min(v), 4) if math.isfinite(sum(v)) else None, "eligible": ok, "reason": "; ".join(why)})
    rows.sort(key=lambda r: (not r["eligible"], -(r["robust"] if r["robust"] is not None else -1e9)))
    for pos, r in enumerate(rows, 1):
        r["rank"] = pos
    return rows


def plateau(winner: dict[str, Any], start: dict[str, Any], rows: list[dict[str, Any]], grid: dict[str, list[float]]) -> dict[str, Any]:
    """Is the winner still ahead of the starting settings one grid step away? If not, the lead hangs on one exact value."""
    close = {rows[i]["index"] for i in neighbours(winner["settings"], [r["settings"] for r in rows], grid)} - {start["index"]}
    near = [r["robust"] for r in rows if r["index"] in close and r["eligible"] and r["robust"] is not None]
    if not near or start["robust"] is None:
        return {"neighbours": len(near), "status": "unknown"}
    mid = float(np.median(near))
    return {"neighbours": len(near), "median": round(mid, 4), "worst": round(min(near), 4), "status": "plateau" if mid >= start["robust"] else "spike"}


def verdict(winner: dict[str, Any], start: dict[str, Any], flat: dict[str, Any], hold: dict[str, Any], hold_start: dict[str, Any], objective: str) -> dict[str, Any]:
    """Keep the starting settings unless every check speaks for the change."""
    if winner["index"] == start["index"]:
        return {"change": False, "reasons": ["The starting settings already have the best robust score."]}
    against = []
    if winner["worst"] < (start["worst"] if start["worst"] is not None else -1e9):
        against.append("Its worst period is worse than that of the starting settings.")
    if flat["status"] == "spike":
        against.append("Settings one step away do not beat the starting settings, so the lead may be luck.")
    elif flat["status"] == "unknown":
        against.append("No other setting one step away was tried, so a lucky lead cannot be ruled out. Add values around the best one.")
    if not (math.isfinite(hold[objective]) and math.isfinite(hold_start[objective])):
        against.append("The holdout run gave no usable result.")
    elif hold[objective] <= hold_start[objective]:
        against.append("It did not beat the starting settings in the holdout.")
    return {"change": not against, "reasons": against or ["Better robust score, no worse in the worst period, settings one step away also beat the start, and it is ahead in the holdout."]}


# ---------------------------------------------------------------- run
def _metrics(out) -> dict[str, float]:
    m = build_backtest_report(out)["metrics"]
    return {k: float(m.get(k, float("nan"))) for k in ("sharpe", "sortino", "ir_vs_spy", "cagr", "total_return", "excess_return_vs_spy", "max_drawdown", "annualized_turnover", "trade_count")}


def plan(req: RobustRequest) -> tuple[ExperimentConfig, list[dict[str, Any]]]:
    """Check the request without running anything."""
    cfg = check_inputs(ExperimentConfig.model_validate(req.config))
    if not cfg.strategy.name.startswith("topk") or cfg.signal.model_id in ("equal_weight", "spy"):
        raise ValueError("Only strategies that pick stocks from a model signal have settings to choose.")
    extra = BUFFER_ONLY & set(req.grid)
    if extra and cfg.strategy.name != "topk_rank_buffer":
        raise ValueError(f"{', '.join(sorted(extra))} only apply to the rank buffer strategy.")
    settings = expand_grid(req.grid, cfg.strategy.model_dump())
    if len(settings) > MAX_SETTINGS:
        raise ValueError(f"The grid has {len(settings)} settings, at most {MAX_SETTINGS} are allowed. More tries also make a lucky winner more likely.")
    if len(settings) < 2:
        raise ValueError("The grid needs at least two different settings.")
    return cfg, settings


def run_robust(req: RobustRequest, run_id: str | None = None, progress: Callable[[float, str], None] | None = None, stop: Callable[[], None] | None = None) -> dict[str, Any]:
    cfg, settings = plan(req)
    uri = ensure_qlib_initialized()
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    panel = load_signal_panel(cfg.signal.model_id, _resolve_predictions_file(cfg))
    # a day can only be traded with a signal from the day before
    end = min(pd.Timestamp(cfg.backtest.end_time), cal[-2], cal[min(len(cal) - 1, cal.searchsorted(panel["date"].max()) + 1)])
    days = cal[(cal >= pd.Timestamp(cfg.backtest.start_time)) & (cal <= end)]
    periods, hold = split_periods(days, req.periods, req.holdout)

    provider = _resolve_universe_provider(cfg, uri)
    tickers = sorted(set(provider.sector_map()) | {cfg.backtest.benchmark.upper()})
    matrices = _load_qlib_price_matrices(tickers, f"{days[0]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}")
    if hasattr(provider, "members_on"):           # the same day is asked for many times
        cache, ask = {}, provider.members_on
        provider.members_on = lambda d: cache.setdefault(pd.Timestamp(d), ask(d))

    def one(s: dict[str, Any], span: tuple[pd.Timestamp, pd.Timestamp]) -> dict[str, float]:
        c = cfg.model_copy(deep=True)
        c.strategy = type(c.strategy).model_validate({**c.strategy.model_dump(), **s})
        c.backtest.start_time, c.backtest.end_time = (f"{d:%Y-%m-%d}" for d in span)
        upto = tuple(m.loc[:span[1]] for m in matrices)                    # later prices are not even in memory of the run
        return _metrics(run_qlib_backtest(c, signal_panel_override=panel[panel["date"] <= span[1]], preloaded_matrices=upto, preloaded_uni_provider=provider))

    total, done = len(settings) * len(periods) + 2, 0
    results: list[list[dict[str, float]]] = []
    for i, s in enumerate(settings):
        row = []
        for j, span in enumerate(periods):
            if stop:
                stop()
            if progress:
                progress(100 * done / total, f"Setting {i + 1} of {len(settings)}, period {j + 1} of {len(periods)}")
            row.append(one(s, span))
            done += 1
        results.append(row)
    rows = rank_settings(settings, [[m[req.objective] for m in r] for r in results], [[int(m["trade_count"]) for m in r] for r in results], req.min_trades)
    start_s = {k: cfg.strategy.model_dump()[k] for k in req.grid}
    start = next(r for r in rows if r["settings"] == start_s)
    winner = rows[0]
    report: dict[str, Any] = {
        "id": run_id or uuid.uuid4().hex[:12], "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "objective": req.objective, "objective_label": OBJECTIVES[req.objective],
        "config": cfg.model_dump(mode="json"), "grid": req.grid, "min_trades": req.min_trades, "median_weight": MEDIAN_WEIGHT,
        "periods": [[f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"] for a, b in periods], "holdout": [f"{d:%Y-%m-%d}" for d in hold], "tried": len(settings), "rows": rows, "start": start["index"],
        "notes": [f"{len(settings)} settings were tried. The best of many tries looks better than it is; the holdout is the fairer number.",
                  "This range has been used in earlier research of this project, so the holdout is not fully unseen. Only forward results are.",
                  "Each period starts from cash."]}
    if not winner["eligible"]:
        report.update(winner=None, verdict={"change": False, "reasons": ["No setting passed the checks in every period."]})
    else:
        if progress:
            progress(100 * done / total, "Holdout run")
        hold_w = one(winner["settings"], hold)
        hold_s = hold_w if winner["index"] == start["index"] else one(start["settings"], hold)
        flat = plateau(winner, start, rows, req.grid)
        report.update(winner=winner["index"], plateau=flat, holdout_result={"winner": hold_w, "start": hold_s}, verdict=verdict(winner, start, flat, hold_w, hold_s, req.objective))
    ROBUST_DIR.mkdir(parents=True, exist_ok=True)
    (ROBUST_DIR / f"{report['id']}.json").write_text(json.dumps(_clean(report), indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def list_robust(limit: int = 30) -> list[dict[str, Any]]:
    files = sorted(ROBUST_DIR.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:limit] if ROBUST_DIR.exists() else []
    out = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append({"id": d["id"], "created_at": d["created_at"], "objective": d["objective"], "tried": d["tried"], "change": d["verdict"]["change"],
                    "universe": d["config"]["universe"], "model_id": d["config"]["signal"]["model_id"], "strategy": d["config"]["strategy"]["name"]})
    return out


def get_robust(run_id: str) -> dict[str, Any]:
    p = ROBUST_DIR / f"{run_id}.json"
    if not re.fullmatch(r"[0-9a-f]{6,32}", run_id) or not p.exists():
        raise FileNotFoundError(f"No robust selection with id {run_id}")
    return json.loads(Path(p).read_text(encoding="utf-8"))
