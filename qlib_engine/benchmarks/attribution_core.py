"""Return attribution arithmetic: no files, no Qlib, no prices fetched. See docs/architecture.md section 6.9.

Each trading day is three consecutive steps:
  overnight   previous close -> open, holdings before the opening trades
  trade       the opening fills: commission and slippage, nothing else
  intraday    open -> close, holdings after the opening trades

Within a step (Brinson-Fachler, cash is its own bucket with zero return and zero benchmark weight):
  cash               = cash weight * (0 - benchmark return)
  sector allocation  = (portfolio sector weight - benchmark sector weight) * (benchmark sector return - benchmark return)
  stock selection    = portfolio sector weight * (portfolio sector return - benchmark sector return)
Selection uses the portfolio weight, so it contains the interaction term; `interaction` is reported as a memo only.
The benchmark here is the constituent proxy; `proxy_minus_spy` carries proxy return - SPY return.

Steps are compounded with Carino (1999) logarithmic linking, which leaves no residual and gives the same total
whether steps are linked directly or day by day.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

EFFECTS = ("cash", "sector_allocation", "stock_selection", "commission", "slippage", "proxy_minus_spy", "spy_entry_cost")
MIN_RISK_DAYS = 60
TRADING_DAYS = 252


def _zero() -> dict[str, float]:
    return dict.fromkeys(EFFECTS, 0.0)


def market_step(values: dict[str, float], cash: float, returns: dict[str, float], sectors: dict[str, str],
                bench: pd.DataFrame, spy_return: float) -> dict[str, Any]:
    """Attribute one price move. `bench` is indexed by code with columns weight (sums to 1), ret, sector."""
    nav = cash + sum(values.values())
    contrib = bench["weight"] * bench["ret"]
    proxy = float(contrib.sum())
    bw = bench.groupby("sector")["weight"].sum()
    br = contrib.groupby(bench["sector"]).sum() / bw
    by_sector: dict[str, list[float]] = {}
    for tk, v in values.items():
        acc = by_sector.setdefault(sectors.get(tk, "Unclassified"), [0.0, 0.0])
        acc[0] += v / nav
        acc[1] += v / nav * returns[tk]
    sector_rows, interaction = {}, 0.0
    for sec in sorted(set(bw.index) | set(by_sector)):
        pw, pc = by_sector.get(sec, (0.0, 0.0))
        w, r = float(bw.get(sec, 0.0)), float(br.get(sec, proxy))      # no benchmark sector: judge against the whole proxy
        sector_rows[sec] = {"sector_allocation": (pw - w) * (r - proxy), "stock_selection": pc - pw * r}
        if pw > 0:
            interaction += (pw - w) * (pc / pw - r)
    effects = _zero()
    effects["cash"] = -cash / nav * proxy
    effects["sector_allocation"] = sum(x["sector_allocation"] for x in sector_rows.values())
    effects["stock_selection"] = sum(x["stock_selection"] for x in sector_rows.values())
    effects["proxy_minus_spy"] = proxy - spy_return
    return {"rp": sum(pc for _, pc in by_sector.values()), "rb": spy_return, "proxy": proxy, "effects": effects, "sectors": sector_rows, "interaction": interaction}


def trade_step(nav_at_open: float, commission: float, slippage: float, spy_entry_return: float = 0.0) -> dict[str, Any]:
    """The opening fills. The ledger's SPY line pays its own entry cost once, on the first day (`spy_entry_return` < 0)."""
    effects = _zero()
    effects["commission"], effects["slippage"], effects["spy_entry_cost"] = -commission / nav_at_open, -slippage / nav_at_open, -spy_entry_return
    return {"rp": -(commission + slippage) / nav_at_open, "rb": spy_entry_return, "proxy": 0.0, "effects": effects, "sectors": {}, "interaction": 0.0}


def _log_ratio(rp: float, rb: float) -> float:
    """(ln(1+rp) - ln(1+rb)) / (rp - rb), continuous at rp == rb."""
    x = (rp - rb) / (1.0 + rb)
    return (math.log1p(x) / x if abs(x) > 1e-12 else 1.0) / (1.0 + rb)


def link(steps: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compound steps (or already linked days) into one result whose effects sum exactly to rp - rb."""
    steps = list(steps)
    rp = math.prod(1.0 + s["rp"] for s in steps) - 1.0
    rb = math.prod(1.0 + s["rb"] for s in steps) - 1.0
    total = _log_ratio(rp, rb)
    effects, sectors, interaction = _zero(), {}, 0.0
    for s in steps:
        k = _log_ratio(s["rp"], s["rb"]) / total
        interaction += k * s["interaction"]
        for e in EFFECTS:
            effects[e] += k * s["effects"][e]
        for sec, x in s["sectors"].items():
            acc = sectors.setdefault(sec, {"sector_allocation": 0.0, "stock_selection": 0.0})
            for e in acc:
                acc[e] += k * x[e]
    return {"rp": rp, "rb": rb, "proxy": math.prod(1.0 + s["proxy"] for s in steps) - 1.0, "effects": effects, "sectors": sectors, "interaction": interaction}


def reconciliation_error(result: dict[str, Any], portfolio_return: float, benchmark_return: float) -> float:
    """Sum of effects minus the independently recorded excess return."""
    return sum(result["effects"].values()) - (portfolio_return - benchmark_return)


def common_window(days: dict[str, dict[str, str]], calendar: list[str]) -> dict[str, Any]:
    """Sessions usable for all strategies: one unbroken run from the first common day to the last settled one.

    `days` maps strategy -> {date: valuation status}. A pending price in any strategy stops the run, because
    compounding across it would put that stock's move on the wrong day.
    """
    if not days or not all(days.values()):
        return {"dates": [], "stopped_at": None, "reason": None}
    start = max(min(d) for d in days.values())
    last = max(max(d) for d in days.values())
    used: list[str] = []
    for day in (c for c in calendar if start <= c <= last):
        missing = sorted(s for s, d in days.items() if day not in d)
        pending = sorted(s for s, d in days.items() if d.get(day) == "PRICE_PENDING")
        if missing or pending:
            return {"dates": used, "stopped_at": day, "reason": f"price pending: {', '.join(pending)}" if pending else f"no ledger row: {', '.join(missing)}"}
        used.append(day)
    return {"dates": used, "stopped_at": None, "reason": None}


def risk_summary(daily_net: list[float], daily_spy: list[float], min_days: int = MIN_RISK_DAYS) -> dict[str, Any]:
    """Drawdown from day one; Sharpe (zero risk-free rate) and tracking error only with enough days."""
    r, b = np.asarray(daily_net, float), np.asarray(daily_spy, float)
    nav = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    out: dict[str, Any] = {"days": len(r), "min_days": min_days, "max_drawdown": float((nav / np.maximum.accumulate(nav) - 1.0).min()), "sharpe": None, "tracking_error": None}
    out["status"] = "READY" if len(r) >= min_days else "ACCUMULATING"
    if out["status"] == "READY":
        sd = float(r.std(ddof=1))
        out["sharpe"] = float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else None
        out["tracking_error"] = float((r - b).std(ddof=1) * math.sqrt(TRADING_DAYS))
    return out
