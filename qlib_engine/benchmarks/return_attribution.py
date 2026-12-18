"""Phase 7: why each of the three frozen forward strategies beat or trailed SPY.

Reads the PIT lake, the Qlib store, the saved pre-open orders and the forward ledgers; changes none of them.
Writes only `data/qlib/benchmarks/phase7_attribution_{live,replay}.json` and the CSV tables in `attribution/`.

  Forward ledger (the daily task runs this too):
    D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.return_attribution
  Historical replay, labelled as such and kept apart from forward results:
    D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.return_attribution --replay --end 2026-12-14 --days 60

Exit code 1 when any recorded return is not explained to within RECON_TOL.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

import numpy as np
import pandas as pd

from pit_data.providers import spy_holdings
from pit_data.store import PITDataStore
from qlib_engine.benchmarks import attribution_core as core
from qlib_engine.benchmarks import forward_shadow_engine as fe

log = logging.getLogger("qlib_engine.benchmarks.return_attribution")

RECON_TOL = 5e-6                                   # ledger values are stored to 1e-6
SPY_ENTRY_RETURN = 1 / (1.0005 * 1.001) - 1        # the ledger charges SPY one entry: 5 bps slippage, 10 bps fee
MAX_FILL_WEIGHT = 0.01
OUT_DIR = fe.BENCH_DIR / "attribution"
STRATEGIES = {
    "orig_base32": "Original Base32",
    "orig_deepseek_pareto": "Original DeepSeek-enhanced",
    "challenger_ensemble_deepseek": "Ensemble + DeepSeek",
}


def report_path(mode: str):
    return fe.BENCH_DIR / f"phase7_attribution_{mode}.json"


# ------------------------------------------------------------------ market data
class Market:
    """Adjusted Qlib prices for returns, lake prices and SPY filings for benchmark weights."""

    def __init__(self, start: str):
        uri = fe.ensure_qlib_initialized()
        cfg = fe.ExperimentConfig(universe=fe.UNIVERSE_ID)
        self.universe = fe._resolve_universe_provider(cfg, uri)
        self.calendar = pd.DatetimeIndex(fe.D.calendar(freq="day"))
        self.sector_map = self.universe.sector_map()
        codes = sorted(set(self.sector_map) | {"SPY"})
        # The simulator gets the float32 matrices the live engine uses, so share rounding is identical; the arithmetic here uses float64
        self.sim_prices = fe._load_qlib_price_matrices(codes, start, str(self.calendar[-1].date()))
        self.close, self.open = (m.astype(float) for m in self.sim_prices[:2])
        self.last_close = self.close.ffill()
        self._load_weights_sources()

    def sim_inputs(self) -> dict[str, pd.DataFrame]:
        return dict(zip(("close_wide", "open_wide", "factor_wide"), self.sim_prices))

    def _load_weights_sources(self) -> None:
        store, index = PITDataStore(), spy_holdings.load_index()
        if not index:
            raise FileNotFoundError("No stored SPY holdings. Run `.venv\\Scripts\\python.exe -m pit_data.providers.spy_holdings` first.")
        sid_to_code = fe._load_sid_to_code_map()
        since = min(index[0]["report_date"], str(self.close.index[0].date()))
        px = store.get_prices(start_date=since)
        px["code"], px["date"] = px["security_id"].astype(str).map(sid_to_code), pd.to_datetime(px["trade_date"])
        px = px[px["code"].isin(self.sector_map)].sort_values("date")
        split = px["split_factor"].fillna(1.0).replace(0.0, 1.0).groupby(px["code"]).cumprod()
        # Price of one share as it existed on the first date: splits change the count, dividends do not
        self.split_price = px.assign(v=px["close"] * split).pivot(index="date", columns="code", values="v").ffill()
        self.cum_split = px.assign(v=split).pivot(index="date", columns="code", values="v").ffill()
        names = store.catalog.read_table("security_master").set_index("security_id")["company_name"]
        self.filings = []
        for f in index:
            day = pd.Timestamp(f["report_date"])
            bars = px[px["date"] == day].assign(company_name=lambda d: d["security_id"].map(names))
            held = spy_holdings.parse_holdings(spy_holdings.NPORT_DIR / f["file"])
            matched, unmatched = spy_holdings.match_to_members(held, bars[["security_id", "code", "company_name", "close"]])
            m = matched.set_index("code")
            self.filings.append({**f, "usable_after": fe.to_et(f["accepted_utc"]).date(), "units": m["shares"] / self.cum_split.loc[day, m.index],
                                 "matched": len(m), "positions": len(held), "unmatched_weight": float(unmatched["value_usd"].sum() / held["value_usd"].sum()), "unmatched": unmatched["name"].tolist()})
        caps = store.catalog.query_df(
            f"SELECT security_id, CAST(trade_date AS DATE) AS d, pit_shares_split_adj AS shares FROM pit_market_cap WHERE trade_date >= DATE '{since}'")
        caps["code"], caps["d"] = caps["security_id"].astype(str).map(sid_to_code), pd.to_datetime(caps["d"])
        shares = caps[caps["code"].isin(self.sector_map)].drop_duplicates(["d", "code"]).pivot(index="d", columns="code", values="shares")
        split_on = self.cum_split.reindex(shares.index, method="ffill").reindex(columns=shares.columns)
        self.cap_units = (shares / split_on).ffill()

    def benchmark_day(self, day: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Proxy constituents for `day`: weight at the previous close, overnight and intraday returns, sector."""
        prev = self.calendar[self.calendar.get_loc(day) - 1]
        usable = [f for f in self.filings if f["usable_after"] < day.date()]
        if not usable:
            raise RuntimeError(f"No SPY holdings filing was public before {day.date()}")
        filing = usable[-1]
        members = self.universe.members_on(day)
        unit = self.split_price.loc[:prev].iloc[-1].reindex(members)
        value = filing["units"].reindex(members) * unit
        caps = self.cap_units.loc[:prev]
        fill = caps.iloc[-1].reindex(members) if len(caps) else pd.Series(np.nan, index=members)
        scale = float((filing["units"].reindex(members) / fill).median())
        filled = value.isna() & fill.notna() & unit.notna()
        value[filled] = fill[filled] * scale * unit[filled]
        too_big = filled & (value / value.sum() > MAX_FILL_WEIGHT)          # a fill this large is a bad share count
        bars = self.open.loc[day].reindex(members).notna() & self.close.loc[day].reindex(members).notna() & self.last_close.loc[prev].reindex(members).notna()
        keep = value.notna() & bars & ~too_big
        weight = value[keep] / value[keep].sum()
        codes = weight.index
        p0, o, c = self.last_close.loc[prev, codes], self.open.loc[day, codes], self.close.loc[day, codes]
        sectors = self.universe.sector_map_on(day)
        out = pd.DataFrame({"weight": weight, "overnight": o / p0 - 1, "intraday": c / o - 1, "sector": [sectors[x] for x in codes]}, index=codes)
        meta = {"accession": filing["accession"], "report_date": filing["report_date"], "members": len(members), "used": int(len(out)),
                "filled_from_market_cap": sorted(weight.index[filled[keep]]), "filled_weight": float(weight[filled[keep]].sum()), "excluded": sorted(set(members) - set(codes))}
        return out, meta


def valuation_status(market_close: pd.DataFrame, day: pd.Timestamp, held: list[str]) -> tuple[str, list[str]]:
    """SETTLED, PRICE_PENDING (no bar yet, nor any later one) or CARRIED_CLOSE (a known hole, valued at the last close)."""
    gaps = [tk for tk in held if pd.isna(market_close.at[day, tk])]
    if not gaps:
        return "SETTLED", []
    pending = [tk for tk in gaps if market_close.loc[day:, tk].isna().all()]
    return ("PRICE_PENDING", pending) if pending else ("CARRIED_CLOSE", gaps)


# ------------------------------------------------------------------ one strategy
def attribute_days(market: Market, rows: list[dict[str, Any]], trace: list[dict[str, Any]], dates: list[str]) -> list[dict[str, Any]]:
    """One record per date. `rows` are ledger rows, `trace` the holdings and fills behind them."""
    by_day, led, out = {t["date"]: t for t in trace}, {str(r["date"]): r for r in rows}, []
    for d in dates:
        day, t, row = pd.Timestamp(d), by_day[d], led[d]
        prev = market.calendar[market.calendar.get_loc(day) - 1]
        bench, meta = market.benchmark_day(day)
        sectors = {**market.sector_map, **market.universe.sector_map_on(day)}
        held = sorted(set(t["before"]) | set(t["after"]) | {"SPY"})
        p0, c = market.last_close.loc[prev, held], market.last_close.loc[day, held]
        o = market.open.loc[day, held].fillna(p0)
        first = d == trace[0]["date"]
        steps = []
        if not first:
            steps.append(core.market_step({k: q * p0[k] for k, q in t["before"].items()}, t["cash_before"], (o / p0 - 1).to_dict(), sectors,
                                          bench[["weight", "sector"]].assign(ret=bench["overnight"]), float(o["SPY"] / p0["SPY"] - 1)))
        nav_open = t["cash_before"] + sum(q * o[k] for k, q in t["before"].items())
        commission, slippage = (sum(f[k] for f in t["fills"]) for k in ("commission_usd", "slippage_usd"))
        steps.append(core.trade_step(nav_open, commission, slippage, SPY_ENTRY_RETURN if first else 0.0))
        at_open = bench["weight"] * (1 + bench["overnight"])
        values = {k: q * o[k] for k, q in t["after"].items()}
        steps.append(core.market_step(values, t["cash_after"], (c / o - 1).to_dict(), sectors,
                                      bench[["sector"]].assign(weight=at_open / at_open.sum(), ret=bench["intraday"]), float(c["SPY"] / o["SPY"] - 1)))
        linked = core.link(steps)
        net, spy = float(row["nav_net"]) / float(row["prev_nav_net"]) - 1, float(row["spy_nav"]) / float(row["prev_spy_nav"]) - 1
        at_close = {k: q * c[k] for k, q in t["after"].items()}
        nav_close = t["cash_after"] + sum(at_close.values())
        port_w = pd.Series(at_close, dtype=float).groupby(lambda k: sectors.get(k, "Unclassified")).sum() / nav_close
        end = at_open * (1 + bench["intraday"])
        bench_w = end.groupby(bench["sector"]).sum() / end.sum()
        status, names = valuation_status(market.close, day, sorted(t["after"]))
        out.append({
            "date": d, "valuation_status": status, "valuation_names": names, "net_return": net, "spy_return": spy, "linked": linked,
            "reconciliation_error": core.reconciliation_error(linked, net, spy), "cash_weight": t["cash_after"] / nav_close,
            "sector_weights": port_w.to_dict(), "benchmark_sector_weights": bench_w.to_dict(),
            "traded_value": sum(abs(f["shares"]) * f["open"] for f in t["fills"]) / nav_open, "fills": len(t["fills"]),
            "commission_usd": commission, "slippage_usd": slippage, "benchmark": meta,
        })
    return out


def summarize(days: list[dict[str, Any]], rows: list[dict[str, Any]], opened_on: str) -> dict[str, Any]:
    led = {str(r["date"]): r for r in rows}
    first, last = led[days[0]["date"]], led[days[-1]["date"]]
    net, spy = (float(last[a]) / float(first[b]) - 1 for a, b in (("nav_net", "prev_nav_net"), ("spy_nav", "prev_spy_nav")))
    total = core.link(d["linked"] for d in days)
    all_sectors = sorted({s for d in days for k in ("sector_weights", "benchmark_sector_weights") for s in d[k]})
    avg = lambda key, s: float(np.mean([d[key].get(s, 0.0) for d in days]))
    sectors = [{"sector": s, "avg_weight": avg("sector_weights", s), "avg_benchmark_weight": avg("benchmark_sector_weights", s),
                "avg_deviation": avg("sector_weights", s) - avg("benchmark_sector_weights", s), "latest_weight": days[-1]["sector_weights"].get(s, 0.0),
                **total["sectors"].get(s, {"sector_allocation": 0.0, "stock_selection": 0.0})} for s in all_sectors]
    peak_w, peak_s, peak_d = max((w, s, d["date"]) for d in days for s, w in (d["sector_weights"] or {"None": 0.0}).items())
    return {
        "net_return": net, "spy_return": spy, "excess_return": net - spy, "proxy_return": total["proxy"], "effects": total["effects"],
        "interaction_inside_selection": total["interaction"], "reconciliation_error": core.reconciliation_error(total, net, spy),
        "max_daily_reconciliation_error": max(abs(d["reconciliation_error"]) for d in days), "sectors": sectors,
        "risk": {
            "avg_cash_weight": float(np.mean([d["cash_weight"] for d in days])), "max_sector_weight": peak_w, "max_sector": peak_s, "max_sector_date": peak_d,
            "largest_overweight": max(sectors, key=lambda x: x["avg_deviation"]), "largest_underweight": min(sectors, key=lambda x: x["avg_deviation"]),
            "entry_turnover": sum(d["traded_value"] for d in days if d["date"] == opened_on), "rebalance_turnover": sum(d["traded_value"] for d in days if d["date"] != opened_on),
            "commission_usd": sum(d["commission_usd"] for d in days), "slippage_usd": sum(d["slippage_usd"] for d in days),
            **core.risk_summary([d["net_return"] for d in days], [d["spy_return"] for d in days]),
        },
    }


def build_report(mode: str, market: Market, books: dict[str, dict[str, Any]], extra: dict[str, Any], labels: dict[str, str] | None = None) -> dict[str, Any]:
    """`books`: strategy -> {"rows": ledger rows, "trace": holdings and fills}."""
    labels = labels or STRATEGIES
    statuses = {}
    for sid, b in books.items():
        after = {t["date"]: sorted(t["after"]) for t in b["trace"]}
        statuses[sid] = {str(r["date"]): valuation_status(market.close, pd.Timestamp(r["date"]), after[str(r["date"])]) for r in b["rows"]}
    calendar = [str(d.date()) for d in market.calendar]
    window = core.common_window({s: {d: v[0] for d, v in x.items()} for s, x in statuses.items()}, calendar)
    dates, strategies, sources = window["dates"], [], {}
    for sid, label in labels.items():
        b = books.get(sid, {"rows": [], "trace": []})
        item: dict[str, Any] = {"strategy_id": sid, "label": label, "recorded_days": len(b["rows"]), "result": None, "daily": [],
                                "valuation": [{"date": d, "status": s, "names": n} for d, (s, n) in statuses.get(sid, {}).items()]}
        if dates:
            days = attribute_days(market, b["rows"], b["trace"], dates)
            item["result"] = summarize(days, b["rows"], b["trace"][0]["date"])
            for i, d in enumerate(days):
                compounded = core.link(x["linked"] for x in days[: i + 1])
                src = d["benchmark"]
                sources.setdefault(src["accession"], {"accession": src["accession"], "report_date": src["report_date"], "first_day": d["date"]})["last_day"] = d["date"]
                item["daily"].append({**{k: v for k, v in d.items() if k != "linked"}, "effects": d["linked"]["effects"], "interaction_inside_selection": d["linked"]["interaction"],
                                      "cumulative_excess": compounded["rp"] - compounded["rb"], "cumulative_effects": compounded["effects"]})
        strategies.append(item)
    gaps = [d["benchmark"] for d in strategies[0]["daily"]]
    by_acc = {f["accession"]: f for f in market.filings}
    worst = max((abs(e) for s in strategies if s["result"] for e in (s["result"]["reconciliation_error"], s["result"]["max_daily_reconciliation_error"])), default=None)
    report = {
        "mode": mode, "generated_at_et": fe.fmt_et(fe.now_et()), "llm_calls": 0, **extra,
        "common_window": {"start": dates[0] if dates else None, "end": dates[-1] if dates else None, "days": len(dates), "stopped_at": window["stopped_at"], "reason": window["reason"]},
        "benchmark": {
            "comparison": "SPY total return, as in the forward ledger: entry at the first open with 5 bps slippage and 10 bps fee.",
            "proxy": "S&P 500 members on each date, weighted by SPY's own share counts from the latest SEC N-PORT filing public before that date; weights drift with prices. Sector returns come from the same constituents.",
            "sector_labels": "PIT sector map of the lake (SEC SIC codes plus documented GICS changes), an approximation of licensed GICS.",
            "filings": [{**v, "url": by_acc[a]["url"], "accepted_et": fe.fmt_et(by_acc[a]["accepted_utc"]), "matched": by_acc[a]["matched"], "positions": by_acc[a]["positions"],
                         "unmatched_weight": by_acc[a]["unmatched_weight"], "unmatched": by_acc[a]["unmatched"]} for a, v in sources.items()],
            "max_filled_weight": max((g["filled_weight"] for g in gaps), default=None), "filled_from_market_cap": sorted({x for g in gaps for x in g["filled_from_market_cap"]}),
            "excluded": sorted({x for g in gaps for x in g["excluded"]}), "min_members_used": min((g["used"] for g in gaps), default=None),
        },
        "method": {
            "day": "Previous close to open on the old holdings, then fills at the open, then open to close on the new holdings.",
            "selection": "Stock selection uses the portfolio's sector weight, so it includes the interaction term.",
            "costs": "Commission and slippage are each counted once, against the opening price.",
            "linking": "Carino logarithmic linking, no residual.", "sharpe": f"Zero risk-free rate, {core.TRADING_DAYS} days a year, shown from {core.MIN_RISK_DAYS} days.",
            "turnover": "Bought plus sold value divided by net asset value, summed over days.",
        },
        "reconciliation": {"tolerance": RECON_TOL, "max_abs_error": worst, "ok": None if worst is None else bool(worst <= RECON_TOL)},
        "strategies": strategies,
    }
    return report


def save(report: dict[str, Any]) -> None:
    mode = report["mode"]
    fe._atomic_write_json(report_path(mode), report)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, daily = [], []
    for s in report["strategies"]:
        if not s["result"]:
            continue
        r, w = s["result"], report["common_window"]
        head = {"mode": mode, "strategy_id": s["strategy_id"]}
        summary.append({**head, "start": w["start"], "end": w["end"], "days": w["days"], **{k: r[k] for k in ("net_return", "spy_return", "excess_return")}, **r["effects"],
                        "reconciliation_error": r["reconciliation_error"], **{k: r["risk"][k] for k in ("avg_cash_weight", "max_sector_weight", "max_sector", "max_drawdown", "entry_turnover", "rebalance_turnover", "sharpe", "tracking_error")}})
        daily += [{**head, **{k: d[k] for k in ("date", "valuation_status", "net_return", "spy_return")}, **d["effects"], "reconciliation_error": d["reconciliation_error"],
                   "cumulative_excess": d["cumulative_excess"], **{f"cum_{k}": v for k, v in d["cumulative_effects"].items()}} for d in s["daily"]]
    for name, table in (("summary", summary), ("daily", daily)):
        path = OUT_DIR / f"{mode}_{name}.csv"
        if table:
            pd.DataFrame(table).to_csv(path, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ forward ledger
def live_books(market: Market, strategy_ids: list[str] | None = None) -> tuple[dict[str, dict[str, Any]], str, int]:
    """Verified ledger days with the holdings and fills rebuilt from the saved pre-open orders in `fe.FORWARD_DIR`."""
    period, first_dates, books = int(fe._load_frozen_strategy_cfg().rebalance_period), [], {}
    for sid in strategy_ids or STRATEGIES:
        snaps = sorted(fe.FORWARD_DIR.glob(f"live_pretrade_for_*_{sid}.json"))
        if not snaps:
            raise FileNotFoundError(f"No pre-open snapshot for {sid}")
        doc = json.loads(snaps[0].read_text(encoding="utf-8"))
        first_dates.append(doc["target_execution_date"])
        rows = fe.effective_ledger_rows(fe._load_daily_ledger_jsonl(fe.FORWARD_DIR / f"daily_ledger_{sid}.jsonl"),
                                        fe._load_daily_ledger_jsonl(fe.FORWARD_DIR / f"daily_ledger_corrections_{sid}.jsonl"))
        rows = [r for r in rows if r.get("pretrade_verified") is True]
        books[sid] = {"rows": rows, "trace": simulate(market, doc, rows, fe.verified_rebalance_targets(sid, doc["config_sha256"]), period) if rows else []}
    return books, max(first_dates), period


def simulate(market: Market, order: dict[str, Any], rows: list[dict[str, Any]], rebalances: dict[str, dict], period: int) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    fe._simulate_forward_from_pretrade(
        target_weights=order["target_weights"], signal_date=pd.Timestamp(order["signal_date"]), exec_date=pd.Timestamp(order["target_execution_date"]),
        eval_dates=[pd.Timestamp(r["date"]) for r in rows], **market.sim_inputs(),
        sector_map=market.sector_map, fee_bps=10.0, slip_bps=5.0, rebalance_period=period, rebalance_targets=rebalances, trace=trace)
    return trace


def run_live() -> dict[str, Any]:
    market = Market("2026-12-01")
    books, entry, period = live_books(market)
    report = build_report("live", market, books, {"label": "Forward results", "evidence": "Orders were on disk before the opening bell."})
    n = report["common_window"]["days"]
    report["data_quality_notes"] = fe._load_daily_ledger_jsonl(fe.DATA_QUALITY_NOTES_PATH)
    report["first_window"] = {"target_days": period, "completed_days": min(n, period), "complete": n >= period, "entry_date": entry, "expected_complete_date": fe.nth_nyse_trading_day(entry, period)}
    save(report)
    return report


# ------------------------------------------------------------------ historical replay
def run_replay(end: str, n_days: int, signals: str | None = None, tag: str = "replay") -> dict[str, Any]:
    """Run the frozen signals and frozen rules over past sessions. No order existed before those opens.

    `signals` is a folder with `<strategy>.parquet` files to use instead of the stored signals (counterfactuals).
    """
    cfg = fe._load_frozen_strategy_cfg()
    period = int(cfg.rebalance_period)
    market = Market(str((pd.Timestamp(end) - pd.Timedelta(days=int(n_days * 1.6) + 20)).date()))
    cal = market.calendar[market.calendar <= pd.Timestamp(end)]
    days, entry_signal = list(cal[-n_days:]), cal[-n_days - 1]
    codes = fe._load_sid_to_code_map()
    orig = json.loads(fe.ORIG_P41_META_PATH.read_text(encoding="utf-8"))["signals"]
    arms = {"orig_base32": orig["orig_p41_base32"], "orig_deepseek_pareto": orig["orig_p41_deepseek_pareto"],
            "challenger_ensemble_deepseek": json.loads(fe.TRAINING_MANIFEST_PATH.read_text(encoding="utf-8"))["arms"]["ensemble__base32_deepseek_pareto"]}
    spy_entry = float(market.open.loc[days[0], "SPY"]) * 1.0005 * 1.001
    spy_nav = [1.0] + [float(market.close.loc[d, "SPY"]) / spy_entry for d in days]
    books = {}
    for sid, arm in arms.items():
        panel = fe._load_arm_signal_panel({**arm, "signals_file": f"{signals}/{sid}.parquet"} if signals else arm, codes)
        _, weights, _ = fe._build_pretrade_target_weights(sig_panel=panel, signal_date=entry_signal, close_wide=market.sim_prices[0].loc[:entry_signal], sector_map=market.sector_map,
                                                          active_members=set(market.universe.members_on(entry_signal)), strat_cfg=cfg)
        rebalances: dict[str, dict] = {}

        def simulate_to(k: int, trace=None) -> dict[str, Any]:
            return fe._simulate_forward_from_pretrade(
                target_weights=weights, signal_date=entry_signal, exec_date=days[0], eval_dates=days[:k], **market.sim_inputs(),
                sector_map=market.sector_map, fee_bps=10.0, slip_bps=5.0, rebalance_period=period, rebalance_targets=rebalances, trace=trace)

        for k in range(period, n_days, period):                  # the same step the live engine takes after each fifth close
            sig = days[k - 1]
            order = fe._plan_next_rebalance(cfg, panel, sig, days[k], simulate_to(k), market.sim_prices[0].loc[:sig], market.sim_prices[2].loc[:sig], market.sector_map, set(market.universe.members_on(sig)))
            if order is None:
                log.warning("%s %s: no signals, holdings kept", sid, days[k].date())
                continue
            rebalances[str(days[k].date())] = order
        trace: list[dict[str, Any]] = []
        nav = [1.0] + [1.0 + p["net_return"] for p in simulate_to(n_days, trace)["daily_mark_to_market"]]
        books[sid] = {"trace": trace, "rows": [{"date": str(d.date()), "prev_nav_net": nav[i], "nav_net": nav[i + 1], "prev_spy_nav": spy_nav[i], "spy_nav": spy_nav[i + 1]} for i, d in enumerate(days)]}
    report = build_report(tag, market, books, {
        "label": "Historical replay" + (f", counterfactual signals from {signals}" if signals else ""), "evidence": "REPLAY_NO_PRETRADE_PROOF: frozen signals and rules run over past sessions. No order was saved before these opens, so this is not a forward result."})
    save(report)
    return report


def print_table(report: dict[str, Any]) -> None:
    w = report["common_window"]
    print(f"\n{report['label']}: {w['days']} common days {w['start']} to {w['end']}" + (f", stopped at {w['stopped_at']} ({w['reason']})" if w["stopped_at"] else ""))
    if "first_window" in report:
        print(f"First window: {report['first_window']}")
    done = {s["label"]: {**{k: s["result"][k] for k in ("net_return", "spy_return", "excess_return")}, **s["result"]["effects"], "reconciliation_error": s["result"]["reconciliation_error"]} for s in report["strategies"] if s["result"]}
    if done:
        print(pd.DataFrame(done).map(lambda v: f"{v * 100:+.4f}%").to_string())
    print("Reconciliation:", report["reconciliation"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true", help="historical replay instead of the forward ledger")
    ap.add_argument("--end", default="2026-12-14", help="last replay session")
    ap.add_argument("--days", type=int, default=60, help="replay length in sessions")
    ap.add_argument("--signals", help="folder with counterfactual <strategy>.parquet signals (needs --tag)")
    ap.add_argument("--tag", default="replay", help="name of the replay report")
    a = ap.parse_args()
    if a.signals and a.tag in ("replay", "live"):
        ap.error("--signals needs its own --tag, so the standard replay is not overwritten")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run_replay(a.end, a.days, a.signals, a.tag) if a.replay else run_live()
    print_table(report)
    return 1 if report["reconciliation"]["ok"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
