"""Check that the PIT lake, the Qlib store and the forward ledgers agree on prices, splits and dividends.

  1. Every bar since the first forward bar: adjusted open/close and factor in the lake vs Qlib.
  2. Every split and dividend since then: the adjusted return equals the traded return plus the event, once.
  3. Every recorded ledger day (with corrections applied): net value recomputed from lake prices alone.

Read-only for the lake, Qlib, orders and ledgers; writes only its own report.

  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.reconcile_forward_prices
"""
from __future__ import annotations

import json
import sys
from typing import Any

import pandas as pd

from pit_data.store import PITDataStore
from qlib_engine.backtest.runner import ensure_qlib_initialized
from qlib_engine.benchmarks import forward_shadow_engine as fe
from qlib_engine.benchmarks.run_low_turnover_study import _load_sid_to_code_map

PRICE_TOL, RETURN_TOL, NAV_TOL = 1e-6, 1e-6, 5e-6
REPORT_PATH = fe.BENCH_DIR / "forward_price_reconciliation.json"


def _lake_bars(start: str) -> pd.DataFrame:
    p = PITDataStore().get_prices(start_date=start)
    p["date"] = pd.to_datetime(p["trade_date"])
    p["code"] = p["security_id"].astype(str).map(_load_sid_to_code_map())
    return p.dropna(subset=["code"]).sort_values(["code", "date"])


def compare_with_qlib(lake: pd.DataFrame, qlib: pd.DataFrame) -> dict[str, Any]:
    m = lake.set_index(["code", "date"])[["adj_open", "adj_close", "adj_factor"]].join(qlib, how="outer")
    gaps = {a: float((m[b] / m[a] - 1).abs().max()) for a, b in (("adj_open", "$open"), ("adj_close", "$close"), ("adj_factor", "$factor"))}
    missing = int(m[["adj_close", "$close"]].isna().any(axis=1).sum())
    return {"bars": int(len(m)), "missing_on_one_side": missing, "max_relative_gap": gaps, "ok": missing == 0 and max(gaps.values()) <= PRICE_TOL}


def check_events(lake: pd.DataFrame, since: pd.Timestamp) -> dict[str, Any]:
    """adjusted return - (close * split + dividend) / previous close, net of same-day reinvestment, must be zero."""
    g = lake.groupby("code")
    prev, adj_ret = g["close"].shift(1), g["adj_close"].pct_change()
    ev = lake[(lake["date"] >= since) & prev.notna() & ((lake["div_cash"] > 0) | (lake["split_factor"] != 1.0))]
    y = ev["div_cash"] * ev["split_factor"] / prev[ev.index]
    expected = ev["close"] * ev["split_factor"] / prev[ev.index] / (1 - y) - 1
    err = (adj_ret[ev.index] - expected).abs()
    # A day without an event must have no factor change, or a dividend or split is missing from the event columns
    silent = lake[(lake["date"] >= since) & prev.notna() & ~lake.index.isin(ev.index)]
    drift = (g["adj_factor"].pct_change()[silent.index]).abs()
    rows = [{"ticker": r.code, "date": str(r.date.date()), "dividend": r.div_cash, "split": r.split_factor,
             "traded_return": round(r.close / prev[i] - 1, 6), "total_return": round(adj_ret[i], 6), "error": float(err[i])} for i, r in zip(ev.index, ev.itertuples())]
    bad = [r for r in rows if r["error"] > 1e-5] + [{"ticker": lake.at[i, "code"], "date": str(lake.at[i, "date"].date()), "factor_change": float(v)} for i, v in drift[drift > 2e-5].items()]
    return {"events": len(rows), "splits": int((ev["split_factor"] != 1).sum()), "dividends": int((ev["div_cash"] > 0).sum()), "max_error": float(err.max()) if len(err) else 0.0, "unexplained": bad, "ok": not bad, "rows": rows}


def check_ledgers(lake: pd.DataFrame) -> list[dict[str, Any]]:
    wide = {f: lake.pivot(index="date", columns="code", values=f"adj_{f}") for f in ("open", "close", "factor")}
    cfg = fe._load_frozen_strategy_cfg()
    out = []
    for first in sorted(fe.FORWARD_DIR.glob("live_pretrade_for_*.json")):
        doc = json.loads(first.read_text(encoding="utf-8"))
        sid, entry = doc["strategy_id"], pd.Timestamp(doc["target_execution_date"])
        corrections = fe._load_daily_ledger_jsonl(fe.FORWARD_DIR / f"daily_ledger_corrections_{sid}.jsonl")
        rows = fe.effective_ledger_rows(fe._load_daily_ledger_jsonl(fe.FORWARD_DIR / f"daily_ledger_{sid}.jsonl"), corrections)
        res = {"strategy_id": sid, "entry_date": str(entry.date()), "recorded_days": len(rows), "corrected_days": sorted({c["date"] for c in corrections})}
        if not rows:
            out.append({**res, "max_nav_gap": None, "ok": True, "note": "No live day recorded yet."})
            continue
        sim = fe._simulate_forward_from_pretrade(
            target_weights=doc["target_weights"], signal_date=pd.Timestamp(doc["signal_date"]), exec_date=entry,
            eval_dates=[pd.Timestamp(r["date"]) for r in rows], open_wide=wide["open"], close_wide=wide["close"], factor_wide=wide["factor"],
            sector_map={}, fee_bps=10.0, slip_bps=5.0, rebalance_period=int(cfg.rebalance_period),
            rebalance_targets=fe.verified_rebalance_targets(sid, doc["config_sha256"]),
        )
        gap = max(abs(1 + p["net_return"] - float(r["nav_net"])) for p, r in zip(sim["daily_mark_to_market"], rows))
        out.append({**res, "max_nav_gap": gap, "ok": gap <= NAV_TOL})
    return out


def reconcile() -> dict[str, Any]:
    ensure_qlib_initialized()
    from qlib.data import D

    store = PITDataStore()
    first = pd.Timestamp(store.catalog.query_df("SELECT MIN(trade_date) AS d FROM prices_daily WHERE source LIKE '%_forward'")["d"].iloc[0])
    lake = _lake_bars(str((first - pd.Timedelta(days=10)).date())).reset_index(drop=True)
    q = D.features(D.instruments("all"), ["$open", "$close", "$factor"], start_time=lake["date"].min(), end_time=lake["date"].max())
    q.index = q.index.set_names(["code", "date"])
    report = {
        "checked_at_et": fe.fmt_et(fe.now_et()), "first_forward_bar": str(first.date()), "last_bar": str(lake["date"].max().date()),
        "lake_vs_qlib": compare_with_qlib(lake, q.dropna(how="all")), "corporate_actions": check_events(lake, first), "ledgers": check_ledgers(lake),
    }
    report["ok"] = report["lake_vs_qlib"]["ok"] and report["corporate_actions"]["ok"] and all(x["ok"] for x in report["ledgers"])
    fe._atomic_write_json(REPORT_PATH, report)
    return report


if __name__ == "__main__":
    res = reconcile()
    print(json.dumps({**res, "corporate_actions": {k: v for k, v in res["corporate_actions"].items() if k != "rows"}}, indent=2, ensure_ascii=False))
    sys.exit(0 if res["ok"] else 1)
