"""$1,000,000 Institutional Long-Only AI Paper-Trading Fund Ledger & Benchmark Engine.

Tracks a live forward-looking paper portfolio starting at $1,000,000 USD with:
  * Strict Long-Only execution (`cash >= 0`) and realistic 10 bps one-way transaction costs
  * Deterministic Risk Guardrails: 10% max single stock, 18% max correlated cluster (stocks whose market-neutral
    60-day returns correlate >= 0.75 with each other), 30% max GICS sector, SPY market-regime cash floor; share
    counts leave room for commissions, so no cap is exceeded after costs
  * Automatic 2.0x ATR(20) stop-loss enforcement on every mark-to-market update
  * Parallel $1,000,000 live benchmarks anchored to the same inception date:
      1) SPY Buy-and-Hold
      2) Pure-Quant HRP Portfolio (auto-rebalanced every 5 trading days using portfolio.optimizer.build_portfolio)
  * Dual persistence: MongoDB collections (`paper_fund_*`) or local FileStore JSON/JSONL files
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from portfolio.optimizer import build_portfolio
from portfolio.risk import market_regime

DEFAULT_FUND_ID = "ai_alpha_1m"
DEFAULT_CONFIG = {
    "fund_id": DEFAULT_FUND_ID,
    "fund_name": "AlphaPulse AI $1M Paper Fund",
    "initial_capital": 1_000_000.0,
    "mode": "long_only",
    "max_single_weight": 0.10,
    "max_sector_weight": 0.30,
    "max_cluster_weight": 0.18,     # combined cap on a cluster of highly correlated stocks
    "cluster_corr": 0.75,           # every pair in a cluster has residual (market-neutral) correlation >= this
    "corr_window": 60,              # trading days of returns used for the correlations
    "cost_bps": 10.0,
    "min_trade_usd": 2_500.0,
    "rebalance_band": 0.02,         # resize a held position only when its weight moves by >= 2 points (no churn)
    "atr_stop_mult": 2.0,           # stop = highest price since entry - 2 x ATR20 (a trailing stop: it only moves up)
    "take_profit_min_pct": 0.08,    # take profit once a gain reaches max(8%, 3 x ATR20 as % of cost) ...
    "take_profit_atr_mult": 3.0,
    "take_profit_fraction": 0.5,    # ... by selling half; the trailing stop then protects the rest
    "review_max_days": 5,           # AI review at least every 5 trading days (the model's forecast horizon)
    "review_idle_cash": 0.10,       # AI review when cash exceeds the regime floor by more than this
    "hrp_rebalance_days": 5,
    "regime_cash_floors": {"normal": 0.0, "cautious": 0.15, "high_stress": 0.35},
}


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


# ------------------------------------------------------------------ persistence helpers (MongoDB or FileStore)
def _load_state(store, fund_id: str = DEFAULT_FUND_ID) -> dict | None:
    if hasattr(store, "db"):
        return store.db["paper_fund_state"].find_one({"fund_id": fund_id}, {"_id": 0})
    p = Path(store.folder) / f"paper_fund_state_{fund_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _save_state(store, state: dict) -> None:
    doc = _clean_json(state)
    fid = doc["fund_id"]
    if hasattr(store, "db"):
        store.db["paper_fund_state"].replace_one({"fund_id": fid}, doc, upsert=True)
    else:
        p = Path(store.folder) / f"paper_fund_state_{fid}.json"
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _load_records(store, kind: str, fund_id: str = DEFAULT_FUND_ID, limit: int | None = None,
                  sort_field: str = "created_at", ascending: bool = False) -> list[dict]:
    coll = f"paper_fund_{kind}"
    if hasattr(store, "db"):
        cur = store.db[coll].find({"fund_id": fund_id}, {"_id": 0}).sort(sort_field, 1 if ascending else -1)
        if limit:
            cur = cur.limit(limit)
        return list(cur)
    p = Path(store.folder) / f"{coll}_{fund_id}.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
            if d.get("fund_id") == fund_id:
                rows.append(d)
        except ValueError:
            continue
    rows.sort(key=lambda r: str(r.get(sort_field) or ""), reverse=not ascending)
    return rows[:limit] if limit else rows


def _append_records(store, kind: str, rows: list[dict]) -> None:
    if not rows:
        return
    coll = f"paper_fund_{kind}"
    cleaned = [_clean_json(r) for r in rows]
    if hasattr(store, "db"):
        store.db[coll].insert_many(cleaned)
    else:
        fid = cleaned[0]["fund_id"]
        p = Path(store.folder) / f"{coll}_{fid}.jsonl"
        with p.open("a", encoding="utf-8") as fh:
            for r in cleaned:
                fh.write(json.dumps(r) + "\n")


def _upsert_nav(store, nav_row: dict) -> None:
    doc = _clean_json(nav_row)
    fid, dt = doc["fund_id"], doc["date"]
    if hasattr(store, "db"):
        store.db["paper_fund_nav"].replace_one({"fund_id": fid, "date": dt}, doc, upsert=True)
    else:
        p = Path(store.folder) / f"paper_fund_nav_{fid}.jsonl"
        existing = _load_records(store, "nav", fid, sort_field="date", ascending=True)
        by_date = {r["date"]: r for r in existing}
        by_date[dt] = doc
        ordered = [by_date[k] for k in sorted(by_date)]
        with p.open("w", encoding="utf-8") as fh:
            for r in ordered:
                fh.write(json.dumps(r) + "\n")


def _clear_fund(store, fund_id: str = DEFAULT_FUND_ID) -> None:
    if hasattr(store, "db"):
        for kind in ("state", "nav", "trades", "decisions"):
            store.db[f"paper_fund_{kind}"].delete_many({"fund_id": fund_id})
    else:
        folder = Path(store.folder)
        for name in (f"paper_fund_state_{fund_id}.json", f"paper_fund_nav_{fund_id}.jsonl",
                     f"paper_fund_trades_{fund_id}.jsonl", f"paper_fund_decisions_{fund_id}.jsonl"):
            p = folder / name
            if p.exists():
                p.unlink()


# ------------------------------------------------------------------ market price & ATR helpers
def _latest_prices_and_atr(prices: pd.DataFrame, quotes: dict | None = None) -> tuple[str, dict[str, float], dict[str, float]]:
    """Return (latest_bar_date, {ticker: latest_price}, {ticker: atr20_dollars})."""
    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    px = px.sort_values(["ticker", "date"])
    last_date = f"{px.date.max():%Y-%m-%d}"

    latest_px: dict[str, float] = {}
    atr20: dict[str, float] = {}
    for tk, g in px.groupby("ticker", sort=False):
        tail = g.tail(25)
        c = tail.adjClose.to_numpy(dtype=np.float64)
        if len(c) == 0 or not np.isfinite(c[-1]) or c[-1] <= 0:
            continue
        p_last = float(c[-1])
        # Use fresh delayed intraday quote if available and finite
        if quotes and tk in quotes and quotes[tk].get("price"):
            qp = float(quotes[tk]["price"])
            if np.isfinite(qp) and qp > 0:
                p_last = qp
        latest_px[tk] = p_last
        if {"adjHigh", "adjLow"}.issubset(tail.columns) and len(c) >= 2:
            h = tail.adjHigh.to_numpy(dtype=np.float64)
            lo = tail.adjLow.to_numpy(dtype=np.float64)
            prev_c = np.roll(c, 1)
            prev_c[0] = c[0]
            tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
            a = float(np.nanmean(tr[-20:])) if np.isfinite(tr).any() else p_last * 0.02
            atr20[tk] = max(a, p_last * 0.005)
        else:
            atr20[tk] = p_last * 0.02
    return last_date, latest_px, atr20


def correlated_clusters(
    prices: pd.DataFrame,
    tickers,
    window: int = DEFAULT_CONFIG["corr_window"],
    threshold: float = DEFAULT_CONFIG["cluster_corr"],
    market: str = "SPY",
) -> list[dict]:
    """Groups of stocks that move together beyond the market, e.g. three oil refiners.

    Correlations are computed on market-neutral returns (each stock's daily return minus beta x SPY return over the
    last `window` days), because in a stressed market raw correlations of almost all stocks rise together and would
    link unrelated names. Clusters use complete linkage: every pair inside a cluster has a correlation of at least
    `threshold`, so one stock cannot chain two unrelated groups together. Only clusters of two or more stocks are
    returned, each as {"tickers": [...], "min_corr": float}.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    names = sorted({str(t).upper() for t in tickers})
    if len(names) < 2:
        return []
    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    wide = px.pivot_table(index="date", columns="ticker", values="adjClose").sort_index()
    if market not in wide.columns:
        return []
    rets = wide.pct_change().iloc[-window:]
    m = rets[market]
    cols = [t for t in names if t in rets.columns and rets[t].notna().sum() >= max(20, window // 2)]
    if len(cols) < 2:
        return []
    resid = {}
    for t in cols:
        pair = pd.concat([rets[t], m], axis=1).dropna()
        b = np.cov(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1] / max(pair.iloc[:, 1].var(), 1e-12)
        resid[t] = rets[t] - b * m
    corr = pd.DataFrame(resid).corr().fillna(0.0)
    dist = squareform((1.0 - corr.to_numpy()).clip(0.0), checks=False)
    labels = fcluster(linkage(dist, method="complete"), t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for t, lab in zip(corr.index, labels):
        groups.setdefault(int(lab), []).append(t)
    out = []
    for g in groups.values():
        if len(g) > 1:
            sub = corr.loc[g, g].to_numpy()
            out.append({"tickers": sorted(g), "min_corr": round(float(sub[np.triu_indices(len(g), 1)].min()), 3)})
    return out


def _project_weights(
    raw_weights: dict[str, float],
    sector_map: dict[str, str],
    max_single: float,
    max_sector: float,
    max_invested: float,
    clusters: list[dict] | None = None,
    max_cluster: float = DEFAULT_CONFIG["max_cluster_weight"],
) -> tuple[dict[str, float], list[str]]:
    """Enforce long-only, single-name cap, correlated-cluster cap, GICS sector cap and the regime exposure ceiling.

    Every step only scales weights down, so a later step never breaks an earlier cap.
    """
    notes: list[str] = []
    clean: dict[str, float] = {}
    for tk, w in raw_weights.items():
        t = str(tk).upper().strip()
        if t not in sector_map:
            notes.append(f"Dropped unknown ticker {t}")
            continue
        wf = float(w or 0.0)
        if not math.isfinite(wf) or wf <= 1e-4:
            continue
        if wf > max_single + 1e-6:
            notes.append(f"Capped {t} from {100 * wf:.1f}% to {100 * max_single:.0f}% single-name limit")
            wf = max_single
        clean[t] = wf

    # Correlated-cluster caps (e.g. three refiners that are one bet on refining margins)
    for cl in clusters or []:
        members = [t for t in cl["tickers"] if t in clean]
        tot = sum(clean[t] for t in members)
        if len(members) > 1 and tot > max_cluster + 1e-6:
            scale = max_cluster / tot
            notes.append(f"Scaled correlated cluster {' + '.join(members)} (market-neutral correlation >= "
                         f"{cl['min_corr']:.2f}) from {100 * tot:.1f}% to {100 * max_cluster:.0f}%")
            for t in members:
                clean[t] *= scale

    # Sector caps
    sec_totals: dict[str, float] = {}
    for t, w in clean.items():
        s = sector_map.get(t, "Unknown")
        sec_totals[s] = sec_totals.get(s, 0.0) + w
    for s, tot in sec_totals.items():
        if tot > max_sector + 1e-6:
            scale = max_sector / tot
            notes.append(f"Scaled {s} sector from {100 * tot:.1f}% to {100 * max_sector:.0f}% sector cap")
            for t in list(clean):
                if sector_map.get(t, "Unknown") == s:
                    clean[t] *= scale

    # Market regime gross ceiling
    gross = sum(clean.values())
    if gross > max_invested + 1e-6 and gross > 0:
        scale = max_invested / gross
        notes.append(f"Scaled total invested weight from {100 * gross:.1f}% to {100 * max_invested:.0f}% (regime cash floor)")
        clean = {t: w * scale for t, w in clean.items()}

    clean = {t: round(w, 6) for t, w in clean.items() if w >= 0.002}
    return clean, notes


# ------------------------------------------------------------------ exit rules (code, no LLM)
def _exit_rules(st: dict, holdings: dict, latest_px: dict, atr20: dict, as_of: str, cash: float,
                realized: float, total_comm: float, fund_id: str) -> tuple[list[dict], float, float, float]:
    """Trailing stop and take-profit for every holding, at the latest price (daily close or intraday quote).

    1. Trailing stop: the stop is the highest price since entry minus atr_stop_mult x ATR20. It only moves up, so
       a stock that has risen a lot is sold once it gives back about two ATRs from its high.
    2. Take profit: once the gain reaches max(take_profit_min_pct, take_profit_atr_mult x ATR20 / cost), half the
       position is sold, once per position; the trailing stop protects the rest.
    `holdings` is changed in place; returns (trades, cash, realized, total_commission).
    """
    cost_rate = float(st.get("cost_bps", 10.0)) / 1e4
    atr_mult = float(st.get("atr_stop_mult", DEFAULT_CONFIG["atr_stop_mult"]))
    tp_min = float(st.get("take_profit_min_pct", DEFAULT_CONFIG["take_profit_min_pct"]))
    tp_atr = float(st.get("take_profit_atr_mult", DEFAULT_CONFIG["take_profit_atr_mult"]))
    tp_frac = float(st.get("take_profit_fraction", DEFAULT_CONFIG["take_profit_fraction"]))
    trades: list[dict] = []

    def sell(tk, sh, p, side, reason):
        nonlocal cash, realized, total_comm
        pos = holdings[tk]
        notional = sh * p
        comm = notional * cost_rate
        pnl = (p - float(pos["avg_cost"])) * sh - comm
        cash += notional - comm
        realized += pnl
        total_comm += comm
        trades.append({
            "trade_id": uuid.uuid4().hex[:12], "fund_id": fund_id, "created_at": _utcnow(), "date": as_of,
            "ticker": tk, "side": side, "shares": int(sh), "price": round(p, 4),
            "notional_usd": round(notional, 2), "commission_usd": round(comm, 2),
            "realized_pnl_usd": round(pnl, 2), "reason": reason,
        })
        rem = int(pos["shares"]) - int(sh)
        if rem <= 0:
            del holdings[tk]
        else:
            pos["shares"] = rem

    for tk in list(holdings):
        pos = holdings[tk]
        p = latest_px.get(tk)
        if not p or p <= 0:
            continue
        cost = float(pos["avg_cost"])
        atr = float(atr20.get(tk, p * 0.02))
        peak = max(float(pos.get("peak_price") or cost), p)
        pos["peak_price"] = round(peak, 4)
        trail = round(peak - atr_mult * atr, 2)
        stop = max(float(pos.get("stop_loss") or 0.0), trail)
        pos["stop_loss"] = stop
        gain = p / cost - 1.0
        if p <= stop:
            side = "TRAIL_STOP" if stop > cost else "STOP_LOSS"
            sell(tk, int(pos["shares"]), p, side,
                 f"{'Trailing' if side == 'TRAIL_STOP' else 'ATR'} stop: price ${p:.2f} <= stop ${stop:.2f} "
                 f"(high since entry ${peak:.2f}, {atr_mult:g} x ATR20 ${atr:.2f}); gain {100 * gain:+.1f}%")
            continue
        threshold = max(tp_min, tp_atr * atr / cost)
        if not pos.get("take_profit_done") and gain >= threshold:
            sh = int(math.floor(int(pos["shares"]) * tp_frac))
            if sh > 0:
                pos["take_profit_done"] = True
                sell(tk, sh, p, "TAKE_PROFIT",
                     f"Take profit: gain {100 * gain:+.1f}% >= {100 * threshold:.1f}% "
                     f"(max of {100 * tp_min:.0f}% and {tp_atr:g} x ATR20); sold {int(100 * tp_frac)}%, "
                     f"trailing stop ${stop:.2f} protects the rest")
    return trades, cash, realized, total_comm


def quote_session_date(quotes: dict | None) -> str | None:
    """Trading date of the latest quote (YYYY-MM-DD), or None without quotes."""
    days = [str(v.get("session_date") or v.get("quote_time") or "")[:10] for v in (quotes or {}).values()]
    days = [d for d in days if d]
    return max(days) if days else None


def intraday_review(store, prices: pd.DataFrame, universe_df: pd.DataFrame, quotes: dict,
                    fund_id: str = DEFAULT_FUND_ID) -> dict:
    """Hourly check between closes: trailing stops and take profit at the latest (delayed) quotes.

    Only exits are made here, by code; no NAV row is written (the daily mark-to-market does that at the close).
    """
    st = _load_state(store, fund_id)
    if not st or not st.get("holdings"):
        return {"paper_fund_intraday": "no holdings"}
    _, latest_px, atr20 = _latest_prices_and_atr(prices, quotes=quotes)
    as_of = quote_session_date(quotes) or f"{pd.Timestamp.utcnow():%Y-%m-%d}"
    holdings = dict(st["holdings"])
    trades, cash, realized, comm = _exit_rules(
        st, holdings, latest_px, atr20, as_of, float(st["cash"]), float(st.get("realized_pnl", 0.0)),
        float(st.get("total_commission", 0.0)), fund_id)
    st.update(holdings=holdings, cash=round(cash, 2), realized_pnl=round(realized, 2),
              total_commission=round(comm, 2), last_intraday_check=_utcnow(),
              exits_since_review=int(st.get("exits_since_review") or 0) + len(trades))
    _save_state(store, st)
    if trades:
        _append_records(store, "trades", trades)
    return {"paper_fund_intraday_exits": [f"{t['side']} {t['ticker']} {t['shares']}" for t in trades]}


def ai_review_reasons(st: dict, as_of: str, regime: str, cash_floor: float) -> list[str]:
    """Why the AI manager should review the fund today (empty list: no review needed).

    Event driven instead of a fixed weekly date: after an exit freed cash, when cash sits idle well above the
    regime floor, when the market regime changed, or when the last review is older than the forecast horizon.
    """
    reasons = []
    last = st.get("last_rebalance_date") or st.get("last_rebalance_at")
    if not last:
        return ["the fund has not been invested yet"]
    last_day = str(last)[:10]
    if last_day >= as_of:
        return []                                   # at most one AI review per trading day
    days = int(np.busday_count(last_day, as_of))
    if days >= int(st.get("review_max_days", DEFAULT_CONFIG["review_max_days"])):
        reasons.append(f"{days} trading days since the last review (forecast horizon 5)")
    equity = max(float(st.get("equity") or 0.0), 1.0)
    cash_pct = float(st.get("cash", 0.0)) / equity
    idle = float(st.get("review_idle_cash", DEFAULT_CONFIG["review_idle_cash"]))
    if cash_pct > cash_floor + idle:
        reasons.append(f"cash {100 * cash_pct:.0f}% is more than {100 * idle:.0f} points above the "
                       f"{100 * cash_floor:.0f}% regime floor")
    if st.get("last_rebalance_regime") and st["last_rebalance_regime"] != regime:
        reasons.append(f"market regime changed from {st['last_rebalance_regime']} to {regime}")
    if st.get("exits_since_review"):
        reasons.append(f"{st['exits_since_review']} stop / take-profit exits since the last review")
    return reasons


# ------------------------------------------------------------------ HRP benchmark helper
def _rebalance_hrp_book(
    bench_state: dict,
    as_of: str,
    latest_px: dict[str, float],
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    forecasts: pd.DataFrame | None,
    cfg: dict,
) -> dict:
    """Update the parallel $1M Pure-Quant HRP benchmark (rebalanced every 5 trading days with 10 bps cost)."""
    b = dict(bench_state)
    holdings = dict(b.get("holdings") or {})
    cash = float(b.get("cash", cfg["initial_capital"]))
    equity = cash + sum(sh * latest_px.get(t, 0.0) for t, sh in holdings.items())

    last_reb = b.get("last_rebalance_date")
    days_since = 999
    if last_reb:
        days_since = int(np.busday_count(last_reb, as_of)) if as_of >= last_reb else 0

    if forecasts is not None and not forecasts.empty and (not holdings or days_since >= cfg["hrp_rebalance_days"]):
        try:
            opt = build_portfolio(
                forecasts, prices, universe_df,
                method="hrp", mode="long_only", top_k=15,
                capital=equity, max_single_weight=cfg["max_single_weight"],
                max_sector_weight=cfg["max_sector_weight"], apply_regime_gate=True,
            )
            targets = {h["ticker"]: float(h["weight"]) for h in opt["holdings"] if float(h["weight"]) > 0}
            cost_rate = cfg["cost_bps"] / 1e4
            new_holdings: dict[str, int] = {}
            traded_usd = 0.0
            for t in set(holdings) | set(targets):
                p = latest_px.get(t, 0.0)
                if p <= 0:
                    continue
                cur_sh = int(holdings.get(t, 0))
                tgt_sh = int(math.floor((targets.get(t, 0.0) * equity) / (p * (1.0 + cost_rate))))
                traded_usd += abs(tgt_sh - cur_sh) * p
                if tgt_sh > 0:
                    new_holdings[t] = tgt_sh
            commission = traded_usd * cost_rate
            invested = sum(sh * latest_px[t] for t, sh in new_holdings.items())
            cash = max(0.0, equity - invested - commission)
            b["holdings"] = new_holdings
            b["cash"] = round(cash, 2)
            b["last_rebalance_date"] = as_of
            b["equity"] = round(cash + invested, 2)
            return b
        except Exception:
            pass

    b["equity"] = round(equity, 2)
    return b


# ------------------------------------------------------------------ core lifecycle
def get_or_init_fund(
    store,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    quotes: dict | None = None,
    fund_id: str = DEFAULT_FUND_ID,
) -> dict:
    """Return existing fund state or initialize a brand-new $1,000,000 live paper fund."""
    st = _load_state(store, fund_id)
    if st is not None:
        return st

    last_date, latest_px, _ = _latest_prices_and_atr(prices, quotes=quotes)
    cap = float(DEFAULT_CONFIG["initial_capital"])
    spy_px = float(latest_px.get("SPY", 0.0))
    spy_shares = (cap / spy_px) if spy_px > 0 else 0.0

    hrp_bench = _rebalance_hrp_book(
        {"cash": cap, "holdings": {}, "equity": cap, "last_rebalance_date": None},
        last_date, latest_px, prices, universe_df, forecasts, DEFAULT_CONFIG,
    )

    st = {
        **DEFAULT_CONFIG,
        "fund_id": fund_id,
        "created_at": _utcnow(),
        "inception_date": last_date,
        "last_mtm_date": last_date,
        "last_rebalance_at": None,
        "cash": cap,
        "equity": cap,
        "realized_pnl": 0.0,
        "total_commission": 0.0,
        "holdings": {},          # ticker -> {shares, avg_cost, stop_loss, entry_date, conviction, thesis}
        "spy_benchmark": {"start_price": round(spy_px, 4), "shares": spy_shares, "equity": cap},
        "hrp_benchmark": hrp_bench,
    }
    _save_state(store, st)
    _upsert_nav(store, {
        "fund_id": fund_id,
        "date": last_date,
        "updated_at": _utcnow(),
        "equity": cap,
        "cash": cap,
        "invested": 0.0,
        "spy_nav": cap,
        "hrp_nav": round(float(hrp_bench.get("equity", cap)), 2),
        "n_positions": 0,
    })
    return st


def reset_fund(
    store,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    quotes: dict | None = None,
    initial_capital: float = 1_000_000.0,
    fund_id: str = DEFAULT_FUND_ID,
) -> dict:
    _clear_fund(store, fund_id)
    st = get_or_init_fund(store, prices, universe_df, forecasts=forecasts, quotes=quotes, fund_id=fund_id)
    if abs(initial_capital - st["initial_capital"]) > 1.0:
        cap = float(initial_capital)
        last_date, latest_px, _ = _latest_prices_and_atr(prices, quotes=quotes)
        spy_px = float(latest_px.get("SPY", 0.0))
        st["initial_capital"] = cap
        st["cash"] = cap
        st["equity"] = cap
        st["spy_benchmark"] = {"start_price": round(spy_px, 4), "shares": (cap / spy_px) if spy_px > 0 else 0.0, "equity": cap}
        st["hrp_benchmark"] = _rebalance_hrp_book(
            {"cash": cap, "holdings": {}, "equity": cap, "last_rebalance_date": None},
            last_date, latest_px, prices, universe_df, forecasts, {**DEFAULT_CONFIG, "initial_capital": cap},
        )
        _save_state(store, st)
        _upsert_nav(store, {
            "fund_id": fund_id, "date": last_date, "updated_at": _utcnow(),
            "equity": cap, "cash": cap, "invested": 0.0,
            "spy_nav": cap, "hrp_nav": round(float(st["hrp_benchmark"]["equity"]), 2), "n_positions": 0,
        })
    return st


def mark_to_market(
    store,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    quotes: dict | None = None,
    check_stops: bool = True,
    fund_id: str = DEFAULT_FUND_ID,
) -> dict:
    """Revalue holdings and benchmarks at latest prices, enforce ATR stop-losses, and record today's NAV.

    With intraday quotes the state is revalued at those quotes, but no NAV row is written: NAV rows are closes only
    (the daily update writes the row once the session's close is in `prices`).
    """
    st = get_or_init_fund(store, prices, universe_df, forecasts=forecasts, quotes=quotes, fund_id=fund_id)
    last_date, latest_px, _ = _latest_prices_and_atr(prices, quotes=quotes)
    trade_day = quote_session_date(quotes) or last_date
    cost_rate = float(st.get("cost_bps", 10.0)) / 1e4

    holdings = dict(st.get("holdings") or {})
    cash = float(st["cash"])
    realized = float(st.get("realized_pnl", 0.0))
    total_comm = float(st.get("total_commission", 0.0))
    stop_trades: list[dict] = []

    if check_stops and holdings:
        _, _, atr20 = _latest_prices_and_atr(prices, quotes=quotes)
        stop_trades, cash, realized, total_comm = _exit_rules(
            st, holdings, latest_px, atr20, trade_day, cash, realized, total_comm, fund_id)

    if stop_trades:
        _append_records(store, "trades", stop_trades)
        st["exits_since_review"] = int(st.get("exits_since_review") or 0) + len(stop_trades)

    invested = sum(int(pos["shares"]) * latest_px.get(tk, float(pos["avg_cost"])) for tk, pos in holdings.items())
    equity = cash + invested

    spy_b = dict(st.get("spy_benchmark") or {})
    spy_px = latest_px.get("SPY")
    if spy_px and spy_b.get("shares"):
        spy_nav = float(spy_b["shares"]) * spy_px
    else:
        spy_nav = float(st["initial_capital"])
    spy_b["equity"] = round(spy_nav, 2)

    hrp_b = _rebalance_hrp_book(
        st.get("hrp_benchmark") or {"cash": st["initial_capital"], "holdings": {}, "equity": st["initial_capital"]},
        last_date, latest_px, prices, universe_df, forecasts, st,
    )

    st["holdings"] = holdings
    st["cash"] = round(cash, 2)
    st["equity"] = round(equity, 2)
    st["realized_pnl"] = round(realized, 2)
    st["total_commission"] = round(total_comm, 2)
    st["spy_benchmark"] = spy_b
    st["hrp_benchmark"] = hrp_b
    if quotes:                                       # intraday valuation: keep the close NAV rows as they are
        _save_state(store, st)
        return st
    st["last_mtm_date"] = last_date
    _save_state(store, st)

    _upsert_nav(store, {
        "fund_id": fund_id,
        "date": last_date,
        "updated_at": _utcnow(),
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "invested": round(invested, 2),
        "spy_nav": round(spy_nav, 2),
        "hrp_nav": round(float(hrp_b["equity"]), 2),
        "n_positions": len(holdings),
    })
    return st


def execute_target_weights(
    store,
    raw_targets: dict[str, float],
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    decision_meta: dict,
    forecasts: pd.DataFrame | None = None,
    quotes: dict | None = None,
    theses: dict[str, str] | None = None,
    convictions: dict[str, str] | None = None,
    fund_id: str = DEFAULT_FUND_ID,
) -> dict:
    """Validate target weights through deterministic risk guardrails, execute orders with 10 bps cost, and log decision."""
    st = mark_to_market(store, prices, universe_df, forecasts=forecasts, quotes=quotes, check_stops=True, fund_id=fund_id)
    last_date, latest_px, atr20 = _latest_prices_and_atr(prices, quotes=quotes)
    book_date = quote_session_date(quotes) or last_date     # trades at intraday quotes belong to the quote session
    sec_map = dict(zip(universe_df.ticker, universe_df.sector))

    reg = market_regime(prices)
    cash_floor = float((st.get("regime_cash_floors") or DEFAULT_CONFIG["regime_cash_floors"]).get(reg["regime"], 0.0))
    max_invested = max(0.0, 1.0 - cash_floor)

    max_single = float(st["max_single_weight"])
    max_sector = float(st["max_sector_weight"])
    max_cluster = float(st.get("max_cluster_weight", DEFAULT_CONFIG["max_cluster_weight"]))
    holdings = dict(st.get("holdings") or {})
    clusters = correlated_clusters(
        prices, set(holdings) | {str(t).upper() for t in raw_targets},
        window=int(st.get("corr_window", DEFAULT_CONFIG["corr_window"])),
        threshold=float(st.get("cluster_corr", DEFAULT_CONFIG["cluster_corr"])),
    )
    targets, guardrail_notes = _project_weights(
        raw_targets, sec_map, max_single=max_single, max_sector=max_sector,
        max_invested=max_invested, clusters=clusters, max_cluster=max_cluster,
    )

    cash = float(st["cash"])
    equity = cash + sum(int(pos["shares"]) * latest_px.get(tk, float(pos["avg_cost"])) for tk, pos in holdings.items())
    cost_rate = float(st.get("cost_bps", 10.0)) / 1e4
    # Commissions shrink equity after the trades. Sizing on equity x (1 - 2 x cost) covers the worst case (selling
    # and buying the whole book), so a position sized to a cap stays within the cap after costs.
    sizing_equity = equity * (1.0 - 2.0 * cost_rate)
    cur_w = {tk: int(pos["shares"]) * latest_px.get(tk, float(pos["avg_cost"])) / max(equity, 1.0)
             for tk, pos in holdings.items()}
    over_cap: set[str] = {tk for tk, w in cur_w.items() if w > max_single + 1e-6}
    for cl in clusters:
        if sum(cur_w.get(t, 0.0) for t in cl["tickers"]) > max_cluster + 1e-6:
            over_cap |= {t for t in cl["tickers"] if t in cur_w}
    sec_now: dict[str, float] = {}
    for tk, w in cur_w.items():
        sec_now[sec_map.get(tk, "Unknown")] = sec_now.get(sec_map.get(tk, "Unknown"), 0.0) + w
    over_cap |= {tk for tk in cur_w if sec_now.get(sec_map.get(tk, "Unknown"), 0.0) > max_sector + 1e-6}
    min_trade = float(st.get("min_trade_usd", 2_500.0))
    band = float(st.get("rebalance_band", DEFAULT_CONFIG["rebalance_band"]))
    atr_mult = float(st.get("atr_stop_mult", 2.0))
    realized = float(st.get("realized_pnl", 0.0))
    total_comm = float(st.get("total_commission", 0.0))

    decision_id = uuid.uuid4().hex[:12]
    theses = theses or {}
    convictions = convictions or {}
    trades: list[dict] = []
    turnover_usd = 0.0

    # Compute desired share deltas
    all_tickers = sorted(set(holdings) | set(targets))
    sells, buys = [], []
    for tk in all_tickers:
        p = latest_px.get(tk)
        if not p or p <= 0:
            continue
        cur_sh = int(holdings[tk]["shares"]) if tk in holdings else 0
        tgt_w = float(targets.get(tk, 0.0))
        tgt_usd = tgt_w * sizing_equity
        tgt_sh = 0 if tgt_w <= 0 else int(math.floor(tgt_usd / p))
        delta = tgt_sh - cur_sh
        delta_usd = abs(delta) * p
        # no-trade band: a held position that stays held is resized only by a large enough change
        if cur_sh > 0 and tgt_sh > 0 and tk not in over_cap and abs(tgt_w - cur_w.get(tk, 0.0)) < band:
            delta = 0
        # a trim that a cap requires is executed even when it is smaller than the minimum trade size
        if delta < 0 and (tgt_sh == 0 or delta_usd >= min_trade or tk in over_cap):
            sells.append((tk, -delta, p, tgt_sh == 0))
        elif delta > 0 and delta_usd >= min_trade:
            buys.append((tk, delta, p))
        elif tk in holdings:
            # Update thesis/conviction metadata on held names even without a trade
            if tk in theses:
                holdings[tk]["thesis"] = theses[tk]
            if tk in convictions:
                holdings[tk]["conviction"] = convictions[tk]

    # 1. Execute SELL / TRIM orders first to free cash
    for tk, sell_sh, p, full_exit in sells:
        pos = holdings[tk]
        sell_sh = min(sell_sh, int(pos["shares"]))
        if sell_sh <= 0:
            continue
        notional = sell_sh * p
        comm = notional * cost_rate
        pnl = (p - float(pos["avg_cost"])) * sell_sh - comm
        cash += notional - comm
        realized += pnl
        total_comm += comm
        turnover_usd += notional
        rem = int(pos["shares"]) - sell_sh
        if rem <= 0 or full_exit:
            del holdings[tk]
        else:
            pos["shares"] = rem
            if tk in theses:
                pos["thesis"] = theses[tk]
        trades.append({
            "trade_id": uuid.uuid4().hex[:12],
            "decision_id": decision_id,
            "fund_id": fund_id,
            "created_at": _utcnow(),
            "date": book_date,
            "ticker": tk,
            "side": "SELL" if rem <= 0 else "TRIM",
            "shares": sell_sh,
            "price": round(p, 4),
            "notional_usd": round(notional, 2),
            "commission_usd": round(comm, 2),
            "realized_pnl_usd": round(pnl, 2),
            "reason": theses.get(tk) or ("Full exit on rebalance" if rem <= 0 else "Trimmed to target weight"),
        })

    # 2. Execute BUY orders within available cash (strict cash >= 0)
    for tk, buy_sh, p in buys:
        max_affordable = int(math.floor(cash / (p * (1.0 + cost_rate))))
        exec_sh = min(buy_sh, max_affordable)
        if exec_sh <= 0 or exec_sh * p < min_trade * 0.5:
            continue
        notional = exec_sh * p
        comm = notional * cost_rate
        cash -= notional + comm
        total_comm += comm
        turnover_usd += notional
        stop_px = round(max(0.01, p - atr_mult * atr20.get(tk, p * 0.02)), 2)
        if tk in holdings:
            old_sh = int(holdings[tk]["shares"])
            old_cost = float(holdings[tk]["avg_cost"])
            new_sh = old_sh + exec_sh
            holdings[tk]["avg_cost"] = round((old_sh * old_cost + notional) / new_sh, 4)
            holdings[tk]["shares"] = new_sh
            holdings[tk]["stop_loss"] = max(float(holdings[tk].get("stop_loss") or 0.0), stop_px)
            holdings[tk]["thesis"] = theses.get(tk) or holdings[tk].get("thesis", "")
            holdings[tk]["conviction"] = convictions.get(tk) or holdings[tk].get("conviction", "medium")
        else:
            holdings[tk] = {
                "shares": exec_sh,
                "avg_cost": round(p, 4),
                "stop_loss": stop_px,
                "peak_price": round(p, 4),
                "take_profit_done": False,
                "entry_date": book_date,
                "conviction": convictions.get(tk, "medium"),
                "thesis": theses.get(tk, ""),
            }
        trades.append({
            "trade_id": uuid.uuid4().hex[:12],
            "decision_id": decision_id,
            "fund_id": fund_id,
            "created_at": _utcnow(),
            "date": book_date,
            "ticker": tk,
            "side": "BUY",
            "shares": exec_sh,
            "price": round(p, 4),
            "notional_usd": round(notional, 2),
            "commission_usd": round(comm, 2),
            "realized_pnl_usd": 0.0,
            "reason": theses.get(tk) or "Opened/added long position per AI rebalance",
        })

    if trades:
        _append_records(store, "trades", trades)

    invested = sum(int(pos["shares"]) * latest_px.get(tk, float(pos["avg_cost"])) for tk, pos in holdings.items())
    new_equity = cash + invested
    st["holdings"] = holdings
    st["cash"] = round(cash, 2)
    st["equity"] = round(new_equity, 2)
    st["realized_pnl"] = round(realized, 2)
    st["total_commission"] = round(total_comm, 2)
    st["last_rebalance_at"] = _utcnow()
    st["last_rebalance_regime"] = reg["regime"]
    st["last_rebalance_date"] = book_date            # session date of the review (the quote day when intraday)
    st["exits_since_review"] = 0
    _save_state(store, st)

    executed_weights = {
        tk: round((int(pos["shares"]) * latest_px.get(tk, float(pos["avg_cost"]))) / max(new_equity, 1.0), 4)
        for tk, pos in holdings.items()
    }
    decision_record = {
        "decision_id": decision_id,
        "fund_id": fund_id,
        "created_at": _utcnow(),
        "date": book_date,
        "provider": decision_meta.get("provider", "manual"),
        "model": decision_meta.get("model", "manual"),
        "instruction": decision_meta.get("instruction"),
        "market_view": decision_meta.get("market_view", ""),
        "risk_notes": decision_meta.get("risk_notes", ""),
        "regime": reg["regime"],
        "regime_cash_floor": cash_floor,
        "correlated_clusters": clusters,
        "guardrail_adjustments": guardrail_notes,
        "proposed_targets": {k: round(float(v), 4) for k, v in raw_targets.items() if float(v or 0) > 0},
        "executed_targets": executed_weights,
        "n_trades": len(trades),
        "turnover_pct": round(turnover_usd / max(equity, 1.0), 4),
        "equity_after": round(new_equity, 2),
        "cash_pct_after": round(cash / max(new_equity, 1.0), 4),
    }
    _append_records(store, "decisions", [decision_record])

    # Refresh today's NAV row
    mark_to_market(store, prices, universe_df, forecasts=forecasts, quotes=quotes, check_stops=False, fund_id=fund_id)
    return {
        "decision": decision_record,
        "trades": trades,
        "dashboard": fund_dashboard(store, prices, universe_df, forecasts=forecasts, quotes=quotes, fund_id=fund_id),
    }


# ------------------------------------------------------------------ dashboard payload
def _perf_stats(nav_rows: list[dict], key: str, init_cap: float) -> dict:
    if not nav_rows:
        return {"total_return": 0.0, "max_drawdown": 0.0, "sharpe": None, "ann_vol": None}
    vals = np.array([float(r.get(key, init_cap)) for r in nav_rows], dtype=np.float64)
    tot_ret = float(vals[-1] / init_cap - 1.0)
    peaks = np.maximum.accumulate(vals)
    dd = float(np.min(vals / np.maximum(peaks, 1e-9) - 1.0))
    sharpe = None
    ann_vol = None
    if len(vals) >= 4:
        rets = np.diff(vals) / np.maximum(vals[:-1], 1e-9)
        sd = float(np.std(rets, ddof=1))
        if sd > 1e-9:
            ann_vol = round(sd * math.sqrt(252.0), 4)
            sharpe = round(float(np.mean(rets)) / sd * math.sqrt(252.0), 2)
    return {"total_return": round(tot_ret, 5), "max_drawdown": round(dd, 5), "sharpe": sharpe, "ann_vol": ann_vol}


def fund_dashboard(
    store,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    quotes: dict | None = None,
    fund_id: str = DEFAULT_FUND_ID,
) -> dict:
    """Build complete live dashboard payload for the $1M Paper Fund tab (a view: it never trades)."""
    st = mark_to_market(store, prices, universe_df, forecasts=forecasts, quotes=quotes, check_stops=False, fund_id=fund_id)
    last_date, latest_px, _ = _latest_prices_and_atr(prices, quotes=quotes)
    sec_map = dict(zip(universe_df.ticker, universe_df.sector))
    name_map = dict(zip(universe_df.ticker, universe_df.name))
    fc_map = {}
    if forecasts is not None and not forecasts.empty:
        for r in forecasts.to_dict("records"):
            fc_map[r["ticker"]] = r

    equity = float(st["equity"])
    cash = float(st["cash"])
    init_cap = float(st["initial_capital"])
    holdings_rows = []
    sec_alloc: dict[str, float] = {}
    unrealized_total = 0.0

    for tk, pos in (st.get("holdings") or {}).items():
        sh = int(pos["shares"])
        avg = float(pos["avg_cost"])
        px = float(latest_px.get(tk, avg))
        mv = sh * px
        upnl = (px - avg) * sh
        upnl_pct = (px / avg - 1.0) if avg > 0 else 0.0
        unrealized_total += upnl
        w = mv / max(equity, 1.0)
        sec = sec_map.get(tk, "Unknown")
        sec_alloc[sec] = sec_alloc.get(sec, 0.0) + w
        stop = float(pos.get("stop_loss") or 0.0)
        stop_buf = (px / stop - 1.0) if stop > 0 else None
        fcr = fc_map.get(tk) or {}
        holdings_rows.append({
            "ticker": tk,
            "name": name_map.get(tk, tk),
            "sector": sec,
            "shares": sh,
            "avg_cost": round(avg, 2),
            "last_price": round(px, 2),
            "market_value": round(mv, 2),
            "weight": round(w, 4),
            "unrealized_pnl": round(upnl, 2),
            "unrealized_pct": round(upnl_pct, 4),
            "stop_loss": round(stop, 2),
            "stop_buffer_pct": round(stop_buf, 4) if stop_buf is not None else None,
            "entry_date": pos.get("entry_date"),
            "conviction": pos.get("conviction", "medium"),
            "thesis": pos.get("thesis", ""),
            "model_pred_5d": fcr.get("pred_ret_5d"),
            "model_rank": fcr.get("rank"),
        })

    holdings_rows.sort(key=lambda r: r["weight"], reverse=True)
    sector_rows = [{"sector": s, "weight": round(w, 4)} for s, w in sorted(sec_alloc.items(), key=lambda kv: kv[1], reverse=True)]
    sector_rows.append({"sector": "Cash Reserve", "weight": round(cash / max(equity, 1.0), 4)})

    nav = _load_records(store, "nav", fund_id, sort_field="date", ascending=True)
    trades = _load_records(store, "trades", fund_id, limit=60, sort_field="created_at", ascending=False)
    decisions = _load_records(store, "decisions", fund_id, limit=25, sort_field="created_at", ascending=False)

    ai_stats = _perf_stats(nav, "equity", init_cap)
    spy_stats = _perf_stats(nav, "spy_nav", init_cap)
    hrp_stats = _perf_stats(nav, "hrp_nav", init_cap)

    reg = market_regime(prices)
    cash_floor = float((st.get("regime_cash_floors") or DEFAULT_CONFIG["regime_cash_floors"]).get(reg["regime"], 0.0))

    return {
        "fund_id": fund_id,
        "fund_name": st.get("fund_name", DEFAULT_CONFIG["fund_name"]),
        "inception_date": st.get("inception_date"),
        "as_of": last_date,
        "last_rebalance_at": st.get("last_rebalance_at"),
        "config": {
            "initial_capital": init_cap,
            "mode": st.get("mode", "long_only"),
            "max_single_weight": st.get("max_single_weight", 0.10),
            "max_sector_weight": st.get("max_sector_weight", 0.30),
            "max_cluster_weight": st.get("max_cluster_weight", DEFAULT_CONFIG["max_cluster_weight"]),
            "cluster_corr": st.get("cluster_corr", DEFAULT_CONFIG["cluster_corr"]),
            "cost_bps": st.get("cost_bps", 10.0),
            "atr_stop_mult": st.get("atr_stop_mult", 2.0),
            "regime_cash_floor": cash_floor,
        },
        "market_regime": reg,
        "summary": {
            "equity": round(equity, 2),
            "cash": round(cash, 2),
            "invested": round(equity - cash, 2),
            "cash_pct": round(cash / max(equity, 1.0), 4),
            "invested_pct": round((equity - cash) / max(equity, 1.0), 4),
            "n_positions": len(holdings_rows),
            "total_pnl": round(equity - init_cap, 2),
            "total_return": ai_stats["total_return"],
            "spy_return": spy_stats["total_return"],
            "hrp_return": hrp_stats["total_return"],
            "alpha_vs_spy": round(ai_stats["total_return"] - spy_stats["total_return"], 5),
            "alpha_vs_hrp": round(ai_stats["total_return"] - hrp_stats["total_return"], 5),
            "realized_pnl": round(float(st.get("realized_pnl", 0.0)), 2),
            "unrealized_pnl": round(unrealized_total, 2),
            "total_commission": round(float(st.get("total_commission", 0.0)), 2),
            "sharpe": ai_stats["sharpe"],
            "ann_vol": ai_stats["ann_vol"],
            "max_drawdown": ai_stats["max_drawdown"],
            "n_trades": len(trades),
            "n_decisions": len(decisions),
        },
        "holdings": holdings_rows,
        "sectors": sector_rows,
        "nav_curve": nav,
        "trades": trades,
        "decisions": decisions,
    }
