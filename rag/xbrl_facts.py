"""Point-in-time SEC XBRL financial fact-checker tool for RAG and online agents.

Eliminates numeric hallucinations when financial statement tables are stripped from narrative MD&A chunks by
reading official SEC XBRL `companyfacts` (`data/raw/fundamentals_xbrl.parquet` plus any live updates) strictly
point-in-time (`filed + 1 day <= as_of`).
"""
from __future__ import annotations

from functools import lru_cache
import math
import os
import threading
import numpy as np
import pandas as pd

from rag.config import RAW
from rag.retrieve import as_of_timestamp


@lru_cache(maxsize=1)
def _raw_xbrl() -> pd.DataFrame:
    path = RAW / "fundamentals_xbrl.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    return df


_BUILD_LOCK = threading.Lock()


@lru_cache(maxsize=64)
def _member_tables(ticker: str, day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The same three tables for one S&P 500 stock outside the 99, from the lake (built once a day per stock)."""
    from pit_data import current_members
    return _tables(current_members.xbrl_facts(ticker))


def _tables_for(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from pit_data import current_members
    if current_members.member(ticker) is not None:
        return _member_tables(ticker, f"{pd.Timestamp.now():%Y-%m-%d}")
    return _pit_tables()


def _pit_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Built once (about a minute); concurrent requests wait for that one build instead of each starting their own."""
    with _BUILD_LOCK:
        return _build_pit_tables()


@lru_cache(maxsize=1)
def _build_pit_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return _tables(_raw_xbrl())


def _tables(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from research.factor_library.fundamentals import balance_sheet, point_in_time_table, quarterly_flows, shares_outstanding

    if raw.empty:
        empty = pd.DataFrame()
        return empty, empty, empty
    pit = point_in_time_table(raw)
    pit["usable"] = pit.available + pd.Timedelta(days=1)
    q_flows = quarterly_flows(raw)
    q_flows["usable"] = q_flows.available + pd.Timedelta(days=1)
    sh = shares_outstanding(raw)
    sh["usable"] = sh.available + pd.Timedelta(days=1)
    return pit, q_flows, sh


@lru_cache(maxsize=1)
def _snap_px_by_ticker() -> dict[str, pd.DataFrame]:
    snap = RAW / "prices_tiingo.parquet"
    if not snap.exists():
        return {}
    s = pd.read_parquet(snap, columns=["ticker", "date", "close", "adjClose", "splitFactor"])
    s["date"] = pd.to_datetime(s.date).dt.tz_localize(None).dt.normalize()
    return {tk: g.sort_values("date").reset_index(drop=True) for tk, g in s.groupby("ticker", sort=False)}


def _latest_price_and_split(ticker: str, as_of: pd.Timestamp) -> tuple[float | None, float | None, pd.Timestamp | None]:
    """Point-in-time unadjusted close and cumulative split factor since the share-count report date."""
    px_frames = []
    snap_df = _snap_px_by_ticker().get(ticker)
    if snap_df is not None and not snap_df.empty:
        px_frames.append(snap_df)
    loc = os.getenv("LIVE_STORE")
    if loc:
        try:
            from live_store import open_store
            live = open_store(loc).read("prices", ticker=ticker)
            if not live.empty:
                cols = [c for c in ["ticker", "date", "close", "adjClose", "splitFactor"] if c in live.columns]
                px_frames.append(live[cols])
        except Exception:
            pass
    if not px_frames:
        from pit_data import current_members
        bars = current_members.daily_bars(ticker)
        if bars.empty:
            return None, None, None
        px_frames.append(bars.rename(columns={"adj_close": "adjClose", "split_factor": "splitFactor"})[["date", "close", "adjClose", "splitFactor"]])
    px = pd.concat(px_frames, ignore_index=True)
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    px = px.drop_duplicates("date", keep="last").sort_values("date")
    px = px[px.date <= as_of.normalize()]
    if px.empty:
        return None, None, None
    last = px.iloc[-1]
    raw_c = float(last.close) if "close" in last and pd.notna(last.close) else float(last.adjClose)
    return raw_c, px, last.date


def _safe_div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or abs(b) < 1e-9:
        return None
    return float(a / b)


def _fmt_usd(v: float | None) -> str:
    if v is None or not math.isfinite(v):
        return "n/a"
    av = abs(v)
    sign = "-" if v < 0 else ""
    if av >= 1e9:
        return f"{sign}${av / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:,.1f}M"
    return f"{sign}${av:,.0f}"


def lookup_xbrl_facts(ticker: str, as_of=None, quarters: int = 4) -> dict:
    """Return point-in-time SEC XBRL financial metrics, ratios, and recent quarterly trend for `ticker`."""
    t = as_of_timestamp(as_of)
    tk = ticker.upper().strip()
    pit, q_flows, sh = _tables_for(tk)
    if pit.empty:
        return {"ticker": tk, "as_of": t.strftime("%Y-%m-%d"), "available": False, "metrics": {}, "quarterly": []}

    sub = pit[(pit.ticker == tk) & (pit.usable <= t)].sort_values(["end", "usable"])
    if sub.empty:
        return {"ticker": tk, "as_of": t.strftime("%Y-%m-%d"), "available": False, "metrics": {}, "quarterly": []}

    latest_vals: dict[str, float] = {}
    lag4_vals: dict[str, float] = {}
    meta_dates: dict[str, tuple[str, str]] = {}
    for concept, g in sub.groupby("concept"):
        g = g.sort_values("end")
        row = g.iloc[-1]
        latest_vals[concept] = float(row.value)
        meta_dates[concept] = (f"{pd.Timestamp(row.end):%Y-%m-%d}", f"{pd.Timestamp(row.available):%Y-%m-%d}")
        if len(g) >= 5:
            lag4_vals[concept] = float(g.iloc[-5].value)

    # Split-adjusted shares and market cap
    raw_close, px_hist, px_date = _latest_price_and_split(tk, t)
    sh_sub = sh[(sh.ticker == tk) & (sh.usable <= t)].sort_values("end")
    shares_adj = None
    mcap = None
    if not sh_sub.empty:
        srow = sh_sub.iloc[-1]
        shares_adj = float(srow.shares)
        if px_hist is not None and "splitFactor" in px_hist.columns:
            after = px_hist[px_hist.date > pd.Timestamp(srow.usable).normalize()]
            if not after.empty:
                shares_adj *= float(after.splitFactor.fillna(1.0).prod())
        if raw_close is not None:
            mcap = shares_adj * raw_close
    if as_of is None:
        from pit_data import current_members
        mcap = current_members.market_cap(tk) or mcap         # checked against the filings; None for the 99

    rev_ttm = latest_vals.get("revenue_ttm")
    ni_ttm = latest_vals.get("net_income_ttm")
    gp_ttm = latest_vals.get("gross_profit_ttm")
    if gp_ttm is None and rev_ttm is not None and "cost_of_revenue_ttm" in latest_vals:
        gp_ttm = rev_ttm - latest_vals["cost_of_revenue_ttm"]
    op_ttm = latest_vals.get("operating_income_ttm")
    cfo_ttm = latest_vals.get("cfo_ttm")
    capex_ttm = latest_vals.get("capex_ttm", 0.0) if cfo_ttm is not None else None
    fcf_ttm = (cfo_ttm - (capex_ttm or 0.0)) if cfo_ttm is not None else None
    rd_ttm = latest_vals.get("rd_ttm")
    div_ttm = latest_vals.get("dividends_ttm")
    buy_ttm = latest_vals.get("buybacks_ttm")

    assets = latest_vals.get("assets")
    equity = latest_vals.get("equity")
    cash = latest_vals.get("cash")
    debt = latest_vals.get("long_term_debt")
    cur_a = latest_vals.get("current_assets")
    cur_l = latest_vals.get("current_liabilities")

    rev_yoy = _safe_div(rev_ttm - lag4_vals["revenue_ttm"], abs(lag4_vals["revenue_ttm"])) if "revenue_ttm" in lag4_vals and rev_ttm is not None else None
    ni_q_yoy = _safe_div(latest_vals["net_income_q"] - lag4_vals["net_income_q"], abs(lag4_vals["net_income_q"])) if "net_income_q" in latest_vals and "net_income_q" in lag4_vals else None
    rev_q_yoy = _safe_div(latest_vals["revenue_q"] - lag4_vals["revenue_q"], abs(lag4_vals["revenue_q"])) if "revenue_q" in latest_vals and "revenue_q" in lag4_vals else None

    # Build recent quarterly table
    q_sub = q_flows[(q_flows.ticker == tk) & (q_flows.usable <= t) & q_flows.concept.isin(["revenue", "net_income", "operating_income", "cfo"])]
    quarterly_rows = []
    if not q_sub.empty:
        piv = q_sub.pivot_table(index="end", columns="concept", values="value", aggfunc="last").sort_index().tail(quarters)
        filed_map = q_sub.groupby("end").available.max()
        for end_dt, r in piv.iterrows():
            quarterly_rows.append({
                "period_end": f"{pd.Timestamp(end_dt):%Y-%m-%d}",
                "filed": f"{pd.Timestamp(filed_map.loc[end_dt]):%Y-%m-%d}",
                "revenue": None if pd.isna(r.get("revenue")) else float(r.get("revenue")),
                "operating_income": None if pd.isna(r.get("operating_income")) else float(r.get("operating_income")),
                "net_income": None if pd.isna(r.get("net_income")) else float(r.get("net_income")),
                "cfo": None if pd.isna(r.get("cfo")) else float(r.get("cfo")),
            })

    period_ref = meta_dates.get("revenue_ttm") or meta_dates.get("net_income_ttm") or meta_dates.get("assets") or ("n/a", "n/a")
    ratios = {
        "gross_margin": _safe_div(gp_ttm, rev_ttm),
        "operating_margin": _safe_div(op_ttm, rev_ttm),
        "net_margin": _safe_div(ni_ttm, rev_ttm),
        "fcf_margin": _safe_div(fcf_ttm, rev_ttm),
        "roe": _safe_div(ni_ttm, equity) if equity and equity > 0 else None,
        "roa": _safe_div(ni_ttm, assets),
        "cash_flow_accruals_to_assets": _safe_div((cfo_ttm - ni_ttm) if cfo_ttm is not None and ni_ttm is not None else None, assets),
        "debt_to_assets": _safe_div(debt, assets),
        "current_ratio": _safe_div(cur_a, cur_l),
        "pe_ttm": _safe_div(mcap, ni_ttm) if ni_ttm and ni_ttm > 0 else None,
        "fcf_yield": _safe_div(fcf_ttm, mcap),
        "earnings_yield": _safe_div(ni_ttm, mcap),
        "book_to_market": _safe_div(equity, mcap),
        "revenue_ttm_yoy": rev_yoy,
        "revenue_q_yoy": rev_q_yoy,
        "net_income_q_yoy": ni_q_yoy,
    }

    return {
        "ticker": tk,
        "as_of": t.strftime("%Y-%m-%d"),
        "available": True,
        "latest_period_end": period_ref[0],
        "latest_filed": period_ref[1],
        "price_date": f"{px_date:%Y-%m-%d}" if px_date is not None else None,
        "market_cap": mcap,
        "shares_outstanding": shares_adj,
        "ttm": {
            "revenue": rev_ttm,
            "gross_profit": gp_ttm,
            "operating_income": op_ttm,
            "net_income": ni_ttm,
            "cfo": cfo_ttm,
            "capex": capex_ttm,
            "free_cash_flow": fcf_ttm,
            "rd_expense": rd_ttm,
            "dividends": div_ttm,
            "buybacks": buy_ttm,
        },
        "balance_sheet": {
            "assets": assets,
            "cash": cash,
            "long_term_debt": debt,
            "equity": equity,
            "current_assets": cur_a,
            "current_liabilities": cur_l,
        },
        "ratios": {k: (round(v, 4) if v is not None else None) for k, v in ratios.items()},
        "quarterly": quarterly_rows,
        "source": "SEC EDGAR XBRL companyfacts (point-in-time, filed + 1 day)",
    }


def xbrl_summary_text(facts: dict) -> str:
    """Compact deterministic text block for LLM prompts so figures are grounded in official XBRL filings."""
    if not facts.get("available"):
        return f"SEC XBRL facts for {facts.get('ticker')}: not available as of {facts.get('as_of')}."
    ttm = facts["ttm"]
    bs = facts["balance_sheet"]
    rt = facts["ratios"]
    pct = lambda x: "n/a" if x is None else f"{100 * x:+.1f}%" if "yoy" in str(x) else f"{100 * x:.1f}%"
    spct = lambda x: "n/a" if x is None else f"{100 * x:+.1f}%"
    pe = f"{rt['pe_ttm']:.1f}x" if rt.get("pe_ttm") else "n/a"

    lines = [
        f"SEC XBRL Point-in-Time Financials for {facts['ticker']} as of {facts['as_of']} "
        f"(latest period ended {facts['latest_period_end']}, filed {facts['latest_filed']}; Market Cap {_fmt_usd(facts.get('market_cap'))}):",
        f"- TTM Income: Revenue {_fmt_usd(ttm['revenue'])} (YoY {spct(rt['revenue_ttm_yoy'])}), "
        f"Gross Margin {pct(rt['gross_margin'])}, Operating Margin {pct(rt['operating_margin'])}, "
        f"Net Income {_fmt_usd(ttm['net_income'])} (Latest Q YoY {spct(rt['net_income_q_yoy'])}).",
        f"- TTM Cash Flow: Operating Cash Flow {_fmt_usd(ttm['cfo'])}, CapEx {_fmt_usd(ttm['capex'])}, "
        f"Free Cash Flow {_fmt_usd(ttm['free_cash_flow'])} (FCF Margin {pct(rt['fcf_margin'])}, FCF Yield {pct(rt['fcf_yield'])}), "
        f"Buybacks {_fmt_usd(ttm['buybacks'])}, Dividends {_fmt_usd(ttm['dividends'])}.",
        f"- Balance Sheet & Valuation: Cash {_fmt_usd(bs['cash'])}, Long-Term Debt {_fmt_usd(bs['long_term_debt'])}, "
        f"Equity {_fmt_usd(bs['equity'])}, Debt/Assets {pct(rt['debt_to_assets'])}, ROE {pct(rt['roe'])}, "
        f"P/E (TTM) {pe}.",
    ]
    if facts.get("quarterly"):
        q_txt = "; ".join(
            f"{q['period_end']} (filed {q['filed']}): Rev {_fmt_usd(q['revenue'])}, NI {_fmt_usd(q['net_income'])}, CFO {_fmt_usd(q['cfo'])}"
            for q in facts["quarterly"][-4:]
        )
        lines.append(f"- Recent Quarters: {q_txt}")
    return "\n".join(lines)
