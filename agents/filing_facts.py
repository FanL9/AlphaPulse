"""Point-in-time facts from the SEC filing index, computed by code (no LLM) for the Filings & News agent.

    filing_overview(ticker, as_of) -> {"latest_reports", "events_8k", "earnings", "tone", "news_count"}

* latest 10-K and 10-Q available on as_of, and the 8-K events of the last 30 days with their item names;
* earnings timing: the date of the last earnings release (8-K item 2.02) and the next one estimated from the
  company's past release dates, so the agent knows when results may fall inside the 5-day forecast window;
* tone: Loughran-McDonald negative and uncertainty word shares of the latest 10-K / 10-Q (MD&A when found,
  otherwise the whole document) and their change from the previous report of the same form;
* the number of news items about the company in the last 7 and 30 days.

The rule is the one used for the model factors and the RAG corpus: a filing is available from the day after its
filing date. The frozen research snapshot is used, plus the live store's newer filings when LIVE_STORE is set
in .env (the daily update writes them there).
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

import pandas as pd

from rag.config import PROCESSED, RAW
from rag.retrieve import as_of_timestamp, build_filters

_LIVE_TTL_SECONDS = 60.0
_LIVE_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}

ITEMS_8K = {
    "1.01": "Entry into a material definitive agreement",
    "1.02": "Termination of a material definitive agreement",
    "1.03": "Bankruptcy or receivership",
    "1.05": "Material cybersecurity incident",
    "2.01": "Completion of an acquisition or disposition of assets",
    "2.02": "Results of operations and financial condition (earnings release)",
    "2.03": "Creation of a direct financial obligation",
    "2.04": "Triggering events that accelerate a financial obligation",
    "2.05": "Costs associated with exit or disposal activities",
    "2.06": "Material impairments",
    "3.01": "Notice of delisting or failure to meet a listing rule",
    "3.02": "Unregistered sales of equity securities",
    "3.03": "Material modification to the rights of security holders",
    "4.01": "Change of the certifying accountant",
    "4.02": "Non-reliance on previously issued financial statements",
    "5.01": "Change in control",
    "5.02": "Departure or appointment of directors or officers",
    "5.03": "Amendment to the articles of incorporation or bylaws",
    "5.07": "Shareholder vote results",
    "7.01": "Regulation FD disclosure",
    "8.01": "Other events",
}
NOTABLE_8K = {"1.03", "1.05", "2.04", "2.05", "2.06", "3.01", "4.01", "4.02", "5.01"}   # rare and usually material
EVENT_DAYS = 30
HORIZON_DAYS = 7                    # 5 trading days are about 7 calendar days


def _live(name: str) -> pd.DataFrame:
    location = os.getenv("LIVE_STORE")
    if not location:
        return pd.DataFrame()
    try:
        from live_store import open_store          # data_pipeline is on sys.path (rag.config)
        return open_store(location).read(name)
    except Exception as e:                         # live store not reachable: the snapshot is still used
        print(f"  live store not available ({e}); using the research snapshot only")
        return pd.DataFrame()


@lru_cache(maxsize=1)
def _snapshot_filings() -> pd.DataFrame:
    return pd.read_parquet(RAW / "filings_index.parquet")


@lru_cache(maxsize=1)
def _snapshot_scores() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "filing_sentiment.parquet")


def filings() -> pd.DataFrame:
    hit = _LIVE_CACHE.get("filings")
    if hit and time.time() - hit[0] < _LIVE_TTL_SECONDS:
        return hit[1]
    df = pd.concat([_snapshot_filings(), _live("filings")], ignore_index=True)
    df["filingDate"] = pd.to_datetime(df.filingDate)
    df = df.drop_duplicates("accessionNumber", keep="last")
    df["available_from"] = df.filingDate.dt.normalize() + pd.Timedelta(days=1)
    _LIVE_CACHE["filings"] = (time.time(), df)
    return df


def filing_scores() -> pd.DataFrame:
    hit = _LIVE_CACHE.get("filing_scores")
    if hit and time.time() - hit[0] < _LIVE_TTL_SECONDS:
        return hit[1]
    df = pd.concat([_snapshot_scores(), _live("filing_scores")], ignore_index=True)
    df["filingDate"] = pd.to_datetime(df.filingDate)
    df = df[df.status == "ok"].drop_duplicates("accessionNumber", keep="last")
    df["available_from"] = df.filingDate.dt.normalize() + pd.Timedelta(days=1)
    _LIVE_CACHE["filing_scores"] = (time.time(), df)
    return df


def _items(value) -> list[str]:
    return [i.strip() for i in str(value or "").split(",") if i.strip() and i.strip() != "9.01"]


def _tone(row) -> dict:
    part = "mdna" if row.get("mdna_found") and (row.get("mdna_words") or 0) > 500 else "doc"
    words = row[f"{part}_words"]
    return {"part": "MD&A" if part == "mdna" else "whole document",
            "negative_pct": round(100 * row[f"{part}_negative"] / words, 3),
            "uncertainty_pct": round(100 * row[f"{part}_uncertainty"] / words, 3)}


def tone_change(ticker: str, t: pd.Timestamp) -> list[dict]:
    s = filing_scores()
    s = s[(s.ticker == ticker) & (s.available_from <= t)].sort_values("filingDate")
    out = []
    for form in ["10-K", "10-Q"]:
        f = s[s.form == form]
        if f.empty:
            continue
        now = _tone(f.iloc[-1])
        item = {"form": form, "filed": f"{f.iloc[-1].filingDate:%Y-%m-%d}", **now}
        if len(f) > 1:
            before = _tone(f.iloc[-2])
            if before["part"] == now["part"]:
                item["previous_filed"] = f"{f.iloc[-2].filingDate:%Y-%m-%d}"
                item["negative_change_pp"] = round(now["negative_pct"] - before["negative_pct"], 3)
                item["uncertainty_change_pp"] = round(now["uncertainty_pct"] - before["uncertainty_pct"], 3)
        out.append(item)
    return out


def earnings_timing(f8k: pd.DataFrame, t: pd.Timestamp) -> dict:
    releases = f8k[f8k["items"].map(lambda v: "2.02" in _items(v))].filingDate.drop_duplicates().sort_values()
    if releases.empty:
        return {"last_release": None}
    last = releases.iloc[-1]
    out = {"last_release": f"{last:%Y-%m-%d}", "days_since_last_release": int((t.normalize() - last).days)}
    gaps = releases.diff().dt.days.dropna()
    gaps = gaps[gaps > 45].tail(4)                 # quarterly releases (ignore corrections a few days apart)
    if len(gaps) >= 2:
        nxt = last + pd.Timedelta(days=float(gaps.median()))
        days = int((nxt - t.normalize()).days)
        out.update({"estimated_next_release": f"{nxt:%Y-%m-%d}", "days_to_estimated_next_release": days,
                    "release_may_fall_in_forecast_window": -3 <= days <= HORIZON_DAYS + 3,
                    "estimate_note": "median gap of the last quarterly release dates; not an announced date"})
    return out


def news_count(ticker: str, t: pd.Timestamp, store) -> dict:
    out = {}
    for days in (7, 30):
        docs = store.filter_documents(filters=build_filters("news", t, ticker, t - pd.Timedelta(days=days)))
        out[f"last_{days}_days"] = len(docs)
    return out


def filing_overview(ticker: str, as_of=None, store=None) -> dict:
    t = as_of_timestamp(as_of)
    ticker = ticker.upper()
    f = filings()
    f = f[(f.ticker == ticker) & (f.available_from <= t)].sort_values("filingDate")
    latest = []
    for form in ["10-K", "10-Q"]:
        g = f[f.form == form]
        if len(g):
            r = g.iloc[-1]
            latest.append({"form": form, "filed": f"{r.filingDate:%Y-%m-%d}",
                           "period": f"{pd.Timestamp(r.reportDate):%Y-%m-%d}" if pd.notna(r.reportDate) else None,
                           "days_ago": int((t.normalize() - r.filingDate).days), "url": r.url})
    f8k = f[f.form.isin(["8-K", "8-K/A"])]
    events = []
    for r in f8k[f8k.filingDate >= t.normalize() - pd.Timedelta(days=EVENT_DAYS)].itertuples():
        items = _items(r.items)
        events.append({"filed": f"{r.filingDate:%Y-%m-%d}", "form": r.form, "items": items,
                       "item_names": [ITEMS_8K.get(i, i) for i in items],
                       "notable": any(i in NOTABLE_8K for i in items), "url": r.url})
    index_end = filings().filingDate.max()
    out = {"ticker": ticker, "as_of": t.isoformat(), "index_up_to": f"{min(index_end, t):%Y-%m-%d}",
           "latest_reports": latest, "events_8k": events[::-1],
           "earnings": earnings_timing(f8k, t), "tone": tone_change(ticker, t)}
    if store is not None:
        out["news_count"] = news_count(ticker, t, store)
    return out


def overview_text(o: dict) -> str:
    """The overview as short plain text for the prompts."""
    lines = []
    if o["index_up_to"] < f"{pd.Timestamp(o['as_of']) - pd.Timedelta(days=1):%Y-%m-%d}":
        lines.append(f"- Note: the filing index only covers filings up to {o['index_up_to']}; later 8-Ks, "
                     f"10-Qs and 10-Ks are missing")
    for r in o["latest_reports"]:
        lines.append(f"- Latest {r['form']}: filed {r['filed']} (period {r['period']}), {r['days_ago']} days ago")
    if not o["latest_reports"]:
        lines.append("- No 10-K or 10-Q available")
    for e in o["events_8k"]:
        flag = " [NOTABLE]" if e["notable"] else ""
        lines.append(f"- 8-K filed {e['filed']}: {'; '.join(e['item_names']) or 'no item listed'}{flag}")
    if not o["events_8k"]:
        lines.append(f"- No 8-K in the last {EVENT_DAYS} days")
    e = o["earnings"]
    if e.get("last_release"):
        s = f"- Last earnings release (8-K 2.02): {e['last_release']}, {e['days_since_last_release']} days ago"
        if "estimated_next_release" in e:
            s += (f"; next one estimated around {e['estimated_next_release']} from past release dates"
                  f"{' - it may fall inside the 5-day forecast window' if e['release_may_fall_in_forecast_window'] else ''}")
        lines.append(s)
    for x in o["tone"]:
        s = (f"- Loughran-McDonald tone of the {x['form']} filed {x['filed']} ({x['part']}): negative words "
             f"{x['negative_pct']:.2f}%, uncertainty words {x['uncertainty_pct']:.2f}%")
        if "negative_change_pp" in x:
            s += (f"; change from the {x['form']} filed {x['previous_filed']}: negative "
                  f"{x['negative_change_pp']:+.2f} pp, uncertainty {x['uncertainty_change_pp']:+.2f} pp")
        lines.append(s)
    if "news_count" in o:
        lines.append(f"- News items: {o['news_count']['last_7_days']} in the last 7 days, "
                     f"{o['news_count']['last_30_days']} in the last 30 days")
    return "\n".join(lines)
