"""PIT daily market cap (version 2): verified share counts only.

Version 1 (`sec_edgar.build_pit_market_cap_v1`) is kept unchanged for the frozen forward strategies. It had four faults:
  - within a filing it kept the weighted-average count instead of the cover-page count, sometimes of a prior period;
  - it trusted the filer's XBRL scale (Waters' 2026-08-11 10-Q reports the average 1,000 times too large);
  - it treated spin-offs, which Yahoo lists as odd split factors such as 1.281, as share splits, and applied a real
    split again to counts the company had already restated;
  - it carried a count forever (Visa's last usable one is from 2010).

Rules here, all using only what was public on the day:
  - source order inside a filing: cover page, balance sheet, weighted average; latest period, shortest span;
  - a count is accepted when it agrees with the last accepted one, or a second source of the same filing or the next
    filing confirms the change, and the stock's own trading volume is plausible for it;
  - a count that is off by exactly a power of 1,000 from the last accepted one is rescaled and flagged;
  - anything else is missing, with the reason, never guessed.
"""
from __future__ import annotations

from datetime import datetime
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from pit_data.providers.base import ensure_pit_columns

BASIS = {0: "cover_page", 1: "balance_sheet", 2: "weighted_average"}
MULTI_CLASS_TICKERS = {"GOOGL", "GOOG", "FOX", "FOXA", "NWS", "NWSA", "BRK-B", "BRK-A", "UA", "UAA"}
BRK_B_PER_A = 1500.0
STALE_DAYS, EXPIRE_DAYS = 200, 400
SAME, CONFIRM = 1.5, 1.5                        # largest accepted change against the last count / between two sources
TURNOVER_RANGE = (5e-5, 0.35)                   # median daily volume / shares outstanding
FIRST_DAYS_CAP_RANGE = (1e7, 1e13)              # only while a new listing has too little volume history
OK_FLAGS = ("OK", "UNIT_CORRECTED", "CHANGE_CONFIRMED")


def share_ratio(factor: float) -> tuple[float, bool]:
    """(change in share count, is it known). Yahoo writes spin-offs as odd factors above 1: the count stays the same.

    An odd factor below 1 mixes a reverse split with a spin-off, so the new count is unknown until the next filing.
    """
    if not np.isfinite(factor) or factor <= 0 or factor == 1.0:
        return 1.0, True
    big = factor if factor > 1 else 1 / factor
    if big >= 2 and abs(round(big) / big - 1) < 2e-3:                  # Alphabet's class C distribution is listed as 2.002
        return (float(round(big)) if factor > 1 else 1 / round(big)), True
    frac = Fraction(big).limit_denominator(5)
    if abs(float(frac) / big - 1) < 2e-4:
        return (float(frac) if factor > 1 else 1 / float(frac)), True
    return 1.0, factor > 1


def _ratio(a: float, b: float) -> float:
    return max(a / b, b / a)


def filing_counts(facts: pd.DataFrame, primary_cik: dict[str, float]) -> pd.DataFrame:
    """One row per filing and source: the latest period, then the shortest span.

    A merged company's other registrant counts only before the security's own CIK starts filing: RTX, for example,
    also carries the filings of the old Raytheon Company.
    """
    f = facts[(facts["concept"] == "shares_outstanding") & (facts["value"] > 0)].copy()
    f["avail"] = pd.to_datetime(f["available_trade_date"]).dt.tz_localize(None).dt.normalize()
    own = f["cik"] == f["security_id"].map(primary_cik)
    starts = f["avail"].where(own).groupby(f["security_id"]).transform("min")
    f = f[own | starts.isna() | (f["avail"] < starts)]
    f["end"] = pd.to_datetime(f["period_end"])
    f["span"] = (f["end"] - pd.to_datetime(f["period_start"])).dt.days.fillna(0)
    f = f.sort_values(["security_id", "avail", "published_at", "accession_number", "tag_priority", "end", "span"], ascending=[True, True, True, True, True, False, True], kind="mergesort")
    return f.drop_duplicates(["security_id", "accession_number", "tag_priority"])


def accept_counts(filings: pd.DataFrame, days: np.ndarray, cum: np.ndarray, base_volume: np.ndarray, conversion: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Decide the share count each filing supports, in units of the first trading day's shares."""
    out: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    waiting: float | None = None
    last_end = pd.Timestamp("1990-01-01")
    for accn, g in filings.groupby("accession_number", sort=False):
        avail, newest = g["avail"].iloc[0], g["end"].max()
        i = int(np.searchsorted(days, avail.to_datetime64(), side="left"))
        if newest < last_end - pd.Timedelta(days=45):
            continue                                                  # a late amendment of an old period
        j = min(i, len(days) - 1)
        window = base_volume[max(0, j - 60):max(j, 1)]
        volume = float(np.nanmedian(window)) if np.isfinite(window).any() else np.nan

        def plausible(base: float) -> bool:
            return not np.isfinite(volume) or volume <= 0 or TURNOVER_RANGE[0] <= volume / base <= TURNOVER_RANGE[1]

        cands = []
        for r in g.sort_values("tag_priority").itertuples():
            value = float(r.value) * (conversion[j] if conversion is not None else 1.0)
            # Counts dated before a split may already be restated for it: take the reading closest to the last count
            at_end = max(int(np.searchsorted(days, r.end.to_datetime64(), side="right")) - 1, 0)
            bases = [value / cum[k] for k in dict.fromkeys((j, max(i - 1, 0), min(at_end, j)))]
            base = min(bases, key=lambda b: abs(np.log(b / prev["base"]))) if prev else bases[0]
            cands.append({"base": base, "raw": float(r.value), "basis": BASIS[int(r.tag_priority)]})
        fresh = prev if prev and (avail - prev["avail"]).days <= EXPIRE_DAYS else None
        pick, flag = None, None
        if fresh:
            pick = next((c for c in cands if _ratio(c["base"], fresh["base"]) <= SAME and plausible(c["base"])), None)
            flag = "OK"
        if pick is None:
            agreed = [c for c in cands if plausible(c["base"]) and any(o is not c and _ratio(o["base"], c["base"]) <= CONFIRM for o in cands)]
            repeat = [c for c in cands if plausible(c["base"]) and waiting and _ratio(c["base"], waiting) <= CONFIRM]
            if agreed or repeat:
                pick, flag = (agreed or repeat)[0], "CHANGE_CONFIRMED" if prev else "OK"
        if pick is None and fresh:
            scaled = [{**c, "base": c["base"] * s} for c in cands for s in (1e3, 1e-3, 1e6, 1e-6)]
            pick = next((c for c in scaled if _ratio(c["base"], fresh["base"]) <= 1.25 and plausible(c["base"])), None)
            flag = "UNIT_CORRECTED"
        if pick is None and not fresh and np.isfinite(volume):
            pick, flag = next((c for c in cands if plausible(c["base"])), None), "OK"
        rec = {"avail": avail, "accession": accn, "available_from": g["available_from"].iloc[0]}
        if pick is None:
            waiting = cands[0]["base"]
            out.append({**rec, "base": np.nan, "raw": np.nan, "basis": None, "flag": "UNVERIFIED_COUNT", "reported": cands[0]["raw"]})
        else:
            waiting, last_end = None, max(last_end, newest)
            prev = {**rec, **pick}
            out.append({**rec, **pick, "flag": flag, "reported": pick["raw"]})
    return out


def build_pit_market_cap(prices_df: pd.DataFrame, fundamentals_df: pd.DataFrame, security_master: pd.DataFrame, ingested_at: datetime, data_version: str) -> pd.DataFrame:
    """Daily market cap per security. Days without a verifiable share count are kept with a null cap and the reason."""
    if prices_df.empty or fundamentals_df.empty:
        return pd.DataFrame()
    p = prices_df.sort_values("source").drop_duplicates(["security_id", "trade_date"], keep="first").copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"]).dt.tz_localize(None).dt.normalize()
    by_sid = {s: g for s, g in filing_counts(fundamentals_df, dict(zip(security_master["security_id"], security_master["cik"]))).groupby("security_id")}
    tickers = dict(zip(security_master["security_id"], security_master["current_ticker"].astype(str)))
    parts = []
    for sid, gp in p.sort_values("trade_date").groupby("security_id", sort=True):
        if sid not in by_sid:
            continue
        days = gp["trade_date"].to_numpy(dtype="datetime64[ns]")
        ratios = [share_ratio(float(x)) for x in gp["split_factor"].fillna(1.0)]
        cum = np.cumprod([r for r, _ in ratios])
        unknown_split = np.flatnonzero([not ok for _, ok in ratios])
        ticker = tickers.get(sid, "")
        conversion = None
        if ticker == "BRK-B":                                          # counts are class A equivalents; B split 50:1 on 2010-01-21
            conversion = np.where(days < np.datetime64("2010-01-21"), BRK_B_PER_A / 50, BRK_B_PER_A)
        accepted = accept_counts(by_sid[sid], days, cum, gp["volume"].to_numpy(dtype=float) / cum, conversion)
        if not accepted:
            continue
        a = pd.DataFrame(accepted).drop_duplicates("avail", keep="last")
        m = pd.merge_asof(gp[["security_id", "trade_date", "close", "event_time", "published_at", "available_from"]].rename(columns={"available_from": "bar_from"}).assign(cum=cum, volume=(gp["volume"] / cum).rolling(60, min_periods=20).median().to_numpy()),
                          a, left_on="trade_date", right_on="avail", direction="backward").dropna(subset=["avail"])
        age = (m["trade_date"] - m["avail"]).dt.days
        flag = m["flag"].where(~((age > EXPIRE_DAYS) & m["base"].notna()), "EXPIRED_COUNT")
        for k in unknown_split:                                        # unknown from the event until a filing after it
            hit = (m["trade_date"] >= days[k]) & (m["avail"] <= days[k]) & flag.isin(OK_FLAGS)
            flag = flag.where(~hit, "UNVERIFIED_SPLIT")
        turnover = m["volume"] / m["base"]
        cap = m["close"] * m["base"] * m["cum"]
        odd = np.where(turnover.notna() & (turnover > 0), ~turnover.between(*TURNOVER_RANGE), ~cap.between(*FIRST_DAYS_CAP_RANGE))
        flag = flag.where(~(flag.isin(OK_FLAGS) & odd), "IMPLAUSIBLE_COUNT")
        good = flag.isin(OK_FLAGS)
        shares = (m["base"] * m["cum"]).where(good)
        parts.append(pd.DataFrame({
            "security_id": sid, "trade_date": m["trade_date"], "raw_close": m["close"], "pit_shares_raw": m["raw"].where(good), "pit_shares_split_adj": shares,
            "shares_filing_accession": m["accession"], "shares_available_from": m["available_from"], "pit_market_cap_usd": m["close"] * shares,
            # One company-wide count at this class's price, so classes of one company must not be added together
            "cap_scope": "entity_total_at_class_price" if ticker in MULTI_CLASS_TICKERS else "entity_total",
            "is_stale_shares": age > STALE_DAYS, "shares_basis": m["basis"].where(good), "quality_flag": flag, "reported_shares": m["reported"],
            "event_time": m["event_time"], "published_at": m["published_at"], "available_from": m["bar_from"],
        }))
    if not parts:
        return pd.DataFrame()
    return ensure_pit_columns(pd.concat(parts, ignore_index=True), source="pit_market_cap_derived_v2", ingested_at=ingested_at, data_version=data_version, is_backfill=True)
