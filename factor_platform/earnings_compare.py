"""Quarter-to-quarter earnings comparison with revision history and SEC evidence, as known on a given date.

Built on the Phase 5 fact rules (`event_features.prepare_fact_rows`, `latest_versions`):
  - a fact or revision counts only from its first usable NYSE session (never earlier than SEC acceptance);
  - a directly reported quarter wins, otherwise quarter = year-to-date minus the previous year-to-date;
  - nothing disclosed after `as_of` is returned, not even a hint that a later revision exists.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from factor_platform.event_features import latest_versions, prepare_fact_rows, sec_acceptance_sessions
from pit_data.store import PITDataStore

METRICS = {"revenue": "Revenue", "net_income": "Net income", "cfo": "Operating cash flow"}
# Up to 17 weeks (Phase 5 stops at 108 days): retailers such as Kroger and Costco have 16-week fiscal quarters
QUARTER_DAYS, NEAR_DAYS = (75, 119), 10
COMPARE_MODES = {"qoq": QUARTER_DAYS, "yoy": (345, 385)}
YTD_DAYS = {"Q1": 91, "Q2": 182, "Q3": 273, "FY": 364}
SAME_VALUE_TOL = 1e-5
LARGE_REVISION = 0.5
NY = ZoneInfo("America/New_York")


class SecurityNotFound(LookupError):
    pass


def sec_filing_url(cik: int, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"


def _day(x: Any) -> str | None:
    return None if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= SAME_VALUE_TOL * max(abs(b), 1.0)


# ---------------------------------------------------------------------------------------------- inputs
def load_facts(store: PITDataStore, security_id: str) -> pd.DataFrame:
    """Phase 5 fact rows of the three metrics for one company, with their filing evidence attached."""
    raw = store.catalog.query_df(
        "SELECT * FROM fundamentals_pit WHERE security_id = ? AND concept IN ('revenue', 'net_income', 'cfo')", [security_id]
    )
    if raw.empty:
        return raw
    filings = store.catalog.query_df(
        "SELECT accession_number, acceptance_datetime_utc FROM filings_pit WHERE security_id = ?", [security_id]
    ).dropna().drop_duplicates("accession_number")
    rows = prepare_fact_rows(raw, acceptance_sessions=sec_acceptance_sessions(filings) if not filings.empty else None)
    ev = raw.assign(
        p_start=pd.to_datetime(raw["period_start"]), p_end=pd.to_datetime(raw["period_end"]),
        filed_at=pd.to_datetime(raw["published_at"], utc=True),
    )[["concept", "p_start", "p_end", "accession_number", "cik", "xbrl_tag", "unit", "filed_at", "fiscal_year", "fiscal_period"]]
    rows = rows.merge(ev.drop_duplicates(["concept", "p_start", "p_end", "accession_number"]),
                      on=["concept", "p_start", "p_end", "accession_number"], how="left")
    accepted = pd.to_datetime(filings.set_index("accession_number")["acceptance_datetime_utc"], utc=True)
    rows["accepted_at"] = pd.to_datetime(rows["accession_number"].map(accepted), utc=True)
    return rows.sort_values(["avail", "revision_seq"], kind="mergesort").reset_index(drop=True)


def _source(r: pd.Series) -> dict[str, Any]:
    exact = pd.notna(r["accepted_at"])
    ts = (r["accepted_at"] if exact else r["filed_at"]).tz_convert(NY)
    return {
        "value": float(r["val"]), "currency": r["unit"], "period_start": _day(r["p_start"]), "period_end": _day(r["p_end"]),
        "form": r["form"], "accession_number": r["accession_number"], "url": sec_filing_url(r["cik"], r["accession_number"]),
        "xbrl_tag": r["xbrl_tag"], "usable_from": _day(r["avail"]),
        "disclosed_at_et": ts.strftime("%Y-%m-%d %H:%M ET") if exact else ts.strftime("%Y-%m-%d"),
        "disclosed_at_precision": "sec_acceptance_time" if exact else "filing_date_only",
    }


# ------------------------------------------------------------------------------------- values on one date
def _missing(reason: str, sources: list[pd.Series] | None = None) -> dict[str, Any]:
    return {"value": None, "method": "missing", "missing_reason": reason, "rows": sources or []}


def _quarter(latest: pd.DataFrame, metric: str, q_end: pd.Timestamp) -> dict[str, Any]:
    """Single-quarter value ending `q_end` from one latest-version fact set (same rule as Phase 5)."""
    ending = latest[latest["p_end"] == q_end]
    direct = ending[ending["dur"].between(*QUARTER_DAYS)]
    if not direct.empty:
        r = direct.iloc[-1]
        return {"value": float(r["val"]), "method": "reported", "rows": [r]}
    for _, cur in ending[ending["dur"] >= 160].sort_values("p_start").iterrows():
        prev = latest[(latest["p_start"] == cur["p_start"]) & (latest["p_end"] < q_end)].sort_values("p_end").tail(1)
        if prev.empty or not QUARTER_DAYS[0] <= (q_end - prev.iloc[0]["p_end"]).days <= QUARTER_DAYS[1]:
            continue
        r = prev.iloc[0]
        if cur["unit"] != r["unit"]:
            return _missing("The two year-to-date figures use different currencies.", [cur, r])
        value = float(cur["val"] - r["val"])
        if metric == "revenue" and value < 0:
            return _missing("The two year-to-date figures give negative revenue, so one filing is probably mis-tagged. Check both sources.", [cur, r])
        return {"value": value, "method": "derived", "rows": [cur, r]}
    if ending.empty:
        return _missing("Not disclosed for this period.")
    return _missing("Only a cumulative figure is available; the earlier year-to-date figure needed to derive the quarter is missing.", [ending.iloc[-1]])


def _year_to_date(latest: pd.DataFrame, metric: str, q_end: pd.Timestamp, fiscal_period: str | None) -> dict[str, Any]:
    ending = latest[latest["p_end"] == q_end]
    if fiscal_period in YTD_DAYS:
        ending = ending[(ending["dur"] - YTD_DAYS[fiscal_period]).abs() <= 30]
    if ending.empty:
        return _missing("No year-to-date figure disclosed for this period.")
    r = ending.sort_values("dur", kind="mergesort").iloc[-1]
    return {"value": float(r["val"]), "method": "reported", "rows": [r]}


# ------------------------------------------------------------------------------------- revision history
def _history(known: pd.DataFrame, metric: str, q_end: pd.Timestamp, basis: str, fiscal_period: str | None) -> dict[str, Any]:
    """Every version of one figure up to `as_of`: first disclosure, revisions, unchanged re-filings."""
    rows = known[known["concept"] == metric]
    ends = rows["p_end"].drop_duplicates()
    near = ends[(ends - q_end).abs() <= pd.Timedelta(days=NEAR_DAYS)]
    if not near.empty:
        q_end = near.loc[(near - q_end).abs().idxmin()]
    rows = rows[(rows["p_end"] <= q_end) & (rows["p_end"] >= q_end - pd.Timedelta(days=QUARTER_DAYS[1]))]
    versions: list[dict[str, Any]] = []
    state = _missing("Not disclosed for this period.")
    last_value: float | None = None
    for day in rows["avail"].drop_duplicates().sort_values():
        latest = latest_versions(rows, day, presorted=True)
        state = _quarter(latest, metric, q_end) if basis == "quarter" else _year_to_date(latest, metric, q_end, fiscal_period)
        sources = [_source(r) for r in state["rows"]]
        ids = [(s["accession_number"], s["value"]) for s in sources]
        if not sources or (versions and ids == versions[-1]["_ids"]):
            continue
        v = state["value"]
        if v is None:
            kind = "unusable"
        elif last_value is None:
            kind = "first"
        elif not _same(v, last_value):
            kind = "revised"
        else:
            kind = "refiled_unchanged"
        change = None if v is None or last_value is None else v - last_value
        versions.append({
            "_ids": ids, "kind": kind, "value": v, "method": state["method"], "missing_reason": state.get("missing_reason"),
            "currency": sources[0]["currency"], "usable_from": _day(day),
            "change_vs_previous": change, "change_vs_previous_pct": change / abs(last_value) if change and last_value else None,
            "large_change": bool(change and last_value and abs(change / last_value) >= LARGE_REVISION),
            "tag_changed": bool(versions and sources[0]["xbrl_tag"] != versions[-1]["sources"][0]["xbrl_tag"]),
            "sources": sources,
        })
        if v is not None:
            last_value = v
    for v in versions:
        v.pop("_ids")
    first = next((v for v in versions if v["kind"] == "first"), None)
    return {
        "basis": basis,
        "period_start": _period_start(state), "period_end": _day(q_end),
        "value": state["value"], "currency": versions[-1]["currency"] if versions else None,
        "method": state["method"], "missing_reason": state.get("missing_reason"),
        "first_disclosed": first, "latest": versions[-1] if versions else None,
        "revised": any(v["kind"] == "revised" for v in versions), "versions": versions,
    }


def _period_start(state: dict[str, Any]) -> str | None:
    rows = state["rows"]
    if state["method"] == "derived":
        return _day(rows[1]["p_end"] + pd.Timedelta(days=1))
    return _day(rows[0]["p_start"]) if rows and state["value"] is not None else None


# ------------------------------------------------------------------------------------------ comparison
def disclosed_quarter_ends(known: pd.DataFrame) -> list[pd.Timestamp]:
    """Quarter ends with any disclosed figure, newest first (near-duplicate fiscal ends merged)."""
    out: list[pd.Timestamp] = []
    for e in sorted(known["p_end"].unique(), reverse=True):
        if not out or (out[-1] - pd.Timestamp(e)).days >= 30:
            out.append(pd.Timestamp(e))
    return out


def _period(known: pd.DataFrame, q_end: pd.Timestamp) -> dict[str, Any]:
    r = known[(known["p_end"] - q_end).abs() <= pd.Timedelta(days=NEAR_DAYS)].iloc[0]          # first disclosure
    own_filing = (r["avail"] - q_end).days <= 135 and r["fiscal_period"] in YTD_DAYS            # else only a later comparative
    fp = r["fiscal_period"] if own_filing else None
    label = f"FY{int(r['fiscal_year'])} {'Q4' if fp == 'FY' else fp}" if fp and pd.notna(r["fiscal_year"]) else f"Quarter to {_day(q_end)}"
    src = _source(r)
    return {
        "label": label, "fiscal_period": fp, "quarter_end": _day(q_end), "first_seen_as_comparative": not own_filing,
        "first_disclosed_at_et": src["disclosed_at_et"], "first_usable_from": src["usable_from"],
        "first_filing": {k: src[k] for k in ("form", "accession_number", "url")},
    }


def _change(cur: dict[str, Any], prev: dict[str, Any] | None) -> dict[str, Any]:
    none = {"absolute": None, "pct": None}
    if prev is None or cur["value"] is None or prev["value"] is None:
        return {**none, "note": "Not available: a value is missing."}
    if cur["currency"] != prev["currency"]:
        return {**none, "note": "Not comparable: different currencies."}
    days = [(pd.Timestamp(x["period_end"]) - pd.Timestamp(x["period_start"])).days + 1 for x in (cur, prev)]
    uneven = abs(days[0] - days[1]) > 20
    if uneven and cur["basis"] == "ytd":
        return {**none, "note": f"Not comparable: the year-to-date periods cover {days[0]} and {days[1]} days."}
    diff = cur["value"] - prev["value"]
    note = f"The quarters have different lengths: {days[0]} and {days[1]} days." if uneven else None
    if prev["value"] <= 0:
        return {"absolute": diff, "pct": None, "note": "No percentage: the comparison value is zero or negative."}
    return {"absolute": diff, "pct": diff / prev["value"], "note": note}


def compare_facts(facts: pd.DataFrame, as_of: pd.Timestamp, mode: str = "qoq") -> dict[str, Any] | None:
    """Compare the newest quarter disclosed by `as_of` with the previous quarter or the year-ago quarter."""
    known = facts[facts["avail"] <= as_of]
    if known.empty:
        return None
    lo, hi = COMPARE_MODES[mode]
    ends = disclosed_quarter_ends(known)
    current = ends[0]
    prior = next((e for e in ends if lo <= (current - e).days <= hi), None)
    periods = {"current": _period(known, current), "comparison": _period(known, prior) if prior is not None else None}
    metrics = []
    for key, name in METRICS.items():
        for basis in ("quarter", "ytd"):
            cur = _history(known, key, current, basis, periods["current"]["fiscal_period"])
            prv = _history(known, key, prior, basis, periods["comparison"]["fiscal_period"]) if prior is not None else None
            metrics.append({"metric": key, "label": name, "basis": basis, "current": cur, "comparison": prv, "change": _change(cur, prv)})
    return {"periods": periods, "metrics": metrics}


def resolve_one(store: PITDataStore, ticker: str, as_of: str) -> dict[str, Any]:
    q = ticker.strip().upper()
    hits = store.resolve_security(q, as_of=as_of)
    if hits.empty:
        raise SecurityNotFound(f"No security found for '{ticker}'.")
    at_date = hits["ticker_at_date"].astype(str).str.upper() if "ticker_at_date" in hits else pd.Series("", index=hits.index)
    rank = (at_date == q).astype(int) * 2 + (hits["current_ticker"].astype(str).str.upper() == q).astype(int)
    r = hits.loc[rank.sort_values(ascending=False, kind="mergesort").index[0]]
    return {"security_id": str(r["security_id"]), "ticker": str(r["current_ticker"]), "company_name": str(r["company_name"])}


def compare_earnings(store: PITDataStore, ticker: str, as_of: str | None = None, mode: str = "qoq") -> dict[str, Any]:
    if mode not in COMPARE_MODES:
        raise ValueError(f"compare must be one of {sorted(COMPARE_MODES)}")
    today = pd.Timestamp(datetime.now(NY).date())
    day = today if not as_of else pd.Timestamp(datetime.strptime(as_of, "%Y-%m-%d"))
    if day > today:
        raise ValueError("as_of cannot be in the future.")
    sec = resolve_one(store, ticker, _day(day))
    facts = load_facts(store, sec["security_id"])
    result = compare_facts(facts, day, mode) if not facts.empty else None
    through = store.catalog.query_df("SELECT MAX(CAST(available_trade_date AS DATE)) AS d FROM fundamentals_pit")["d"].iloc[0]
    out = {"security": sec, "as_of": _day(day), "compare": mode, "sec_data_through": _day(through), "available": result is not None}
    if result is None:
        return {**out, "message": f"No revenue, net income or operating cash flow was disclosed in SEC XBRL filings by {_day(day)}."}
    return {**out, **result}
