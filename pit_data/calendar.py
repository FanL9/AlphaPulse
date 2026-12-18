"""Authoritative NYSE trading calendar, timezone, DST and disclosure session rules.

Backed by `exchange_calendars` (XNYS, Apache-2.0) to accurately capture:
- Historical special closures (e.g. Hurricane Sandy 2012-10-29/30, George H.W. Bush 2018-12-05,
  Jimmy Carter 2025-01-09, 9/11 2001)
- Early close / half-day sessions (13:00 America/New_York, e.g. Black Friday, Christmas Eve)
- Exact America/New_York EST (-05:00) vs EDT (-04:00) daylight saving time transitions to UTC
- Point-in-Time disclosure cutoff mapping (pre-market / intraday / after-hours / non-trading day)
"""
from __future__ import annotations

from bisect import bisect_right
from datetime import date, datetime, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

# 20 minutes after NYSE close: daily EOD bar is considered finalized
CLOSE_FINAL_DELAY_MINUTES = 20


@lru_cache(maxsize=1)
def get_xnys() -> xcals.ExchangeCalendar:
    """Return cached NYSE calendar covering 2000-01-01 through future scheduled sessions."""
    return xcals.get_calendar("XNYS", start="2000-01-01", end="2028-12-31")


@lru_cache(maxsize=1)
def _session_lookup_tables() -> tuple[dict[date, tuple[pd.Timestamp, pd.Timestamp]], list[date]]:
    """Precompute O(1) lookup table: session_date -> (open_utc, close_utc) across 2000-2028."""
    cal = get_xnys()
    sched = cal.schedule
    opens = sched["open"].dt.tz_convert("UTC")
    closes = sched["close"].dt.tz_convert("UTC")
    bounds: dict[date, tuple[pd.Timestamp, pd.Timestamp]] = {}
    dates_sorted: list[date] = []
    for idx_dt, op, cl in zip(sched.index, opens, closes):
        d = idx_dt.date()
        bounds[d] = (op, cl)
        dates_sorted.append(d)
    return bounds, dates_sorted


def _next_session_date(d: date) -> pd.Timestamp:
    _, dates_sorted = _session_lookup_tables()
    pos = bisect_right(dates_sorted, d)
    if pos < len(dates_sorted):
        return pd.Timestamp(dates_sorted[pos])
    return pd.Timestamp(dates_sorted[-1])


def _to_session_ts(d: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(d)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return ts.normalize()


def is_trading_day(d: str | date | datetime | pd.Timestamp) -> bool:
    cal = get_xnys()
    s = _to_session_ts(d)
    return bool(cal.is_session(s))


def trading_days(start: str | date | pd.Timestamp, end: str | date | pd.Timestamp) -> pd.DatetimeIndex:
    """All NYSE sessions in [start, end] inclusive as tz-naive normalized Timestamps."""
    cal = get_xnys()
    s0 = _to_session_ts(start)
    s1 = _to_session_ts(end)
    if s1 < s0:
        return pd.DatetimeIndex([])
    return cal.sessions_in_range(s0, s1)


def next_trading_days(day: str | date | pd.Timestamp, n: int) -> list[pd.Timestamp]:
    """Return the next `n` NYSE sessions strictly after `day`."""
    if n <= 0:
        return []
    cal = get_xnys()
    s = _to_session_ts(day)
    first = cal.date_to_session(s + pd.Timedelta(days=1), direction="next")
    idx = cal.sessions.get_loc(first)
    return list(cal.sessions[idx : idx + n])


def prev_trading_day(day: str | date | pd.Timestamp) -> pd.Timestamp:
    """Most recent NYSE session on or before `day`."""
    cal = get_xnys()
    s = _to_session_ts(day)
    return cal.date_to_session(s, direction="previous")


def next_trading_day(day: str | date | pd.Timestamp, strict: bool = False) -> pd.Timestamp:
    """Earliest NYSE session on or after `day` (or strictly after if `strict=True`)."""
    cal = get_xnys()
    s = _to_session_ts(day)
    if strict:
        s = s + pd.Timedelta(days=1)
    return cal.date_to_session(s, direction="next")


def session_open_utc(day: str | date | pd.Timestamp) -> pd.Timestamp:
    """Exact UTC open timestamp for NYSE session `day` (typically 09:30 ET -> 13:30 or 14:30 UTC)."""
    bounds, _ = _session_lookup_tables()
    d = _to_session_ts(day).date()
    if d not in bounds:
        raise ValueError(f"{d} is not an NYSE trading session")
    return bounds[d][0]


def session_close_utc(day: str | date | pd.Timestamp) -> pd.Timestamp:
    """Exact UTC close timestamp for NYSE session `day` (16:00 ET regular, 13:00 ET half-day)."""
    bounds, _ = _session_lookup_tables()
    d = _to_session_ts(day).date()
    if d not in bounds:
        raise ValueError(f"{d} is not an NYSE trading session")
    return bounds[d][1]


def is_early_close(day: str | date | pd.Timestamp) -> bool:
    """True when `day` is an NYSE early-close / half-day session (e.g., 13:00 ET)."""
    cal = get_xnys()
    s = _to_session_ts(day)
    if not cal.is_session(s):
        return False
    close_et = cal.session_close(s).tz_convert("America/New_York")
    return close_et.hour < 16


def session_close_final_utc(day: str | date | pd.Timestamp) -> pd.Timestamp:
    """UTC timestamp when `day`'s official EOD bar is considered final (close + 20 min)."""
    return session_close_utc(day) + pd.Timedelta(minutes=CLOSE_FINAL_DELAY_MINUTES)


def as_of_close_utc(as_of: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    """Convert a date or timestamp to an exact UTC cutoff.

    - Date-only inputs (e.g. '2024-01-15' or date(2024, 1, 15)) map to that day's NYSE session
      close in UTC (handling EST=21:00 UTC, EDT=20:00 UTC, and early closes=18:00/17:00 UTC).
      If the date is a weekend/holiday, maps to 16:00 America/New_York on that calendar date in UTC.
    - Datetime inputs with time-of-day are preserved and converted to UTC (naive treated as UTC).
    """
    if isinstance(as_of, date) and not isinstance(as_of, datetime):
        s = pd.Timestamp(as_of)
        if is_trading_day(s):
            return session_close_utc(s)
        return pd.Timestamp(datetime(as_of.year, as_of.month, as_of.day, 16, 0, tzinfo=NY_TZ)).tz_convert("UTC")

    if isinstance(as_of, str) and len(as_of.strip()) <= 10:
        d = pd.Timestamp(as_of.strip()).date()
        return as_of_close_utc(d)

    ts = pd.Timestamp(as_of)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def last_closed_session(now: str | datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    """Latest NYSE trading session whose daily bar is final at `now` (default: current wall clock)."""
    cal = get_xnys()
    now_utc = pd.Timestamp.now(tz="UTC") if now is None else (
        pd.Timestamp(now).tz_localize("UTC") if pd.Timestamp(now).tzinfo is None else pd.Timestamp(now).tz_convert("UTC")
    )
    day_et = now_utc.tz_convert("America/New_York").tz_localize(None).normalize()
    if cal.is_session(day_et):
        if now_utc >= session_close_final_utc(day_et):
            return day_et
        return cal.date_to_session(day_et - pd.Timedelta(days=1), direction="previous")
    return cal.date_to_session(day_et, direction="previous")


def classify_disclosure(published_utc: str | datetime | pd.Timestamp) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """Classify an SEC/news/macro disclosure timestamp against NYSE trading hours.

    Returns:
        (disclosure_session, available_from_utc, available_trade_date)

    Rules (strict Point-in-Time for daily-close signal generation):
    - Non-trading day (weekend/holiday): `disclosure_session = "non_trading_day"`,
      earliest usable session is the next NYSE trading day.
    - Pre-market (`published_utc < open_utc`): `disclosure_session = "pre_market"`,
      usable on that same NYSE trading day (`available_trade_date = same_day`).
    - Intraday (`open_utc <= published_utc < close_utc`): `disclosure_session = "intraday"`,
      already public before the 16:00 ET close signal (`available_trade_date = same_day`).
    - After-hours (`published_utc >= close_utc`): `disclosure_session = "after_hours"`,
      CANNOT be used for that day's close signal -> deferred to next NYSE session!
    """
    ts_utc = pd.Timestamp(published_utc)
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    else:
        ts_utc = ts_utc.tz_convert("UTC")

    ts_et = ts_utc.tz_convert("America/New_York")
    cal_date = ts_et.date()
    bounds, _ = _session_lookup_tables()

    if cal_date not in bounds:
        return "non_trading_day", ts_utc, _next_session_date(cal_date)

    open_u, close_u = bounds[cal_date]
    if ts_utc < open_u:
        return "pre_market", ts_utc, pd.Timestamp(cal_date)
    if ts_utc < close_u:
        return "intraday", ts_utc, pd.Timestamp(cal_date)
    return "after_hours", ts_utc, _next_session_date(cal_date)


def available_trade_date_strict_premarket(published_utc: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Conservative variant: only filings published strictly BEFORE 09:30 ET open count for that day."""
    session_kind, _, avail_day = classify_disclosure(published_utc)
    if session_kind == "intraday":
        return next_trading_day(avail_day, strict=True)
    return avail_day
