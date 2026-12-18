"""US equity trading calendar generation and alignment helpers for Qlib REG_US."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def extract_trading_calendar(prices: pd.DataFrame, benchmark: str = "SPY") -> pd.DatetimeIndex:
    """Build an ordered, deduplicated NYSE trading calendar from price bars.

    Prefers the union of benchmark trading dates and valid equity dates so every
    observable NYSE session in the price snapshot is represented cleanly without
    weekends or holidays.
    """
    if prices.empty or "date" not in prices.columns:
        raise ValueError("Prices DataFrame is empty or missing 'date' column.")
    dates = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    if benchmark in set(prices["ticker"].unique()):
        bench_dates = dates[prices["ticker"] == benchmark].dropna().unique()
        all_dates = dates.dropna().unique()
        # Keep the sorted union; any date missing in benchmark is flagged by validation
        cal = pd.DatetimeIndex(sorted(set(bench_dates) | set(all_dates)))
    else:
        cal = pd.DatetimeIndex(sorted(dates.dropna().unique()))
    return cal


def write_qlib_calendar(calendar: Iterable[pd.Timestamp], target_path: Path) -> list[str]:
    """Write Qlib calendars/day.txt (one YYYY-MM-DD per line, ascending)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    formatted = sorted({pd.Timestamp(d).tz_localize(None).strftime("%Y-%m-%d") for d in calendar})
    target_path.write_text("\n".join(formatted) + "\n", encoding="utf-8")
    return formatted


def read_qlib_calendar(calendar_path: Path) -> list[str]:
    if not calendar_path.exists():
        return []
    return [line.strip() for line in calendar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
