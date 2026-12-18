"""NYSE trading calendar & session utilities (backed by `exchange_calendars` XNYS via `pit_data.calendar`).

Preserves full backward compatibility (`TRADING_DAY`, `next_trading_days`, `last_closed_session`,
`CLOSE_FINAL_MINUTES`) while accurately handling historical special closures (Hurricane Sandy
2012-10-29/30, George H.W. Bush 2018-12-05, Jimmy Carter 2025-01-09), early closes (13:00 ET),
and America/New_York EST/EDT daylight saving time transitions.
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay

from pit_data.calendar import (
    as_of_close_utc,
    classify_disclosure,
    is_early_close,
    is_trading_day,
    last_closed_session,
    next_trading_day,
    next_trading_days,
    prev_trading_day,
    session_close_final_utc,
    session_close_utc,
    session_open_utc,
    trading_days,
)


def _saturday_not_moved(dt):
    return dt if dt.weekday() == 5 else nearest_workday(dt)


class NYSECalendar(AbstractHolidayCalendar):
    """Retained for legacy imports; authoritative sessions come from `exchange_calendars` XNYS."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=_saturday_not_moved),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


TRADING_DAY = CustomBusinessDay(calendar=NYSECalendar())
CLOSE_FINAL_MINUTES = 16 * 60 + 20  # 16:20 America/New_York on regular sessions

__all__ = [
    "CLOSE_FINAL_MINUTES",
    "NYSECalendar",
    "TRADING_DAY",
    "as_of_close_utc",
    "classify_disclosure",
    "is_early_close",
    "is_trading_day",
    "last_closed_session",
    "next_trading_day",
    "next_trading_days",
    "prev_trading_day",
    "session_close_final_utc",
    "session_close_utc",
    "session_open_utc",
    "trading_days",
]
