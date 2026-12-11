"""NYSE trading days, used to date the 5-day forecast path on the chart and to tell which close is final.

The rules cover the regular full-day NYSE holidays (New Year, Martin Luther King Jr. Day, Washington's Birthday,
Good Friday, Memorial Day, Juneteenth from 2022, Independence Day, Labor Day, Thanksgiving, Christmas). Special
closures (for example national days of mourning) are not known in advance and are ignored. Realised returns in
the forward test never use this calendar: they use the actual trading days in the price data.
"""
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday)
from pandas.tseries.offsets import CustomBusinessDay


def _saturday_not_moved(dt):
    """NYSE moves a Sunday holiday to Monday and a Saturday one to Friday, except New Year's Day on a Saturday."""
    return dt if dt.weekday() == 5 else nearest_workday(dt)


class NYSECalendar(AbstractHolidayCalendar):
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


def next_trading_days(day, n: int) -> list[pd.Timestamp]:
    """The n NYSE trading days after `day`."""
    start = pd.Timestamp(day).normalize()
    return list(pd.date_range(start + TRADING_DAY, periods=n, freq=TRADING_DAY))


CLOSE_FINAL_MINUTES = 16 * 60 + 20      # 16:20 New York time: the daily bar of the 16:00 close is final


def last_closed_session(now=None) -> pd.Timestamp:
    """The latest NYSE trading day whose daily bar is final at `now` (default: the current time)."""
    now = pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now)
    now = now.tz_convert("America/New_York") if now.tzinfo else now.tz_localize("UTC").tz_convert("America/New_York")
    day = now.tz_localize(None).normalize()
    if not TRADING_DAY.is_on_offset(day) or now.hour * 60 + now.minute < CLOSE_FINAL_MINUTES:
        day -= pd.Timedelta(days=1)
    return TRADING_DAY.rollback(day)
