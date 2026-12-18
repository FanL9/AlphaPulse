"""Daily sync with real 2026 splits and dividends, replayed day by day as Yahoo showed them.

Fixture: Yahoo bars for SNDK (8:1 split 2026-11-20), CTVA (6.665:1 split 2026-10-01, dividend 2026-12-01),
DD (reverse split 2026-06-24, dividend 2026-11-30), ARES and CRM (dividends 2026-12-17) and SPY (dividend 2026-09-18).
On 2026-12-17 the real job ran 75 minutes after the close and Yahoo had none of that day's dividends yet.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pit_data.sync_forward_bars as sf
from pit_data.calendar import trading_days
from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.price_store import carry_over_newer_bars

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "yahoo_corporate_actions_2026.csv"
KEY = ["security_id", "trade_date", "source"]


def final_vendor() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(FIXTURE, parse_dates=["date"])
    return {t: g.drop(columns="ticker").set_index("date") for t, g in df.groupby("ticker")}


def as_seen(final: pd.DataFrame, day: pd.Timestamp, hide: set[pd.Timestamp] = frozenset()) -> pd.DataFrame:
    """What Yahoo returned on `day`: prices divided only by splits known then, no event listed in `hide`."""
    split = final["Stock Splits"].where(final["Stock Splits"] > 0, 1.0)
    traded = split[::-1].cumprod()[::-1] / split                       # undo every later split
    v = final.loc[:day].copy()
    k = traded.loc[:day]
    known = split.loc[:day].where(~v.index.isin(hide), 1.0)
    later = known[::-1].cumprod()[::-1] / known
    v[["Open", "High", "Low", "Close"]] = v[["Open", "High", "Low", "Close"]].mul(k / later, axis=0)
    v["Volume"] = v["Volume"] / k * later
    v["Dividends"] = (v["Dividends"] * k / later).where(~v.index.isin(hide), 0.0)
    v["Stock Splits"] = known.where(known != 1.0, 0.0)
    step = 1.0 - v["Dividends"] / v["Close"].shift(1)
    v["Adj Close"] = v["Close"] * (step[::-1].cumprod()[::-1] / step).fillna(1.0)
    return v


def official_rows(final: pd.DataFrame, sid: str, start: str, end: str) -> pd.DataFrame:
    """Historical lake rows as a full download on `end` would have stored them."""
    v = as_seen(final, pd.Timestamp(end)).loc[start:]
    split = v["Stock Splits"].where(v["Stock Splits"] > 0, 1.0)
    k = split[::-1].cumprod()[::-1] / split
    f = v["Adj Close"] / v["Close"] / k
    d = pd.DataFrame({"trade_date": v.index, "security_id": sid, "ticker_at_date": sid[4:], "adj_factor": f.to_numpy(),
                      "volume": (v["Volume"] / k).to_numpy(), "adj_volume": v["Volume"].to_numpy(),
                      "div_cash": v["Dividends"].to_numpy(), "split_factor": split.to_numpy()})
    for c in ("Open", "High", "Low", "Close"):
        d[c.lower()] = (v[c] * k).to_numpy()
        d[f"adj_{c.lower()}"] = d[c.lower()] * d["adj_factor"]
    ts = d["trade_date"]
    return d.assign(is_trading_halt=False, is_delist_day=False, delisting_return=np.nan, delisting_return_status="none", event_time=ts,
                    published_at=ts, available_from=ts, year=ts.dt.year, ingested_at=pd.Timestamp("2026-12-18", tz="UTC"), revised_at=pd.NaT,
                    source="yfinance_eod", data_version="v0", is_backfill=True)


class Replay:
    def __init__(self, root: Path, monkeypatch, tickers, start, cutoff):
        self.final = {t: final_vendor()[t] for t in tickers}
        self.cat = LakehouseCatalog(lake_root=root / "lake")
        self.mp, self.hide = monkeypatch, {}
        rows = [official_rows(v, f"SEC_{t}", start, cutoff) for t, v in self.final.items()]
        self.sids = [f"SEC_{t}" for t in tickers]
        write_cleaned_table("prices_daily", pd.concat(rows, ignore_index=True), partition_col="year", cleaned_root=self.cat.cleaned_root)
        write_cleaned_table("security_master", pd.DataFrame({"security_id": self.sids, "current_ticker": list(tickers)}), cleaned_root=self.cat.cleaned_root)
        write_cleaned_table("universe_membership", pd.DataFrame({"universe_id": "sp500_pit", "security_id": self.sids, "effective_from": "2010-01-01", "effective_to": None}), cleaned_root=self.cat.cleaned_root)

    def sync(self, day, recheck=False):
        day = pd.Timestamp(day)

        def download(tickers, start, end, **_):
            return pd.concat({t: as_seen(self.final[t], day, self.hide.get(t, set())).loc[start:] for t in tickers}, axis=1)

        self.mp.setattr(sf.yf, "download", download)
        self.mp.setattr(sf, "last_closed_session", lambda: day)
        self.mp.setattr("pit_data.price_store.last_closed_session", lambda: pd.Timestamp("2026-12-17"))
        return sf.sync_forward_closed_bars(lake_root=self.cat.lake_root, recheck=recheck)

    def prices(self, ticker=None):
        p = self.cat.read_table("prices_daily")
        p["trade_date"] = pd.to_datetime(p["trade_date"])
        p = p.sort_values(KEY).reset_index(drop=True)
        return p if ticker is None else p[p["security_id"] == f"SEC_{ticker}"].set_index("trade_date")

    def true_return(self, ticker):
        return self.final[ticker]["Adj Close"].pct_change()            # Yahoo's settled total return


def assert_total_return(rep: Replay, ticker: str):
    r = rep.prices(ticker)["adj_close"].pct_change().dropna()
    np.testing.assert_allclose(r, rep.true_return(ticker).reindex(r.index), atol=2e-5, err_msg=ticker)


@pytest.mark.parametrize("ticker,split_day,ratio,start,cutoff,end", [
    ("SNDK", "2026-11-20", 8.0, "2026-11-02", "2026-11-18", "2026-11-25"),
    ("CTVA", "2026-10-01", 6.665, "2026-09-14", "2026-09-29", "2026-10-06"),
    ("DD", "2026-06-24", 0.333333, "2026-06-15", "2026-06-22", "2026-06-29"),
])
def test_real_split_day_shows_only_the_real_return(tmp_path, monkeypatch, ticker, split_day, ratio, start, cutoff, end):
    rep = Replay(tmp_path, monkeypatch, [ticker, "SPY"], start, cutoff)
    before = rep.prices(ticker)
    for day in trading_days(pd.Timestamp(cutoff) + pd.Timedelta(days=1), end):
        rep.sync(day)
    p = rep.prices(ticker)
    d = pd.Timestamp(split_day)
    raw_move = p["close"].pct_change()[d]
    assert abs(raw_move) > 0.5 and abs(p["adj_close"].pct_change()[d]) < 0.2              # the traded price jumps, the return does not
    assert_total_return(rep, ticker)
    assert p.at[d, "split_factor"] == pytest.approx(ratio, rel=1e-5) and (p["split_factor"] != 1).sum() == 1
    vol = p["adj_volume"] / rep.final[ticker]["Volume"].reindex(p.index)                  # one volume basis throughout
    np.testing.assert_allclose(vol, vol.iloc[0], rtol=1e-6)
    pd.testing.assert_frame_equal(p.loc[before.index, ["close", "adj_close", "adj_factor"]], before[["close", "adj_close", "adj_factor"]])
    assert not sf.read_revisions(rep.cat.lake_root)


def test_catching_up_after_a_split_stores_pre_split_days_as_traded(tmp_path, monkeypatch):
    rep = Replay(tmp_path, monkeypatch, ["SNDK", "SPY"], "2026-11-02", "2026-11-17")
    rep.sync("2026-11-24")                                                                # five sessions at once, split in the middle
    p = rep.prices("SNDK")
    assert p.at[pd.Timestamp("2026-11-19"), "close"] / p.at[pd.Timestamp("2026-11-20"), "close"] > 5
    assert_total_return(rep, "SNDK")


def test_late_dividends_are_counted_once_with_originals_kept(tmp_path, monkeypatch):
    rep = Replay(tmp_path, monkeypatch, ["DD", "CTVA", "SPY"], "2026-11-09", "2026-11-24")
    div = {"DD": pd.Timestamp("2026-11-30"), "CTVA": pd.Timestamp("2026-12-01")}
    for day in trading_days("2026-11-25", "2026-12-04"):
        rep.hide = {t: {day} for t in div if div[t] == day}                               # Yahoo lists it one day late
        rep.sync(day)
        if day == div["DD"]:
            missed = rep.prices("DD").loc[day]
            assert missed["div_cash"] == 0 and missed["adj_factor"] == pytest.approx(rep.prices("DD")["adj_factor"].iloc[0])
    for t, d in div.items():
        assert_total_return(rep, t)
        p = rep.prices(t)
        amount, prev = rep.final[t].at[d, "Dividends"], p["close"].shift(1)[d]
        assert p["adj_factor"].iloc[-1] / p["adj_factor"].iloc[0] == pytest.approx(1 / (1 - amount / prev), rel=1e-9)   # exactly one dividend
        assert p["div_cash"].sum() == pytest.approx(amount)
    log = sf.read_revisions(rep.cat.lake_root)
    assert [(e["ticker"], e["trade_date"], e["reason"]) for e in log] == [("DD", "2026-11-30", "dividend"), ("CTVA", "2026-12-01", "dividend")]
    assert log[0]["original"]["adj_factor"] == missed["adj_factor"] and log[0]["original"]["close"] == log[0]["corrected"]["close"]
    assert rep.prices("DD").loc[div["DD"], "revised_at"] is not pd.NaT

    snapshot = rep.prices()                                                               # reruns change nothing
    assert rep.sync("2026-12-04")["updated"] is False and rep.sync("2026-12-04", recheck=True)["updated"] is False
    pd.testing.assert_frame_equal(rep.prices(), snapshot)
    assert len(sf.read_revisions(rep.cat.lake_root)) == 2

    old_cache = snapshot[snapshot["source"] == "yfinance_eod"]                            # and a rebuild keeps the corrected bars
    merged, _ = carry_over_newer_bars(old_cache, snapshot)
    pd.testing.assert_frame_equal(merged.sort_values(KEY).reset_index(drop=True)[[*KEY, "adj_close", "adj_factor"]], snapshot[[*KEY, "adj_close", "adj_factor"]])


def test_event_listed_before_adjusted_close_catches_up_is_not_doubled(tmp_path, monkeypatch):
    rep = Replay(tmp_path, monkeypatch, ["CRM", "SPY"], "2026-12-01", "2026-12-16")
    view = rep.final["CRM"]
    settled = view["Adj Close"].copy()
    real = as_seen

    def event_only(final, day, hide=frozenset()):
        v = real(final, day, hide)
        return v.assign(**{"Adj Close": v["Close"]}) if final is view else v              # dividend row present, ratio still flat

    monkeypatch.setitem(globals(), "as_seen", event_only)
    rep.sync("2026-12-17")
    r = rep.prices("CRM")["adj_close"].pct_change().iloc[-1]
    assert r == pytest.approx(settled.pct_change()["2026-12-17"], abs=2e-5)
    monkeypatch.setitem(globals(), "as_seen", real)
    assert rep.sync("2026-12-17", recheck=True)["updated"] is False


def test_unannounced_split_is_held_back_until_the_next_session(tmp_path, monkeypatch):
    rep = Replay(tmp_path, monkeypatch, ["SNDK", "SPY"], "2026-11-02", "2026-11-19")
    d = pd.Timestamp("2026-11-20")
    rep.hide = {"SNDK": {d}}
    res = rep.sync(d)
    assert res["held_back"][0]["ticker"] == "SNDK" and "unconfirmed" in res["held_back"][0]["problem"]
    assert rep.prices("SNDK").index.max() < d and rep.prices("SPY").index.max() == d
    rep.hide = {}
    rep.sync("2026-11-23")
    assert_total_return(rep, "SNDK")
    assert d in rep.prices("SNDK").index


def test_recorded_dividend_survives_a_vendor_glitch(tmp_path, monkeypatch):
    rep = Replay(tmp_path, monkeypatch, ["DD", "SPY"], "2026-11-09", "2026-11-27")
    rep.sync("2026-11-30")
    rep.hide = {"DD": {pd.Timestamp("2026-11-30")}}
    f = rep.prices("DD").at[pd.Timestamp("2026-11-30"), "adj_factor"]
    rep.sync("2026-11-30", recheck=True)
    assert rep.prices("DD").at[pd.Timestamp("2026-11-30"), "adj_factor"] == f
    assert json.dumps(sf.read_revisions(rep.cat.lake_root)) == "[]"
