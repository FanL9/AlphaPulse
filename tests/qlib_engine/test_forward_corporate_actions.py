"""Real splits and dividends through lake rows -> Qlib binaries -> forward valuation -> ledger corrections."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pit_data.adjustments import clean_vendor_frame, forward_chain
from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from qlib_engine.benchmarks.forward_shadow_engine import effective_ledger_rows, ledger_correction
from qlib_engine.benchmarks.run_phase4_model_and_forward import _simulate_forward_from_pretrade
from qlib_engine.data.pit_bridge import sync_lakehouse_to_qlib

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "yahoo_corporate_actions_2026.csv"
START, SIGNAL, ENTRY, END = (pd.Timestamp(d) for d in ("2026-11-17", "2026-11-18", "2026-11-19", "2026-12-17"))
NAMES = ["SNDK", "DD", "CTVA", "CRM", "SPY"]


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("ca")
    vendor = {t: g.set_index("date") for t, g in pd.read_csv(FIXTURE, parse_dates=["date"]).groupby("ticker") if t in NAMES}
    rows = []
    for t in NAMES:
        v = clean_vendor_frame(vendor[t])
        first = v.index[v.index < START][-1]
        bars = forward_chain(v, first, float(v.at[first, "Close"] * v.at[first, "later_splits"]), 1.0).bars
        bars = bars.drop(columns="total_return").reset_index(names="trade_date")
        rows.append(bars.assign(security_id=f"SEC_{t}", ticker_at_date=t, year=2026, source="yfinance_forward", available_from=bars["trade_date"], ingested_at=END))
    lake = pd.concat(rows, ignore_index=True)
    cat = LakehouseCatalog(lake_root=root / "lake")
    write_cleaned_table("prices_daily", lake, partition_col="year", cleaned_root=cat.cleaned_root)
    write_cleaned_table("security_master", pd.DataFrame({"security_id": [f"SEC_{t}" for t in NAMES], "current_ticker": NAMES, "is_active": True,
                                                         "ipo_date": "2010-01-01", "delist_date": None, "wiki_sector": "Tech"}), cleaned_root=cat.cleaned_root)
    write_cleaned_table("universe_membership", pd.DataFrame({"universe_id": "sp500_pit", "security_id": [f"SEC_{t}" for t in NAMES],
                                                             "effective_from": "2010-01-01", "effective_to": None}), cleaned_root=cat.cleaned_root)
    sync_lakehouse_to_qlib(provider_uri=root / "qlib", lake_root=cat.lake_root)
    cal = pd.DatetimeIndex((root / "qlib/calendars/day.txt").read_text().split())

    def wide(field):
        out = {}
        for t in NAMES:
            b = np.fromfile(next(d for d in (root / "qlib/features").iterdir() if d.name.lower() == t.lower()) / f"{field}.day.bin", dtype="<f4")
            out[t] = pd.Series(b[1:], index=cal[int(b[0]): int(b[0]) + len(b) - 1])
        return pd.DataFrame(out).astype(float)

    return vendor, lake.set_index(["ticker_at_date", "trade_date"]), {f: wide(f) for f in ("open", "close", "factor")}


def _simulate(q, weights, end=END):
    days = [d for d in q["close"].index if ENTRY <= d <= end]
    return _simulate_forward_from_pretrade(target_weights=weights, signal_date=SIGNAL, exec_date=ENTRY, eval_dates=days,
                                           close_wide=q["close"], open_wide=q["open"], factor_wide=q["factor"], sector_map={})


def test_lake_and_qlib_hold_the_same_total_return(stores):
    vendor, lake, q = stores
    for t in NAMES:
        for f in ("open", "close"):
            np.testing.assert_allclose(q[f][t], lake.loc[t][f"adj_{f}"], rtol=1e-6)
        np.testing.assert_allclose(q["factor"][t], lake.loc[t]["adj_factor"], rtol=1e-6)
        r = q["close"][t].pct_change().dropna()
        np.testing.assert_allclose(r, vendor[t]["Adj Close"].pct_change().reindex(r.index), atol=2e-5)


def test_forward_account_matches_a_share_and_cash_count(stores):
    """Hold SNDK through its 8:1 split and DD, CTVA, CRM through their dividends; compare with plain bookkeeping."""
    vendor, lake, q = stores
    for t, event in (("SNDK", "2026-11-20"), ("DD", "2026-11-30"), ("CTVA", "2026-12-01"), ("CRM", "2026-12-17")):
        sim = _simulate(q, {t: 0.5})
        nav = pd.DataFrame(sim["daily_mark_to_market"]).assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")
        raw = lake.loc[t]
        entry_value = raw.at[ENTRY, "open"] * 1.0005
        shares = (1_000_000 - nav["cash_usd"].iloc[0]) / (entry_value * 1.001)            # as-traded shares bought at the open
        assert shares == pytest.approx(round(shares), abs=1e-3)
        d = pd.Timestamp(event)
        split, div = raw.at[d, "split_factor"], raw.at[d, "div_cash"]
        prev = raw["close"].shift(1)[d]
        held_before = nav["stock_value_usd"].shift(1)[d]
        real_gain = held_before * ((raw.at[d, "close"] * split + div) / prev - 1)         # price change plus one cash dividend
        model_gain = nav["account_usd"].diff()[d]
        # The adjusted-close convention reinvests the dividend at once; the exact difference from holding it as cash:
        y, move = div / prev, raw.at[d, "close"] * split / prev - 1
        assert model_gain == pytest.approx(real_gain + held_before * y * (move + y) / (1 - y), abs=1.0), t
        assert nav["cash_usd"].nunique() == 1                                             # never also booked as cash
        assert abs(nav["account_usd"].pct_change()[d]) < 0.1


def test_recorded_day_gets_one_correction_and_the_original_stays(stores):
    _, _, q = stores
    d = pd.Timestamp("2026-11-30")
    missed = {f: x.copy() for f, x in q.items()}
    late = q["factor"].at[d, "DD"] / q["factor"]["DD"].shift(1)[d]
    for f in missed:                                                                      # what the first fetch stored that evening
        missed[f].loc[d:, "DD"] /= late

    def row(quotes):
        pt = _simulate(quotes, {"DD": 0.5}, end=d)["daily_mark_to_market"][-1]
        nav = round(1 + pt["net_return"], 6)
        return {"date": pt["date"], "strategy_id": "s", "nav_net": nav, "prev_nav_net": 1.0, "basket_nav": nav, "prev_basket_nav": 1.0,
                "spy_nav": 1.0, "prev_spy_nav": 1.0, "cash_weight": pt["cash_weight"]}

    recorded, recomputed = row(missed), row(q)
    cause = {"ticker": "DD", "trade_date": "2026-11-30", "reason": "dividend"}
    fix = ledger_correction(recorded, recomputed, [cause, {**cause, "trade_date": "2026-12-02"}])
    assert fix["original"] == recorded and fix["corrected"] == recomputed and fix["price_revisions"] == [cause]
    assert fix["changes"]["nav_net"][1] - fix["changes"]["nav_net"][0] == pytest.approx(0.5 * (late - 1), rel=0.1)
    ledger = [recorded]
    assert effective_ledger_rows(ledger, [fix]) == [recomputed] and ledger == [recorded]
    assert ledger_correction(effective_ledger_rows(ledger, [fix])[0], row(q), [cause]) is None      # a rerun adds nothing
