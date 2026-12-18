"""Phase 7 attribution: each effect in isolation, cumulative reconciliation, pending prices and holdings around the open."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pit_data.providers.spy_holdings import match_to_members
from qlib_engine.benchmarks import attribution_core as core
from qlib_engine.benchmarks import return_attribution as ra
from qlib_engine.benchmarks.run_phase4_model_and_forward import _simulate_forward_from_pretrade

SECTORS = {"A1": "Tech", "A2": "Tech", "B1": "Energy", "B2": "Energy"}
BENCH = pd.DataFrame({"weight": [0.4, 0.2, 0.1, 0.3], "ret": [0.03, -0.01, 0.02, -0.02], "sector": ["Tech", "Tech", "Energy", "Energy"]}, index=["A1", "A2", "B1", "B2"])
RETS = BENCH["ret"].to_dict()
SPY = float((BENCH["weight"] * BENCH["ret"]).sum())


def effects(values, cash, spy=SPY):
    s = core.market_step(values, cash, RETS, SECTORS, BENCH, spy)
    assert sum(s["effects"].values()) == pytest.approx(s["rp"] - s["rb"], abs=1e-15)
    return s["effects"]


def only(e, *names):
    return all(abs(v) < 1e-15 for k, v in e.items() if k not in names) and all(abs(e[k]) > 1e-6 for k in names)


def test_all_cash():
    e = effects({}, 100.0)
    assert only(e, "cash") and e["cash"] == pytest.approx(-SPY)


def test_sector_tilt_only():
    # 90% tech, 10% energy, but benchmark proportions inside each sector
    assert only(effects({"A1": 60.0, "A2": 30.0, "B1": 2.5, "B2": 7.5}, 0.0), "sector_allocation")


def test_stock_selection_only():
    # benchmark sector weights, one stock per sector
    e = effects({"A1": 60.0, "B2": 40.0}, 0.0)
    tech, energy = (0.4 * 0.03 - 0.2 * 0.01) / 0.6, (0.1 * 0.02 - 0.3 * 0.02) / 0.4
    assert only(e, "stock_selection") and e["stock_selection"] == pytest.approx(0.6 * (0.03 - tech) + 0.4 * (-0.02 - energy))


def test_interaction_is_inside_selection():
    s = core.market_step({"A1": 80.0, "B2": 20.0}, 0.0, RETS, SECTORS, BENCH, SPY)
    tech, energy = (0.4 * 0.03 - 0.2 * 0.01) / 0.6, (0.1 * 0.02 - 0.3 * 0.02) / 0.4
    pure = 0.6 * (0.03 - tech) + 0.4 * (-0.02 - energy)
    assert s["effects"]["stock_selection"] == pytest.approx(pure + s["interaction"])


def test_costs_only_and_once():
    hold = core.market_step({k: 100 * w for k, w in BENCH["weight"].items()}, 0.0, RETS, SECTORS, BENCH, SPY)
    total = core.link([hold, core.trade_step(100.0, commission=0.10, slippage=0.05), hold])
    assert only(total["effects"], "commission", "slippage")
    assert 1 + total["rp"] == pytest.approx((1 + SPY) ** 2 * (1 - 0.0015))
    assert total["effects"]["commission"] == pytest.approx(2 * total["effects"]["slippage"])
    assert sum(total["effects"].values()) == pytest.approx(total["rp"] - total["rb"], abs=1e-15)


def test_proxy_gap_is_its_own_line():
    e = effects({k: 100 * w for k, w in BENCH["weight"].items()}, 0.0, spy=SPY + 0.001)
    assert only(e, "proxy_minus_spy") and e["proxy_minus_spy"] == pytest.approx(-0.001)


def test_cumulative_reconciles_and_day_by_day_linking_agrees():
    rng = np.random.default_rng(7)
    days = []
    for _ in range(80):
        steps = []
        for _ in range(2):
            bench = BENCH.assign(ret=rng.normal(0, 0.03, 4))
            w = rng.dirichlet(np.ones(5)) * 100
            steps.append(core.market_step(dict(zip(BENCH.index, w[:4])), w[4], bench["ret"].to_dict(), SECTORS, bench, float(rng.normal(0, 0.02))))
        days.append([steps[0], core.trade_step(100.0, *rng.uniform(0, 0.1, 2)), steps[1]])
    flat, nested = core.link(s for d in days for s in d), core.link(core.link(d) for d in days)
    assert sum(flat["effects"].values()) == pytest.approx(flat["rp"] - flat["rb"], abs=1e-13)
    assert nested["effects"] == pytest.approx(flat["effects"], abs=1e-13)
    per_sector = sum(x["stock_selection"] for x in flat["sectors"].values())
    assert per_sector == pytest.approx(flat["effects"]["stock_selection"], abs=1e-13)
    assert core.link([])["rp"] == 0.0


def test_common_window_stops_at_a_pending_price():
    cal = ["d1", "d2", "d3", "d4"]
    ok = dict.fromkeys(cal, "SETTLED")
    assert core.common_window({"x": ok, "y": {**ok, "d1": "CARRIED_CLOSE"}}, cal)["dates"] == cal
    w = core.common_window({"x": ok, "y": {**ok, "d3": "PRICE_PENDING"}}, cal)
    assert w["dates"] == ["d1", "d2"] and w["stopped_at"] == "d3" and "y" in w["reason"]
    w = core.common_window({"x": ok, "y": {"d2": "SETTLED", "d4": "SETTLED"}}, cal)
    assert w["dates"] == ["d2"] and w["stopped_at"] == "d3"
    assert core.common_window({"x": ok, "y": {}}, cal)["dates"] == []


def test_valuation_status():
    days = pd.bdate_range("2026-01-05", periods=3)
    close = pd.DataFrame({"A": [1.0, np.nan, 1.0], "B": [1.0, 1.0, np.nan]}, index=days)
    assert ra.valuation_status(close, days[0], ["A", "B"]) == ("SETTLED", [])
    assert ra.valuation_status(close, days[1], ["A", "B"]) == ("CARRIED_CLOSE", ["A"])
    assert ra.valuation_status(close, days[2], ["A", "B"]) == ("PRICE_PENDING", ["B"])


def test_risk_waits_for_enough_days():
    r = core.risk_summary([0.01, -0.05, 0.01], [0.0, 0.0, 0.0])
    assert r["status"] == "ACCUMULATING" and r["sharpe"] is None and r["tracking_error"] is None
    assert r["max_drawdown"] == pytest.approx(-0.05)
    assert core.risk_summary([0.01, -0.01] * 30, [0.0] * 60)["tracking_error"] == pytest.approx(np.std([0.01, -0.01] * 30, ddof=1) * 252 ** 0.5)


def test_filing_positions_match_by_price_then_name():
    held = pd.DataFrame({"name": ["Alpha Inc", "Beta Corp", "Gone Ltd"], "cusip": "", "shares": [10.0, 10.0, 1.0], "value_usd": [500.0, 500.0, 7.0], "price": [50.0, 50.0, 7.0]})
    members = pd.DataFrame({"security_id": ["s1", "s2"], "code": ["BET", "ALP"], "company_name": ["Beta", "Alpha"], "close": [50.0, 50.0]})
    m, missing = match_to_members(held, members)
    assert dict(zip(m["name"], m["code"])) == {"Alpha Inc": "ALP", "Beta Corp": "BET"} and missing["name"].tolist() == ["Gone Ltd"]


class _Universe:
    def members_on(self, _):
        return list(SECTORS)

    def sector_map_on(self, _):
        return SECTORS


def _market(days):
    rng = np.random.default_rng(3)
    m = object.__new__(ra.Market)
    codes = [*SECTORS, "SPY"]
    m.calendar, m.universe, m.sector_map = days, _Universe(), SECTORS
    m.close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(days), 5)), axis=0), index=days, columns=codes)
    m.open = m.close.shift(1).fillna(100.0) * (1 + rng.normal(0, 0.01, (len(days), 5)))
    m.last_close, m.split_price = m.close.ffill(), m.close[list(SECTORS)]
    m.sim_prices = (m.close, m.open, m.close * 0 + 1.0)
    units = pd.Series([4.0, 2.0, 1.0, 3.0], index=list(SECTORS))
    m.filings = [{"accession": "old", "report_date": "x", "usable_after": date(2025, 12, 1), "units": units},
                 {"accession": "new", "report_date": "x", "usable_after": days[4].date(), "units": units[::-1].set_axis(units.index)}]
    m.cap_units = pd.DataFrame([units], index=[days[0]])
    return m


def test_engine_days_reconcile_across_a_rebalance():
    days = pd.bdate_range("2026-01-05", periods=10)
    m = _market(days)
    order = {"signal_date": str(days[5].date()), "target_weights": {"A2": 0.3, "B1": 0.5}}
    args = dict(target_weights={"A1": 0.5, "B1": 0.2}, signal_date=days[0], exec_date=days[1], eval_dates=list(days[1:]), sector_map=SECTORS,
                fee_bps=10.0, slip_bps=5.0, rebalance_targets={str(days[6].date()): order}, **m.sim_inputs())
    trace = []
    sim = _simulate_forward_from_pretrade(**args, trace=trace)
    assert sim == _simulate_forward_from_pretrade(**args)                    # recording changes nothing
    nav = [1.0] + [p["account_usd"] / 1e6 for p in sim["daily_mark_to_market"]]
    spy0 = m.open.loc[days[1], "SPY"] * 1.0005 * 1.001
    spy = [1.0] + [m.close.loc[d, "SPY"] / spy0 for d in days[1:]]
    rows = [{"date": str(d.date()), "prev_nav_net": nav[i], "nav_net": nav[i + 1], "prev_spy_nav": spy[i], "spy_nav": spy[i + 1]} for i, d in enumerate(days[1:])]
    out = ra.attribute_days(m, rows, trace, [r["date"] for r in rows])
    assert max(abs(d["reconciliation_error"]) for d in out) < 1e-7
    total = ra.summarize(out, rows, rows[0]["date"])
    assert abs(total["reconciliation_error"]) < 1e-7
    # Entry: no overnight move on either side. Rebalance: old holdings overnight, new ones after the open
    assert trace[0]["before"] == {} and set(trace[5]["before"]) == {"A1", "B1"} and set(trace[5]["after"]) == {"A2", "B1"}
    assert [d["date"] for d in out if d["fills"]] == [rows[0]["date"], rows[5]["date"]]
    assert total["effects"]["commission"] == pytest.approx(2 * total["effects"]["slippage"], rel=1e-3)      # 10 bps fee, 5 bps slippage
    assert total["risk"]["commission_usd"] + total["risk"]["slippage_usd"] == pytest.approx(sim["daily_mark_to_market"][-1]["cum_cost_usd"], abs=0.01)
    # A filing accepted on a given day counts only from the next session
    assert [d["benchmark"]["accession"] for d in out[2:6]] == ["old", "old", "new", "new"]
