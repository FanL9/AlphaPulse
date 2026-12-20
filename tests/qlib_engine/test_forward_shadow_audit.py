"""Unit tests for strict ET pre-trade timestamp provenance, cash/sleeve decomposition & common-window alignment."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from qlib_engine.benchmarks.forward_shadow_engine import (
    ET,
    FORWARD_LEDGER_PATH,
    audit_pretrade_provenance,
    compute_common_window_comparison,
    decompose_equity_vs_cash,
    first_eligible_exec_open_et,
)


def test_et_timestamp_provenance_disqualifies_post_open_and_accepts_pre_open():
    """Verify strict ET pre-open gating, weekend/holiday skipping, and REPLAY classification."""
    ts_dec17_1045 = datetime(2026, 12, 17, 10, 45, 34, tzinfo=ET)

    # 1. Attempting to score Dec 15 open from a Dec 17 10:45 EST disk write MUST fail -> REPLAY
    res15 = audit_pretrade_provenance(
        freeze_ts_et=datetime(2026, 12, 17, 9, 38, 15, tzinfo=ET),
        prediction_ts_et=ts_dec17_1045,
        persisted_ts_et=ts_dec17_1045,
        target_exec_date="2026-12-15",
    )
    assert res15["pretrade_valid"] is False
    assert res15["classification"] == "REPLAY_NO_PRETRADE_PROOF"
    assert res15["lead_minutes_before_open"] < -2900.0
    assert res15["first_eligible_exec_date"] == "2026-12-18"

    # 2. Attempting to score Dec 17 09:30 open from a Dec 17 10:45 EST freeze MUST fail -> REPLAY
    res17 = audit_pretrade_provenance(
        freeze_ts_et=ts_dec17_1045,
        prediction_ts_et=ts_dec17_1045,
        persisted_ts_et=ts_dec17_1045,
        target_exec_date="2026-12-17",
    )
    assert res17["pretrade_valid"] is False
    assert res17["classification"] == "REPLAY_NO_PRETRADE_PROOF"
    assert res17["first_eligible_exec_date"] == "2026-12-18"

    # 3. Targeting Dec 18 09:30 EST open from Dec 17 11:15 EST MUST pass -> LIVE_FORWARD_VERIFIED
    ts_dec17_1115 = datetime(2026, 12, 17, 11, 15, 0, tzinfo=ET)
    res18 = audit_pretrade_provenance(
        freeze_ts_et=ts_dec17_1045,
        prediction_ts_et=ts_dec17_1115,
        persisted_ts_et=ts_dec17_1115,
        target_exec_date="2026-12-18",
    )
    assert res18["pretrade_valid"] is True
    assert res18["classification"] == "LIVE_FORWARD_VERIFIED"
    assert res18["lead_minutes_before_open"] == pytest.approx(1335.0, abs=1.0)

    # 4. Weekend & Christmas holiday skip checks
    fri_after_open = datetime(2026, 12, 18, 10, 0, 0, tzinfo=ET)
    assert first_eligible_exec_open_et(fri_after_open).strftime("%Y-%m-%d %H:%M") == "2026-12-21 09:30"
    xmas_eve_after_open = datetime(2026, 12, 24, 10, 0, 0, tzinfo=ET)
    assert first_eligible_exec_open_et(xmas_eve_after_open).strftime("%Y-%m-%d %H:%M") == "2026-12-28 09:30"


def test_cash_vs_stock_selection_decomposition_identity():
    """Verify exact identity: Cash Allocation Effect + Stock Selection Contribution == Total Excess vs SPY."""
    dc = decompose_equity_vs_cash(
        portfolio_net_return=0.0060,
        invested_weight=0.40,
        spy_net_return=-0.0086,
    )
    assert dc["cash_weight"] == pytest.approx(0.60, abs=1e-6)
    assert dc["equity_sleeve_net_return"] == pytest.approx(0.0150, abs=1e-6)
    assert dc["cash_allocation_effect"] == pytest.approx(0.60 * 0.0086, abs=1e-6)
    assert dc["stock_selection_contribution"] == pytest.approx(0.40 * (0.0150 - (-0.0086)), abs=1e-6)
    assert dc["total_excess_vs_spy"] == pytest.approx(0.0146, abs=1e-6)
    assert dc["identity_err"] == pytest.approx(0.0, abs=1e-7)


def test_common_trading_window_aligns_staggered_start_dates():
    """Verify staggered start dates align on overlapping verified days and ignore unverified replay rows."""
    curves = {
        "strat_early": [
            # Replay row MUST be ignored
            {"date": "2026-12-15", "pretrade_verified": False, "prev_nav_net": 1.0, "nav_net": 1.05, "prev_spy_nav": 1.0, "spy_nav": 0.99, "cash_weight": 0.6},
            {"date": "2026-12-18", "pretrade_verified": True, "prev_nav_net": 1.0, "nav_net": 1.02, "prev_spy_nav": 1.0, "spy_nav": 1.01, "cash_weight": 0.2, "completed_holding_periods": 0},
            {"date": "2026-12-21", "pretrade_verified": True, "prev_nav_net": 1.02, "nav_net": 1.0404, "prev_spy_nav": 1.01, "spy_nav": 1.0201, "cash_weight": 0.2, "completed_holding_periods": 0},
            {"date": "2026-12-22", "pretrade_verified": True, "prev_nav_net": 1.0404, "nav_net": 1.061208, "prev_spy_nav": 1.0201, "spy_nav": 1.030301, "cash_weight": 0.2, "completed_holding_periods": 0},
        ],
        "strat_late": [
            {"date": "2026-12-21", "pretrade_verified": True, "prev_nav_net": 1.0, "nav_net": 1.01, "prev_spy_nav": 1.0, "spy_nav": 1.01, "cash_weight": 0.0, "completed_holding_periods": 0},
            {"date": "2026-12-22", "pretrade_verified": True, "prev_nav_net": 1.01, "nav_net": 1.0302, "prev_spy_nav": 1.01, "spy_nav": 1.0201, "cash_weight": 0.0, "completed_holding_periods": 0},
        ],
    }
    cmp = compute_common_window_comparison(curves)
    assert cmp["status"] == "ACTIVE_COMMON_WINDOW"
    assert cmp["common_trading_days"] == 2
    assert cmp["common_start_date"] == "2026-12-21"
    assert cmp["common_end_date"] == "2026-12-22"
    # strat_early rebased from prev_nav_net=1.02 -> 1.061208 = +4.04%
    assert cmp["strategies"]["strat_early"]["common_net_return"] == pytest.approx(1.061208 / 1.02 - 1.0, abs=1e-5)
    # strat_late rebased from prev_nav_net=1.00 -> 1.0302 = +3.02%
    assert cmp["strategies"]["strat_late"]["common_net_return"] == pytest.approx(0.0302, abs=1e-5)


def test_live_forward_shadow_ledger_schema_and_provenance():
    """Verify on-disk audited ledger tracks all 3 strategies with verified pre-open snapshots & segregated replay."""
    assert FORWARD_LEDGER_PATH.exists()
    d = json.loads(FORWARD_LEDGER_PATH.read_text(encoding="utf-8"))
    assert d["live_serving_model_modified"] is False
    ids = [s["strategy_id"] for s in d["tracked_strategies"]]
    assert ids == ["orig_base32", "orig_deepseek_pareto", "challenger_ensemble_deepseek"]
    for s in d["tracked_strategies"]:
        assert s["first_eligible_exec_date"] == "2026-12-18"
        assert s["pretrade_provenance"]["pretrade_valid"] is True
        assert Path(s["pretrade_snapshot_file"]).exists()
    # Dec 15-16 strictly segregated as REPLAY_NO_PRETRADE_PROOF
    rep = d["replay_archive_2026_12_15_to_16"]
    assert len(rep["strategies"]) == 3
    for r in rep["strategies"]:
        assert r["classification"] == "REPLAY_NO_PRETRADE_PROOF"
        assert r["decomposition"]["identity_err"] < 1e-6


def test_first_5d_holding_comparison_auto_triggers_on_day5_and_pending_before():
    """Verify automatic 5-day holding comparison is pending <5 days and auto-builds exact table at >=5 common days."""
    from qlib_engine.benchmarks.forward_shadow_engine import (
        compute_first_5d_holding_comparison,
        nth_nyse_trading_day,
    )

    assert nth_nyse_trading_day("2026-12-18", 5) == "2026-12-24"
    tracked = [
        {"strategy_id": "orig_base32", "short_label": "Base32", "first_eligible_exec_date": "2026-12-18"},
        {"strategy_id": "orig_deepseek_pareto", "short_label": "Orig DS", "first_eligible_exec_date": "2026-12-18"},
        {"strategy_id": "challenger_ensemble_deepseek", "short_label": "Challenger", "first_eligible_exec_date": "2026-12-18"},
    ]
    dates5 = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]

    def _mk_curve(days, final_nav, cash_w):
        rows = []
        for idx, d in enumerate(days):
            nav = 1.0 + (final_nav - 1.0) * (idx + 1) / len(days)
            prev_n = 1.0 if idx == 0 else 1.0 + (final_nav - 1.0) * idx / len(days)
            spy_n = 1.0 + 0.01 * (idx + 1) / len(days)
            prev_s = 1.0 if idx == 0 else 1.0 + 0.01 * idx / len(days)
            rows.append(
                {
                    "date": d,
                    "pretrade_verified": True,
                    "prev_nav_net": prev_n,
                    "nav_net": nav,
                    "prev_spy_nav": prev_s,
                    "spy_nav": spy_n,
                    "cash_weight": cash_w,
                    "cum_cost_usd": 1200.0,
                    "completed_holding_periods": (idx + 1) // 5,
                }
            )
        return rows

    # Before 5 days (only 3 common days): ready must be False
    c3 = {s["strategy_id"]: _mk_curve(dates5[:3], 1.02, 0.2) for s in tracked}
    res3 = compute_first_5d_holding_comparison(tracked_strategies=tracked, strategy_curves=c3, rebalance_period=5)
    assert res3["ready"] is False
    assert res3["common_days_elapsed"] == 3
    assert res3["remaining_common_days"] == 2
    assert res3["estimated_first_comparison_date"] == "2026-12-24"
    assert res3["table_rows"] == []

    # At 5 common days: ready auto-flips to True with sorted 3-row table & exact decomposition
    c5 = {
        "orig_base32": _mk_curve(dates5, 1.020, 0.20),
        "orig_deepseek_pareto": _mk_curve(dates5, 1.030, 0.10),
        "challenger_ensemble_deepseek": _mk_curve(dates5, 1.040, 0.00),
    }
    res5 = compute_first_5d_holding_comparison(tracked_strategies=tracked, strategy_curves=c5, rebalance_period=5)
    assert res5["ready"] is True
    assert res5["window"] == ["2026-12-18", "2026-12-24"]
    assert len(res5["table_rows"]) == 3
    assert res5["table_rows"][0]["strategy_id"] == "challenger_ensemble_deepseek"
    for r in res5["table_rows"]:
        assert r["cash_allocation_effect"] + r["stock_selection_contribution"] == pytest.approx(r["excess_vs_spy"], abs=1e-5)


def test_next_rebalance_reuses_rank_buffer_and_executes_saved_targets():
    import pandas as pd

    from qlib_engine.benchmarks.forward_shadow_engine import _plan_next_rebalance
    from qlib_engine.benchmarks.run_phase4_model_and_forward import _simulate_forward_from_pretrade
    from qlib_engine.workflow.schema import StrategyConfig

    dates = pd.bdate_range("2026-12-10", periods=10)
    prices = pd.DataFrame(100.0, index=dates, columns=["A", "B", "C"])
    factors = prices / 100
    signal_day, first_open, next_signal, next_open = dates[0], dates[1], dates[5], dates[6]
    params = dict(
        target_weights={"A": 0.1}, signal_date=signal_day, exec_date=first_open,
        close_wide=prices, open_wide=prices, factor_wide=factors,
        sector_map={"A": "Tech", "B": "Tech", "C": "Health"},
    )
    initial = _simulate_forward_from_pretrade(eval_dates=list(dates[1:6]), **params)
    signal = pd.DataFrame({"date": next_signal, "ticker": ["A", "B", "C"], "raw_pred": [3., 2., 1.]})
    config = StrategyConfig(name="topk_rank_buffer", top_k=2, buy_rank_threshold=2, weight_drift_band=0.025)
    order = _plan_next_rebalance(config, signal, next_signal, next_open, initial, prices, factors,
                                 params["sector_map"], set(signal.ticker))
    assert set(order["target_weights"]) == {"A", "B"}
    result = _simulate_forward_from_pretrade(
        eval_dates=list(dates[1:7]), rebalance_targets={str(next_open.date()): order}, **params,
    )
    assert result["daily_mark_to_market"][:5] == initial["daily_mark_to_market"]
    assert result["daily_mark_to_market"][-1]["holdings_count"] == 2
    assert result["daily_mark_to_market"][-1]["cum_cost_usd"] > initial["entry_total_friction_usd"]


def test_stock_return_on_a_rebalance_day():
    """40% in A becomes 90% in B. The stocks alone made +10% overnight and -5% during the day, before costs."""
    from qlib_engine.benchmarks.forward_shadow_engine import sleeve_return

    prev, opening, close = pd.Series({"A": 100.0, "B": 50.0}), pd.Series({"A": 110.0, "B": 50.0}), pd.Series({"A": 130.0, "B": 47.5})
    day = {"before": {"A": 4.0}, "after": {"B": 18.0}, "fills": []}
    assert sleeve_return(day, prev, opening, close) == pytest.approx(1.10 * 0.95 - 1)
    day["fills"] = [{"commission_usd": 9.0, "slippage_usd": 0.0}]
    assert sleeve_return(day, prev, opening, close) == pytest.approx(1.10 * (0.95 - 0.01) - 1)
    hold = {"before": {"A": 4.0}, "after": {"A": 4.0}, "fills": []}
    assert sleeve_return(hold, prev, opening, close) == pytest.approx(0.30)


def test_built_in_holidays_match_the_exchange_calendar():
    from pit_data.calendar import trading_days
    from qlib_engine.benchmarks import forward_shadow_engine as fe

    weekdays = set(pd.bdate_range("2026-12-18", "2027-12-31").strftime("%Y-%m-%d"))
    closed = weekdays - set(trading_days("2026-12-18", "2027-12-31").strftime("%Y-%m-%d"))
    assert closed == {str(d) for d in fe._NYSE_HOLIDAYS} & weekdays
