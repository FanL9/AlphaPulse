"""Phase 4 Step 1 automated tests: Rank-Buffer retention/entry, execution timing, hard caps & exact fees/slippage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qlib.backtest.position import Position
from qlib.backtest.utils import CommonInfrastructure

from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import run_qlib_backtest
from qlib_engine.signals.loader import load_signal_panel
from qlib_engine.strategies.portfolio_strategies import AlphaPulseRankBufferStrategy
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig


class _DummyExchange:
    def __init__(self, tradable: set[str]):
        self._tradable = set(tradable)

    def is_stock_tradable(self, stock_id: str, start_time=None, end_time=None) -> bool:
        return stock_id in self._tradable


def _make_position(holdings: dict[str, tuple[float, float]], cash: float = 100_000.0) -> Position:
    pos = Position(cash=cash)
    for tk, (amt, px) in holdings.items():
        pos.position[tk] = {"amount": float(amt), "price": float(px), "weight": 0.0, "count_day": 5}
    return pos


def test_rank_buffer_retention_buy_threshold_max_drop_and_forced_exit():
    """Verify hold buffer retention, stricter buy rank entry, max voluntary drop cap, cash retention & forced PIT exit."""
    tickers = [f"S{i:02d}" for i in range(1, 21)]
    sector_map = {tk: f"Sec{idx % 6}" for idx, tk in enumerate(tickers)}
    sector_map["ZOMBIE"] = "Sec0"

    # Scores strictly descending: S01=rank 1, S02=rank 2, ..., S20=rank 20 (ZOMBIE absent -> forced PIT exit!)
    score = pd.Series({tk: float(100 - idx) for idx, tk in enumerate(tickers)})

    # Current holdings:
    # - S01 (rank 1 <= hold 10 -> keep)
    # - S08 (rank 8 <= hold 10 -> keep even though > top_k=5!)
    # - S14 (rank 14 > hold 10 -> degraded #1, kept if max_drop=1!)
    # - S18 (rank 18 > hold 10 -> degraded #2, worst ranked -> voluntarily dropped!)
    # - ZOMBIE (not in score -> forced PIT exit immediately, does NOT consume max_drop!)
    current = _make_position(
        {
            "S01": (1000.0, 20.0),
            "S08": (1000.0, 20.0),
            "S14": (1000.0, 20.0),
            "S18": (1000.0, 20.0),
            "ZOMBIE": (1000.0, 20.0),
        },
        cash=5_000.0,
    )

    strat = AlphaPulseRankBufferStrategy(
        signal=score,
        top_k=5,
        hold_rank_buffer=10,
        buy_rank_threshold=3,  # Only S02 (rank 2) and S03 (rank 3) qualify as new buys!
        max_drop_per_rebalance=1,
        weight_drift_band=0.0,
        base_weighting="topk_equal",
        max_single_weight=0.25,
        max_sector_weight=0.50,
        sector_map=sector_map,
        common_infra=CommonInfrastructure(trade_exchange=_DummyExchange(set(tickers) | {"ZOMBIE"})),
    )

    w = strat.generate_target_weight_position(
        score=score,
        current=current,
        trade_start_time=pd.Timestamp("2025-01-06"),
        trade_end_time=pd.Timestamp("2025-01-06"),
        signal_date=pd.Timestamp("2025-01-03"),
    )

    # Expected kept: S01 (in buffer), S08 (in buffer), S14 (degraded overflow beyond max_drop=1)
    # Expected dropped: ZOMBIE (forced PIT exit) + S18 (1 voluntary drop, worst ranked)
    # Open slots = 5 - 3 = 2 -> filled ONLY by non-held ranks <= 3 -> S02, S03
    assert set(w.keys()) == {"S01", "S08", "S14", "S02", "S03"}
    assert "ZOMBIE" not in w
    assert "S18" not in w
    audit = strat.rebalance_audit[-1]
    assert audit["forced_exit_count"] == 1
    assert audit["voluntary_sold_count"] == 1
    assert audit["retained_count"] == 3
    assert audit["bought_count"] == 2

    # Now test stricter buy_rank_threshold=1 (no non-held stock qualifies since S01 is already held!)
    # -> Open slots stay unfilled (< top_k) and excess stays in cash when max_single_weight binds!
    strat_strict = AlphaPulseRankBufferStrategy(
        signal=score,
        top_k=5,
        hold_rank_buffer=10,
        buy_rank_threshold=1,
        max_drop_per_rebalance=2,
        weight_drift_band=0.0,
        base_weighting="topk_equal",
        max_single_weight=0.25,
        max_sector_weight=0.50,
        sector_map=sector_map,
        common_infra=CommonInfrastructure(trade_exchange=_DummyExchange(set(tickers) | {"ZOMBIE"})),
    )
    w2 = strat_strict.generate_target_weight_position(
        score=score,
        current=current,
        trade_start_time=pd.Timestamp("2025-01-06"),
        trade_end_time=pd.Timestamp("2025-01-06"),
        signal_date=pd.Timestamp("2025-01-03"),
    )
    # S14 & S18 dropped, ZOMBIE forced out -> only S01 & S08 kept, 0 new buys -> 2 * 0.25 = 0.50 invested, 0.50 cash!
    assert set(w2.keys()) == {"S01", "S08"}
    assert sum(w2.values()) == pytest.approx(0.50, abs=1e-6)
    assert strat_strict.rebalance_audit[-1]["target_cash_weight"] == pytest.approx(0.50, abs=1e-6)


def test_rank_buffer_hard_caps_cash_retention_and_drift_band():
    """Verify drift band keeps compliant retained stocks sticky while strictly trimming cap breaches."""
    tickers = [f"A{i}" for i in range(1, 13)]
    sector_map = {tk: f"Sec{i % 4}" for i, tk in enumerate(tickers)}
    score = pd.Series({tk: float(50 - i) for i, tk in enumerate(tickers)})

    # Portfolio total value = $100,000:
    # A1 drifted to 14.0% (BREACHES max_single_weight=10% -> MUST NOT be sticky, MUST be trimmed <= 10%!)
    # A2 drifted to 8.5% (within 2.5% of ~8.33% target & <= 10% -> MUST be sticky!)
    # A3 drifted to 8.0% (within 2.5% of ~8.33% target & <= 10% -> MUST be sticky!)
    current = _make_position(
        {
            "A1": (140.0, 100.0),
            "A2": (85.0, 100.0),
            "A3": (80.0, 100.0),
        },
        cash=69_500.0,
    )

    strat = AlphaPulseRankBufferStrategy(
        signal=score,
        top_k=12,
        hold_rank_buffer=24,
        buy_rank_threshold=12,
        max_drop_per_rebalance=3,
        weight_drift_band=0.025,
        base_weighting="topk_equal",
        max_single_weight=0.10,
        max_sector_weight=0.30,
        sector_map=sector_map,
        common_infra=CommonInfrastructure(trade_exchange=_DummyExchange(set(tickers))),
    )

    w = strat.generate_target_weight_position(
        score=score,
        current=current,
        trade_start_time=pd.Timestamp("2025-01-06"),
        trade_end_time=pd.Timestamp("2025-01-06"),
        signal_date=pd.Timestamp("2025-01-03"),
    )

    assert w["A1"] <= 0.10 + 1e-9
    assert "A1" not in strat._sticky_holdings
    assert "A2" in strat._sticky_holdings
    assert "A3" in strat._sticky_holdings
    assert w["A2"] == pytest.approx(0.085, abs=1e-6)
    assert w["A3"] == pytest.approx(0.080, abs=1e-6)
    # Hard sector caps strictly respected
    sec_sums: dict[str, float] = {}
    for tk, wt in w.items():
        sec = sector_map[tk]
        sec_sums[sec] = sec_sums.get(sec, 0.0) + wt
    assert max(sec_sums.values()) <= 0.30 + 1e-6
    assert sum(w.values()) <= 1.0 + 1e-6


def test_rank_buffer_execution_timing_and_zero_lookahead():
    """Real Qlib backtest verifies T-1 close signal -> T open execution and exact future-perturbation invariance."""
    panel = load_signal_panel("ridge|enhanced", start_time="2024-01-01", end_time="2024-06-28")
    cutoff = pd.Timestamp("2024-04-15")

    cfg = ExperimentConfig(
        run_name="test_p4_no_lookahead",
        universe=C.UNIVERSE_NAME,
        signal=SignalConfig(model_id="ridge|enhanced", signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_rank_buffer",
            top_k=12,
            hold_rank_buffer=24,
            buy_rank_threshold=12,
            max_drop_per_rebalance=3,
            weight_drift_band=0.025,
            rebalance_period=5,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2024-06-28",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            deal_price="open",
            signal_shift_days=1,
        ),
    )

    out_orig = run_qlib_backtest(cfg, signal_panel_override=panel)
    rep_orig = build_backtest_report(out_orig)

    # 1. Strict 3-date lineage on EVERY executed order: signal_date < trade_date <= settlement_date
    assert len(out_orig.executed_orders) > 0
    for o in out_orig.executed_orders:
        assert pd.Timestamp(o["signal_date"]) < pd.Timestamp(o["trade_date"])
        assert pd.Timestamp(o["trade_date"]) <= pd.Timestamp(o["settlement_date"])
        # Fill price must equal T open * (1 ± 5bps slippage)
        mult = 1.0005 if o["side"] == "BUY" else 0.9995
        assert o["deal_price"] == pytest.approx(o["ref_price"] * mult, rel=1e-4)

    # 2. Perturb all signals strictly AFTER cutoff -> NAV up to cutoff MUST remain bit-for-bit identical!
    panel_pert = panel.copy()
    mask_future = panel_pert["date"] > cutoff
    panel_pert.loc[mask_future, "raw_pred"] = -panel_pert.loc[mask_future, "raw_pred"] * 10.0
    out_pert = run_qlib_backtest(cfg, signal_panel_override=panel_pert)
    rep_pert = build_backtest_report(out_pert)

    nav_orig = rep_orig["nav_df"]
    nav_pert = rep_pert["nav_df"]
    pre_orig = nav_orig[nav_orig["date"] <= cutoff.strftime("%Y-%m-%d")]["nav_net"].to_numpy()
    pre_pert = nav_pert[nav_pert["date"] <= cutoff.strftime("%Y-%m-%d")]["nav_net"].to_numpy()
    assert len(pre_orig) > 30
    assert np.allclose(pre_orig, pre_pert, atol=1e-12, rtol=0.0)


def test_rank_buffer_reduces_turnover_and_exact_cost_accounting():
    """Real Qlib paired comparison confirms lower turnover, exact 10bps fee + 5bps slippage & cost-drag identity."""
    base_cfg = ExperimentConfig(
        run_name="test_p4_baseline",
        universe=C.UNIVERSE_NAME,
        signal=SignalConfig(model_id="ridge|enhanced", signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=12,
            rebalance_period=5,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2024-09-30",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            deal_price="open",
            signal_shift_days=1,
        ),
    )
    buf_cfg = base_cfg.model_copy(deep=True)
    buf_cfg.run_name = "test_p4_rank_buffer"
    buf_cfg.strategy.name = "topk_rank_buffer"
    buf_cfg.strategy.hold_rank_buffer = 24
    buf_cfg.strategy.buy_rank_threshold = 12
    buf_cfg.strategy.max_drop_per_rebalance = 3
    buf_cfg.strategy.weight_drift_band = 0.025

    out_base = run_qlib_backtest(base_cfg)
    rep_base = build_backtest_report(out_base)
    out_buf = run_qlib_backtest(buf_cfg)
    rep_buf = build_backtest_report(out_buf)

    mb = rep_base["metrics"]
    ml = rep_buf["metrics"]

    # Rank buffer must strictly reduce annualized turnover and total trading friction
    assert ml["annualized_turnover"] < mb["annualized_turnover"] * 0.75
    assert ml["total_friction_usd"] < mb["total_friction_usd"] * 0.75
    assert ml["target_max_single_weight"] <= 0.10 + 1e-5
    assert ml["target_max_sector_weight"] <= 0.30 + 1e-5

    # Exact gross - net == cost_drag_cagr identity
    assert ml["cost_drag_cagr"] == pytest.approx(ml["gross_cagr"] - ml["cagr"], abs=1e-5)
    assert mb["cost_drag_cagr"] == pytest.approx(mb["gross_cagr"] - mb["cagr"], abs=1e-5)

    # Exact 10 bps commission and 5 bps slippage on every executed order
    for o in out_buf.executed_orders:
        assert o["commission_usd"] == pytest.approx(o["trade_value_usd"] * 0.001, rel=1e-3, abs=0.05)
        expected_slip = o["ref_price"] * 0.0005 * o["adj_shares"]
        assert o["slippage_usd"] == pytest.approx(expected_slip, rel=1e-3, abs=0.05)


def test_rank_buffer_yaml_schema_and_catalog(tmp_path):
    """Verify topk_rank_buffer YAML serialization round-trip and STRATEGY_CATALOG registration."""
    from qlib_engine.strategies.registry import STRATEGY_CATALOG
    from qlib_engine.workflow.schema import load_experiment_yaml

    assert any(s["id"] == "topk_rank_buffer" for s in STRATEGY_CATALOG)
    cfg = ExperimentConfig(
        run_name="yaml_roundtrip_buf",
        universe="sp500_pit",
        strategy=StrategyConfig(
            name="topk_rank_buffer",
            top_k=12,
            hold_rank_buffer=30,
            buy_rank_threshold=10,
            max_drop_per_rebalance=2,
            weight_drift_band=0.025,
            base_weighting="topk_inv_vol",
            rebalance_period=5,
            rebalance_offset=2,
        ),
    )
    yml_path = tmp_path / "buf.yaml"
    yml_path.write_text(cfg.to_yaml_str(), encoding="utf-8")
    loaded = load_experiment_yaml(yml_path)
    assert loaded.strategy.name == "topk_rank_buffer"
    assert loaded.strategy.hold_rank_buffer == 30
    assert loaded.strategy.buy_rank_threshold == 10
    assert loaded.strategy.max_drop_per_rebalance == 2
    assert loaded.strategy.weight_drift_band == pytest.approx(0.025)
    assert loaded.strategy.rebalance_offset == 2


def test_forward_shadow_pretrade_caps_and_partial_cycle_scoring():
    """Verify forward shadow pre-trade caps, T-1 close sizing -> T open fill, exact 10/5bp fees & unsettled count."""
    from qlib_engine.benchmarks.run_phase4_model_and_forward import (
        _build_pretrade_target_weights,
        _simulate_forward_from_pretrade,
    )

    dates = pd.bdate_range("2026-09-01", periods=75)
    sig_dt = dates[-3]
    exec_dt = dates[-2]
    mark_dts = [dates[-2], dates[-1]]
    tickers = [f"T{i:02d}" for i in range(1, 16)]
    sector_map = {tk: f"Sec{i % 5}" for i, tk in enumerate(tickers)}

    rng = np.random.default_rng(123)
    rets = rng.normal(0.0005, 0.015, size=(len(dates), len(tickers)))
    close_wide = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)
    open_wide = close_wide.shift(1).fillna(100.0) * 1.002
    factor_wide = pd.DataFrame(1.0, index=dates, columns=tickers)

    sig_panel = pd.DataFrame(
        {
            "date": [sig_dt] * len(tickers),
            "ticker": tickers,
            "raw_pred": [float(20 - i) for i in range(len(tickers))],
        }
    )
    sc = StrategyConfig(
        name="topk_rank_buffer",
        top_k=12,
        hold_rank_buffer=30,
        buy_rank_threshold=10,
        max_drop_per_rebalance=2,
        weight_drift_band=0.025,
        max_single_weight=0.10,
        max_sector_weight=0.30,
    )
    top30, target_w, cash_w = _build_pretrade_target_weights(
        sig_panel=sig_panel,
        signal_date=sig_dt,
        close_wide=close_wide,
        sector_map=sector_map,
        active_members=set(tickers),
        strat_cfg=sc,
    )
    # Initial entry respects buy_rank_threshold=10 & hard 10% single / 30% sector caps
    assert len(target_w) == 10
    assert max(target_w.values()) <= 0.10 + 1e-6
    assert sum(target_w.values()) + cash_w == pytest.approx(1.0, abs=1e-5)

    res = _simulate_forward_from_pretrade(
        target_weights=target_w,
        signal_date=sig_dt,
        exec_date=exec_dt,
        eval_dates=mark_dts,
        close_wide=close_wide,
        open_wide=open_wide,
        factor_wide=factor_wide,
        sector_map=sector_map,
        account=1_000_000.0,
        fee_bps=10.0,
        slip_bps=5.0,
        rebalance_period=5,
    )
    assert res["elapsed_trading_days"] == 2
    assert res["holding_period_complete"] is False
    assert res["remaining_days_to_rebalance"] == 3
    assert res["settled_closed_trades"] == 0
    assert res["unsettled_open_positions"] == 10
    # Exact 2:1 ratio between 10bps fee and 5bps slippage
    assert res["entry_commission_usd"] == pytest.approx(res["entry_slippage_usd"] * 2.0, rel=5e-3)
    assert res["accumulated_gross_return"] > res["accumulated_net_return"]


