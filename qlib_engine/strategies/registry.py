"""Strategy registry & factory mapping YAML strategy configs to Qlib strategy instances."""
from __future__ import annotations

import importlib
from typing import Any

import pandas as pd

from qlib_engine.strategies.portfolio_strategies import (
    AlphaPulseRankBufferStrategy,
    AlphaPulseTopkDropoutStrategy,
    AlphaPulseWeightStrategy,
    EqualWeightUniverseStrategy,
    SPYBuyHoldStrategy,
)
from qlib_engine.workflow.schema import ExperimentConfig

STRATEGY_CATALOG: list[dict[str, Any]] = [
    {
        "id": "topk_inv_vol",
        "label": "Top-K Inverse Volatility (Alpha Tilted)",
        "base_class": "WeightStrategyBase",
        "description": "Selects Top-K stocks by signal, weights inversely by PIT 60d volatility with rank tilt & hard caps.",
    },
    {
        "id": "topk_rank_buffer",
        "label": "Top-K Low-Turnover Rank Buffer (Phase 4)",
        "base_class": "WeightStrategyBase",
        "description": "Holds existing positions inside hold_rank_buffer, buys new names only inside buy_rank_threshold, caps voluntary exits, and applies a no-trade weight drift band under hard caps.",
    },
    {
        "id": "topk_equal",
        "label": "Top-K Equal Weight",
        "base_class": "WeightStrategyBase",
        "description": "Equal-weights the Top-K ranked stocks subject to hard single-name & GICS sector caps.",
    },
    {
        "id": "topk_hrp",
        "label": "Top-K Hierarchical Risk Parity (HRP)",
        "base_class": "WeightStrategyBase",
        "description": "Lopez de Prado Ward-linkage HRP tilted by cross-sectional alpha using strictly PIT 120d covariance.",
    },
    {
        "id": "topk_mvo",
        "label": "Top-K Mean-Variance (Ledoit-Wolf)",
        "base_class": "WeightStrategyBase",
        "description": "Ledoit-Wolf shrinkage covariance SLSQP Mean-Variance optimizer with hard single-name & sector caps.",
    },
    {
        "id": "topk_dropout",
        "label": "Qlib Native TopkDropoutStrategy",
        "base_class": "TopkDropoutStrategy",
        "description": "Official Microsoft Qlib TopkDropoutStrategy with periodic rebalance cadence.",
    },
    {
        "id": "equal_weight_universe",
        "label": "Equal Weight (99 Universe Benchmark)",
        "base_class": "WeightStrategyBase",
        "description": "Periodic equal-weight allocation across all active stocks in the 99-leader universe.",
    },
    {
        "id": "spy_buy_hold",
        "label": "SPY Buy & Hold Benchmark",
        "base_class": "WeightStrategyBase",
        "description": "Buys and holds SPY inside Qlib Exchange under identical execution/cost rules.",
    },
]


def build_strategy(
    cfg: ExperimentConfig,
    signal_series: pd.Series | None,
    sector_map: dict[str, str],
    universe_tickers: list[str],
    close_matrix: pd.DataFrame,
    factor_matrix: pd.DataFrame | None = None,
    members_fn=None,
):
    sc = cfg.strategy
    bc = cfg.backtest
    cost_buf = (bc.open_cost_bps + bc.close_cost_bps + bc.slippage_bps) * 1e-4 + 0.002

    # Passive overrides when user picks equal_weight or spy as model_id
    eff_name = sc.name
    if cfg.signal.model_id == "equal_weight":
        eff_name = "equal_weight_universe"
    elif cfg.signal.model_id == "spy":
        eff_name = "spy_buy_hold"

    def _dummy_signal() -> pd.Series:
        idx = pd.MultiIndex.from_tuples(
            [(pd.Timestamp(bc.start_time), bc.benchmark.upper())],
            names=["datetime", "instrument"],
        )
        return pd.Series([1.0], index=idx, name="score", dtype=float)

    if eff_name == "spy_buy_hold":
        return SPYBuyHoldStrategy(
            signal=signal_series if signal_series is not None else _dummy_signal(),
            benchmark_ticker=bc.benchmark,
            rebalance_period=sc.rebalance_period,
            rebalance_offset=sc.rebalance_offset,
            target_exposure=sc.target_exposure,
            signal_shift_days=bc.signal_shift_days,
            sector_map=sector_map,
            close_matrix=close_matrix,
            factor_matrix=factor_matrix,
            cost_buffer=cost_buf,
        )

    if eff_name == "equal_weight_universe":
        return EqualWeightUniverseStrategy(
            signal=signal_series if signal_series is not None else _dummy_signal(),
            universe_tickers=universe_tickers,
            members_fn=members_fn,
            rebalance_period=sc.rebalance_period,
            rebalance_offset=sc.rebalance_offset,
            max_single_weight=sc.max_single_weight,
            max_sector_weight=sc.max_sector_weight,
            target_exposure=sc.target_exposure,
            signal_shift_days=bc.signal_shift_days,
            sector_map=sector_map,
            close_matrix=close_matrix,
            factor_matrix=factor_matrix,
            cost_buffer=cost_buf,
        )

    if eff_name == "topk_dropout":
        if signal_series is None or signal_series.empty:
            raise ValueError("TopkDropoutStrategy requires a non-empty prediction signal.")
        return AlphaPulseTopkDropoutStrategy(
            signal=signal_series,
            topk=sc.top_k,
            n_drop=min(sc.n_drop, sc.top_k),
            risk_degree=min(0.98, sc.target_exposure),
            rebalance_period=sc.rebalance_period,
            rebalance_offset=sc.rebalance_offset,
            sector_map=sector_map,
        )

    if eff_name == "custom":
        if not sc.custom_class or "." not in sc.custom_class:
            raise ValueError("strategy.custom_class must be 'module.path.ClassName' when strategy.name='custom'.")
        mod_path, cls_name = sc.custom_class.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod_path), cls_name)
        return cls(signal=signal_series, **sc.custom_kwargs)

    if signal_series is None or signal_series.empty:
        raise ValueError(f"Strategy '{eff_name}' requires a non-empty prediction signal.")

    if eff_name == "topk_rank_buffer":
        if signal_series is None or signal_series.empty:
            raise ValueError("Strategy 'topk_rank_buffer' requires a non-empty prediction signal.")
        return AlphaPulseRankBufferStrategy(
            signal=signal_series,
            top_k=sc.top_k,
            hold_rank_buffer=sc.hold_rank_buffer,
            buy_rank_threshold=sc.buy_rank_threshold,
            max_drop_per_rebalance=sc.max_drop_per_rebalance,
            weight_drift_band=sc.weight_drift_band,
            base_weighting=sc.base_weighting,
            rebalance_period=sc.rebalance_period,
            rebalance_offset=sc.rebalance_offset,
            max_single_weight=sc.max_single_weight,
            max_sector_weight=sc.max_sector_weight,
            target_exposure=sc.target_exposure,
            fill_from_next_rank=sc.fill_from_next_rank,
            vol_lookback=sc.vol_lookback,
            cov_lookback=sc.cov_lookback,
            risk_aversion=sc.risk_aversion,
            rank_tilt=sc.rank_tilt,
            signal_shift_days=bc.signal_shift_days,
            sector_map=sector_map,
            close_matrix=close_matrix,
            factor_matrix=factor_matrix,
            cost_buffer=cost_buf,
        )

    return AlphaPulseWeightStrategy(
        signal=signal_series,
        method=eff_name,
        top_k=sc.top_k,
        rebalance_period=sc.rebalance_period,
        rebalance_offset=sc.rebalance_offset,
        max_single_weight=sc.max_single_weight,
        max_sector_weight=sc.max_sector_weight,
        target_exposure=sc.target_exposure,
        fill_from_next_rank=sc.fill_from_next_rank,
        vol_lookback=sc.vol_lookback,
        cov_lookback=sc.cov_lookback,
        risk_aversion=sc.risk_aversion,
        rank_tilt=sc.rank_tilt,
        signal_shift_days=bc.signal_shift_days,
        sector_map=sector_map,
        close_matrix=close_matrix,
        factor_matrix=factor_matrix,
        cost_buffer=cost_buf,
    )
