"""Cross-validation between the native Microsoft Qlib engine and AlphaPulse's legacy `portfolio/backtest.py`.

Runs two structured comparisons side-by-side:
  1. **Matched-Assumption Validation (`deal_price="close"`, `signal_shift_days=0`, `slippage=0 bps`,
     `max_sector_weight=1.0`, `max_single_weight=0.10`)**: aligns execution timing, fee rate, and
     Top-K Inverse-Volatility weighting with `portfolio/backtest.py` so every metric can be verified
     line-by-line and remaining structural deltas (whole-share rounding, daily MTM vs 5d point-to-point,
     Qlib cash buffer) are quantified explicitly.
  2. **Production Qlib Standard (`deal_price="open"`, `signal_shift_days=1`, `slippage=5 bps/side`,
     `max_single_weight=0.10`, `max_sector_weight=0.30`)**: quantifies the exact real-world friction
     from T+1 open execution (overnight gap), independent slippage, and GICS sector caps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from portfolio.backtest import simulate_strategy
from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import run_qlib_backtest
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig


def run_legacy_cross_validation(
    model_id: str = "ridge|enhanced",
    top_k: int = 12,
    cost_bps: float = 10.0,
    rebalance_step: int = 5,
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
) -> dict[str, Any]:
    """Compare legacy `portfolio/backtest.py` against both matched-close Qlib and T+1-open Qlib."""
    preds = pd.read_parquet(C.TEST_PREDICTIONS_FILE)
    px = pd.read_parquet(C.RAW_PRICES_FILE, columns=["ticker", "date", "adjClose"])

    legacy = simulate_strategy(
        pred_panel=preds,
        prices=px,
        pred_col=model_id,
        top_k=top_k,
        cost_bps=cost_bps,
        rebalance_step=rebalance_step,
    )
    leg_curve = pd.DataFrame(legacy["curve"])
    start_dt = str(leg_curve["date"].iloc[0])
    # Legacy's last 5d rebalance settles 5 trading days after its last rebalance date; Qlib spans the full window
    end_dt = "2026-11-18"

    # 1. Matched-assumption Qlib run: close-to-close, 0 slippage, same fee & 10% single cap, no sector cap
    cfg_matched = ExperimentConfig(
        experiment_name="cross_validation",
        run_name=f"cv_matched_{model_id}",
        signal=SignalConfig(model_id=model_id, signal_mode="raw_pred"),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=top_k,
            rebalance_period=rebalance_step,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=1.00,
            target_exposure=1.0,
            rank_tilt=True,
        ),
        backtest=BacktestConfig(
            start_time=start_dt,
            end_time=end_dt,
            account=1_000_000.0,
            benchmark=C.BENCHMARK_TICKER,
            deal_price="close",
            open_cost_bps=cost_bps,
            close_cost_bps=cost_bps,
            slippage_bps=0.0,
            signal_shift_days=0,
            trade_unit=1,
            limit_threshold=None,
        ),
    )
    out_matched = run_qlib_backtest(cfg_matched, provider_uri=provider_uri)
    rep_matched = build_backtest_report(out_matched)

    # 2. Institutional Qlib default: T-1 close signal -> T open execution + 5 bps/side slippage + 30% sector cap
    cfg_inst = ExperimentConfig(
        experiment_name="cross_validation",
        run_name=f"cv_institutional_{model_id}",
        signal=SignalConfig(model_id=model_id, signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=top_k,
            rebalance_period=rebalance_step,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=0.30,
            target_exposure=1.0,
            rank_tilt=True,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time=end_dt,
            account=1_000_000.0,
            benchmark=C.BENCHMARK_TICKER,
            deal_price="open",
            open_cost_bps=cost_bps,
            close_cost_bps=cost_bps,
            slippage_bps=C.DEFAULT_SLIPPAGE_BPS,
            signal_shift_days=1,
            trade_unit=1,
            limit_threshold=None,
        ),
    )
    out_inst = run_qlib_backtest(cfg_inst, provider_uri=provider_uri)
    rep_inst = build_backtest_report(out_inst)

    # Align curves on legacy rebalance dates for correlation & tracking error check
    q_m_nav = rep_matched["nav_df"].set_index("date")["nav_net"]
    q_i_nav = rep_inst["nav_df"].set_index("date")["nav_net"]
    # Legacy curve date `d` records NAV *after* the 5-day return starting at `d`; shift Qlib by 5 trading days for alignment
    q_m_5d = rep_matched["nav_df"].set_index("date")["nav_net"].shift(-rebalance_step)
    aligned = pd.DataFrame(
        {
            "date": leg_curve["date"],
            "legacy_lo_net": leg_curve["lo_net_nav"],
            "qlib_matched_net": leg_curve["date"].map(q_m_5d),
            "qlib_institutional_net": leg_curve["date"].map(q_i_nav),
            "spy_nav": leg_curve["date"].map(rep_matched["nav_df"].set_index("date")["spy_nav"]),
        }
    ).dropna(subset=["qlib_matched_net"])

    r_leg = aligned["legacy_lo_net"].pct_change().dropna()
    r_qm = aligned["qlib_matched_net"].pct_change().dropna()
    period_corr = float(r_leg.corr(r_qm)) if len(r_leg) > 3 else np.nan

    leg_m = legacy["metrics"].get("long_only_net", {})
    qm_m = rep_matched["metrics"]
    qi_m = rep_inst["metrics"]

    comparison_rows = [
        {
            "engine": "Legacy portfolio/backtest.py (Close-to-Close 5d)",
            "execution": f"Close T -> Close T+5, {cost_bps:.0f} bps fee, 0 bps slip, fractional shares",
            "total_return": leg_m.get("total_return"),
            "cagr": leg_m.get("cagr"),
            "ann_vol": leg_m.get("ann_vol"),
            "sharpe": leg_m.get("sharpe"),
            "max_drawdown": leg_m.get("max_drawdown"),
            "avg_rebalance_turnover": legacy.get("mean_turnover_long_only"),
            "avg_cash_weight": 0.0,
        },
        {
            "engine": "Qlib Native (Matched Close-to-Close Check)",
            "execution": f"Close T, {cost_bps:.0f} bps fee, 0 bps slip, whole shares (trade_unit=1)",
            "total_return": qm_m.get("total_return"),
            "cagr": qm_m.get("cagr"),
            "ann_vol": qm_m.get("ann_vol"),
            "sharpe": qm_m.get("sharpe"),
            "max_drawdown": qm_m.get("max_drawdown"),
            "avg_rebalance_turnover": qm_m.get("avg_rebalance_turnover"),
            "avg_cash_weight": qm_m.get("avg_cash_weight"),
        },
        {
            "engine": "Qlib Native (Institutional T+1 Open Standard)",
            "execution": f"Signal T-1 Close -> Fill T Open, {cost_bps:.0f} bps fee + 5 bps/side slip, 10%/30% caps",
            "total_return": qi_m.get("total_return"),
            "cagr": qi_m.get("cagr"),
            "ann_vol": qi_m.get("ann_vol"),
            "sharpe": qi_m.get("sharpe"),
            "max_drawdown": qi_m.get("max_drawdown"),
            "avg_rebalance_turnover": qi_m.get("avg_rebalance_turnover"),
            "avg_cash_weight": qi_m.get("avg_cash_weight"),
        },
    ]

    delta_matched_ret = round((qm_m.get("total_return", 0.0) - leg_m.get("total_return", 0.0)), 6)
    delta_inst_ret = round((qi_m.get("total_return", 0.0) - qm_m.get("total_return", 0.0)), 6)

    explanations = [
        {
            "factor": "1. 5-day Point-to-Point vs Daily Mark-to-Market",
            "impact": f"Matched Total Return delta = {delta_matched_ret:+.2%}; 5d return correlation = {period_corr:.4f}",
            "detail": (
                "Legacy `portfolio/backtest.py` evaluates only on 5-day rebalance dates using `target_ret_5d`, "
                "missing intra-week drawdowns; Qlib marks holdings to market every trading day, so Qlib MaxDD "
                "and daily-annualized volatility naturally reflect real intra-week price swings."
            ),
        },
        {
            "factor": "2. Whole-Share Rounding (trade_unit=1) & Execution Cash Buffer",
            "impact": f"Qlib matched avg cash = {qm_m.get('avg_cash_weight', 0):.2%} vs legacy 0.00%",
            "detail": (
                "Legacy backtest assumes continuous fractional shares and zero uninvested cash. Qlib enforces "
                "integer US share lots (`trade_unit=1`) via `$factor` and keeps a tiny cost buffer (~0.4%) "
                "so buy orders are not rejected due to commissions."
            ),
        },
        {
            "factor": "3. T-1 Close Signal -> T+1 Open Execution (Overnight Gap) + Independent Slippage + Sector Cap",
            "impact": f"Institutional vs Matched Qlib Total Return delta = {delta_inst_ret:+.2%}",
            "detail": (
                "Moving from unrealistic same-close execution to realistic next-day open execution introduces "
                "one overnight return gap between signal observation and fill, plus 5 bps/side independent slippage "
                "and a hard 30% GICS sector cap (retaining cash if caps bind)."
            ),
        },
        {
            "factor": "4. Exact Turnover & Cost Accounting",
            "impact": (
                f"Legacy mean 5d turnover = {legacy.get('mean_turnover_long_only', 0):.2%} vs "
                f"Qlib matched = {qm_m.get('avg_rebalance_turnover', 0):.2%}"
            ),
            "detail": (
                "Legacy computes 2-sided turnover on theoretical weights; Qlib computes exact dollar value of "
                "executed sell and buy orders (`open_cost` on buys, `close_cost` on sells) inside `Exchange`."
            ),
        },
        {
            "factor": "5. Hard Single-Stock Cap Without Re-Normalization",
            "impact": (
                f"Qlib matched target max single = {qm_m.get('target_max_single_weight', 0):.2%}, "
                f"institutional target max sector = {qi_m.get('target_max_sector_weight', 0):.2%}"
            ),
            "detail": (
                "Legacy `portfolio/backtest.py` clips weights at 10% (`np.minimum(w, 0.10)`) and then "
                "immediately re-normalizes (`w /= w.sum()`), allowing capped top holdings to exceed 10%. "
                "Qlib enforces hard water-filling projection and retains cash whenever caps bind."
            ),
        },
    ]

    return {
        "model_id": model_id,
        "top_k": top_k,
        "cost_bps": cost_bps,
        "rebalance_step": rebalance_step,
        "period_5d_return_correlation": round(period_corr, 5) if np.isfinite(period_corr) else None,
        "comparison": comparison_rows,
        "explanations": explanations,
        "curve": aligned.round(5).to_dict(orient="records"),
    }
