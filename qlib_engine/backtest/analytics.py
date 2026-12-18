"""Portfolio analytics, Qlib `risk_analysis` integration, holdings & trade cost attribution."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from qlib.contrib.evaluate import risk_analysis

from qlib_engine.backtest.runner import QlibBacktestOutput


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _series_metrics(daily_ret: np.ndarray, periods_per_year: float = 252.0) -> dict[str, float]:
    r = np.asarray(daily_ret, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {}
    nav = np.cumprod(1.0 + r)
    total_ret = float(nav[-1] - 1.0)
    years = len(r) / periods_per_year
    cagr = float(nav[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if nav[-1] > 0 else -1.0
    ann_vol = float(r.std(ddof=1) * math.sqrt(periods_per_year)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() * periods_per_year) / ann_vol) if ann_vol > 1e-12 else 0.0
    down = r[r < 0.0]
    down_vol = float(np.sqrt(np.mean(down ** 2)) * math.sqrt(periods_per_year)) if len(down) else 0.0
    sortino = float((r.mean() * periods_per_year) / down_vol) if down_vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.r_[1.0, nav])
    dd = np.r_[1.0, nav] / peak - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    return {
        "trading_days": int(len(r)),
        "total_return": round(total_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "win_rate_daily": round(float((r > 0).mean()), 4),
    }


def compute_signal_metrics(aligned_signal_df: pd.DataFrame | None) -> dict[str, Any]:
    """Compute cross-sectional Rank IC, ICIR, and point prediction accuracy on the backtest window."""
    if aligned_signal_df is None or aligned_signal_df.empty or "y" not in aligned_signal_df.columns:
        return {}
    df = aligned_signal_df.dropna(subset=["score", "y"])
    if df.empty:
        return {}

    ics = []
    for _, g in df.groupby("date", sort=True):
        if len(g) >= 10 and g["score"].nunique() > 1 and g["y"].nunique() > 1:
            ics.append(float(g["score"].corr(g["y"], method="spearman")))
    ic_arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.nanmean(ic_arr)) if len(ic_arr) else 0.0
    ic_std = float(np.nanstd(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
    icir = float(mean_ic / ic_std * math.sqrt(252.0 / 5.0)) if ic_std > 1e-12 else 0.0
    err = df["score"].to_numpy(dtype=np.float64) - df["y"].to_numpy(dtype=np.float64)
    return {
        "signal_days": int(len(ic_arr)),
        "mean_rank_ic": round(mean_ic, 6),
        "rank_ic_std": round(ic_std, 6),
        "annualized_icir": round(icir, 4),
        "ic_positive_rate": round(float(np.mean(ic_arr > 0)), 4) if len(ic_arr) else 0.0,
        "rmse_5d": round(float(np.sqrt(np.mean(err ** 2))), 6),
        "mae_5d": round(float(np.mean(np.abs(err))), 6),
    }


def extract_positions_frame(out: QlibBacktestOutput) -> pd.DataFrame:
    """Convert Qlib `positions_dict` into a tidy daily holdings DataFrame with sector weights & cash."""
    rows: list[dict[str, Any]] = []
    for dt_raw, pos in sorted(out.positions_dict.items()):
        dt_str = pd.Timestamp(dt_raw).strftime("%Y-%m-%d")
        total_val = _safe_float(pos.calculate_value(), 0.0)
        cash = _safe_float(pos.get_cash(), 0.0)
        if total_val <= 1e-6:
            continue
        stock_list = pos.get_stock_list()
        for tk in sorted(stock_list):
            amt = _safe_float(pos.get_stock_amount(tk), 0.0)
            px = _safe_float(pos.get_stock_price(tk), 0.0)
            val = amt * px
            if val <= 1e-6:
                continue
            tk_u = str(tk).upper()
            rows.append(
                {
                    "date": dt_str,
                    "ticker": tk_u,
                    "sector": out.sector_map.get(tk_u, "Benchmark" if tk_u == out.config.backtest.benchmark.upper() else "Unknown"),
                    "adj_shares": round(amt, 6),
                    "price": round(px, 6),
                    "market_value_usd": round(val, 2),
                    "weight": round(val / total_val, 6),
                    "cash_weight_day": round(cash / total_val, 6),
                    "account_value_usd": round(total_val, 2),
                }
            )
    return pd.DataFrame(rows)


def build_backtest_report(out: QlibBacktestOutput) -> dict[str, Any]:
    """Build complete daily NAV, drawdown, cost breakdown, holdings audit, and Qlib risk_analysis metrics."""
    rep = out.report_df.copy().sort_index()
    initial_account = float(out.config.backtest.account)

    # Account value in Qlib already incorporates both commissions (trade_cost) and slippage (in deal_price)
    account_s = rep["account"].astype(float)
    nav_net = account_s / initial_account
    net_ret = nav_net.pct_change().fillna(nav_net.iloc[0] - 1.0)

    # Gross daily return before commissions (Qlib's `return` column is pre-commission; slippage is in execution price)
    gross_ret_no_comm = rep["return"].astype(float).fillna(0.0)
    comm_cost_rate = rep["cost"].astype(float).fillna(0.0)
    turnover_rate = rep["turnover"].astype(float).fillna(0.0)

    # Aggregate executed order commissions & slippage by trade_date
    trades_df = pd.DataFrame(out.executed_orders)
    if not trades_df.empty:
        daily_costs = (
            trades_df.groupby("trade_date", sort=True)[["trade_value_usd", "commission_usd", "slippage_usd", "total_friction_usd"]]
            .sum()
        )
        daily_costs.index = pd.to_datetime(daily_costs.index)
    else:
        daily_costs = pd.DataFrame(columns=["trade_value_usd", "commission_usd", "slippage_usd", "total_friction_usd"])

    date_idx = rep.index
    comm_usd_s = daily_costs["commission_usd"].reindex(date_idx).fillna(0.0) if not daily_costs.empty else pd.Series(0.0, index=date_idx)
    slip_usd_s = daily_costs["slippage_usd"].reindex(date_idx).fillna(0.0) if not daily_costs.empty else pd.Series(0.0, index=date_idx)
    trade_val_s = daily_costs["trade_value_usd"].reindex(date_idx).fillna(0.0) if not daily_costs.empty else pd.Series(0.0, index=date_idx)

    # Also build gross return adding back both commission and slippage to quantify total friction drag
    prev_acct = account_s.shift(1).fillna(initial_account)
    slip_ret_s = slip_usd_s / prev_acct.replace(0.0, np.nan)
    gross_ret_total = net_ret + comm_cost_rate + slip_ret_s.fillna(0.0)
    nav_gross = (1.0 + gross_ret_total).cumprod()

    # Benchmarks (SPY & Equal Weight) normalized to 1.0 on the exact same start date
    spy_ret = out.spy_daily_ret.reindex(date_idx).fillna(0.0)
    ew_ret = out.equal_weight_daily_ret.reindex(date_idx).fillna(0.0)
    spy_nav = (1.0 + spy_ret).cumprod()
    ew_nav = (1.0 + ew_ret).cumprod()

    # Underwater drawdown series
    peak_net = nav_net.cummax().clip(lower=1.0)
    dd_net = nav_net / peak_net - 1.0
    dd_spy = spy_nav / spy_nav.cummax().clip(lower=1.0) - 1.0
    dd_ew = ew_nav / ew_nav.cummax().clip(lower=1.0) - 1.0

    # Excess returns vs SPY and Equal Weight + Qlib native risk_analysis
    excess_vs_spy = net_ret - spy_ret
    excess_vs_ew = net_ret - ew_ret
    qlib_ra_spy = risk_analysis(excess_vs_spy, freq="day")
    qlib_ra_abs = risk_analysis(net_ret, freq="day")

    net_stats = _series_metrics(net_ret.to_numpy())
    gross_stats = _series_metrics(gross_ret_total.to_numpy())
    spy_stats = _series_metrics(spy_ret.to_numpy())
    ew_stats = _series_metrics(ew_ret.to_numpy())

    ex_spy_ann = _safe_float(qlib_ra_spy.loc["annualized_return", "risk"]) if "annualized_return" in qlib_ra_spy.index else 0.0
    ex_spy_ir = _safe_float(qlib_ra_spy.loc["information_ratio", "risk"]) if "information_ratio" in qlib_ra_spy.index else 0.0
    ex_spy_mdd = _safe_float(qlib_ra_spy.loc["max_drawdown", "risk"]) if "max_drawdown" in qlib_ra_spy.index else 0.0

    ex_ew_ra = risk_analysis(excess_vs_ew, freq="day")
    ex_ew_ann = _safe_float(ex_ew_ra.loc["annualized_return", "risk"]) if "annualized_return" in ex_ew_ra.index else 0.0
    ex_ew_ir = _safe_float(ex_ew_ra.loc["information_ratio", "risk"]) if "information_ratio" in ex_ew_ra.index else 0.0

    total_comm_usd = float(comm_usd_s.sum())
    total_slip_usd = float(slip_usd_s.sum())
    total_friction_usd = total_comm_usd + total_slip_usd
    total_traded_usd = float(trade_val_s.sum())
    one_way_turnover_daily = 0.5 * turnover_rate
    rebal_days = int((turnover_rate > 1e-6).sum())
    avg_reb_turnover = float(one_way_turnover_daily[turnover_rate > 1e-6].mean()) if rebal_days > 0 else 0.0
    ann_turnover = float(one_way_turnover_daily.mean() * 252.0)

    # Holdings & hard constraint compliance verification across all backtest days
    positions_df = extract_positions_frame(out)
    max_single_observed = float(positions_df["weight"].max()) if not positions_df.empty else 0.0
    if not positions_df.empty:
        sec_day = positions_df.groupby(["date", "sector"])["weight"].sum()
        max_sector_observed = float(sec_day.max())
        daily_counts = positions_df.groupby("date")["ticker"].count()
        avg_holdings = float(daily_counts.mean())
        min_holdings = int(daily_counts.min())
        max_holdings = int(daily_counts.max())
    else:
        max_sector_observed = 0.0
        avg_holdings = 0.0
        min_holdings = 0
        max_holdings = 0
    cash_weight_series = (rep["cash"] / rep["account"].replace(0.0, np.nan)).fillna(0.0)
    avg_cash_weight = float(cash_weight_series.mean())
    max_cash_weight = float(cash_weight_series.max()) if not cash_weight_series.empty else 0.0

    # Target-level constraint compliance from rebalance audit (exact at decision time, before intraday price drift)
    target_max_single = max((r.get("max_single_actual", 0.0) for r in out.rebalance_audit), default=0.0)
    target_max_sector = max((r.get("max_sector_actual", 0.0) for r in out.rebalance_audit), default=0.0)
    cash_retention_days = sum(1 for r in out.rebalance_audit if r.get("target_cash_weight", 0.0) > 1e-4)

    years = max(len(net_ret) / 252.0, 1e-6)
    cost_drag_cagr = round(gross_stats.get("cagr", 0.0) - net_stats.get("cagr", 0.0), 6)
    ann_cost_pct_initial = round((total_friction_usd / initial_account) / years, 6)

    metrics = {
        **net_stats,
        "gross_total_return": gross_stats.get("total_return", 0.0),
        "gross_cagr": gross_stats.get("cagr", 0.0),
        "gross_sharpe": gross_stats.get("sharpe", 0.0),
        "cost_drag_total_return": round(gross_stats.get("total_return", 0.0) - net_stats.get("total_return", 0.0), 6),
        "cost_drag_cagr": cost_drag_cagr,
        "annualized_cost_pct": ann_cost_pct_initial,
        "spy_total_return": spy_stats.get("total_return", 0.0),
        "spy_cagr": spy_stats.get("cagr", 0.0),
        "spy_sharpe": spy_stats.get("sharpe", 0.0),
        "spy_max_drawdown": spy_stats.get("max_drawdown", 0.0),
        "ew_total_return": ew_stats.get("total_return", 0.0),
        "ew_cagr": ew_stats.get("cagr", 0.0),
        "ew_sharpe": ew_stats.get("sharpe", 0.0),
        "ew_max_drawdown": ew_stats.get("max_drawdown", 0.0),
        "excess_return_vs_spy": round(net_stats.get("total_return", 0.0) - spy_stats.get("total_return", 0.0), 6),
        "excess_cagr_vs_spy": round(ex_spy_ann, 6),
        "ir_vs_spy": round(ex_spy_ir, 4),
        "excess_max_drawdown_vs_spy": round(ex_spy_mdd, 6),
        "excess_return_vs_ew": round(net_stats.get("total_return", 0.0) - ew_stats.get("total_return", 0.0), 6),
        "excess_cagr_vs_ew": round(ex_ew_ann, 6),
        "ir_vs_ew": round(ex_ew_ir, 4),
        "qlib_abs_ann_return": round(_safe_float(qlib_ra_abs.loc["annualized_return", "risk"]), 6) if "annualized_return" in qlib_ra_abs.index else 0.0,
        "qlib_abs_ir": round(_safe_float(qlib_ra_abs.loc["information_ratio", "risk"]), 4) if "information_ratio" in qlib_ra_abs.index else 0.0,
        "rebalance_days": rebal_days,
        "trade_count": int(len(trades_df)),
        "avg_rebalance_turnover": round(avg_reb_turnover, 4),
        "annualized_turnover": round(ann_turnover, 4),
        "total_traded_usd": round(total_traded_usd, 2),
        "total_commission_usd": round(total_comm_usd, 2),
        "total_slippage_usd": round(total_slip_usd, 2),
        "total_friction_usd": round(total_friction_usd, 2),
        "commission_pct_of_initial": round(total_comm_usd / initial_account, 6),
        "slippage_pct_of_initial": round(total_slip_usd / initial_account, 6),
        "final_account_usd": round(float(account_s.iloc[-1]), 2),
        "avg_holdings": round(avg_holdings, 2),
        "min_holdings": min_holdings,
        "max_holdings": max_holdings,
        "avg_cash_weight": round(avg_cash_weight, 4),
        "max_cash_weight": round(max_cash_weight, 4),
        "target_max_single_weight": round(target_max_single, 6),
        "target_max_sector_weight": round(target_max_sector, 6),
        "observed_eod_max_single_weight": round(max_single_observed, 6),
        "observed_eod_max_sector_weight": round(max_sector_observed, 6),
        "cash_retention_rebalances": int(cash_retention_days),
    }

    signal_metrics = compute_signal_metrics(out.aligned_signal_df)
    if signal_metrics:
        metrics.update(
            {
                "mean_rank_ic": signal_metrics["mean_rank_ic"],
                "annualized_icir": signal_metrics["annualized_icir"],
                "rmse_5d": signal_metrics["rmse_5d"],
                "mae_5d": signal_metrics["mae_5d"],
            }
        )

    cum_comm = comm_usd_s.cumsum()
    cum_slip = slip_usd_s.cumsum()
    nav_df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in date_idx],
            "account_usd": np.round(account_s.to_numpy(), 2),
            "cash_usd": np.round(rep["cash"].astype(float).to_numpy(), 2),
            "stock_value_usd": np.round(rep["value"].astype(float).to_numpy(), 2),
            "nav_net": np.round(nav_net.to_numpy(), 6),
            "nav_gross": np.round(nav_gross.to_numpy(), 6),
            "spy_nav": np.round(spy_nav.to_numpy(), 6),
            "ew_nav": np.round(ew_nav.to_numpy(), 6),
            "daily_ret_net": np.round(net_ret.to_numpy(), 6),
            "daily_ret_spy": np.round(spy_ret.to_numpy(), 6),
            "daily_ret_ew": np.round(ew_ret.to_numpy(), 6),
            "drawdown_net": np.round(dd_net.to_numpy(), 6),
            "drawdown_spy": np.round(dd_spy.to_numpy(), 6),
            "drawdown_ew": np.round(dd_ew.to_numpy(), 6),
            "turnover_one_way": np.round(one_way_turnover_daily.to_numpy(), 6),
            "commission_usd": np.round(comm_usd_s.to_numpy(), 2),
            "slippage_usd": np.round(slip_usd_s.to_numpy(), 2),
            "cum_commission_usd": np.round(cum_comm.to_numpy(), 2),
            "cum_slippage_usd": np.round(cum_slip.to_numpy(), 2),
        }
    )

    return {
        "metrics": metrics,
        "signal_metrics": signal_metrics,
        "nav_df": nav_df,
        "positions_df": positions_df,
        "trades_df": trades_df,
        "rebalance_audit": out.rebalance_audit,
        "period": [nav_df["date"].iloc[0], nav_df["date"].iloc[-1]] if not nav_df.empty else [],
        "survivorship_bias": out.manifest.get("survivorship_bias", {}),
        "data_version": out.manifest.get("data_version", "unknown"),
    }
