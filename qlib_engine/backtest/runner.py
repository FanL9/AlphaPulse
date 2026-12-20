"""Native Microsoft Qlib backtest runner (REG_US, T-1 close signal -> T open execution).

Reuses Qlib's native components:
  - `qlib.init(provider_uri=..., region=REG_US)`
  - `qlib.backtest.backtest` + `qlib.backtest.exchange.Exchange`
  - `qlib.backtest.executor.SimulatorExecutor` (lightly extended to capture every executed Order for audit)
  - Separate independent commission (`open_cost`, `close_cost`) and symmetric per-side slippage
    (`deal_price = ("$open * (1 + slip)", "$open * (1 - slip)")`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import qlib
from qlib.backtest import backtest as qlib_backtest
from qlib.backtest.decision import Order
from qlib.backtest.executor import SimulatorExecutor
from qlib.constant import REG_US
from qlib.data import D

from qlib_engine import config as C
from qlib_engine.data.adapter import build_qlib_us_data
from qlib_engine.data.feature_bridge import StaticLeadersUniverseProvider
from qlib_engine.data.manifest import load_manifest
from qlib_engine.signals.alignment import apply_signal_mode, to_qlib_score_series
from qlib_engine.signals.loader import load_signal_panel
from qlib_engine.strategies.registry import build_strategy
from qlib_engine.workflow.schema import ExperimentConfig

_QLIB_INITIALIZED_URI: str | None = None


def ensure_qlib_initialized(provider_uri: Path | str = C.QLIB_PROVIDER_URI, force_reinit: bool = False) -> str:
    """Initialize Qlib for REG_US once per provider_uri; auto-build bin store if missing."""
    global _QLIB_INITIALIZED_URI
    uri_path = Path(provider_uri).resolve()
    cal_file = uri_path / "calendars" / "day.txt"
    if not cal_file.exists():
        build_qlib_us_data(provider_uri=uri_path, include_live=False)

    uri_str = str(uri_path)
    if force_reinit or _QLIB_INITIALIZED_URI != uri_str:
        C.ensure_runtime_dirs()
        # Use kernels=1 to avoid Windows multiprocessing spawn overhead on ~100 local binary files
        qlib.init(
            provider_uri=uri_str,
            region=REG_US,
            kernels=1,
            exp_manager={
                "class": "MLflowExpManager",
                "module_path": "qlib.workflow.expm",
                "kwargs": {
                    "uri": C.mlflow_tracking_uri(),
                    "default_exp_name": C.DEFAULT_EXPERIMENT_NAME,
                },
            },
        )
        _QLIB_INITIALIZED_URI = uri_str
    return uri_str


class AuditingSimulatorExecutor(SimulatorExecutor):
    """Thin subclass of Qlib's native `SimulatorExecutor` that captures exact executed orders."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed_orders: list[dict[str, Any]] = []

    def _collect_data(self, trade_decision, level=0):
        res, kwargs = super()._collect_data(trade_decision, level=level)
        for item in res:
            if isinstance(item, tuple) and len(item) == 4 and isinstance(item[0], Order):
                order, trade_val, trade_cost, trade_price = item
                if getattr(order, "deal_amount", 0.0) > 1e-9 and np.isfinite(trade_price) and trade_val > 1e-5:
                    self.executed_orders.append(
                        {
                            "trade_date": pd.Timestamp(order.start_time).strftime("%Y-%m-%d"),
                            "settlement_date": pd.Timestamp(order.end_time).strftime("%Y-%m-%d"),
                            "ticker": str(order.stock_id).upper(),
                            "side": "BUY" if order.direction == Order.BUY else "SELL",
                            "adj_shares": float(order.deal_amount),
                            "factor": float(getattr(order, "factor", 1.0) or 1.0),
                            "raw_shares": float(order.deal_amount * float(getattr(order, "factor", 1.0) or 1.0)),
                            "deal_price": float(trade_price),
                            "trade_value_usd": float(trade_val),
                            "commission_usd": float(trade_cost),
                        }
                    )
        return res, kwargs


@dataclass
class QlibBacktestOutput:
    config: ExperimentConfig
    manifest: dict[str, Any]
    report_df: pd.DataFrame
    positions_dict: dict[pd.Timestamp, Any]
    executed_orders: list[dict[str, Any]]
    rebalance_audit: list[dict[str, Any]]
    aligned_signal_df: pd.DataFrame | None
    sector_map: dict[str, str]
    close_matrix: pd.DataFrame
    open_matrix: pd.DataFrame
    equal_weight_daily_ret: pd.Series
    spy_daily_ret: pd.Series


def _build_deal_price_expr(deal_price: str, slippage_bps: float) -> str | tuple[str, str]:
    base = f"${deal_price.lstrip('$')}"
    slip = float(slippage_bps) * 1e-4
    if slip <= 0.0:
        return base
    buy_expr = f"{base} * {1.0 + slip:.8f}"
    sell_expr = f"{base} * {1.0 - slip:.8f}"
    return (buy_expr, sell_expr)


def _load_qlib_price_matrices(
    tickers: list[str],
    start_time: str,
    end_time: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load wide (date x ticker) adjusted close, open & factor matrices strictly from Qlib D.features."""
    # Pull extra 260 calendar days prior to start_time for PIT 60d vol / 120d cov / T-1 close sizing warmup
    warmup_start = (pd.Timestamp(start_time) - pd.Timedelta(days=260)).strftime("%Y-%m-%d")
    raw = D.features(tickers, ["$open", "$close", "$factor"], start_time=warmup_start, end_time=end_time, freq="day")
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df = raw.reset_index()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None).dt.normalize()
    df["instrument"] = df["instrument"].astype(str).str.upper()
    close_wide = df.pivot(index="datetime", columns="instrument", values="$close").sort_index()
    open_wide = df.pivot(index="datetime", columns="instrument", values="$open").sort_index()
    factor_wide = df.pivot(index="datetime", columns="instrument", values="$factor").sort_index()
    return close_wide, open_wide, factor_wide


def _resolve_universe_provider(cfg: ExperimentConfig, uri_str: str):
    """Select dynamic PIT Lakehouse universe provider when available, else fallback to legacy static 99."""
    inst_file = Path(uri_str) / "instruments" / f"{cfg.universe}.txt"
    is_pit_uid = cfg.universe in ("sp500_pit", "sector_top9_pit", "fixed_99") or cfg.universe.startswith("custom_")
    if is_pit_uid:
        try:
            from qlib_engine.data.pit_bridge import LakehousePITUniverseProvider

            prov = LakehousePITUniverseProvider(cfg.universe, provider_uri=uri_str)
            if prov.all_codes():
                return prov
        except Exception:
            pass
    return StaticLeadersUniverseProvider(C.UNIVERSE_FILE, instruments_txt=inst_file)


def _resolve_predictions_file(cfg: ExperimentConfig) -> Path:
    """Resolve universe-specific independently trained OOS predictions when running a PIT universe."""
    req_path = Path(cfg.signal.predictions_file)
    # If caller explicitly passed a non-default custom predictions file, always honor it
    if req_path.resolve() != C.TEST_PREDICTIONS_FILE.resolve() and req_path.exists():
        return req_path
    # For dynamic PIT universes, NEVER reuse legacy fixed-99 predictions!
    if cfg.universe in ("sp500_pit", "sector_top9_pit") or cfg.universe.startswith("custom_"):
        try:
            from pit_data.catalog import LakehouseCatalog

            cat = LakehouseCatalog()
            snap = cat.get_snapshot(cfg.data_snapshot_id)
            snap_id = snap["snapshot_id"] if snap else None
            if snap_id:
                cand = cat.features_root / cfg.universe / snap_id / "oos_predictions.parquet"
                if cand.exists():
                    return cand
            # Fallback to newest snapshot directory for this universe
            u_dir = cat.features_root / cfg.universe
            if u_dir.exists():
                found = sorted(u_dir.glob("*/oos_predictions.parquet"), reverse=True)
                if found:
                    return found[0]
        except Exception:
            pass
        raise FileNotFoundError(
            f"No independently trained OOS predictions found for dynamic universe '{cfg.universe}'. "
            "Refusing to reuse static fixed_99 predictions."
        )
    return req_path


def run_qlib_backtest(
    cfg: ExperimentConfig,
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
    prices_df_override: pd.DataFrame | None = None,
    signal_panel_override: pd.DataFrame | None = None,
    preloaded_matrices: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    preloaded_uni_provider: Any = None,
    strategy_hook: Any = None,
) -> QlibBacktestOutput:
    """Execute a complete native Qlib backtest for the supplied `ExperimentConfig`.

    `strategy_hook(strategy)` is called once, when the strategy is built; the future-data check uses it (backtest/evidence.py).
    """
    uri_str = ensure_qlib_initialized(provider_uri=provider_uri)
    manifest = load_manifest(Path(uri_str) / "meta" / "dataset_manifest.json") or {}

    uni_provider = preloaded_uni_provider if preloaded_uni_provider is not None else _resolve_universe_provider(cfg, uri_str)
    sector_map = uni_provider.sector_map()
    equity_tickers = sorted(sector_map.keys())
    all_tickers = sorted(set(equity_tickers) | {cfg.backtest.benchmark.upper()})

    # Determine valid calendar boundaries inside Qlib.
    # Qlib TradeCalendarManager computes each step as [cal[i], cal[i+1] - 1us],
    # so the last tradable backtest day without a future calendar is strictly cal[-2].
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    max_bt_end = cal[-2] if len(cal) >= 2 else cal[-1]
    req_start = pd.Timestamp(cfg.backtest.start_time)
    req_end = min(pd.Timestamp(cfg.backtest.end_time), max_bt_end)
    cal_slice = cal[(cal >= req_start) & (cal <= req_end)]
    if len(cal_slice) < 2:
        raise ValueError(f"Insufficient trading days in Qlib calendar for [{cfg.backtest.start_time}, {cfg.backtest.end_time}].")
    eff_start = cal_slice[0].strftime("%Y-%m-%d")
    eff_end = cal_slice[-1].strftime("%Y-%m-%d")

    if preloaded_matrices is not None:
        close_wide, open_wide, factor_wide = preloaded_matrices
    else:
        close_wide, open_wide, factor_wide = _load_qlib_price_matrices(all_tickers, eff_start, eff_end)
    # Keep only tickers that actually have price data inside Qlib during the window
    equity_tickers = [t for t in equity_tickers if t in close_wide.columns]
    all_tickers = sorted(set(equity_tickers) | {cfg.backtest.benchmark.upper()})

    # Load and align signals for model-driven experiments
    aligned_df: pd.DataFrame | None = None
    score_series: pd.Series | None = None
    is_passive = cfg.signal.model_id in ("equal_weight", "spy") or cfg.strategy.name in (
        "equal_weight_universe",
        "spy_buy_hold",
    )
    if not is_passive:
        # Load signal dates starting 10 days before eff_start so T-1 signal on eff_start is always available
        sig_start = (pd.Timestamp(eff_start) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        pred_file = _resolve_predictions_file(cfg)
        if signal_panel_override is not None:
            panel = signal_panel_override.copy()
            if not panel.empty and "date" in panel.columns:
                dts = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
                panel = panel.loc[(dts >= pd.Timestamp(sig_start)) & (dts <= pd.Timestamp(eff_end))].reset_index(drop=True)
        else:
            panel = load_signal_panel(
                model_id=cfg.signal.model_id,
                predictions_path=pred_file,
                start_time=sig_start,
                end_time=eff_end,
            )
        # Enforce strict Point-in-Time universe membership on every signal date (no post-delist/non-member picks)
        if not panel.empty and hasattr(uni_provider, "members_on") and not uni_provider.has_survivorship_bias:
            keep_mask = []
            cache_members: dict[pd.Timestamp, set[str]] = {}
            for dt_val, tk_val in zip(panel["date"], panel["ticker"]):
                dt_n = pd.Timestamp(dt_val).normalize()
                if dt_n not in cache_members:
                    cache_members[dt_n] = set(uni_provider.members_on(dt_n))
                keep_mask.append(str(tk_val).upper() in cache_members[dt_n])
            panel = panel.loc[keep_mask].reset_index(drop=True)

        aligned_df = apply_signal_mode(
            panel,
            signal_mode=cfg.signal.signal_mode,
            prices=prices_df_override,
            prices_path=C.RAW_PRICES_FILE,
            benchmark=cfg.backtest.benchmark,
        )
        score_series = to_qlib_score_series(aligned_df, score_col="score")

    strategy = build_strategy(
        cfg=cfg,
        signal_series=score_series,
        sector_map=sector_map,
        universe_tickers=equity_tickers,
        close_matrix=close_wide,
        factor_matrix=factor_wide,
        members_fn=uni_provider.members_on if hasattr(uni_provider, "members_on") else None,
    )

    if strategy_hook is not None:
        strategy_hook(strategy)

    executor = AuditingSimulatorExecutor(
        time_per_step="day",
        generate_portfolio_metrics=True,
        verbose=False,
    )

    deal_price_expr = _build_deal_price_expr(cfg.backtest.deal_price, cfg.backtest.slippage_bps)
    exchange_kwargs = {
        "freq": "day",
        "codes": all_tickers,
        "limit_threshold": cfg.backtest.limit_threshold,
        "deal_price": deal_price_expr,
        "open_cost": float(cfg.backtest.open_cost_bps) * 1e-4,
        "close_cost": float(cfg.backtest.close_cost_bps) * 1e-4,
        "min_cost": float(cfg.backtest.min_cost),
        "impact_cost": 0.0,  # Independent symmetric slippage is modeled directly in buy/sell deal_price
        "trade_unit": cfg.backtest.trade_unit,
    }

    portfolio_metric_dict, _indicator_dict = qlib_backtest(
        start_time=eff_start,
        end_time=eff_end,
        strategy=strategy,
        executor=executor,
        benchmark=cfg.backtest.benchmark,
        account=float(cfg.backtest.account),
        exchange_kwargs=exchange_kwargs,
        pos_type="Position",
    )

    # Extract 1day report & positions from Qlib native return structure
    freq_key = "1day" if "1day" in portfolio_metric_dict else next(iter(portfolio_metric_dict.keys()))
    report_df, positions_dict = portfolio_metric_dict[freq_key]
    report_df = report_df.copy()
    report_df.index = pd.DatetimeIndex(pd.to_datetime(report_df.index)).tz_localize(None).normalize()

    # Map trade_date -> signal_date from strategy rebalance audit and enrich executed orders with independent slippage USD
    audit_log = list(getattr(strategy, "rebalance_audit", []))
    sig_date_by_trade = {row["trade_date"]: row["signal_date"] for row in audit_log}
    ref_mat = open_wide if cfg.backtest.deal_price == "open" else close_wide
    slip_rate = float(cfg.backtest.slippage_bps) * 1e-4

    enriched_orders: list[dict[str, Any]] = []
    for o in executor.executed_orders:
        tdt = pd.Timestamp(o["trade_date"])
        tk = o["ticker"]
        ref_px = float(ref_mat.loc[tdt, tk]) if (tdt in ref_mat.index and tk in ref_mat.columns) else o["deal_price"]
        if not np.isfinite(ref_px) or ref_px <= 0:
            ref_px = o["deal_price"]
        # Exact dollar slippage = |fill_price - mid/open_ref_price| * adj_shares
        slip_usd = abs(o["deal_price"] - ref_px) * o["adj_shares"] if slip_rate > 0 else 0.0
        # Derive fallback signal_date strictly as previous trading day in calendar if not in audit map
        sig_dt = sig_date_by_trade.get(o["trade_date"])
        if sig_dt is None:
            pos_idx = cal.get_indexer([tdt])[0]
            lag = max(0, int(cfg.backtest.signal_shift_days))
            sig_dt = cal[max(0, pos_idx - lag)].strftime("%Y-%m-%d") if pos_idx >= 0 else o["trade_date"]
        enriched_orders.append(
            {
                "signal_date": sig_dt,
                **o,
                "ref_price": round(ref_px, 6),
                "slippage_usd": round(float(slip_usd), 4),
                "total_friction_usd": round(float(o["commission_usd"] + slip_usd), 4),
                "sector": sector_map.get(tk, "Benchmark" if tk == cfg.backtest.benchmark.upper() else "Unknown"),
            }
        )

    # Compute passive daily benchmark series aligned to report_df index
    eq_cols = [c for c in equity_tickers if c in close_wide.columns]
    eq_rets = close_wide[eq_cols].pct_change(fill_method=None).mean(axis=1).reindex(report_df.index).fillna(0.0)
    spy_col = cfg.backtest.benchmark.upper()
    spy_rets = (
        close_wide[spy_col].pct_change(fill_method=None).reindex(report_df.index).fillna(0.0)
        if spy_col in close_wide.columns
        else report_df["bench"].fillna(0.0)
    )

    return QlibBacktestOutput(
        config=cfg,
        manifest=manifest,
        report_df=report_df,
        positions_dict=positions_dict,
        executed_orders=enriched_orders,
        rebalance_audit=audit_log,
        aligned_signal_df=aligned_df,
        sector_map=sector_map,
        close_matrix=close_wide,
        open_matrix=open_wide,
        equal_weight_daily_ret=eq_rets,
        spy_daily_ret=spy_rets,
    )
