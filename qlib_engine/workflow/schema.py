"""Pydantic schemas for YAML-driven Qlib Workflow experiments."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from qlib_engine import config as C


class SignalConfig(BaseModel):
    model_id: str = Field("ridge|enhanced", description="Model candidate ID or passive benchmark ('equal_weight', 'spy')")
    predictions_file: str = Field(str(C.TEST_PREDICTIONS_FILE), description="Path to out-of-sample predictions parquet")
    signal_mode: Literal["pure_alpha", "raw_pred", "dynamic_capm"] = Field(
        "pure_alpha",
        description="Offline/online prediction alignment mode (dynamic CAPM is an explicit toggleable variable).",
    )
    model_version: str = Field("v1", description="Tracked model artifact version tag")


class StrategyConfig(BaseModel):
    name: Literal[
        "topk_dropout",
        "topk_rank_buffer",
        "topk_equal",
        "topk_inv_vol",
        "topk_hrp",
        "topk_mvo",
        "equal_weight_universe",
        "spy_buy_hold",
        "custom",
    ] = Field("topk_inv_vol", description="Portfolio construction strategy")
    top_k: int = Field(C.DEFAULT_TOP_K, ge=1, le=500)
    n_drop: int = Field(4, ge=1, le=200, description="Used only by Qlib native TopkDropoutStrategy")
    hold_rank_buffer: int = Field(
        24,
        ge=1,
        le=500,
        description="Retention rank threshold (1-based) for topk_rank_buffer: held stocks ranked <= this stay held",
    )
    buy_rank_threshold: int = Field(
        12,
        ge=1,
        le=500,
        description="Entry rank threshold (1-based) for topk_rank_buffer: new stocks must rank <= this to enter",
    )
    max_drop_per_rebalance: int = Field(
        3,
        ge=1,
        le=200,
        description="Max voluntary exits per rebalance for topk_rank_buffer (forced PIT universe exits always exit immediately)",
    )
    weight_drift_band: float = Field(
        0.025,
        ge=0.0,
        le=0.50,
        description="No-trade weight tolerance band for retained holdings inside hard caps (0 disables band)",
    )
    base_weighting: Literal["topk_inv_vol", "topk_equal"] = Field(
        "topk_inv_vol",
        description="Underlying weighting scheme inside topk_rank_buffer",
    )
    rebalance_period: int = Field(C.DEFAULT_REBALANCE_PERIOD, ge=1, le=63, description="Rebalance interval in trading days")
    rebalance_offset: int = Field(
        C.DEFAULT_REBALANCE_OFFSET,
        ge=0,
        le=62,
        description="Starting trading-day phase offset (0..rebalance_period-1) for start-date robustness checks",
    )
    max_single_weight: float = Field(C.DEFAULT_MAX_SINGLE_WEIGHT, gt=0.0, le=1.0)
    max_sector_weight: float = Field(C.DEFAULT_MAX_SECTOR_WEIGHT, gt=0.0, le=1.0)
    target_exposure: float = Field(1.0, gt=0.0, le=1.0, description="Long-only maximum gross exposure")
    fill_from_next_rank: bool = Field(
        False,
        description="If True, backfill next-ranked tickers when sector cap binds before retaining cash; caps are never breached.",
    )
    vol_lookback: int = Field(60, ge=10, le=252)
    cov_lookback: int = Field(120, ge=20, le=252)
    risk_aversion: float = Field(12.0, gt=0.0, le=200.0, description="Risk aversion lambda for MVO")
    rank_tilt: bool = Field(True, description="Apply mild rank/alpha tilt in InvVol and HRP")
    custom_class: str | None = Field(None, description="Fully qualified class name when name='custom'")
    custom_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("rebalance_offset")
    @classmethod
    def _validate_offset(cls, v: int, info) -> int:
        period = info.data.get("rebalance_period", 5)
        if period and v >= period:
            return v % period
        return v


class BacktestConfig(BaseModel):
    start_time: str = Field("2024-01-03", description="First execution trading date (T+1 after first signal 2024-01-02)")
    end_time: str = Field("2026-11-18", description="Last execution trading date")
    account: float = Field(C.DEFAULT_ACCOUNT, gt=0.0)
    benchmark: str = Field(C.BENCHMARK_TICKER)
    deal_price: Literal["open", "close"] = Field(
        C.DEFAULT_DEAL_PRICE,
        description="Execution price: 'open' (default T-1 close signal -> T open fill) or 'close' (legacy cross-validation mode)",
    )
    open_cost_bps: float = Field(C.DEFAULT_OPEN_COST_BPS, ge=0.0, le=200.0, description="Buy commission in bps")
    close_cost_bps: float = Field(C.DEFAULT_CLOSE_COST_BPS, ge=0.0, le=200.0, description="Sell commission in bps")
    slippage_bps: float = Field(
        C.DEFAULT_SLIPPAGE_BPS,
        ge=0.0,
        le=200.0,
        description="Independent per-side slippage in bps (applied symmetrically to buys and sells via Qlib impact_cost)",
    )
    min_cost: float = Field(C.DEFAULT_MIN_COST, ge=0.0)
    trade_unit: int | None = Field(C.DEFAULT_TRADE_UNIT, description="1 share for US equities; None disables rounding")
    limit_threshold: float | None = Field(C.DEFAULT_LIMIT_THRESHOLD, description="None for US equities (no price limits)")
    signal_shift_days: int = Field(
        1,
        ge=0,
        le=5,
        description="Lag in trading days between signal_date and trade_date (1 = T-1 close signal executed on T open; 0 only for same-day close cross-validation).",
    )


class ExperimentConfig(BaseModel):
    experiment_name: str = Field(C.DEFAULT_EXPERIMENT_NAME)
    run_name: str = Field("ridge_enhanced_topk_inv_vol")
    description: str = Field("")
    universe: str = Field(C.UNIVERSE_NAME)
    data_snapshot_id: str | None = Field(None, description="Pinned PIT Lakehouse snapshot_id (default: latest)")
    universe_version: str | None = Field(None, description="Tracked PIT universe version tag")
    dq_status: str | None = Field(None, description="Data quality monitor status at run time (PASS|WARN|FAIL)")
    pit_mode: Literal["latest_as_of", "first_reported"] = Field("latest_as_of")
    signal: SignalConfig = Field(default_factory=SignalConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    tags: dict[str, str] = Field(default_factory=dict)
    # Forward-compatible slots for future Factor Agent / Qlib native Model / RAG integration
    future_extensions: dict[str, Any] = Field(
        default_factory=lambda: {
            "qlib_model_task": None,
            "external_feature_sources": [],
            "factor_agent_pool": None,
        }
    )

    def to_yaml_str(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


CUSTOM_CLASS_PACKAGES = ("qlib_engine.strategies.", "qlib.contrib.strategy.")


def check_inputs(cfg: ExperimentConfig) -> ExperimentConfig:
    """Limits for a configuration that arrives over HTTP: files inside the data folders, strategies of this project or Qlib."""
    f = Path(cfg.signal.predictions_file).resolve()
    if not any(f.is_relative_to(d) for d in (C.DATA_DIR, C.QLIB_DATA_ROOT)):
        raise ValueError("signal.predictions_file must be inside the project's data folder.")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", cfg.universe):
        raise ValueError("universe may only contain letters, digits and underscores.")
    if cfg.strategy.custom_class and not cfg.strategy.custom_class.startswith(CUSTOM_CLASS_PACKAGES):
        raise ValueError(f"strategy.custom_class must start with one of: {', '.join(CUSTOM_CLASS_PACKAGES)}")
    return cfg


def load_experiment_yaml(path: Path | str, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    return ExperimentConfig.model_validate(raw)


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
