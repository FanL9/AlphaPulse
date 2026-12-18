"""Unified Built-in Factor Catalog (9 Categories + Qlib Alpha158/Alpha360 + Legacy v4 AI Archive).

Covers:
1. Price/Volume technical factors (Phase 2 Benchmark core)
2. Momentum & Reversal factors
3. Volatility & Liquidity anomalies
4. Fundamental & Valuation factors (true bi-temporal PIT)
5. Earnings Quality & Growth factors (true bi-temporal PIT)
6. Filing Event (full PIT) & Legacy Filing Text Sentiment (explicitly tagged `core99_text_subset`)
7. Sector (2D PIT GICS) & Market Regime (ALFRED macro) factors
8. Microsoft Qlib official Alpha158 (all 158 factors precomputed & cached)
9. Microsoft Qlib official Alpha360 (all 360 specs registered, materialized on demand)
10. Historical frozen v4 AI factors (archived for cross-phase reference)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.pit_panel import PITWidePanel
from factor_platform.registry import FactorRegistry

log = logging.getLogger("factor_platform.builtin_factors")

EPS = 1e-12
ALPHA158_WINDOWS = (5, 10, 20, 30, 60)

# Canonical factor ID sets for Phase 3 fair benchmark comparison (Groups A, B, C)
FACTOR_SET_BENCHMARK_24: tuple[str, ...] = (
    # 16 price/volume technical & risk factors
    "pv_ret_1d",
    "mom_ret_5d",
    "mom_ret_20d",
    "mom_ret_60d",
    "mom_ret_120d",
    "mom_12_1",
    "vl_vol_20d",
    "vl_vol_60d",
    "vl_vol_ratio",
    "vl_beta_60d",
    "pv_hl_range_20d",
    "pv_rsi_14",
    "pv_dist_52w_high",
    "pv_volume_ratio",
    "pv_log_dollar_vol",
    "pv_resid_ret_20d",
    # 8 full-PIT SEC filing & fundamental factors (matching Phase 2 BENCHMARK_FACTOR_COLS)
    "fs_days_since_filing",
    "fs_n_8k_30d",
    "fs_has_amendment_180d",
    "fv_book_to_market",
    "fv_earnings_yield",
    "qg_roe",
    "fv_debt_to_assets",
    "fv_cash_to_assets",
)

FACTOR_SET_ENHANCED_32: tuple[str, ...] = FACTOR_SET_BENCHMARK_24 + (
    "vl_sharpe_60d",
    "vl_idio_vol_20d",
    "mom_rev_5d_vol_adj",
    "mom_60_5",
    "vl_amihud_20d",
    "pv_dollar_vol_trend",
    "qg_gross_margin",
    "qg_asset_growth",
)


@dataclass(frozen=True)
class FactorSpec:
    factor_id: str
    name: str
    category: str
    formula: str
    economic_logic: str
    data_sources: tuple[str, ...]
    coverage_scope: str = "sp500_pit_full"
    generation_mode: str = "builtin"
    horizon_days: int = 5
    direction: int = 1
    dsl_parseable: bool = True
    is_lazy: bool = False


# ------------------------------------------------------------------ Non-Alpha158 Built-in Specifications
BUILTIN_DSL_SPECS: tuple[FactorSpec, ...] = (
    # --- 1. Price / Volume ---
    FactorSpec("pv_ret_1d", "1-Day Return", "price_volume", "returns", "Short-term 1-day price change capturing microstructure liquidity bounce.", ("prices_daily",), direction=-1),
    FactorSpec("pv_hl_range_20d", "20D High-Low Range", "price_volume", "ts_mean((high - low) / close, 20)", "Average intraday trading range measuring realized dispersion.", ("prices_daily",), direction=-1),
    FactorSpec("pv_dist_52w_high", "Distance to 52W High", "price_volume", "close / ts_max(high, 252) - 1", "George & Hwang (2004) anchoring bias near 52-week price highs.", ("prices_daily",)),
    FactorSpec("pv_volume_ratio", "Volume Ratio 5D/60D", "price_volume", "ts_mean(volume, 5) / ts_mean(volume, 60)", "Short-term abnormal volume surge relative to quarterly baseline.", ("prices_daily",)),
    FactorSpec("pv_log_dollar_vol", "Log Dollar Volume 20D", "price_volume", "log(ts_mean(dollar_volume, 20))", "Cross-sectional liquidity proxy based on 20-day average dollar volume.", ("prices_daily",)),
    FactorSpec("pv_dollar_vol_trend", "Dollar Volume Trend", "price_volume", "ts_mean(dollar_volume, 10) / ts_mean(dollar_volume, 60) - 1", "Liquidity expansion / institutional participation trend.", ("prices_daily",)),
    FactorSpec("pv_vwap_dev_5d", "5D Close-to-VWAP Deviation", "price_volume", "ts_mean((close - vwap) / close, 5)", "Closing auction buying pressure relative to daily typical price.", ("prices_daily",)),
    FactorSpec("pv_vol_price_corr_20d", "20D Price-Volume Correlation", "price_volume", "ts_corr(returns, log(volume), 20)", "Volume confirmation of directional price moves over 20 trading days.", ("prices_daily",)),
    # --- 2. Momentum & Reversal ---
    FactorSpec("mom_ret_5d", "5-Day Return", "momentum_reversal", "close / delay(close, 5) - 1", "Weekly short-term reversal / overreaction signal.", ("prices_daily",), direction=-1),
    FactorSpec("mom_ret_20d", "20-Day Return", "momentum_reversal", "close / delay(close, 20) - 1", "One-month return capturing short-horizon reversal vs trend.", ("prices_daily",), direction=-1),
    FactorSpec("mom_ret_60d", "60-Day Return", "momentum_reversal", "close / delay(close, 60) - 1", "Quarterly price momentum.", ("prices_daily",)),
    FactorSpec("mom_ret_120d", "120-Day Return", "momentum_reversal", "close / delay(close, 120) - 1", "Six-month intermediate price momentum.", ("prices_daily",)),
    FactorSpec("mom_12_1", "12-1 Month Momentum", "momentum_reversal", "delay(close, 21) / delay(close, 252) - 1", "Jegadeesh & Titman classic 12-month momentum skipping most recent month.", ("prices_daily",)),
    FactorSpec("mom_60_5", "60-5 Day Intermediate Momentum", "momentum_reversal", "delay(close, 5) / delay(close, 60) - 1", "Quarterly momentum skipping most recent week's liquidity reversal.", ("prices_daily",)),
    FactorSpec("mom_rev_5d_vol_adj", "Vol-Adjusted 5D Reversal", "momentum_reversal", "-(close / delay(close, 5) - 1) / ts_std(returns, 20)", "Volatility-scaled weekly short-term reversal.", ("prices_daily",)),
    FactorSpec("mom_overnight_20d", "20D Overnight Return Sum", "momentum_reversal", "ts_sum(ret_overnight, 20)", "Lou, Polk & Skouras (2019) persistent overnight institutional/retail order flow.", ("prices_daily",)),
    FactorSpec("mom_ov_minus_intra_20d", "Overnight Minus Intraday 20D", "momentum_reversal", "ts_sum(ret_overnight, 20) - ts_sum(ret_intraday, 20)", "Tug-of-war spread between overnight news reaction and intraday mean reversion.", ("prices_daily",)),
    # --- 3. Volatility & Liquidity ---
    FactorSpec("vl_vol_20d", "20D Realized Volatility", "volatility_liquidity", "ts_std(returns, 20)", "Short-term realized return volatility (low-volatility anomaly).", ("prices_daily",), direction=-1),
    FactorSpec("vl_vol_60d", "60D Realized Volatility", "volatility_liquidity", "ts_std(returns, 60)", "Quarterly realized volatility.", ("prices_daily",), direction=-1),
    FactorSpec("vl_vol_ratio", "Volatility Ratio 20D/60D", "volatility_liquidity", "ts_std(returns, 20) / ts_std(returns, 60)", "Volatility regime compression vs expansion ratio.", ("prices_daily",), direction=-1),
    FactorSpec("vl_beta_60d", "60D Market Beta", "volatility_liquidity", "ts_cov(returns, mkt_ret, 60) / (ts_std(mkt_ret, 60) * ts_std(mkt_ret, 60))", "Rolling 60-day market beta (Betting-Against-Beta anomaly).", ("prices_daily",), direction=-1),
    FactorSpec("vl_sharpe_60d", "60D Risk-Adjusted Return", "volatility_liquidity", "ts_mean(returns, 60) / ts_std(returns, 60)", "Information-ratio style trend quality over 60 trading days.", ("prices_daily",)),
    FactorSpec("vl_amihud_20d", "20D Amihud Illiquidity", "volatility_liquidity", "log(ts_mean(abs(returns) / (dollar_volume + 1), 20) * 1000000000)", "Amihud (2002) price impact per dollar traded.", ("prices_daily",)),
    FactorSpec("vl_downside_beta_120d", "120D Downside Beta", "volatility_liquidity", "ts_cov(returns, min(mkt_ret, 0), 120) / (ts_std(min(mkt_ret, 0), 120) * ts_std(mkt_ret, 120) + 0.0001)", "Ang, Chen & Xing (2006) asymmetric downside market sensitivity.", ("prices_daily",), direction=-1),
    FactorSpec("vl_coskew_60d", "60D Market Co-Skewness", "volatility_liquidity", "ts_corr(returns, mkt_ret * mkt_ret, 60)", "Harvey & Siddique (2000) sensitivity to large market variance shocks.", ("prices_daily",)),
    FactorSpec("vl_skew_60d", "60D Return Skewness", "volatility_liquidity", "ts_skew(returns, 60)", "Lottery-like positive skewness anomaly (Boyer et al. 2010).", ("prices_daily",), direction=-1),
    FactorSpec("vl_max_ret_20d", "20D Max Daily Return (MAX)", "volatility_liquidity", "ts_max(returns, 20)", "Bali, Cakici & Whitelaw (2011) lottery demand MAX effect.", ("prices_daily",), direction=-1),
    # --- 4. Fundamental & Valuation (True Bi-Temporal PIT) ---
    FactorSpec("fv_size", "Log PIT Market Cap (Size)", "fundamental_valuation", "log(mcap)", "Fama-French size factor using split-adjusted PIT market cap.", ("pit_market_cap",), direction=-1),
    FactorSpec("fv_book_to_market", "PIT Book-to-Market", "fundamental_valuation", "equity / mcap", "Fama-French (1992) value factor strictly aligned to SEC acceptance date.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_earnings_yield", "PIT Earnings Yield (E/P)", "fundamental_valuation", "net_income / mcap", "Trailing 12-month PIT earnings-to-price valuation ratio.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_sales_yield", "PIT Sales Yield (S/P)", "fundamental_valuation", "revenue / mcap", "Trailing 12-month PIT revenue-to-market-cap valuation.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_cfo_yield", "PIT Cash Flow Yield (CFO/P)", "fundamental_valuation", "cfo / mcap", "Operating cash flow relative to PIT market capitalization.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_fcf_yield", "PIT Free Cash Flow Yield", "fundamental_valuation", "(cfo - capex) / mcap", "Free cash flow generation relative to market value.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_shareholder_yield", "PIT Shareholder Yield", "fundamental_valuation", "(dividends + buybacks) / mcap", "Total cash returned to shareholders via dividends and buybacks.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("fv_debt_to_assets", "PIT Leverage (Debt/Assets)", "fundamental_valuation", "debt / assets", "Balance-sheet financial leverage risk.", ("fundamentals_pit",), direction=-1),
    FactorSpec("fv_cash_to_assets", "PIT Cash Cushion (Cash/Assets)", "fundamental_valuation", "cash / assets", "Balance-sheet liquidity buffer against credit stress.", ("fundamentals_pit",)),
    # --- 5. Quality & Growth (True Bi-Temporal PIT) ---
    FactorSpec("qg_roe", "PIT Return on Equity (ROE)", "quality_growth", "net_income / max(equity, 1)", "Trailing profitability relative to shareholders equity.", ("fundamentals_pit",)),
    FactorSpec("qg_roa", "PIT Return on Assets (ROA)", "quality_growth", "net_income / assets", "Operating return on total balance-sheet assets.", ("fundamentals_pit",)),
    FactorSpec("qg_cash_roa", "PIT Cash ROA (CFO/Assets)", "quality_growth", "cfo / assets", "Cash-based return on total assets resistant to accrual manipulation.", ("fundamentals_pit",)),
    FactorSpec("qg_gross_profitability", "PIT Gross Profitability (GP/A)", "quality_growth", "gross_profit / assets", "Novy-Marx (2013) gross profits-to-assets quality premium.", ("fundamentals_pit",)),
    FactorSpec("qg_gross_margin", "PIT Gross Margin", "quality_growth", "gross_profit / revenue", "Pricing power and unit-economics margin.", ("fundamentals_pit",)),
    FactorSpec("qg_accruals", "PIT Sloan Accruals", "quality_growth", "(net_income - cfo) / assets", "Sloan (1996) earnings quality: high non-cash accruals underperform.", ("fundamentals_pit",), direction=-1),
    FactorSpec("qg_asset_growth", "PIT 1Y Asset Growth", "quality_growth", "assets / delay(assets, 252) - 1", "Cooper, Gulen & Schill (2008) investment/asset-growth anomaly.", ("fundamentals_pit",), direction=-1),
    FactorSpec("qg_earnings_surprise", "PIT YoY Earnings Surprise", "quality_growth", "(net_income_q - net_income_q_lag4) / mcap", "Standardized quarterly year-over-year earnings surprise scaled by market cap.", ("fundamentals_pit", "pit_market_cap")),
    FactorSpec("qg_revenue_surprise", "PIT YoY Revenue Surprise", "quality_growth", "(revenue_q - revenue_q_lag4) / assets", "Quarterly year-over-year top-line surprise scaled by assets.", ("fundamentals_pit",)),
    # --- 6. Filing Event (Full PIT) & Filing Text Sentiment (Core99 Explicit Subset) ---
    FactorSpec("fs_days_since_filing", "Days Since Latest 10-K/10-Q", "filing_sentiment", "days_since_filing", "Information staleness since latest PIT periodic SEC filing.", ("filings_pit",)),
    FactorSpec("fs_n_8k_30d", "8-K Event Count (30D)", "filing_sentiment", "n_8k_30d", "Recent corporate event intensity from PIT 8-K filings.", ("filings_pit",)),
    FactorSpec("fs_has_amendment_180d", "SEC Restatement Flag (180D)", "filing_sentiment", "has_amendment_180d", "Accounting risk flag: 10-K/A or 10-Q/A filing within last 180 days.", ("filings_pit",), direction=-1),
    FactorSpec("fs_pead_car", "PEAD Filing CAR (Decayed)", "filing_sentiment", "pead_car", "Post-earnings announcement drift using decayed 2-day abnormal return post-filing.", ("filings_pit", "prices_daily")),
    FactorSpec("fs_lm_negative", "LM Negative Tone (Core99)", "filing_sentiment", "lm_negative", "Loughran-McDonald negative word share in 10-K/10-Q (core99 text subset ONLY).", ("model_dataset_lm",), coverage_scope="core99_text_subset", direction=-1),
    FactorSpec("fs_lm_positive", "LM Positive Tone (Core99)", "filing_sentiment", "lm_positive", "Loughran-McDonald positive word share in 10-K/10-Q (core99 text subset ONLY).", ("model_dataset_lm",), coverage_scope="core99_text_subset"),
    FactorSpec("fs_lm_uncertainty", "LM Uncertainty Tone (Core99)", "filing_sentiment", "lm_uncertainty", "Loughran-McDonald uncertainty word share in 10-K/10-Q (core99 text subset ONLY).", ("model_dataset_lm",), coverage_scope="core99_text_subset", direction=-1),
    FactorSpec("fs_lm_net_tone", "LM Net Sentiment Tone (Core99)", "filing_sentiment", "lm_net_tone", "Loughran-McDonald net filing sentiment tone (core99 text subset ONLY).", ("model_dataset_lm",), coverage_scope="core99_text_subset"),
    FactorSpec("fs_lm_neg_change", "LM Negative Tone Change (Core99)", "filing_sentiment", "lm_neg_change", "Sequential change in negative wording vs prior filing (core99 text subset ONLY).", ("model_dataset_lm",), coverage_scope="core99_text_subset", direction=-1),
    # --- 7. Sector (2D PIT GICS) & Market Regime (ALFRED Macro) ---
    FactorSpec("sr_ind_rel_ret_5d", "5D Sector-Relative Reversal", "sector_regime", "-sector_neutral(close / delay(close, 5) - 1)", "Weekly short-term reversal relative to dynamic 2D PIT GICS sector peers.", ("prices_daily", "universe_membership")),
    FactorSpec("sr_ind_rel_ret_20d", "20D Sector-Relative Momentum", "sector_regime", "sector_neutral(close / delay(close, 20) - 1)", "Monthly peer-relative performance within dynamic 2D PIT GICS sector.", ("prices_daily", "universe_membership")),
    FactorSpec("sr_ind_mom_20d", "20D Industry Momentum", "sector_regime", "(close / delay(close, 20) - 1) - sector_neutral(close / delay(close, 20) - 1)", "Moskowitz & Grinblatt (1999) dynamic PIT industry momentum.", ("prices_daily", "universe_membership")),
    FactorSpec("sr_sector_rel_vol", "Sector-Relative Volatility", "sector_regime", "-sector_neutral(ts_std(returns, 60))", "Low-volatility preference strictly within dynamic PIT GICS sectors.", ("prices_daily", "universe_membership")),
    FactorSpec("sr_vix_cond_quality", "VIX-Conditioned Cash Quality", "sector_regime", "sector_neutral(rank(cfo / assets)) * (vix / ts_mean(vix, 60))", "Flight-to-quality: cash-flow quality amplified during VIX volatility spikes.", ("fundamentals_pit", "macro_pit")),
    FactorSpec("sr_credit_cond_leverage", "Credit-Spread Conditioned Safety", "sector_regime", "-sector_neutral(rank(debt / assets)) * (credit_spread / ts_mean(credit_spread, 60))", "De-leveraging preference amplified when US HY credit spreads widen.", ("fundamentals_pit", "macro_pit")),
)

# Non-DSL builtin factors (e.g., Wilder RSI-14, 20D idiosyncratic vol & residual return)
NON_DSL_BUILTIN_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec("pv_rsi_14", "14-Day Wilder RSI", "price_volume", "wilder_rsi(close, 14)", "14-day exponential Relative Strength Index measuring short-term overbought/oversold state.", ("prices_daily",), direction=-1, dsl_parseable=False),
    FactorSpec("pv_resid_ret_20d", "20D Beta-Residual Return", "price_volume", "ts_sum(returns - beta60 * mkt_ret, 20)", "Stock-specific 20-day return orthogonal to market beta.", ("prices_daily",), dsl_parseable=False),
    FactorSpec("vl_idio_vol_20d", "20D Idiosyncratic Volatility", "volatility_liquidity", "ts_std(returns - beta60 * mkt_ret, 20)", "Ang et al. (2006) 20-day idiosyncratic return volatility.", ("prices_daily",), direction=-1, dsl_parseable=False),
)

# Historical Phase 0/1 v4 Frozen AI Agent Factors (archived for honest historical continuity)
LEGACY_V4_AI_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec("ai_v4_1", "Legacy v4 Agent #1 (Downside Beta)", "ai_mined", "sector_neutral(ts_cov(returns, min(mkt_ret, 0), 120) / (ts_std(min(mkt_ret, 0), 120) * ts_std(mkt_ret, 120) + 0.001))", "Historical v4 frozen factor: sector-neutral 120D downside market sensitivity.", ("prices_daily",), generation_mode="ai_legacy_v4"),
    FactorSpec("ai_v4_2", "Legacy v4 Agent #2 (Tone x Intraday)", "ai_mined", "lm_neg_change * ts_sum(ret_intraday, 5) * (-1) / (1 + days_since_filing)", "Historical v4 frozen factor (core99 text subset): negative tone change x intraday drift.", ("model_dataset_lm", "prices_daily"), coverage_scope="core99_text_subset", generation_mode="ai_legacy_v4"),
    FactorSpec("ai_v4_3", "Legacy v4 Agent #3 (Net Tone - Intraday)", "ai_mined", "sector_neutral(lm_net_tone) - sector_neutral(ts_mean(ret_intraday, 10))", "Historical v4 frozen factor (core99 text subset): filing tone minus 10D intraday drift.", ("model_dataset_lm", "prices_daily"), coverage_scope="core99_text_subset", generation_mode="ai_legacy_v4"),
    FactorSpec("ai_v4_4", "Legacy v4 Agent #4 (Co-Skewness Ratio)", "ai_mined", "sector_neutral(ts_corr(returns, mkt_ret * mkt_ret, 120) / (abs(ts_corr(returns, mkt_ret, 120)) + 0.1))", "Historical v4 frozen factor: nonlinear market shock sensitivity scaled by linear correlation.", ("prices_daily",), generation_mode="ai_legacy_v4"),
    FactorSpec("ai_v4_5", "Legacy v4 Agent #5 (Trend Efficiency)", "ai_mined", "sign(ts_sum(returns, 20)) * sector_neutral(ts_sum(returns, 20) / (ts_sum(abs(returns), 20) + 0.001))", "Historical v4 frozen factor: signed 20-day Kaufman efficiency ratio.", ("prices_daily",), generation_mode="ai_legacy_v4"),
    FactorSpec("ai_v4_6", "Legacy v4 Agent #6 (Signed Volume Flow)", "ai_mined", "sector_neutral(ts_sum(sign(returns) * volume, 20) / (ts_sum(volume, 20) + 1))", "Historical v4 frozen factor: net up-day vs down-day volume share.", ("prices_daily",), generation_mode="ai_legacy_v4", direction=-1),
    FactorSpec("ai_v4_7", "Legacy v4 Agent #7 (Intraday x 8K x Downside)", "ai_mined", "-1 * sector_neutral(ts_mean(ret_intraday, 3)) * sign(n_8k_30d - ts_mean(n_8k_30d, 120)) * sign(ts_cov(returns, min(mkt_ret, 0), 60))", "Historical v4 frozen factor: intraday reversal gated by abnormal 8-K flow and downside cov.", ("prices_daily", "filings_pit"), generation_mode="ai_legacy_v4", direction=-1),
    FactorSpec("ai_v4_8", "Legacy v4 Agent #8 (60D Signed Vol Share)", "ai_mined", "sector_neutral(ts_mean(sign(returns) * volume / (volume + 1), 60))", "Historical v4 frozen factor: 60-day directional volume balance.", ("prices_daily",), generation_mode="ai_legacy_v4", direction=-1),
)


# ------------------------------------------------------------------ Qlib Official Alpha158 & Alpha360
def _roll(x: pd.DataFrame, d: int):
    return x.rolling(d, min_periods=max(2, d // 2))


def _window_apply(x: pd.DataFrame, d: int, fn: Callable[[np.ndarray], np.ndarray]) -> pd.DataFrame:
    a = x.to_numpy(dtype=np.float64)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    if len(a) >= d:
        w = sliding_window_view(a, d, axis=0)
        valid = np.isfinite(w).sum(axis=-1) >= max(2, d // 2)
        res = fn(w)
        out[d - 1 :] = np.where(valid, res, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _slope_stats(y: pd.DataFrame, d: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    k = pd.Series(np.arange(len(y), dtype=np.float64), index=y.index)
    r = y.rolling(d, min_periods=d)
    sy = r.sum()
    syy = (y * y).rolling(d, min_periods=d).sum()
    sky = y.mul(k, axis=0).rolling(d, min_periods=d).sum()
    start = k - d + 1
    siy = sky.sub(sy.mul(start, axis=0))
    si = d * (d - 1) / 2.0
    sii = (d - 1) * d * (2 * d - 1) / 6.0
    var_i = sii - si * si / d
    slope = (siy - si * sy / d) / var_i
    var_y = syy - sy * sy / d
    rsq = (slope * slope * var_i / var_y.where(var_y > EPS)).clip(0.0, 1.0)
    resid = y - (sy / d + slope * (d - 1) / 2.0)
    return slope, rsq, resid


def alpha158_specs() -> list[FactorSpec]:
    """Exact 158 official Microsoft Qlib Alpha158 feature specifications (matching Alpha158DL)."""
    kbar = [
        ("KMID", "($close-$open)/$open", "Qlib Alpha158 K-bar body ratio"),
        ("KLEN", "($high-$low)/$open", "Qlib Alpha158 K-bar full range"),
        ("KMID2", "($close-$open)/($high-$low+1e-12)", "Qlib Alpha158 normalized body ratio"),
        ("KUP", "($high-Greater($open, $close))/$open", "Qlib Alpha158 upper shadow"),
        ("KUP2", "($high-Greater($open, $close))/($high-$low+1e-12)", "Qlib Alpha158 normalized upper shadow"),
        ("KLOW", "(Less($open, $close)-$low)/$open", "Qlib Alpha158 lower shadow"),
        ("KLOW2", "(Less($open, $close)-$low)/($high-$low+1e-12)", "Qlib Alpha158 normalized lower shadow"),
        ("KSFT", "(2*$close-$high-$low)/$open", "Qlib Alpha158 close shift"),
        ("KSFT2", "(2*$close-$high-$low)/($high-$low+1e-12)", "Qlib Alpha158 normalized close shift"),
        ("OPEN0", "$open/$close", "Qlib Alpha158 open-to-close ratio"),
        ("HIGH0", "$high/$close", "Qlib Alpha158 high-to-close ratio"),
        ("LOW0", "$low/$close", "Qlib Alpha158 low-to-close ratio"),
        ("VWAP0", "$vwap/$close", "Qlib Alpha158 vwap-to-close ratio"),
    ]
    specs = [
        FactorSpec(
            factor_id=f"q158_{name}",
            name=f"Alpha158 {name}",
            category="qlib_alpha158",
            formula=expr,
            economic_logic=desc,
            data_sources=("prices_daily",),
            generation_mode="qlib_alpha158",
            dsl_parseable=False,
        )
        for name, expr, desc in kbar
    ]
    rolling_defs = [
        ("ROC", "Ref($close, {d})/$close", "{d}D price rate of change"),
        ("MA", "Mean($close, {d})/$close", "{d}D moving average ratio"),
        ("STD", "Std($close, {d})/$close", "{d}D normalized price volatility"),
        ("BETA", "Slope($close, {d})/$close", "{d}D linear trend slope"),
        ("RSQR", "Rsquare($close, {d})", "{d}D linear trend R-squared"),
        ("RESI", "Resi($close, {d})/$close", "{d}D linear trend residual"),
        ("MAX", "Max($high, {d})/$close", "{d}D high ratio"),
        ("MIN", "Min($low, {d})/$close", "{d}D low ratio"),
        ("QTLU", "Quantile($close, {d}, 0.8)/$close", "{d}D 80% quantile price ratio"),
        ("QTLD", "Quantile($close, {d}, 0.2)/$close", "{d}D 20% quantile price ratio"),
        ("RANK", "Rank($close, {d})", "{d}D time-series close percentile rank"),
        ("RSV", "($close-Min($low, {d}))/(Max($high, {d})-Min($low, {d})+1e-12)", "{d}D stochastic RSV"),
        ("IMAX", "IdxMax($high, {d})/{d}", "{d}D normalized index of high"),
        ("IMIN", "IdxMin($low, {d})/{d}", "{d}D normalized index of low"),
        ("IMXD", "(IdxMax($high, {d})-IdxMin($low, {d}))/{d}", "{d}D Aroon-like high/low lag spread"),
        ("CORR", "Corr($close, Log($volume+1), {d})", "{d}D price-log-volume correlation"),
        ("CORD", "Corr($close/Ref($close,1), Log($volume/Ref($volume,1)+1), {d})", "{d}D return-volume-change correlation"),
        ("CNTP", "Mean($close>Ref($close, 1), {d})", "{d}D fraction of up days"),
        ("CNTN", "Mean($close<Ref($close, 1), {d})", "{d}D fraction of down days"),
        ("CNTD", "Mean($close>Ref($close, 1), {d})-Mean($close<Ref($close, 1), {d})", "{d}D net up/down day imbalance"),
        ("SUMP", "Sum(Greater($close-Ref($close, 1), 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)", "{d}D RSI-like gain ratio"),
        ("SUMN", "Sum(Greater(Ref($close, 1)-$close, 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)", "{d}D loss ratio"),
        ("SUMD", "(SUMP{d}-SUMN{d})", "{d}D net gain-loss ratio"),
        ("VMA", "Mean($volume, {d})/($volume+1e-12)", "{d}D moving average volume ratio"),
        ("VSTD", "Std($volume, {d})/($volume+1e-12)", "{d}D volume volatility ratio"),
        ("WVMA", "Std(Abs($close/Ref($close, 1)-1)*$volume, {d})/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {d})+1e-12)", "{d}D volatility-weighted volume variability"),
        ("VSUMP", "Sum(Greater($volume-Ref($volume, 1), 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)", "{d}D up-volume share"),
        ("VSUMN", "Sum(Greater(Ref($volume, 1)-$volume, 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)", "{d}D down-volume share"),
        ("VSUMD", "(VSUMP{d}-VSUMN{d})", "{d}D net volume momentum"),
    ]
    for d in ALPHA158_WINDOWS:
        for prefix, expr_t, desc_t in rolling_defs:
            fname = f"{prefix}{d}"
            specs.append(
                FactorSpec(
                    factor_id=f"q158_{fname}",
                    name=f"Alpha158 {fname}",
                    category="qlib_alpha158",
                    formula=expr_t.format(d=d),
                    economic_logic=f"Qlib Alpha158: {desc_t.format(d=d)}.",
                    data_sources=("prices_daily",),
                    generation_mode="qlib_alpha158",
                    dsl_parseable=False,
                )
            )
    assert len(specs) == 158
    return specs


def alpha360_specs() -> list[FactorSpec]:
    """Exact 360 official Microsoft Qlib Alpha360 specs (registered lazy, materialized on demand)."""
    specs: list[FactorSpec] = []
    for base, q_expr, desc in (
        ("CLOSE", "Ref($close, {lag})/$close", "Normalized {lag}d-lagged close"),
        ("OPEN", "Ref($open, {lag})/$close", "Normalized {lag}d-lagged open"),
        ("HIGH", "Ref($high, {lag})/$close", "Normalized {lag}d-lagged high"),
        ("LOW", "Ref($low, {lag})/$close", "Normalized {lag}d-lagged low"),
        ("VWAP", "Ref($vwap, {lag})/$close", "Normalized {lag}d-lagged vwap"),
        ("VOLUME", "Ref($volume, {lag})/($volume+1e-12)", "Normalized {lag}d-lagged volume"),
    ):
        for lag in range(59, -1, -1):
            fname = f"{base}{lag}"
            expr = q_expr.format(lag=lag) if lag > 0 else q_expr.replace("Ref($", "$").replace(", {lag})", "")
            specs.append(
                FactorSpec(
                    factor_id=f"q360_{fname}",
                    name=f"Alpha360 {fname}",
                    category="qlib_alpha360",
                    formula=expr,
                    economic_logic=f"Qlib Alpha360: {desc.format(lag=lag)}.",
                    data_sources=("prices_daily",),
                    generation_mode="qlib_alpha360",
                    dsl_parseable=False,
                    is_lazy=True,
                )
            )
    assert len(specs) == 360
    return specs


def compute_alpha158_matrix(panel: PITWidePanel) -> dict[str, pd.DataFrame]:
    """Compute all 158 official Qlib Alpha158 features strictly masked to `panel.active_mask`."""
    o = panel.fields["open"].astype(np.float64)
    h = panel.fields["high"].astype(np.float64)
    l = panel.fields["low"].astype(np.float64)
    c = panel.fields["close"].astype(np.float64)
    v = panel.fields["volume"].astype(np.float64)
    vwap = panel.fields["vwap"].astype(np.float64)
    am = panel.active_mask

    raw: dict[str, pd.DataFrame] = {
        "KMID": (c - o) / o,
        "KLEN": (h - l) / o,
        "KMID2": (c - o) / (h - l + EPS),
        "KUP": (h - np.maximum(o, c)) / o,
        "KUP2": (h - np.maximum(o, c)) / (h - l + EPS),
        "KLOW": (np.minimum(o, c) - l) / o,
        "KLOW2": (np.minimum(o, c) - l) / (h - l + EPS),
        "KSFT": (2 * c - h - l) / o,
        "KSFT2": (2 * c - h - l) / (h - l + EPS),
        "OPEN0": o / c,
        "HIGH0": h / c,
        "LOW0": l / c,
        "VWAP0": vwap / c,
    }
    dc = c - c.shift(1)
    dv = v - v.shift(1)
    lv = np.log(v.clip(lower=0) + 1.0)
    ret = c / c.shift(1)
    vrat_log = np.log((v / v.shift(1).where(v.shift(1) > 0)).clip(lower=0) + 1.0)

    for d in ALPHA158_WINDOWS:
        slope, rsq, resid = _slope_stats(c, d)
        mx = _roll(h, d).max()
        mn = _roll(l, d).min()
        imax = _window_apply(h, d, lambda w: np.argmax(np.where(np.isfinite(w), w, -np.inf), axis=-1)) + 1.0
        imin = _window_apply(l, d, lambda w: np.argmin(np.where(np.isfinite(w), w, np.inf), axis=-1)) + 1.0
        cntp = _roll((dc > 0).astype(np.float64).where(dc.notna()), d).mean()
        cntn = _roll((dc < 0).astype(np.float64).where(dc.notna()), d).mean()
        sump = _roll(dc.clip(lower=0.0), d).sum() / (_roll(dc.abs(), d).sum() + EPS)
        sumn = _roll((-dc).clip(lower=0.0), d).sum() / (_roll(dc.abs(), d).sum() + EPS)
        vsump = _roll(dv.clip(lower=0.0), d).sum() / (_roll(dv.abs(), d).sum() + EPS)
        vsumn = _roll((-dv).clip(lower=0.0), d).sum() / (_roll(dv.abs(), d).sum() + EPS)
        wv = (ret - 1.0).abs() * v
        raw.update(
            {
                f"ROC{d}": c.shift(d) / c,
                f"MA{d}": _roll(c, d).mean() / c,
                f"STD{d}": _roll(c, d).std() / c,
                f"BETA{d}": slope / c,
                f"RSQR{d}": rsq,
                f"RESI{d}": resid / c,
                f"MAX{d}": mx / c,
                f"MIN{d}": mn / c,
                f"QTLU{d}": _roll(c, d).quantile(0.8) / c,
                f"QTLD{d}": _roll(c, d).quantile(0.2) / c,
                f"RANK{d}": _roll(c, d).rank(pct=True),
                f"RSV{d}": (c - mn) / (mx - mn + EPS),
                f"IMAX{d}": imax / float(d),
                f"IMIN{d}": imin / float(d),
                f"IMXD{d}": (imax - imin) / float(d),
                f"CORR{d}": _roll(c, d).corr(lv, pairwise=False),
                f"CORD{d}": _roll(ret, d).corr(vrat_log, pairwise=False),
                f"CNTP{d}": cntp,
                f"CNTN{d}": cntn,
                f"CNTD{d}": cntp - cntn,
                f"SUMP{d}": sump,
                f"SUMN{d}": sumn,
                f"SUMD{d}": sump - sumn,
                f"VMA{d}": _roll(v, d).mean() / (v + EPS),
                f"VSTD{d}": _roll(v, d).std() / (v + EPS),
                f"WVMA{d}": _roll(wv, d).std() / (_roll(wv, d).mean() + EPS),
                f"VSUMP{d}": vsump,
                f"VSUMN{d}": vsumn,
                f"VSUMD{d}": vsump - vsumn,
            }
        )
    return {
        f"q158_{k}": df.replace([np.inf, -np.inf], np.nan).where(am).astype(np.float32)
        for k, df in raw.items()
    }


def materialize_alpha360(
    panel: PITWidePanel,
    registry: FactorRegistry | None = None,
    subset: list[str] | None = None,
    save_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """On-demand materialization of Qlib Alpha360 factors (full 360 or requested subset)."""
    c = panel.fields["close"].astype(np.float64)
    v = panel.fields["volume"].astype(np.float64)
    base_map = {
        "CLOSE": (c, c),
        "OPEN": (panel.fields["open"].astype(np.float64), c),
        "HIGH": (panel.fields["high"].astype(np.float64), c),
        "LOW": (panel.fields["low"].astype(np.float64), c),
        "VWAP": (panel.fields["vwap"].astype(np.float64), c),
        "VOLUME": (v, v + EPS),
    }
    wanted = set(subset) if subset is not None else None
    am = panel.active_mask
    out: dict[str, pd.DataFrame] = {}
    for prefix, (num, denom) in base_map.items():
        for lag in range(59, -1, -1):
            fid = f"q360_{prefix}{lag}"
            if wanted is not None and fid not in wanted:
                continue
            shifted = num.shift(lag) if lag > 0 else num
            mat = (shifted / denom).replace([np.inf, -np.inf], np.nan).where(am).astype(np.float32)
            out[fid] = mat
            if save_cache and registry is not None:
                registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mat, version="1.0")
    return out


def _compute_non_dsl_builtins(panel: PITWidePanel) -> dict[str, pd.DataFrame]:
    c = panel.fields["close"].astype(np.float64)
    ret = panel.fields["returns"].astype(np.float64)
    mkt = panel.fields["mkt_ret"].astype(np.float64)
    am = panel.active_mask

    # Wilder RSI-14
    diff = c.diff()
    up = diff.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    dn = (-diff.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rsi14 = 100.0 - 100.0 / (1.0 + up / dn.replace(0.0, np.nan))

    # 60D beta -> 20D residual return & 20D idiosyncratic volatility
    mvar = mkt.rolling(60, min_periods=30).var()
    beta60 = ret.rolling(60, min_periods=30).cov(mkt, pairwise=False).div(mvar.where(mvar > EPS))
    abn = ret - beta60 * mkt
    resid20 = abn.rolling(20, min_periods=10).sum()
    ivol20 = abn.rolling(20, min_periods=10).std()

    return {
        "pv_rsi_14": rsi14.replace([np.inf, -np.inf], np.nan).where(am).astype(np.float32),
        "pv_resid_ret_20d": resid20.replace([np.inf, -np.inf], np.nan).where(am).astype(np.float32),
        "vl_idio_vol_20d": ivol20.replace([np.inf, -np.inf], np.nan).where(am).astype(np.float32),
    }


def all_builtin_specs() -> list[FactorSpec]:
    return (
        list(BUILTIN_DSL_SPECS)
        + list(NON_DSL_BUILTIN_SPECS)
        + list(LEGACY_V4_AI_SPECS)
        + alpha158_specs()
        + alpha360_specs()
    )


def register_and_cache_library(
    panel: PITWidePanel,
    registry: FactorRegistry,
    include_alpha158: bool = True,
    force_recompute: bool = False,
) -> dict[str, object]:
    """Register all 9 factor categories (including lazy Alpha360) and persist active caches to Parquet."""
    t0 = time.time()
    specs = all_builtin_specs()
    reg_rows: list[dict[str, object]] = []
    now = registry.register_factor  # reuse helper? Batch-build rows directly for speed!
    from factor_platform.registry import utc_now_iso
    import json

    ts = utc_now_iso()
    for sp in specs:
        canonical = sp.formula
        cg_hash = ""
        c_genes: list[str] = []
        cov_scope = sp.coverage_scope
        if sp.dsl_parseable:
            try:
                p = dsl.parse(sp.formula, allow_core99_text=True)
                canonical = p.canonical
                cg_hash = p.core_gene_hash
                c_genes = sorted(p.core_genes)
                if p.uses_core99_text:
                    cov_scope = "core99_text_subset"
            except dsl.FormulaError:
                pass
        reg_rows.append(
            {
                "factor_id": sp.factor_id,
                "version": "1.0",
                "name": sp.name,
                "category": sp.category,
                "formula": sp.formula,
                "canonical_ast": canonical,
                "core_gene_hash": cg_hash,
                "core_genes_json": json.dumps(c_genes, ensure_ascii=False),
                "economic_logic": sp.economic_logic,
                "data_sources_json": json.dumps(list(sp.data_sources), ensure_ascii=False),
                "coverage_scope": cov_scope,
                "generation_mode": sp.generation_mode,
                "horizon_days": int(sp.horizon_days),
                "direction": int(sp.direction),
                "lifecycle_state": "Monitoring" if sp.factor_id in FACTOR_SET_ENHANCED_32 else ("Candidate" if sp.is_lazy else "Validated"),
                "parent_ids_json": "[]",
                "mining_run_id": "",
                "is_lazy": bool(sp.is_lazy),
                "created_at": ts,
                "updated_at": ts,
            }
        )
    registry.register_many(reg_rows)

    dsl_data = panel.dsl_data()
    computed = 0
    cached_hits = 0

    # 1. Built-in DSL & Legacy v4 specs
    for sp in list(BUILTIN_DSL_SPECS) + list(LEGACY_V4_AI_SPECS):
        if not force_recompute and registry.has_cached_value(panel.universe_id, panel.snapshot_id, sp.factor_id):
            cached_hits += 1
            continue
        p_spec = dsl.parse(
            sp.formula,
            allow_core99_text=True,
            check_dimensions=(sp.generation_mode != "ai_legacy_v4"),
        )
        mat = dsl.evaluate(p_spec, dsl_data, mask_output=True)
        registry.save_factor_value(panel.universe_id, panel.snapshot_id, sp.factor_id, mat)
        computed += 1

    # 2. Non-DSL builtins
    non_dsl_needed = [
        sp.factor_id
        for sp in NON_DSL_BUILTIN_SPECS
        if force_recompute or not registry.has_cached_value(panel.universe_id, panel.snapshot_id, sp.factor_id)
    ]
    if non_dsl_needed:
        mats = _compute_non_dsl_builtins(panel)
        for fid in non_dsl_needed:
            registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mats[fid])
            computed += 1
    else:
        cached_hits += len(NON_DSL_BUILTIN_SPECS)

    # 3. Official Qlib Alpha158 (precomputed & persisted!)
    if include_alpha158:
        a158_specs = alpha158_specs()
        missing_a158 = [
            sp.factor_id
            for sp in a158_specs
            if force_recompute or not registry.has_cached_value(panel.universe_id, panel.snapshot_id, sp.factor_id)
        ]
        if missing_a158:
            a158_mats = compute_alpha158_matrix(panel)
            for fid in missing_a158:
                registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, a158_mats[fid])
                computed += 1
        else:
            cached_hits += len(a158_specs)

    return {
        "universe_id": panel.universe_id,
        "snapshot_id": panel.snapshot_id,
        "registered_total": len(specs),
        "alpha158_cached": 158 if include_alpha158 else 0,
        "alpha360_registered_lazy": 360,
        "computed_now": computed,
        "cache_hits": cached_hits,
        "runtime_s": round(time.time() - t0, 2),
    }


def load_or_compute_factor(
    factor_id: str,
    panel: PITWidePanel,
    registry: FactorRegistry,
    version: str = "1.0",
) -> pd.DataFrame:
    """Load cached factor matrix from Parquet or compute & cache on demand (including Alpha360 & custom DSL)."""
    cached = registry.load_factor_value(panel.universe_id, panel.snapshot_id, factor_id, version=version)
    if cached is not None:
        return cached.reindex(index=panel.dates, columns=panel.securities)

    if factor_id.startswith("q360_"):
        mats = materialize_alpha360(panel, registry=registry, subset=[factor_id], save_cache=True)
        return mats[factor_id]

    if factor_id.startswith("q158_"):
        mats = compute_alpha158_matrix(panel)
        for fid, m in mats.items():
            registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, m)
        return mats[factor_id]

    if factor_id in {"pv_rsi_14", "pv_resid_ret_20d", "vl_idio_vol_20d"}:
        mats = _compute_non_dsl_builtins(panel)
        registry.save_factor_value(panel.universe_id, panel.snapshot_id, factor_id, mats[factor_id])
        return mats[factor_id]

    meta = registry.get_factor(factor_id, version=version)
    if meta is None:
        raise KeyError(f"Unknown factor_id '{factor_id}'")
    mat = dsl.evaluate(str(meta["formula"]), panel.dsl_data(), mask_output=True)
    registry.save_factor_value(panel.universe_id, panel.snapshot_id, factor_id, mat, version=version)
    return mat
