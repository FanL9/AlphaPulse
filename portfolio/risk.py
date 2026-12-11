"""Deterministic quantitative risk engine, market-regime gate, and volatility-targeted position sizer.

All risk numbers and position limits are computed strictly by code from historical/live prices, model uncertainty
bands, and point-in-time SEC filing flags. LLM agents cannot override hard quantitative risk caps; their verified
confidence level acts only as a conservative scaling multiplier (`<= 1.0`).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

RISK_PROFILES = {
    "conservative": {"target_ann_vol": 0.10, "max_single_weight": 0.04, "kelly_fraction": 0.20},
    "moderate": {"target_ann_vol": 0.15, "max_single_weight": 0.08, "kelly_fraction": 0.35},
    "aggressive": {"target_ann_vol": 0.22, "max_single_weight": 0.12, "kelly_fraction": 0.50},
}

CONFIDENCE_MULTIPLIER = {"high": 1.00, "medium": 0.65, "low": 0.25}
HALT_8K_ITEMS = {"1.03", "3.01", "4.02"}  # bankruptcy, delisting, non-reliance on financial statements
HAIRCUT_8K_ITEMS = {"1.05", "2.04", "2.06"}  # material cyber incident, debt acceleration, material impairment


def market_regime(prices: pd.DataFrame, as_of=None, recent_ic: float | None = None) -> dict:
    """Point-in-time market volatility, breadth, cross-sectional dispersion, and signal-health regime gate."""
    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    if as_of is not None:
        px = px[px.date <= pd.Timestamp(as_of).normalize()]
    if px.empty:
        return {"regime": "unknown", "exposure_multiplier": 1.0}

    wide = px.pivot_table(index="date", columns="ticker", values="adjClose", aggfunc="last").sort_index()
    as_of_dt = wide.index[-1]

    spy = wide["SPY"].dropna() if "SPY" in wide.columns else wide.mean(axis=1).dropna()
    spy_ret = spy.pct_change().dropna()
    vol20 = float(spy_ret.tail(20).std() * np.sqrt(252)) if len(spy_ret) >= 20 else 0.15
    vol60 = float(spy_ret.tail(60).std() * np.sqrt(252)) if len(spy_ret) >= 60 else max(vol20, 0.15)
    vol_ratio = vol20 / max(vol60, 1e-6)
    dd_60d = float(spy.iloc[-1] / spy.tail(60).max() - 1.0) if len(spy) >= 5 else 0.0

    stocks = wide.drop(columns=["SPY"], errors="ignore")
    ma60 = stocks.rolling(60, min_periods=30).mean()
    breadth_60d = float((stocks.iloc[-1] > ma60.iloc[-1]).mean()) if len(stocks) >= 30 else 0.5
    ret5_cs = stocks.pct_change(5, fill_method=None).iloc[-1].dropna()
    cs_dispersion_5d = float(ret5_cs.std()) if len(ret5_cs) >= 10 else 0.03

    regime = "normal"
    mult = 1.0
    reasons = []

    if vol20 > 0.28 or vol_ratio > 1.65 or dd_60d < -0.10:
        regime = "high_stress"
        mult = 0.50
        reasons.append(f"elevated market stress (20d SPY ann. vol {100 * vol20:.1f}%, vol ratio {vol_ratio:.2f}x, 60d drawdown {100 * dd_60d:.1f}%)")
    elif vol20 > 0.20 or vol_ratio > 1.30 or breadth_60d < 0.35:
        regime = "cautious"
        mult = 0.75
        reasons.append(f"cautious market regime (20d SPY ann. vol {100 * vol20:.1f}%, breadth {100 * breadth_60d:.0f}% > MA60)")
    else:
        reasons.append(f"constructive volatility regime (20d SPY ann. vol {100 * vol20:.1f}%, breadth {100 * breadth_60d:.0f}% > MA60)")

    ic_state = "untested"
    if recent_ic is not None and math.isfinite(recent_ic):
        if recent_ic < -0.015:
            ic_state = "degraded"
            mult = round(mult * 0.70, 3)
            reasons.append(f"trailing realised Rank IC ({recent_ic:+.3f}) is negative -> 30% signal-decay haircut")
        elif recent_ic >= 0.02:
            ic_state = "strong"
        else:
            ic_state = "normal"

    return {
        "as_of": f"{as_of_dt:%Y-%m-%d}",
        "regime": regime,
        "exposure_multiplier": round(mult, 3),
        "spy_vol_20d_ann": round(vol20, 4),
        "spy_vol_60d_ann": round(vol60, 4),
        "spy_vol_ratio": round(vol_ratio, 3),
        "spy_drawdown_60d": round(dd_60d, 4),
        "breadth_above_ma60": round(breadth_60d, 4),
        "cs_dispersion_5d": round(cs_dispersion_5d, 4),
        "signal_ic_state": ic_state,
        "recent_rank_ic": round(float(recent_ic), 4) if recent_ic is not None and math.isfinite(recent_ic) else None,
        "reasons": reasons,
    }


def evaluate_stock_risk(
    ticker: str,
    forecast: dict,
    prices: pd.DataFrame,
    overview: dict | None = None,
    confidence: str | None = None,
    evidence_view: str | None = None,
    capital: float = 100_000.0,
    risk_profile: str = "moderate",
    regime_info: dict | None = None,
) -> dict:
    """Compute tail risk (VaR/CVaR), stop-loss barriers, firewall circuit breakers, and target position size."""
    tk = ticker.upper().strip()
    prof_name = risk_profile if risk_profile in RISK_PROFILES else "moderate"
    prof = RISK_PROFILES[prof_name]

    as_of = pd.Timestamp(forecast.get("as_of") or forecast.get("date")).normalize()
    px = prices[prices.ticker == tk].copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    px = px[px.date <= as_of].drop_duplicates("date", keep="last").sort_values("date")

    close_price = float(forecast.get("close") or (px.adjClose.iloc[-1] if not px.empty else 100.0))
    ret1 = px.adjClose.pct_change().dropna()
    ret5_hist = px.adjClose.pct_change(5).dropna().tail(252)

    vol20_d = float(ret1.tail(20).std()) if len(ret1) >= 15 else 0.018
    vol60_d = float(ret1.tail(60).std()) if len(ret1) >= 30 else max(vol20_d, 0.018)
    vol_ratio = vol20_d / max(vol60_d, 1e-6)
    ann_vol = vol60_d * math.sqrt(252)
    sigma_5d = vol60_d * math.sqrt(5)

    # Empirical 5-day Historical VaR & Expected Shortfall (CVaR)
    if len(ret5_hist) >= 40:
        q05 = float(np.quantile(ret5_hist, 0.05))
        q01 = float(np.quantile(ret5_hist, 0.01))
        tail05 = ret5_hist[ret5_hist <= q05]
        cvar95 = float(tail05.mean()) if len(tail05) else q05
        var95_5d = abs(min(q05, -1.645 * sigma_5d * 0.7))
        var99_5d = abs(min(q01, -2.326 * sigma_5d * 0.7))
        cvar95_5d = abs(min(cvar95, -var95_5d))
    else:
        var95_5d = 1.645 * sigma_5d
        var99_5d = 2.326 * sigma_5d
        cvar95_5d = 2.063 * sigma_5d

    max_dd_60d = float((px.adjClose.tail(60) / px.adjClose.tail(60).cummax() - 1.0).min()) if len(px) >= 10 else 0.0
    worst_1d_5d = float(ret1.tail(5).min()) if len(ret1) >= 5 else 0.0

    # 20-day ATR (% of price)
    if {"adjHigh", "adjLow", "adjClose"}.issubset(px.columns) and len(px) >= 21:
        sub = px.tail(21)
        prev_c = sub.adjClose.shift(1)
        tr = pd.concat([
            (sub.adjHigh - sub.adjLow).abs(),
            (sub.adjHigh - prev_c).abs(),
            (sub.adjLow - prev_c).abs(),
        ], axis=1).max(axis=1).iloc[1:]
        atr_pct = float((tr / sub.adjClose.iloc[1:]).mean())
    else:
        atr_pct = vol20_d * 1.25

    # Pure stock-specific cross-sectional alpha (stripping dynamic CAPM market component)
    pred_total = float(forecast["pred_ret_5d"])
    mkt_part = float(forecast.get("market_drift") if forecast.get("market_drift") is not None else forecast.get("market_part", 0.0))
    alpha_5d = float(
        forecast["stock_part"]
        if forecast.get("stock_part") is not None
        else (forecast["alpha"] if forecast.get("alpha") is not None else pred_total - mkt_part)
    )
    info_ratio_5d = alpha_5d / max(sigma_5d, 1e-4)

    # Hard Risk Firewall checks
    rules = []
    firewall_mult = 1.0
    halted = False

    if vol_ratio > 1.75:
        firewall_mult *= 0.50
        rules.append({"rule": "vol_spike_breaker", "triggered": True, "effect": "0.50x",
                      "detail": f"20d/60d volatility ratio is {vol_ratio:.2f}x (> 1.75x threshold)"})
    else:
        rules.append({"rule": "vol_spike_breaker", "triggered": False, "effect": "1.00x",
                      "detail": f"20d/60d volatility ratio {vol_ratio:.2f}x within normal bounds"})

    if worst_1d_5d < -3.0 * max(vol60_d, 0.01):
        firewall_mult *= 0.50
        rules.append({"rule": "jump_shock_breaker", "triggered": True, "effect": "0.50x",
                      "detail": f"Recent 1-day drop of {100 * worst_1d_5d:.2f}% exceeded 3-sigma daily move"})

    if overview:
        earn_win = bool((overview.get("earnings") or {}).get("release_may_fall_in_forecast_window"))
        if earn_win:
            firewall_mult *= 0.50
            rules.append({"rule": "earnings_blackout_haircut", "triggered": True, "effect": "0.50x",
                          "detail": "Estimated quarterly earnings release falls inside the 5-day forecast window"})
        else:
            rules.append({"rule": "earnings_blackout_haircut", "triggered": False, "effect": "1.00x",
                          "detail": "No scheduled earnings release estimated inside the 5-day window"})

        items_8k = {it for ev in overview.get("events_8k", []) for it in ev.get("items", [])}
        halt_hits = sorted(items_8k & HALT_8K_ITEMS)
        cut_hits = sorted(items_8k & HAIRCUT_8K_ITEMS)
        if halt_hits:
            halted = True
            firewall_mult = 0.0
            rules.append({"rule": "material_8k_halt", "triggered": True, "effect": "HALT (0x)",
                          "detail": f"Severe 8-K item(s) {halt_hits} filed in last 30 days"})
        elif cut_hits:
            firewall_mult *= 0.50
            rules.append({"rule": "material_8k_haircut", "triggered": True, "effect": "0.50x",
                          "detail": f"Material 8-K item(s) {cut_hits} filed in last 30 days"})

    reg = regime_info or market_regime(prices, as_of=as_of)
    regime_mult = float(reg.get("exposure_multiplier", 1.0))

    # Confidence multiplier (from online Supervisor/Risk debate, or cross-sectional ceiling before agents run)
    pct_rank = float(forecast.get("percentile", 0.5))
    default_conf = "high" if abs(pct_rank - 0.5) >= 0.40 else "medium" if abs(pct_rank - 0.5) >= 0.20 else "low"
    eff_conf = confidence if confidence in CONFIDENCE_MULTIPLIER else default_conf
    conf_mult = CONFIDENCE_MULTIPLIER[eff_conf]
    if evidence_view == "contradicts":
        conf_mult *= 0.50
        rules.append({"rule": "contradictory_evidence_haircut", "triggered": True, "effect": "0.50x",
                      "detail": "Filings & news evidence contradicts the model's cross-sectional direction"})

    # Position sizing: blend Volatility-Targeting + Fractional Kelly on cross-sectional alpha
    # Annualized alpha / variance = (alpha_5d * 50.4) / (ann_vol^2) = alpha_5d / sigma_5d^2
    raw_kelly = prof["kelly_fraction"] * (alpha_5d / max(sigma_5d ** 2, 1e-4))
    vol_cap = prof["target_ann_vol"] / max(ann_vol, 0.10) * prof["max_single_weight"]
    cap = min(prof["max_single_weight"], vol_cap)

    # Deadband: tiny stock-specific alpha (< 8 bps over 5 days) is noise -> stay flat
    if halted:
        signed_weight = 0.0
        stance = "HALTED"
    elif abs(alpha_5d) < 0.0008 or abs(info_ratio_5d) < 0.025:
        signed_weight = 0.0
        stance = "FLAT / NEUTRAL"
    else:
        bounded = max(-cap, min(cap, raw_kelly * 0.25))  # scaled to cross-sectional single-stock book
        signed_weight = bounded * conf_mult * firewall_mult * regime_mult
        if abs(signed_weight) < 0.0025:
            signed_weight = 0.0
            stance = "FLAT / NEUTRAL"
        elif signed_weight > 0:
            stance = "LONG / OVERWEIGHT"
        else:
            stance = "SHORT / UNDERWEIGHT"

    abs_weight = abs(signed_weight)
    dollar_alloc = round(abs_weight * capital, 2)
    shares = int(dollar_alloc // close_price) if close_price > 0 else 0
    actual_dollars = round(shares * close_price, 2)

    # Stop-loss & take-profit levels (2x 5d-scaled ATR or 80% band edge)
    stop_dist = min(max(1.8 * atr_pct * math.sqrt(5) * 0.55, 0.02), 0.12)
    if signed_weight >= 0:
        stop_price = round(close_price * (1.0 - stop_dist), 2)
        target_price = round(close_price * (1.0 + max(pred_total, stop_dist * 0.8)), 2)
    else:
        stop_price = round(close_price * (1.0 + stop_dist), 2)
        target_price = round(close_price * (1.0 + min(pred_total, -stop_dist * 0.8)), 2)

    dollar_var95 = round(actual_dollars * var95_5d, 2)
    dollar_cvar95 = round(actual_dollars * cvar95_5d, 2)

    return {
        "ticker": tk,
        "as_of": f"{as_of:%Y-%m-%d}",
        "close": round(close_price, 2),
        "risk_profile": prof_name,
        "capital": capital,
        "signal": {
            "pred_ret_5d": round(pred_total, 5),
            "market_drift_5d": round(mkt_part, 5),
            "stock_alpha_5d": round(alpha_5d, 5),
            "info_ratio_5d": round(info_ratio_5d, 4),
            "percentile": round(pct_rank, 4),
        },
        "risk_metrics": {
            "ann_volatility": round(ann_vol, 4),
            "sigma_5d": round(sigma_5d, 4),
            "vol_ratio_20_60": round(vol_ratio, 3),
            "atr_daily_pct": round(atr_pct, 4),
            "var95_5d_pct": round(var95_5d, 4),
            "var99_5d_pct": round(var99_5d, 4),
            "cvar95_5d_pct": round(cvar95_5d, 4),
            "max_drawdown_60d": round(max_dd_60d, 4),
        },
        "sizing": {
            "action": stance,
            "target_weight": round(signed_weight, 4),
            "max_allowed_weight": round(cap, 4),
            "confidence_used": eff_conf,
            "confidence_source": "agent_verified" if confidence in CONFIDENCE_MULTIPLIER else "cross_sectional_prior",
            "multipliers": {
                "confidence": round(conf_mult, 3),
                "risk_firewall": round(firewall_mult, 3),
                "market_regime": round(regime_mult, 3),
            },
            "dollar_allocation": actual_dollars,
            "target_shares": shares if signed_weight >= 0 else -shares,
            "stop_loss_price": stop_price,
            "stop_distance_pct": round(stop_dist, 4),
            "target_price_5d": target_price,
            "position_var95_5d_usd": dollar_var95,
            "position_cvar95_5d_usd": dollar_cvar95,
        },
        "firewall_rules": rules,
        "market_regime": reg,
    }
