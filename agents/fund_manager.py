"""Autonomous AI Portfolio Manager for the $1,000,000 Paper-Trading Fund.

Uses the hosted LLM already configured in `.env` (DeepSeek by default via `LLM_PROVIDER=deepseek`,
`LLM_MODEL_DEEP=deepseek-reasoner` / `LLM_MODEL_FAST=deepseek-chat`, and `LLM_API_KEY`) through
`agents.common.get_llm` and `agents.common.ask` — zero extra API keys or dependencies required.
"""
from __future__ import annotations

import json
import os
from contextlib import nullcontext
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from agents.common import ask, get_llm
from portfolio.optimizer import build_portfolio
from portfolio.paper_fund import DEFAULT_FUND_ID, correlated_clusters, execute_target_weights, fund_dashboard
from portfolio.risk import evaluate_stock_risk
from rag.live_news import (
    batch_refresh_catalysts,
    get_context_news,
    refresh_context_news,
)
from rag.xbrl_facts import lookup_xbrl_facts


class PositionPlan(BaseModel):
    ticker: str = Field(..., description="Stock ticker from the provided 99-stock S&P 500 universe")
    action: Literal["BUY", "HOLD", "TRIM", "SELL"] = Field(..., description="Portfolio action")
    target_weight: float = Field(..., ge=0.0, le=0.10, description="Target portfolio weight (0.00 to 0.10; 0.0 for SELL)")
    conviction: Literal["high", "medium", "low"] = Field("medium")
    thesis: str = Field(
        ...,
        description=(
            "Concise 1-2 sentence rationale citing 5d quant alpha, risk metrics, and specific live news/catalysts "
            "(explicitly note 'no major catalyst in past 7d' if none)"
        ),
    )


class FundDecision(BaseModel):
    market_view: str = Field(..., description="2-3 sentence assessment of macro regime, live macro/sector news, alpha dispersion and positioning")
    risk_notes: str = Field(..., description="Key tail risks, negative news catalysts or earnings/8-K events avoided, and cash buffer reasoning")
    target_cash_pct: float = Field(..., ge=0.0, le=1.0, description="Target cash reserve fraction (must respect regime cash floor)")
    positions: list[PositionPlan] = Field(..., description="Complete target book (all holdings to keep/buy, plus explicit SELLs for exits)")


def manager_config(tier_override: str | None = None) -> dict:
    """Resolve active AI Fund Manager provider & model from `.env` (DeepSeek via LLM_PROVIDER/LLM_API_KEY)."""
    tier = (tier_override or os.getenv("PAPER_FUND_TIER") or "deep").strip().lower()
    if tier not in ("deep", "fast"):
        tier = "deep"
    provider = (os.getenv("LLM_PROVIDER") or "deepseek").strip().lower()
    deep_model = (os.getenv("LLM_MODEL_DEEP") or "").strip()
    fast_model = (os.getenv("LLM_MODEL_FAST") or deep_model).strip()
    model = deep_model if tier == "deep" else fast_model
    if not tier_override and os.getenv("LLM_MODEL_FUND"):   # a model of its own for the fund manager
        tier, model = "fund", os.getenv("LLM_MODEL_FUND").strip()
    ready = bool(os.getenv("LLM_PROVIDER") and model and os.getenv("LLM_API_KEY"))

    return {
        "provider": provider,
        "tier": tier,
        "model": model or "unconfigured",
        "deep_model": deep_model,
        "fast_model": fast_model,
        "ready": ready,
        "env_hint": "Uses LLM_PROVIDER (e.g. deepseek), LLM_MODEL_DEEP / LLM_MODEL_FAST and LLM_API_KEY from .env.",
    }


def _compact_headlines(items: list[dict], limit: int = 3) -> list[str]:
    out = []
    for it in (items or [])[:limit]:
        tags = ",".join(c["code"] for c in (it.get("catalysts") or []) if c.get("code") != "general")
        tag_str = f"|{tags}" if tags else ""
        head = (it.get("headline") or "").strip()[:105]
        if head:
            out.append(f"{it.get('date', '')} [{it.get('stance', 'neutral')}{tag_str}] {head}")
    return out


def _macro_and_sector_brief(candidate_tickers: list[str], sectors_by_tk: dict[str, str], refresh_news: bool) -> dict:
    """Gather compact MACRO and per-sector news summaries for the AI Fund Manager briefing."""
    if not candidate_tickers:
        return {"macro": [], "sectors": {}}
    if refresh_news:
        try:
            refresh_context_news(ticker=None, ttl_minutes=30.0)
        except Exception:
            pass
    macro_ctx = get_context_news(candidate_tickers[0], as_of=None, refresh=False, window_days=14, limit_macro=5, limit_sector=0)
    macro_lines = [
        f"{m['date']} ({m['sentiment']:+.2f}) {m['heading'][:115]}"
        for m in (macro_ctx.get("macro_news") or [])
    ]
    seen_sectors: set[str] = set()
    sector_map: dict[str, list[str]] = {}
    for tk in candidate_tickers:
        sec = sectors_by_tk.get(tk)
        if not sec or sec in seen_sectors:
            continue
        seen_sectors.add(sec)
        ctx = get_context_news(tk, as_of=None, refresh=False, window_days=14, limit_macro=0, limit_sector=2)
        lines = [
            f"{s['date']} ({s['sentiment']:+.2f}) {s['heading'][:110]}"
            for s in (ctx.get("sector_news") or [])
        ]
        if lines:
            sector_map[sec] = lines
    return {"macro": macro_lines, "sectors": sector_map}


def build_fund_briefing(
    dash: dict,
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    filings: pd.DataFrame,
    instruction: str | None = None,
    refresh_news: bool = True,
) -> tuple[str, dict]:
    """Assemble compact institutional quantitative + XBRL + live news/catalyst briefing for the AI Fund Manager."""
    fc = forecasts.merge(universe_df[["ticker", "name", "sector"]], on="ticker", how="left").copy()
    if "alpha" in fc.columns and fc["alpha"].notna().all():
        fc["alpha_5d"] = fc["alpha"].astype(float)
    elif "market_part" in fc.columns and fc["market_part"].notna().all():
        fc["alpha_5d"] = fc["pred_ret_5d"].astype(float) - fc["market_part"].astype(float)
    else:
        fc["alpha_5d"] = fc["pred_ret_5d"].astype(float) - float(fc["pred_ret_5d"].mean())
    fc = fc.sort_values("alpha_5d", ascending=False).reset_index(drop=True)

    held_tickers = [h["ticker"] for h in dash["holdings"]]
    top_tickers = fc.head(20).ticker.tolist()
    candidate_tickers = list(dict.fromkeys(held_tickers + top_tickers))

    hrp = build_portfolio(
        forecasts, prices, universe_df,
        method="hrp", mode="long_only", top_k=15,
        capital=dash["summary"]["equity"],
        max_single_weight=dash["config"]["max_single_weight"],
        max_sector_weight=dash["config"]["max_sector_weight"],
        apply_regime_gate=True,
    )
    hrp_w = {h["ticker"]: h["weight"] for h in hrp["holdings"]}

    # Batch-refresh live news & catalysts for all held stocks + Top 20 quant candidates
    catalysts_by_tk = batch_refresh_catalysts(
        candidate_tickers, as_of=None, refresh=refresh_news, limit=5, max_workers=4,
    )

    from agents.filing_facts import filing_overview
    cand_rows = []
    fc_idx = fc.set_index("ticker")
    sectors_by_tk: dict[str, str] = {}
    for tk in candidate_tickers:
        if tk not in fc_idx.index:
            continue
        r = fc_idx.loc[tk]
        sec = r.get("sector")
        if sec:
            sectors_by_tk[tk] = str(sec)
        ov = filing_overview(tk, dash["as_of"])
        rk = evaluate_stock_risk(
            tk, r.to_dict(), prices, overview=ov,
            capital=dash["summary"]["equity"], risk_profile="moderate",
            regime_info=dash["market_regime"],
        )
        rm, sz = rk["risk_metrics"], rk["sizing"]
        cat = catalysts_by_tk.get(tk) or {}
        xb = lookup_xbrl_facts(tk, as_of=None, quarters=4)
        ratios = xb.get("ratios") or {}
        ttm = xb.get("ttm") or {}
        cand_rows.append({
            "ticker": tk,
            "sector": sec,
            "held": tk in held_tickers,
            "rank": int(r["rank"]),
            "pred_5d": round(float(r["pred_ret_5d"]), 4),
            "alpha_5d": round(float(r["alpha_5d"]), 4),
            "var95_5d": rm.get("var95_5d_pct"),
            "vol_ratio": rm.get("vol_ratio"),
            "firewall_action": sz.get("action"),
            "kelly_w": sz.get("target_weight"),
            "hrp_w": round(float(hrp_w.get(tk, 0.0)), 4),
            "breakers": [b["rule"] for b in rk.get("rules_triggered") or []],
            "news_count_7d": int(cat.get("news_count_7d", 0)),
            "news_window_days": int(cat.get("window_days", 0)),
            "catalyst_alert": cat.get("alert_level", "normal"),
            "news_sent_7d": cat.get("sentiment_7d", 0.0),
            "effective_tone": cat.get("effective_sentiment", 0.0),
            "catalyst_tags": cat.get("dominant_catalyst_codes") or [],
            "recent_headlines": _compact_headlines(cat.get("items") or [], limit=3),
            "rev_yoy": ratios.get("revenue_yoy"),
            "gross_margin": ratios.get("gross_margin"),
            "pe_ttm": ratios.get("pe_ttm"),
            "fcf_b": round(float(ttm["fcf"]) / 1e9, 2) if ttm.get("fcf") is not None else None,
        })

    macro_sector = _macro_and_sector_brief(candidate_tickers, sectors_by_tk, refresh_news=refresh_news)
    reg = dash["market_regime"]
    brief_obj = {
        "as_of": dash["as_of"],
        "fund_summary": {
            "equity_usd": dash["summary"]["equity"],
            "cash_usd": dash["summary"]["cash"],
            "cash_pct": dash["summary"]["cash_pct"],
            "total_return": dash["summary"]["total_return"],
            "alpha_vs_spy": dash["summary"]["alpha_vs_spy"],
        },
        "hard_rules": {
            "mode": "long_only (no shorting)",
            "max_single_stock_weight": dash["config"]["max_single_weight"],
            "max_gics_sector_weight": dash["config"]["max_sector_weight"],
            "max_correlated_cluster_weight": dash["config"]["max_cluster_weight"],
            "min_cash_reserve_for_current_regime": dash["config"]["regime_cash_floor"],
            "transaction_cost_bps_one_way": dash["config"]["cost_bps"],
            "atr_stop_loss": "Automatic 2.0x ATR20 enforced daily",
        },
        "market_regime": {
            "state": reg["regime"],
            "exposure_multiplier": reg["exposure_multiplier"],
            "spy_vol_20d_ann": reg.get("spy_vol_20d_ann"),
            "spy_drawdown_60d": reg.get("spy_drawdown_60d"),
            "breadth_above_ma60": reg.get("breadth_above_ma60"),
        },
        "macro_and_sector_news": macro_sector,
        "current_holdings": [
            {
                "ticker": h["ticker"], "sector": h["sector"], "weight": h["weight"],
                "unrealized_pct": h["unrealized_pct"], "stop_buffer_pct": h["stop_buffer_pct"],
                "model_rank": h["model_rank"],
            }
            for h in dash["holdings"]
        ],
        "candidates": cand_rows,
        "correlated_clusters": correlated_clusters(
            prices, [c["ticker"] for c in cand_rows], threshold=dash["config"]["cluster_corr"]),
        "user_directive": instruction or "Construct a high-conviction, well-diversified 10-14 stock institutional long-only portfolio targeting superior 5-day risk-adjusted alpha vs SPY while controlling turnover, negative news catalysts, and tail risk.",
    }
    return json.dumps(brief_obj, indent=2), {
        "n_candidates": len(cand_rows),
        "hrp_weights": hrp_w,
        "n_with_live_news_7d": sum(1 for c in cand_rows if c["news_count_7d"] > 0),
        "macro_news_count": len(macro_sector.get("macro") or []),
        "sector_news_channels": len(macro_sector.get("sectors") or {}),
    }


SYSTEM_PROMPT = """You are the Chief Portfolio Manager of an institutional $1,000,000 US large-cap equity paper-trading fund (99 S&P 500 leaders).
You must synthesize FOUR pillars for every portfolio decision:
  1. Quantitative 5-day cross-sectional alpha & rank from our out-of-sample Ridge multi-factor model,
  2. Quantitative Risk Firewall outputs (5d VaR95, volatility spikes, earnings/8-K circuit breakers, HRP baseline),
  3. Point-in-time SEC XBRL fundamentals (revenue growth, gross margin, free cash flow, P/E), and
  4. Live news catalysts (`news_count_7d`, `news_sent_7d`, `catalyst_alert`, `catalyst_tags`, `recent_headlines`) plus `macro_and_sector_news`.

NEWS & CATALYST DECISION RULES:
  - Severe negative catalysts (e.g., `regulatory_legal` probes/lawsuits/antitrust/export bans, earnings misses or guidance cuts, recalls, or strongly negative `news_sent_7d`): reduce target weight, avoid initiating new buys, or trim/sell existing exposure.
  - Positive catalyst resonance (e.g., earnings beats, major `product_ai_contract` deals/launches, analyst upgrades, positive `news_sent_7d`) aligned with positive `alpha_5d` and clean risk metrics: prioritize allocation and higher conviction.
  - Explainability mandate: in EVERY position's `thesis` (BUY, HOLD, TRIM, SELL), explicitly cite the referenced news/catalyst signal (headline theme, catalyst tag, or 7d tone) alongside quantitative alpha/risk — or explicitly state "no major catalyst in past 7d" when `news_count_7d == 0` or headlines are only routine market chatter.
  - In `risk_notes`, explicitly call out any high-alpha candidates avoided or trimmed due to negative news catalysts, legal/regulatory risk, or macro/sector headwinds.

HARD PORTFOLIO RULES (strictly enforced downstream in Python):
  - Long-only only (weights in [0.00, 0.10] per stock; NEVER exceed 0.10 on a single ticker).
  - Single GICS sector sum MUST NOT exceed 0.30.
  - The stocks of each group in `correlated_clusters` (market-neutral 60-day return correlation >= 0.75 between every
    pair, e.g. three refiners) are effectively one bet: their combined weight MUST NOT exceed 0.18.
  - Total invested weight MUST NOT exceed (1.0 - min_cash_reserve_for_current_regime).
  - Be turnover-aware (10 bps one-way cost): keep solid existing holdings unless alpha decayed sharply or risk/news deteriorated.
  - Prefer 10 to 14 diversified holdings across at least 4-5 sectors.
  - Only pick tickers present in the `candidates` list (or explicitly SELL existing holdings)."""


def run_ai_rebalance(
    store,
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    filings: pd.DataFrame,
    quotes: dict | None = None,
    instruction: str | None = None,
    tier: str | None = None,
    refresh_news: bool = True,
    fund_id: str = DEFAULT_FUND_ID,
    execute_lock=None,
) -> dict:
    """Run one full AI Portfolio Manager rebalance cycle using the configured DeepSeek/LLM API in `.env`.

    `execute_lock` (optional) is held only while the plan is executed, so other jobs can update the store while the
    LLM is thinking.
    """
    cfg = manager_config(tier_override=tier)
    if not cfg["ready"]:
        raise RuntimeError(f"AI Fund Manager LLM is not configured. {cfg['env_hint']}")

    dash = fund_dashboard(store, prices, universe_df, forecasts=forecasts, quotes=quotes, fund_id=fund_id)
    brief_json, _ = build_fund_briefing(
        dash, forecasts, prices, universe_df, filings,
        instruction=instruction, refresh_news=refresh_news,
    )
    prompt = f"Review the following live portfolio & market briefing and produce today's rebalance plan:\n\n{brief_json}"

    llm = get_llm(cfg["tier"], temperature=0.2)
    decision: FundDecision | None = ask(llm, cfg["tier"], SYSTEM_PROMPT, FundDecision, prompt)
    if decision is None:
        raise RuntimeError(f"LLM ({cfg['provider']}/{cfg['model']}) did not return a valid structured rebalance plan.")

    targets: dict[str, float] = {}
    theses: dict[str, str] = {}
    convictions: dict[str, str] = {}
    for p in decision.positions:
        tk = p.ticker.upper().strip()
        w = 0.0 if p.action == "SELL" else max(0.0, float(p.target_weight))
        if w > 0:
            targets[tk] = w
        theses[tk] = p.thesis
        convictions[tk] = p.conviction

    with execute_lock or nullcontext():
        return _execute(store, targets, prices, universe_df, cfg, instruction, decision, forecasts, quotes, theses,
                        convictions, fund_id)


def _execute(store, targets, prices, universe_df, cfg, instruction, decision, forecasts, quotes, theses, convictions,
             fund_id) -> dict:
    return execute_target_weights(
        store=store,
        raw_targets=targets,
        prices=prices,
        universe_df=universe_df,
        decision_meta={
            "provider": cfg["provider"],
            "model": cfg["model"],
            "tier": cfg["tier"],
            "instruction": instruction,
            "market_view": decision.market_view,
            "risk_notes": decision.risk_notes,
        },
        forecasts=forecasts,
        quotes=quotes,
        theses=theses,
        convictions=convictions,
        fund_id=fund_id,
    )
