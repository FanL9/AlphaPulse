"""RD-Agent Inspired Temporally Isolated Research Memory & UCB1 Bandit Family Scheduler.

Strict Anti-Leakage Guarantee:
Every memory record is bound to `(universe_id, split_tag, max_data_date)`. When running
inner factor mining (`2011-2021`), `ResearchMemoryManager` STRICTLY queries and updates
memories with `max_data_date <= cutoff_date`. Outer-selection (`2022-2023`) or retrospective
(`2024-2026`) insights can NEVER cross the temporal barrier into factor search.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from factor_platform import config as C
from factor_platform.registry import FactorRegistry

# Eight economically distinct quantitative hypothesis families
RESEARCH_FAMILIES: dict[str, dict[str, Any]] = {
    "low_turnover_quality_value": {
        "label": "Low-Turnover Quality & Value",
        "description": "Slow-moving bi-temporal PIT fundamentals combined with sector-neutral valuation and quality trends.",
        "fields": ["cfo", "assets", "equity", "mcap", "gross_profit", "net_income", "capex", "revenue", "close"],
        "templates": [
            "sector_neutral(rank(gross_profit / assets) + rank(cfo / mcap))",
            "sector_neutral(rank((cfo - capex) / mcap) - rank(assets / delay(assets, 252)))",
            "sector_neutral(rank(cfo / assets) - rank((net_income - cfo) / assets))",
            "sector_neutral(rank(equity / mcap) + rank(operating_income / assets))",
            "sector_neutral(rank(ts_mean(cfo / assets, 60)) + rank(close / delay(close, 120) - 1))",
            "sector_neutral(rank(gross_profit / revenue) * rank(cfo / mcap))",
            "sector_neutral(ts_zscore(cfo / assets, 252) + rank(equity / mcap))",
            "sector_neutral(rank(net_income / mcap) - rank(ts_std(returns, 60)))",
        ],
    },
    "downside_tail_risk": {
        "label": "Downside & Tail Crash Avoidance",
        "description": "Asymmetric downside volatility, crash sensitivity, and drawdown resilience signals.",
        "fields": ["returns", "mkt_ret", "close", "high", "low", "volume", "mcap"],
        "templates": [
            "-sector_neutral(ts_std(min(returns, 0), 60) / (ts_std(returns, 60) + 0.001))",
            "-sector_neutral(ts_cov(returns, min(mkt_ret, 0), 120) / (ts_std(mkt_ret, 120) + 0.001))",
            "-sector_neutral(ts_max(abs(min(returns, 0)), 40))",
            "-sector_neutral(ts_mean(abs(min(returns - mkt_ret, 0)), 60))",
            "sector_neutral(rank(ts_min(returns, 60)) - rank(ts_std(returns, 60)))",
            "-sector_neutral(rank(ts_std(returns, 20) / ts_std(returns, 120)) + rank(ts_max(returns, 20)))",
            "sector_neutral(rank(close / ts_max(high, 120)) - rank(ts_std(min(returns, 0), 60)))",
            "-sector_neutral(ts_corr(min(returns, 0), log(volume), 60))",
        ],
    },
    "sector_relative_alpha": {
        "label": "2D PIT Sector-Relative Dynamics",
        "description": "Peer-relative trend quality, pullback recovery, and intra-sector dispersion using 2D GICS history.",
        "fields": ["close", "open", "high", "low", "returns", "vwap", "volume"],
        "templates": [
            "sector_neutral(ts_mean(returns, 60) / (ts_std(returns, 60) + 0.001))",
            "sector_neutral(delay(close, 10) / delay(close, 120) - 1) - 0.5 * sector_neutral(close / delay(close, 10) - 1)",
            "sector_neutral(ts_sum(returns, 60) / (ts_sum(abs(returns), 60) + 0.001))",
            "sector_neutral(rank(close / ts_mean(close, 60)) - rank(ts_std(returns, 20)))",
            "sector_neutral(ts_ema(returns, 40) / (ts_std(returns, 40) + 0.001))",
            "-sector_neutral(ts_mean((close - vwap) / close, 10))",
            "sector_neutral(ts_argmax(high, 60) - ts_argmin(low, 60))",
            "sector_neutral(rank(delay(close, 20) / delay(close, 252)) - rank(ts_std(returns, 60)))",
        ],
    },
    "earnings_filing_events": {
        "label": "SEC Filings & Earnings Surprises",
        "description": "Bi-temporal quarterly earnings/revenue surprises, PEAD CAR, and SEC restatement risk.",
        "fields": ["net_income_q", "net_income_q_lag4", "revenue_q", "revenue_q_lag4", "mcap", "assets", "pead_car", "n_8k_30d", "has_amendment_180d", "days_since_filing"],
        "templates": [
            "sector_neutral(rank((net_income_q - net_income_q_lag4) / mcap) + rank(pead_car))",
            "sector_neutral(rank((revenue_q - revenue_q_lag4) / assets) - 0.5 * has_amendment_180d)",
            "sector_neutral(rank(pead_car) - 0.3 * rank(n_8k_30d))",
            "sector_neutral(rank((net_income_q - net_income_q_lag4) / assets) - rank(ts_std(returns, 60)))",
            "sector_neutral(rank((revenue_q - revenue_q_lag4) / mcap) + rank(cfo / assets))",
            "-sector_neutral(has_amendment_180d) + sector_neutral(rank(pead_car))",
            "sector_neutral(rank(decay_linear(pead_car, 20)) + rank((net_income_q - net_income_q_lag4) / mcap))",
            "sector_neutral(rank((revenue_q - revenue_q_lag4) / assets) * rank(1 / (1 + days_since_filing)))",
        ],
    },
    "liquidity_microstructure": {
        "label": "Liquidity & Overnight/Intraday Flow",
        "description": "Overnight vs intraday return persistence, Amihud illiquidity, and volume-confirmed trends.",
        "fields": ["ret_overnight", "ret_intraday", "returns", "volume", "dollar_volume", "close", "open", "vwap"],
        "templates": [
            "sector_neutral(ts_sum(ret_overnight, 20) - ts_sum(ret_intraday, 20))",
            "sector_neutral(ts_mean(ret_overnight, 60) / (ts_std(ret_overnight, 60) + 0.001))",
            "-sector_neutral(ts_mean(ret_intraday, 20) / (ts_std(ret_intraday, 20) + 0.001))",
            "sector_neutral(ts_corr(returns, log(dollar_volume), 40))",
            "sector_neutral(ts_mean(sign(returns) * log(volume / ts_mean(volume, 60)), 40))",
            "-sector_neutral(ts_mean(abs(returns) / (log(dollar_volume) + 1), 40))",
            "sector_neutral(decay_linear(ret_overnight - ret_intraday, 20))",
            "sector_neutral(ts_corr(close / open - 1, volume / ts_mean(volume, 20), 40))",
        ],
    },
    "regime_conditioned": {
        "label": "Macro-Regime Conditioned Alpha",
        "description": "VIX, term-spread, and credit-spread conditioned defensive/quality/momentum switches.",
        "fields": ["vix", "credit_spread", "term_spread", "cfo", "assets", "debt", "cash", "returns", "close", "mcap"],
        "templates": [
            "sector_neutral(rank(cfo / assets) - rank(ts_std(returns, 60))) * (vix / ts_mean(vix, 60))",
            "-sector_neutral(rank(debt / assets) - rank(cash / assets)) * (credit_spread / ts_mean(credit_spread, 60))",
            "sector_neutral(rank(close / delay(close, 120) - 1)) / (vix / ts_mean(vix, 120) + 0.2)",
            "sector_neutral(rank(gross_profit / assets)) * (credit_spread / ts_mean(credit_spread, 120))",
            "-sector_neutral(rank(ts_std(min(returns, 0), 60))) * (vix / ts_mean(vix, 60))",
            "sector_neutral(rank((cfo - capex) / mcap)) * (1 + term_spread / 5)",
            "sector_neutral(rank(cash / assets) - rank(ts_std(returns, 60))) * (vix / 20)",
            "sector_neutral(rank(equity / mcap) * (credit_spread / ts_mean(credit_spread, 60)))",
        ],
    },
    "volatility_compression_trend": {
        "label": "Volatility Compression & Trend Persistence",
        "description": "Low-turnover trend efficiency, volatility contraction breakouts, and smooth persistence.",
        "fields": ["close", "high", "low", "returns", "volume", "vwap"],
        "templates": [
            "sector_neutral(rank(ts_mean(returns, 120) / (ts_std(returns, 120) + 0.001)) - rank(ts_std(returns, 20) / ts_std(returns, 120)))",
            "sector_neutral(rank(close / ts_max(high, 252)) + rank(-ts_std(returns, 60)))",
            "-sector_neutral(ts_mean((high - low) / close, 40) / ts_mean((high - low) / close, 120))",
            "sector_neutral(ts_rank(close, 120) - rank(ts_std(returns, 40)))",
            "sector_neutral(decay_linear(returns, 60) / (ts_std(returns, 60) + 0.001))",
            "sector_neutral(rank(ts_ema(close, 20) / ts_ema(close, 120) - 1) - rank(ts_std(returns, 60)))",
            "sector_neutral(rank(ts_mean(sign(returns), 60)) - rank(ts_skew(returns, 60)))",
            "sector_neutral(ts_sum(returns, 120) / (ts_sum(abs(returns), 120) + 0.001) - 0.5 * rank(ts_std(returns, 20)))",
        ],
    },
    "balance_sheet_capital_allocation": {
        "label": "Capital Allocation & Balance-Sheet Safety",
        "description": "Shareholder yield (buybacks + dividends), conservative asset growth, cash buffer, and R&D efficiency.",
        "fields": ["buybacks", "dividends", "mcap", "assets", "shares", "cash", "debt", "rd", "cfo", "capex"],
        "templates": [
            "sector_neutral(rank((dividends + buybacks) / mcap) - rank(assets / delay(assets, 252)))",
            "sector_neutral(rank(cash / assets) - rank(debt / assets))",
            "sector_neutral(rank((cfo - capex) / assets) - rank(shares / delay(shares, 252)))",
            "sector_neutral(rank(buybacks / mcap) + rank(cfo / assets))",
            "sector_neutral(rank(rd / assets) + rank(gross_profit / assets))",
            "sector_neutral(rank(dividends / mcap) - rank(ts_std(returns, 60)))",
            "-sector_neutral(rank(shares / delay(shares, 252)) + rank(debt / assets))",
            "sector_neutral(rank(cash / mcap) + rank((cfo - capex) / mcap))",
        ],
    },
}


@dataclass
class BanditStats:
    trials: int = 0
    reward_sum: float = 0.0
    accepted: int = 0
    failures: dict[str, int] = field(default_factory=dict)


class ResearchMemoryManager:
    """Temporally isolated memory store & UCB1 multi-armed bandit family scheduler."""

    def __init__(
        self,
        registry: FactorRegistry,
        universe_id: str,
        split_tag: str,
        cutoff_date: str,
        use_memory: bool = True,
        use_ucb: bool = True,
        ucb_c: float = 0.35,
    ):
        self.registry = registry
        self.universe_id = universe_id
        self.split_tag = split_tag
        self.cutoff_date = pd.Timestamp(cutoff_date).strftime("%Y-%m-%d")
        self.use_memory = use_memory
        self.use_ucb = use_ucb
        self.ucb_c = ucb_c

        self.families = list(RESEARCH_FAMILIES.keys())
        self.stats: dict[str, BanditStats] = {f: BanditStats() for f in self.families}
        self.failed_gene_counts: dict[str, int] = {}
        self.success_patterns: list[dict[str, Any]] = []
        self.failure_lessons: list[str] = []
        self._rr_cursor = 0

        if self.use_memory:
            self._hydrate_from_registry()

    def _hydrate_from_registry(self) -> None:
        """Load ONLY memories strictly matching `max_data_date <= self.cutoff_date`."""
        df = self.registry.query_memory(self.universe_id, cutoff_date=self.cutoff_date, split_tag=self.split_tag)
        if df.empty:
            return
        for row in df.itertuples(index=False):
            fam = str(row.family)
            if fam in self.stats:
                self.stats[fam].trials += int(row.ucb_trials)
                self.stats[fam].reward_sum += float(row.ucb_reward_sum)
            ptype = str(row.pattern_type)
            genes = json.loads(row.core_genes_json) if row.core_genes_json else []
            if ptype == "failure_antipattern":
                for g in genes:
                    self.failed_gene_counts[g] = self.failed_gene_counts.get(g, 0) + 1
                self.failure_lessons.append(str(row.summary))
            elif ptype == "success_mechanism":
                self.success_patterns.append({"family": fam, "summary": str(row.summary), "genes": genes})

    def select_family(self, rng: random.Random) -> str:
        """Select next hypothesis family via UCB1 (if enabled) or uniform round-robin."""
        if not self.use_ucb:
            fam = self.families[self._rr_cursor % len(self.families)]
            self._rr_cursor += 1
            return fam

        # Cold-start: ensure each family is explored at least once
        unexplored = [f for f in self.families if self.stats[f].trials == 0]
        if unexplored:
            return unexplored[0]

        total_trials = sum(s.trials for s in self.stats.values())
        best_fam = self.families[0]
        best_score = -1e9
        for fam in self.families:
            st = self.stats[fam]
            mean_r = st.reward_sum / max(st.trials, 1)
            bonus = self.ucb_c * math.sqrt(math.log(total_trials + 1.0) / (st.trials + 1.0))
            # Tiny deterministic tie-break jitter
            score = mean_r + bonus + rng.uniform(0.0, 1e-6)
            if score > best_score:
                best_score = score
                best_fam = fam
        return best_fam

    def record_outcome(
        self,
        *,
        family: str,
        candidate_id: str,
        formula: str,
        core_genes: list[str],
        accepted: bool,
        reward: float,
        failure_taxonomy: str = "",
        reason: str = "",
        persist: bool = True,
    ) -> None:
        if family in self.stats:
            st = self.stats[family]
            st.trials += 1
            st.reward_sum += float(reward)
            if accepted:
                st.accepted += 1
            elif failure_taxonomy:
                st.failures[failure_taxonomy] = st.failures.get(failure_taxonomy, 0) + 1

        if not self.use_memory:
            return

        if accepted:
            summary = f"[{family}] Accepted ({reward:+.4f}): {formula}"
            self.success_patterns.append({"family": family, "formula": formula, "summary": summary, "genes": core_genes})
            if persist:
                self.registry.add_memory(
                    universe_id=self.universe_id,
                    split_tag=self.split_tag,
                    max_data_date=self.cutoff_date,
                    family=family,
                    pattern_type="success_mechanism",
                    core_genes=core_genes,
                    summary=summary,
                    evidence_ids=[candidate_id],
                    ucb_trials=1,
                    ucb_reward_sum=reward,
                )
        else:
            for g in core_genes:
                self.failed_gene_counts[g] = self.failed_gene_counts.get(g, 0) + 1
            summary = f"[{family}] Rejected ({failure_taxonomy}): {reason} | {formula}"
            self.failure_lessons.append(summary)
            if persist:
                self.registry.add_memory(
                    universe_id=self.universe_id,
                    split_tag=self.split_tag,
                    max_data_date=self.cutoff_date,
                    family=family,
                    pattern_type="failure_antipattern",
                    core_genes=core_genes,
                    summary=summary,
                    evidence_ids=[candidate_id],
                    ucb_trials=1,
                    ucb_reward_sum=reward,
                )

    def avoided_genes(self, threshold: int = 4) -> set[str]:
        if not self.use_memory:
            return set()
        return {g for g, cnt in self.failed_gene_counts.items() if cnt >= threshold}

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "cutoff_date": self.cutoff_date,
            "split_tag": self.split_tag,
            "use_memory": self.use_memory,
            "use_ucb": self.use_ucb,
            "family_stats": {
                f: {
                    "trials": s.trials,
                    "mean_reward": round(s.reward_sum / max(s.trials, 1), 5),
                    "accepted": s.accepted,
                    "failures": dict(s.failures),
                }
                for f, s in self.stats.items()
            },
            "avoided_genes": sorted(self.avoided_genes())[:15],
            "recent_lessons": self.failure_lessons[-10:],
        }
