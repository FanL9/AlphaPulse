"""Multi-Objective Pareto AI & Deterministic Factor Mining Orchestrator.

Implements the complete automated quantitative research loop:
    Economic Hypothesis (Family via UCB1)
    -> Candidate Formula Generation (Deterministic Evolutionary/Template OR LLM Adapter)
    -> AST Syntax & Safety Verification (strictly no arbitrary code execution!)
    -> Data Availability & Coverage-Parity Gate (blocks core99_text bias on sp500_pit)
    -> Core-Gene & Subtree Deduplication Gate
    -> Vectorized Single-Factor Evaluation (strictly on `inner_mining_cv` 2011-2021!)
    -> Statistical Credibility Gate (Newey-West HAC + Fold Stability + BH-FDR)
    -> Conditional Marginal Pool Synergy (AlphaGen orthogonal residual + Ridge CV judge)
    -> Pareto Non-Dominated Frontier & Hypervolume Reward Update
    -> Failure Diagnosis & Temporally-Isolated Research Memory Update
    -> Checkpoint Persistence (supports Pause / Resume / Budget Stops!)

STRICT ZERO-COST GUARANTEE:
`proposer_mode="deterministic"` requires ZERO LLM API calls (0 CNY / 0 USD) and powers full
ablation testing (Random vs Single-IC vs Pareto w/o Memory vs Pareto w/o UCB vs Full Pareto).
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.memory import RESEARCH_FAMILIES, ResearchMemoryManager
from factor_platform.evaluator import FactorEvaluationEngine, apply_bh_fdr
from factor_platform.multi_objective import (
    compute_hypervolume,
    extract_objective_matrix,
    rank_candidates_pareto,
    select_pareto_subset,
)
from factor_platform.pit_panel import PITWidePanel
from factor_platform.registry import FactorRegistry, utc_now_iso

log = logging.getLogger("factor_platform.agent.runner")

WINDOW_CHOICES = (5, 10, 20, 40, 60, 120, 252)


@dataclass
class MiningConfig:
    universe_id: str = C.PRIMARY_UNIVERSE
    mode: str = "pareto"  # "pareto" | "single_ic" | "random"
    proposer_mode: str = "deterministic"  # "deterministic" | "llm"
    objectives: tuple[str, ...] = C.DEFAULT_PARETO_OBJECTIVES
    use_memory: bool = True
    use_ucb: bool = True
    ablation_tag: str = "pareto_full"
    max_rounds: int = 12
    candidates_per_round: int = 5
    max_candidates: int = 60
    max_tokens: int = 200_000
    max_cost_cny: float = 10.0
    max_runtime_s: float = 900.0
    top_k: int = C.CONTROL_TOP_K
    horizon: int = C.DEFAULT_HORIZON
    seed: int = C.SEED
    # STRICT temporal boundary: mining NEVER reads beyond INNER_MINING_END (2021-12-31)
    mining_split_tag: str = "inner_mining_cv"
    mining_cutoff_date: str = C.INNER_MINING_END
    persist_memory: bool = True
    register_accepted: bool = True
    # Phase 3C fairness & Track-H hardening controls
    forbid_raw_extensive_cs: bool = False
    persist_run_records: bool = True
    max_selected_factors: int = 8
    # Phase 3C Part 2 LLM model identity (recorded in run artifacts & reports)
    llm_model: str = C.FACTOR_MINING_LLM_MODEL
    llm_model_version: str = C.FACTOR_MINING_LLM_MODEL_VERSION


# ------------------------------------------------------------------ Deterministic Evolutionary / Template Proposer
def _mutate_formula(
    formula: str,
    rng: random.Random,
    family_fields: list[str],
    forbid_raw_extensive_cs: bool = False,
) -> str:
    """Apply semantically clean AST-preserving mutations (window shift, neutralizer, regime/vol gate, crossover)."""
    op_kind = rng.random()
    # 1. Perturb integer rolling windows
    nums = list(re.finditer(r"(?<=[,\s(])(\d+)(?=\s*\))", formula))
    if op_kind < 0.35 and nums:
        m = rng.choice(nums)
        old_w = int(m.group(1))
        choices = [w for w in WINDOW_CHOICES if w != old_w]
        new_w = rng.choice(choices)
        cand = formula[: m.start(1)] + str(new_w) + formula[m.end(1) :]
        return cand

    # 2. Wrap with low-turnover smoothing (decay_linear / ts_ema / ts_mean)
    if op_kind < 0.55:
        w = rng.choice((10, 20, 40))
        wrapper = rng.choice(("decay_linear", "ts_ema", "ts_mean"))
        return f"sector_neutral({wrapper}({formula}, {w}))"

    # 3. Combine with defensive volatility or downside penalty (tail-risk & turnover awareness)
    if op_kind < 0.78:
        addon = rng.choice(
            [
                "rank(-ts_std(returns, 60))",
                "rank(-ts_std(min(returns, 0), 60))",
                "rank(cfo / assets)",
                "rank(gross_profit / assets)",
                "rank(cash / assets)",
                "rank(-debt / assets)",
                "rank(close / ts_max(high, 120))",
                "rank(pead_car)",
            ]
        )
        sign = rng.choice(("+", "-"))
        return f"sector_neutral(rank({formula}) {sign} 0.5 * {addon})"

    # 4. Regime-condition with VIX or credit spread
    if op_kind < 0.90:
        gate = rng.choice(
            [
                "(vix / ts_mean(vix, 60))",
                "(credit_spread / ts_mean(credit_spread, 60))",
                "(1 / (ts_std(returns, 60) + 0.01))",
            ]
        )
        return f"sector_neutral(rank({formula}) * {gate})"

    # 5. Grammar-guided fresh expression in family fields
    return dsl.random_formula(
        rng,
        max_depth=3,
        allowed_fields=dsl.PIT_FULL_FIELDS,
        prefer_fields=family_fields,
        forbid_raw_extensive_cs=forbid_raw_extensive_cs,
    )


def _crossover_formulas(parent_a: str, parent_b: str, rng: random.Random) -> str:
    """Combine two Pareto Front-0/Front-1 parent signals via rank blending or multiplication."""
    if rng.random() < 0.65:
        w = rng.choice((0.5, 0.7, 1.0))
        return f"sector_neutral(rank({parent_a}) + {w} * rank({parent_b}))"
    return f"sector_neutral(rank({parent_a}) * rank({parent_b}))"


class DeterministicProposer:
    """Zero-LLM hypothesis & formula proposer supporting memory-guided evolution + fair random control."""

    def __init__(self, mode: str, seed: int, forbid_raw_extensive_cs: bool = False):
        self.mode = mode
        self.rng = random.Random(seed)
        self.forbid_raw_extensive_cs = forbid_raw_extensive_cs
        self._template_cursors: dict[str, int] = {f: 0 for f in RESEARCH_FAMILIES}
        # Seed-dependent template ordering ensures genuinely independent exploration across multi-seed runs
        self._shuffled_templates: dict[str, list[str]] = {}
        for fam, info in RESEARCH_FAMILIES.items():
            tlist = list(info["templates"])
            if seed != C.SEED:
                self.rng.shuffle(tlist)
            self._shuffled_templates[fam] = tlist

    def propose(
        self,
        *,
        family: str,
        n_candidates: int,
        parents: list[dict[str, Any]],
        avoided_genes: set[str],
        seen_canonicals: set[str],
        use_memory: bool,
    ) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        fam_info = RESEARCH_FAMILIES[family]
        fam_fields = list(fam_info["fields"])

        if self.mode == "random":
            for i in range(n_candidates):
                for _ in range(40):
                    f = dsl.random_formula(
                        self.rng,
                        max_depth=3,
                        allowed_fields=dsl.PIT_FULL_FIELDS,
                        forbid_raw_extensive_cs=self.forbid_raw_extensive_cs,
                    )
                    try:
                        p = dsl.parse(
                            f,
                            allowed_fields=dsl.PIT_FULL_FIELDS,
                            allow_core99_text=False,
                            check_dimensions=True,
                            require_scale_invariant=True,
                            forbid_raw_extensive_cs=self.forbid_raw_extensive_cs,
                        )
                        if p.canonical not in seen_canonicals:
                            seen_canonicals.add(p.canonical)
                            out.append(
                                {
                                    "hypothesis": f"Random AST grammar draw (control baseline #{i+1})",
                                    "formula": p.formula,
                                    "generation_op": "random_grammar",
                                }
                            )
                            break
                    except dsl.FormulaError:
                        continue
            return out

        templates = self._shuffled_templates[family]
        cur = self._template_cursors[family]

        for slot in range(n_candidates):
            cand_formula: str | None = None
            gen_op = "template"
            hyp = f"{fam_info['label']}: {fam_info['description']}"

            for attempt in range(35):
                # Memory-enabled runs exploit successful parents via crossover & targeted mutation
                if use_memory and parents and (slot >= 1 or cur >= len(templates)):
                    if len(parents) >= 2 and self.rng.random() < 0.40:
                        pa, pb = self.rng.sample(parents[: min(len(parents), 8)], 2)
                        raw = _crossover_formulas(pa["formula"], pb["formula"], self.rng)
                        gen_op = "pareto_crossover"
                        hyp = f"Synergistic crossover of top parents ({pa['family']} x {pb['family']})"
                    else:
                        pa = self.rng.choice(parents[: min(len(parents), 8)])
                        raw = _mutate_formula(pa["formula"], self.rng, fam_fields, self.forbid_raw_extensive_cs)
                        gen_op = "memory_mutation"
                        hyp = f"Targeted mutation of high-performing {pa['family']} parent"
                elif cur < len(templates) and attempt == 0:
                    raw = templates[cur]
                    cur += 1
                    gen_op = "domain_template"
                else:
                    # Mutate a family template or draw domain-focused grammar expression
                    if self.rng.random() < 0.65:
                        base_t = self.rng.choice(templates)
                        raw = _mutate_formula(base_t, self.rng, fam_fields, self.forbid_raw_extensive_cs)
                        gen_op = "template_mutation"
                    else:
                        raw = dsl.random_formula(
                            self.rng,
                            max_depth=3,
                            allowed_fields=dsl.PIT_FULL_FIELDS,
                            prefer_fields=fam_fields,
                            forbid_raw_extensive_cs=self.forbid_raw_extensive_cs,
                        )
                        gen_op = "domain_grammar"

                try:
                    p = dsl.parse(
                        raw,
                        allowed_fields=dsl.PIT_FULL_FIELDS,
                        allow_core99_text=False,
                        check_dimensions=True,
                        require_scale_invariant=True,
                        forbid_raw_extensive_cs=self.forbid_raw_extensive_cs,
                    )
                except dsl.FormulaError:
                    continue
                if p.canonical in seen_canonicals:
                    continue
                if use_memory and avoided_genes and (p.core_genes & avoided_genes) and attempt < 25:
                    continue
                cand_formula = p.formula
                seen_canonicals.add(p.canonical)
                break

            if cand_formula:
                out.append({"hypothesis": hyp, "formula": cand_formula, "generation_op": gen_op})

        self._template_cursors[family] = cur
        return out


# Fixed economic nadir & utopia bounds per objective so 4D+ Hypervolume is strictly
# positive and strictly monotonic across rounds (giving UCB1 a genuine ΔHV bandit signal!)
HV_OBJECTIVE_BOUNDS: dict[str, tuple[float, float]] = {
    "J1_cross_ic": (-0.05, 0.30),
    "J2_topk_excess": (-0.12, 0.25),
    "J3_downside_avoid": (-0.05, 0.20),
    "J4_net_efficiency": (-0.50, 2.00),
    "J5_marginal_synergy": (-0.30, 0.40),
    "J6_regime_complement": (-0.30, 0.40),
}

# DeepSeek official API peak pricing in CNY per 1M tokens: (cache_hit_in, cache_miss_in, output)
# Note: `deepseek-flash` (DeepSeek-V4.1-Flash-1214) is 50% cheaper during off-peak hours (0.02 / 1.0 / 4.0 CNY/1M);
# conservative peak rates are used for budget safety caps.
DEEPSEEK_PRICES_CNY: dict[str, tuple[float, float, float]] = {
    "deepseek-chat": (0.5, 2.0, 8.0),
    "deepseek-flash": (0.04, 2.0, 8.0),
    "deepseek-reasoner": (0.5, 4.0, 16.0),
    "deepseek-v4-pro": (0.3, 9.0, 27.0),
}

DEEPSEEK_MODEL_VERSIONS: dict[str, str] = {
    "deepseek-flash": "DeepSeek-V4.1-Flash-1214",
    "deepseek-reasoner": "DeepSeek-Reasoner",
    "deepseek-chat": "DeepSeek-Chat",
    "deepseek-v4-pro": "DeepSeek-V4-Pro",
}


def _estimate_deepseek_cost_cny(model: str, usage: dict[str, Any]) -> tuple[int, float]:
    """Compute exact CNY API cost from DeepSeek OpenAI-compatible usage payload."""
    prompt_tot = int(usage.get("prompt_tokens", 0) or 0)
    comp_tot = int(usage.get("completion_tokens", 0) or 0)
    hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = int(usage.get("prompt_cache_miss_tokens", max(0, prompt_tot - hit)) or 0)
    if hit + miss == 0 and prompt_tot > 0:
        miss = prompt_tot
    total_tokens = int(usage.get("total_tokens", prompt_tot + comp_tot) or (prompt_tot + comp_tot))
    p_hit, p_miss, p_out = DEEPSEEK_PRICES_CNY.get(model, (0.5, 4.0, 16.0))
    cost = (hit * p_hit + miss * p_miss + comp_tot * p_out) / 1_000_000.0
    return total_tokens, float(cost)


# ------------------------------------------------------------------ DeepSeek LLM Adapter (Hard-Budget Gated)
class LLMProposerAdapter:
    """DeepSeek OpenAI-compatible proposer with dimensional instructions, RD-Agent memory, and 1-step repair."""

    def __init__(
        self,
        llm_client: Any | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        deep_model: str | None = None,
        fast_model: str | None = None,
        model_version: str | None = None,
    ):
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv(C.ROOT / ".env", override=False)
        except Exception:
            pass
        self._client = llm_client
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        # Unified Phase 3C Part 2 default: `deepseek-flash` -> DeepSeek V4.1 Flash 1214
        self.deep_model = deep_model or C.FACTOR_MINING_LLM_MODEL
        self.fast_model = fast_model or C.FACTOR_MINING_LLM_REPAIR_MODEL
        self.model_version = model_version or DEEPSEEK_MODEL_VERSIONS.get(self.deep_model, C.FACTOR_MINING_LLM_MODEL_VERSION)
        self.usage_log: list[dict[str, Any]] = []

    def _call_deepseek_http(self, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 2400) -> tuple[str, int, float, dict[str, Any]]:
        import requests

        if self._client is not None:
            resp = self._client.invoke(f"{system_prompt}\n\n{user_prompt}")
            text = resp.content if hasattr(resp, "content") else str(resp)
            u = getattr(resp, "usage_metadata", None) or {}
            tk, cst = _estimate_deepseek_cost_cny(model, u if isinstance(u, dict) else {})
            return text, tk, cst, u if isinstance(u, dict) else {}

        if not self.api_key:
            raise RuntimeError("Missing LLM_API_KEY / DEEPSEEK_API_KEY in environment.")

        url = f"{self.base_url}/chat/completions"
        # Reserve >= 8192 output tokens for reasoning/flash models so JSON output is never truncated
        eff_max = max(max_tokens, 8192) if ("reasoner" in model.lower() or "flash" in model.lower()) else max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": eff_max,
        }
        if "reasoner" not in model.lower():
            payload["temperature"] = 0.7
            payload["response_format"] = {"type": "json_object"}
        else:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        r = requests.post(url, headers=headers, json=payload, timeout=180)
        if r.status_code == 400 and "response_format" in r.text:
            payload.pop("response_format", None)
            r = requests.post(url, headers=headers, json=payload, timeout=180)
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        text = str(msg.get("content") or "").strip()
        usage = data.get("usage") or {}
        tk, cst = _estimate_deepseek_cost_cny(model, usage)
        self.usage_log.append(
            {
                "model": model,
                "model_version": DEEPSEEK_MODEL_VERSIONS.get(model, self.model_version),
                "finish_reason": data["choices"][0].get("finish_reason"),
                "usage": usage,
                "tokens": tk,
                "cost_cny": round(cst, 6),
            }
        )
        return text, tk, cst, usage

    def _parse_json_proposals(self, text: str) -> list[dict[str, str]]:
        # Accept either {"candidates": [...]} or bare JSON array [...]
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
        obj = None
        try:
            obj = json.loads(cleaned)
        except Exception:
            m = re.search(r"\{.*\}|\[.*\]", cleaned, re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except Exception:
                    obj = None
        items = obj.get("candidates", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        out = []
        for x in items:
            if isinstance(x, dict) and x.get("formula"):
                out.append(
                    {
                        "hypothesis": str(x.get("hypothesis") or x.get("economic_logic") or "").strip(),
                        "formula": str(x["formula"]).strip(),
                        "generation_op": "llm_deepseek",
                    }
                )
        return out

    def propose(
        self,
        *,
        family: str,
        n_candidates: int,
        memory_summary: dict[str, Any],
        objectives: tuple[str, ...],
        parents: list[dict[str, Any]] | None = None,
        seen_canonicals: set[str] | None = None,
        mode: str = "pareto",
        forbid_raw_extensive_cs: bool = True,
    ) -> tuple[list[dict[str, str]], int, float, int]:
        """Generate `n_candidates` dimensionally valid economic alpha hypotheses + formulas via DeepSeek.

        Returns `(proposals, total_tokens, total_cost_cny, repair_count)`.
        """
        fam_info = RESEARCH_FAMILIES[family]
        if mode == "single_ic":
            obj_desc = (
                "OPTIMIZATION OBJECTIVE (Single-Objective Rank IC):\n"
                "- Maximize full cross-sectional 5-day Rank IC and ICIR across S&P 500 PIT constituents (2011-2021).\n"
                "- Must be statistically significant (Newey-West HAC p < 0.05) and low-correlation (|corr| <= 0.65) with standard 32 factors."
            )
        else:
            obj_desc = (
                "OPTIMIZATION OBJECTIVES (4D Pareto Multi-Objective Long-Only Frontier):\n"
                "We optimize 4 conflicting objectives WITHOUT arbitrary weights:\n"
                "  1. J2 Top-K Long Selection Alpha: annualized Top-12 excess return * sqrt(hit rate) vs active S&P 500 equal-weight.\n"
                "  2. J3 Downside Tail Crash Avoidance: ROC-AUC for avoiding left-tail bottom-10% 5-day crashes.\n"
                "  3. J4 Low-Turnover Net-of-Cost Efficiency: Top-12 net Sharpe after 30 bps round-trip friction (10 bps fee + 5 bps slippage/side).\n"
                "  4. J5 Marginal Pool Synergy: incremental out-of-fold gain on top of the existing 32-factor pool.\n"
                "CRITICAL INSIGHT: Pure high-turnover 1-5d reversals fail J4 due to 30 bps friction! Prefer persistent, low-turnover\n"
                "signals (20-252d windows, decay_linear/ts_ema smoothing, PIT fundamental quality/cashflow/valuation ratios, downside semi-volatility,\n"
                "sector-neutral peer comparison, and VIX/credit-spread regime conditioning)."
            )

        system_prompt = (
            "You are a senior quantitative researcher designing economically interpretable, dimensionally valid US equity alpha factors.\n"
            "STRICT RULES:\n"
            "1. Only use whitelisted fields and operators below. Strictly backward-looking (no lookahead).\n"
            "2. STRICT DIMENSIONAL CONSISTENCY (enforced by deterministic compiler):\n"
            "   - NEVER add/subtract different physical units (e.g. NEVER `high + vix`, NEVER `close - assets`, NEVER `returns + volume`).\n"
            "   - Valid dimensionless ratios: `PRICE/PRICE` (`close/delay(close,60)-1`, `(high-low)/close`), `USD_FLOW/USD_STOCK` (`cfo/assets`, `gross_profit/assets`, `(cfo-capex)/mcap`, `(dividends+buybacks)/mcap`), `USD_STOCK/USD_STOCK` (`equity/mcap`, `cash/assets`, `debt/assets`), `VOL_POINTS/VOL_POINTS` (`vix/ts_mean(vix,60)`), `SPREAD_PCT/SPREAD_PCT` (`credit_spread/ts_mean(credit_spread,60)`).\n"
            "   - Wrap quantities in `rank(...)`, `cs_zscore(...)`, `ts_zscore(..., d)`, or `ts_rank(..., d)` before combining different concepts with `+`, `-`, or `*`.\n"
            "   - Output MUST be scale-invariant (never raw share price, raw dollar net_income, or raw market cap without ratio/rank/log).\n"
            "   - Wrap cross-sectional signals in `sector_neutral(...)` where appropriate to strip GICS sector bets.\n"
            "3. STRICT COMPLEXITY BUDGET: Keep EVERY formula concise — at most 20 AST nodes and nesting depth <= 6 (usually 2-5 operators total). Overly nested formulas (>30 nodes or depth >7) are strictly rejected.\n"
            "   Good concise examples:\n"
            "     - `sector_neutral(rank(cfo / assets) - rank(ts_std(returns, 60)))`\n"
            "     - `sector_neutral(rank((cfo - capex) / mcap) * (vix / ts_mean(vix, 60)))`\n"
            "     - `-sector_neutral(ts_std(min(returns, 0), 60) / (ts_std(returns, 60) + 0.001))`\n"
            "4. Every candidate MUST have a concise, testable economic hypothesis explaining WHY it works.\n"
            "5. Respond ONLY with a valid JSON object: {\"candidates\": [{\"hypothesis\": \"...\", \"formula\": \"...\"}]}.\n\n"
            + dsl.grammar_help(dsl.PIT_FULL_FIELDS)
        )

        parent_lines = []
        for p in (parents or [])[:6]:
            ov = p.get("objective_vector") or {}
            parent_lines.append(
                f"  - [{p.get('family')}] rank={p.get('pareto_rank')} J1={ov.get('J1_cross_ic',0):.3f} J2={ov.get('J2_topk_excess',0):.3f} "
                f"J3={ov.get('J3_downside_avoid',0):.3f} J4={ov.get('J4_net_efficiency',0):.2f} | {p.get('formula')}"
            )
        lessons_txt = "\n".join(f"  - {l}" for l in (memory_summary.get("recent_lessons") or [])[-6:]) or "  (none yet)"
        avoid_txt = ", ".join((memory_summary.get("avoided_genes") or [])[:12]) or "(none)"

        user_prompt = (
            f"{obj_desc}\n\n"
            f"ASSIGNED RESEARCH FAMILY: {family} — {fam_info['label']}\n"
            f"Focus description: {fam_info['description']}\n"
            f"Suggested fields: {', '.join(fam_info['fields'])}\n\n"
            f"CURRENT TOP FRONT PARENTS (mutate/improve or create complementary orthogonal signals):\n"
            + ("\n".join(parent_lines) if parent_lines else "  (first rounds — explore diverse high-conviction mechanisms)")
            + f"\n\nAVOID OVER-USED / FAILING CORE GENES: {avoid_txt}\n"
            f"RECENT FAILURE LESSONS (2011-2021 inner CV ONLY):\n{lessons_txt}\n\n"
            f"Propose EXACTLY {n_candidates} distinct, original, dimensionally valid, economically motivated alpha factors "
            f"in JSON format {{\"candidates\": [...]}}."
        )

        # Two-stage DeepSeek synthesis:
        # 1) deepseek-reasoner proposes economically grounded hypotheses & concise formulas
        # 2) deepseek-chat repairs any syntax/dimensional/complexity rejections & fills remaining slots
        text, tot_tk, tot_cost, _ = self._call_deepseek_http(self.deep_model, system_prompt, user_prompt, max_tokens=8192)
        raw_props = self._parse_json_proposals(text)
        if not raw_props and self.fast_model != self.deep_model:
            f_text, f_tk, f_cost, _ = self._call_deepseek_http(self.fast_model, system_prompt, user_prompt, max_tokens=2000)
            tot_tk += f_tk
            tot_cost += f_cost
            raw_props = self._parse_json_proposals(f_text)

        valid_props: list[dict[str, str]] = []
        failed_for_repair: list[tuple[dict[str, str], str]] = []
        seen = seen_canonicals if seen_canonicals is not None else set()

        for prop in raw_props:
            try:
                p = dsl.parse(
                    prop["formula"],
                    allowed_fields=dsl.PIT_FULL_FIELDS,
                    allow_core99_text=False,
                    check_dimensions=True,
                    require_scale_invariant=True,
                    forbid_raw_extensive_cs=forbid_raw_extensive_cs,
                )
                if p.canonical in seen:
                    failed_for_repair.append((prop, "duplicate canonical formula already tested"))
                else:
                    seen.add(p.canonical)
                    valid_props.append({"hypothesis": prop["hypothesis"], "formula": p.formula, "generation_op": "llm_deepseek"})
            except dsl.FormulaError as exc:
                failed_for_repair.append((prop, str(exc)))

        # Fast 1-step repair / top-up using deepseek-chat so every round yields clean candidates
        repairs = 0
        if len(valid_props) < n_candidates:
            need = n_candidates - len(valid_props)
            err_lines = "\n".join(
                f"  {i+1}. formula=`{pr['formula']}` -> ERROR: {err} (hypothesis: {pr['hypothesis']})"
                for i, (pr, err) in enumerate(failed_for_repair[:need])
            )
            rep_prompt = (
                f"Generate/fix EXACTLY {need} concise, dimensionally valid alpha formula(s) for family '{family}' "
                f"(each <= 20 AST nodes, depth <= 6, scale-invariant).\n"
                + (f"Previous invalid drafts to repair:\n{err_lines}\n\n" if err_lines else "")
                + "Return ONLY JSON {\"candidates\": [{\"hypothesis\": \"...\", \"formula\": \"...\"}]}."
            )
            try:
                r_text, r_tk, r_cost, _ = self._call_deepseek_http(self.fast_model, system_prompt, rep_prompt, max_tokens=1400)
                tot_tk += r_tk
                tot_cost += r_cost
                for rprop in self._parse_json_proposals(r_text):
                    if len(valid_props) >= n_candidates:
                        break
                    try:
                        p = dsl.parse(
                            rprop["formula"],
                            allowed_fields=dsl.PIT_FULL_FIELDS,
                            allow_core99_text=False,
                            check_dimensions=True,
                            require_scale_invariant=True,
                            forbid_raw_extensive_cs=forbid_raw_extensive_cs,
                        )
                        if p.canonical not in seen:
                            seen.add(p.canonical)
                            repairs += 1
                            valid_props.append({"hypothesis": rprop["hypothesis"], "formula": p.formula, "generation_op": "llm_deepseek_repaired"})
                    except dsl.FormulaError:
                        continue
            except Exception as exc:
                log.warning("LLM repair call failed: %s", exc)

        return valid_props[:n_candidates], tot_tk, tot_cost, repairs


# ------------------------------------------------------------------ Main Mining Runner
class FactorMiningRunner:
    """Stateful, resumable, budget-controlled Multi-Objective Factor Mining Engine."""

    def __init__(
        self,
        panel: PITWidePanel,
        registry: FactorRegistry,
        evaluator: FactorEvaluationEngine,
        config: MiningConfig,
        existing_formulas: list[tuple[str, str]] | None = None,
        llm_client: Any | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        single_eval_cache: dict[str, dict[str, Any]] | None = None,
    ):
        self.panel = panel
        self.registry = registry
        self.evaluator = evaluator
        self.cfg = config
        self.existing_formulas = list(existing_formulas or [])
        self.progress_cb = progress_cb
        # Optional pure single-factor inner-split cache keyed strictly by (snapshot_id, split_tag, canonical_ast)
        self._single_eval_cache: dict[str, dict[str, Any]] = single_eval_cache if single_eval_cache is not None else {}

        # Enforce hard temporal boundary: mining NEVER reads past INNER_MINING_END
        if pd.Timestamp(self.cfg.mining_cutoff_date) > pd.Timestamp(C.INNER_MINING_END):
            raise ValueError(
                f"Temporal violation: mining_cutoff_date {self.cfg.mining_cutoff_date} > INNER_MINING_END {C.INNER_MINING_END}"
            )

        self.active_objectives: tuple[str, ...] = (
            ("J1_cross_ic",) if self.cfg.mode == "single_ic" else tuple(self.cfg.objectives)
        )
        self.memory = ResearchMemoryManager(
            registry=registry,
            universe_id=panel.universe_id,
            split_tag=self.cfg.mining_split_tag,
            cutoff_date=self.cfg.mining_cutoff_date,
            use_memory=self.cfg.use_memory and (self.cfg.mode != "random"),
            use_ucb=self.cfg.use_ucb and (self.cfg.mode != "random"),
        )
        self.det_proposer = DeterministicProposer(
            mode=self.cfg.mode, seed=self.cfg.seed, forbid_raw_extensive_cs=self.cfg.forbid_raw_extensive_cs
        )
        self.llm_proposer = (
            LLMProposerAdapter(
                llm_client,
                deep_model=self.cfg.llm_model,
                fast_model=self.cfg.llm_model,
                model_version=self.cfg.llm_model_version,
            )
            if self.cfg.proposer_mode == "llm"
            else None
        )
        self._pause_requested = False

        # Truncated DSL data strictly <= mining_cutoff_date (physically impossible to read future dates!)
        self._inner_dsl_data = panel.dsl_data(end_date=self.cfg.mining_cutoff_date)

    def request_pause(self) -> None:
        self._pause_requested = True

    def _checkpoint_path(self, run_id: str) -> Path:
        d = self.registry.reports_dir / "mining_checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{run_id}.json"

    def _save_run_state(
        self,
        run_id: str,
        status: str,
        round_idx: int,
        candidates_all: list[dict[str, Any]],
        accepted_pool: list[dict[str, Any]],
        pareto_front: list[dict[str, Any]],
        tokens_used: int,
        cost_cny: float,
        started_at: str,
        runtime_s: float,
        stop_reason: str = "",
    ) -> dict[str, Any]:
        progress = {
            "round": round_idx,
            "max_rounds": self.cfg.max_rounds,
            "candidates_evaluated": len(candidates_all),
            "max_candidates": self.cfg.max_candidates,
            "passed_gates": len(accepted_pool),
            "pareto_front_size": len(pareto_front),
            "tokens_used": tokens_used,
            "cost_cny": round(cost_cny, 4),
            "runtime_s": round(runtime_s, 2),
            "stop_reason": stop_reason,
            "memory_snapshot": self.memory.snapshot_dict(),
        }
        run_row = {
            "run_id": run_id,
            "status": status,
            "universe_id": self.panel.universe_id,
            "snapshot_id": self.panel.snapshot_id,
            "mode": self.cfg.mode,
            "proposer_mode": self.cfg.proposer_mode,
            "objectives_json": json.dumps(list(self.active_objectives)),
            "budget_json": json.dumps(
                {
                    "max_rounds": self.cfg.max_rounds,
                    "max_candidates": self.cfg.max_candidates,
                    "max_tokens": self.cfg.max_tokens,
                    "max_cost_cny": self.cfg.max_cost_cny,
                    "use_memory": self.cfg.use_memory,
                    "use_ucb": self.cfg.use_ucb,
                }
            ),
            "progress_json": json.dumps(progress, ensure_ascii=False),
            "pareto_front_json": json.dumps(
                [
                    {
                        "candidate_id": c["candidate_id"],
                        "factor_id": c.get("factor_id", c["candidate_id"]),
                        "family": c["family"],
                        "formula": c["formula"],
                        "hypothesis": c["hypothesis"],
                        "pareto_rank": c.get("pareto_rank", 0),
                        "crowding_distance": c.get("crowding_distance", 0.0),
                        "objective_vector": c["objective_vector"],
                        "metrics": c["metrics"],
                    }
                    for c in pareto_front
                ],
                ensure_ascii=False,
            ),
            "ablation_tag": self.cfg.ablation_tag,
            "max_data_date": self.cfg.mining_cutoff_date,
            "started_at": started_at,
            "updated_at": utc_now_iso(),
        }
        if self.cfg.persist_run_records:
            self.registry.upsert_rows("mining_runs", [run_row], key_cols=["run_id"])
            ckpt = {
                "run_id": run_id,
                "status": status,
                "round_idx": round_idx,
                "started_at": started_at,
                "tokens_used": tokens_used,
                "cost_cny": cost_cny,
                "candidates_all": candidates_all,
                "accepted_pool": accepted_pool,
                "pareto_front": pareto_front,
                "stop_reason": stop_reason,
                "config": self.cfg.__dict__,
            }
            self._checkpoint_path(run_id).write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")
        if self.progress_cb:
            self.progress_cb(progress)
        return run_row

    def run(self, resume_run_id: str | None = None) -> dict[str, Any]:
        """Execute (or resume from checkpoint) a full multi-objective mining campaign."""
        t0 = time.time()
        rng = random.Random(self.cfg.seed)

        if resume_run_id and self._checkpoint_path(resume_run_id).exists():
            ckpt = json.loads(self._checkpoint_path(resume_run_id).read_text(encoding="utf-8"))
            run_id = resume_run_id
            start_round = int(ckpt["round_idx"]) + 1
            started_at = ckpt["started_at"]
            tokens_used = int(ckpt["tokens_used"])
            cost_cny = float(ckpt["cost_cny"])
            candidates_all: list[dict[str, Any]] = ckpt["candidates_all"]
            accepted_pool: list[dict[str, Any]] = ckpt["accepted_pool"]
        else:
            run_id = resume_run_id or f"mine_{self.cfg.ablation_tag}_{uuid.uuid4().hex[:8]}"
            start_round = 1
            started_at = utc_now_iso()
            tokens_used = 0
            cost_cny = 0.0
            candidates_all = []
            accepted_pool = []

        seen_canonicals: set[str] = set()
        core_gene_counts: dict[str, int] = {}
        accepted_formulas: list[tuple[str, str]] = list(self.existing_formulas)
        accepted_z_map: dict[str, np.ndarray] = {}

        # Rebuild seen & core-gene structures on resume
        for _, fstr in self.existing_formulas:
            try:
                seen_canonicals.add(dsl.parse(fstr, allow_core99_text=True).canonical)
            except dsl.FormulaError:
                pass
        for c in candidates_all:
            if c.get("canonical_ast"):
                seen_canonicals.add(c["canonical_ast"])
        for a in accepted_pool:
            accepted_formulas.append((a["candidate_id"], a["formula"]))
            for cg in a.get("core_genes", []):
                core_gene_counts[cg] = core_gene_counts.get(cg, 0) + 1
            try:
                mat = dsl.evaluate(a["formula"], self._inner_dsl_data, mask_output=True)
                z = dsl.cs_standardize_active(mat, self.panel.active_mask.loc[mat.index])
                full_z = np.full((len(self.panel.dates), len(self.panel.securities)), np.nan, dtype=np.float32)
                full_z[: len(z)] = z.to_numpy(dtype=np.float32)
                accepted_z_map[a["candidate_id"]] = full_z
            except Exception:
                pass

        # Fixed economic nadir & utopia bounds so 4D+ Hypervolume is strictly positive & monotonic
        hv_ref = np.array([HV_OBJECTIVE_BOUNDS.get(o, (-0.2, 1.0))[0] for o in self.active_objectives], dtype=np.float64)
        hv_upper = np.array([HV_OBJECTIVE_BOUNDS.get(o, (-0.2, 1.0))[1] for o in self.active_objectives], dtype=np.float64)

        # Track running Hypervolume for UCB reward signal
        prev_hv = 0.0
        if accepted_pool:
            prev_hv = compute_hypervolume(
                extract_objective_matrix(accepted_pool, self.active_objectives),
                ref_point=hv_ref,
                upper_point=hv_upper,
            )

        stop_reason = "completed"
        status = "completed"
        last_completed_round = start_round - 1
        pareto_front: list[dict[str, Any]] = rank_candidates_pareto(accepted_pool, self.active_objectives) if accepted_pool else []

        # Save initial running state
        self._save_run_state(
            run_id, "running", last_completed_round, candidates_all, accepted_pool, pareto_front,
            tokens_used, cost_cny, started_at, time.time() - t0,
        )

        for r_idx in range(start_round, self.cfg.max_rounds + 1):
            if self._pause_requested:
                status, stop_reason = "paused", "user_paused"
                break
            if len(candidates_all) >= self.cfg.max_candidates:
                stop_reason = "max_candidates_reached"
                break
            if self.cfg.proposer_mode == "llm" and (
                tokens_used >= self.cfg.max_tokens
                or (self.cfg.max_cost_cny > 0 and cost_cny >= self.cfg.max_cost_cny)
            ):
                status, stop_reason = "budget_stopped", "budget_cap_reached"
                break
            if (time.time() - t0) >= self.cfg.max_runtime_s:
                status, stop_reason = "budget_stopped", "runtime_cap_reached"
                break

            family = self.memory.select_family(rng)
            remaining = self.cfg.max_candidates - len(candidates_all)
            n_prop = min(self.cfg.candidates_per_round, remaining)

            # Parent pool = current Pareto Front 0 & Front 1 (for memory-guided crossover/mutation)
            parent_pool = [c for c in pareto_front if c.get("pareto_rank", 99) <= 1] if self.cfg.use_memory else []

            if self.cfg.proposer_mode == "llm" and self.llm_proposer is not None:
                try:
                    proposals, tk, cst, _rep = self.llm_proposer.propose(
                        family=family,
                        n_candidates=n_prop,
                        memory_summary=self.memory.snapshot_dict(),
                        objectives=self.active_objectives,
                        parents=parent_pool,
                        seen_canonicals=seen_canonicals,
                        mode=self.cfg.mode,
                        forbid_raw_extensive_cs=self.cfg.forbid_raw_extensive_cs,
                    )
                    tokens_used += tk
                    cost_cny += cst
                except Exception as exc:
                    status, stop_reason = "paused", f"llm_error: {exc}"
                    self._save_run_state(
                        run_id, status, last_completed_round, candidates_all, accepted_pool, pareto_front,
                        tokens_used, cost_cny, started_at, time.time() - t0, stop_reason,
                    )
                    break
            else:
                proposals = self.det_proposer.propose(
                    family=family,
                    n_candidates=n_prop,
                    parents=parent_pool,
                    avoided_genes=self.memory.avoided_genes(),
                    seen_canonicals=seen_canonicals,
                    use_memory=self.cfg.use_memory,
                )

            round_rows_to_save: list[dict[str, Any]] = []
            for prop in proposals:
                if len(candidates_all) >= self.cfg.max_candidates:
                    break
                cid = f"cand_{run_id[-6:]}_{len(candidates_all) + 1:03d}"
                formula = prop["formula"]
                hypothesis = prop["hypothesis"]

                cand_rec: dict[str, Any] = {
                    "candidate_id": cid,
                    "run_id": run_id,
                    "round_idx": r_idx,
                    "family": family,
                    "hypothesis": hypothesis,
                    "formula": formula,
                    "canonical_ast": "",
                    "core_gene_hash": "",
                    "core_genes": [],
                    "repair_count": 0,
                    "stage_reached": "syntax",
                    "status": "rejected",
                    "failure_taxonomy": "",
                    "reason": "",
                    "objective_vector": {o: 0.0 for o in C.ALL_OBJECTIVES},
                    "pareto_rank": 99,
                    "crowding_distance": 0.0,
                    "metrics": {},
                    "created_at": utc_now_iso(),
                }

                # Gate 1: AST safety, dimensional unit consistency, scale-invariance & core99-text isolation
                try:
                    parsed = dsl.parse(
                        formula,
                        allowed_fields=dsl.PIT_FULL_FIELDS,
                        allow_core99_text=False,
                        check_dimensions=True,
                        require_scale_invariant=True,
                        forbid_raw_extensive_cs=self.cfg.forbid_raw_extensive_cs,
                    )
                except dsl.FormulaError as exc:
                    msg_e = str(exc)
                    cand_rec["failure_taxonomy"] = (
                        "dimensional_mismatch"
                        if ("dimensional" in msg_e or "scale-dependent" in msg_e or "extensive scale leak" in msg_e)
                        else "syntax"
                    )
                    cand_rec["reason"] = msg_e
                    candidates_all.append(cand_rec)
                    round_rows_to_save.append(cand_rec)
                    continue

                cand_rec["canonical_ast"] = parsed.canonical
                cand_rec["core_gene_hash"] = parsed.core_gene_hash
                cand_rec["core_genes"] = sorted(parsed.core_genes)

                # Gate 2: Structural & Core-Gene deduplication
                is_dup, dup_reason, max_sim = self.registry.check_duplicate(
                    parsed.formula, accepted_formulas, existing_core_gene_counts=core_gene_counts
                )
                if is_dup:
                    cand_rec["stage_reached"] = "dedup"
                    cand_rec["failure_taxonomy"] = "core_gene_cap" if "core gene" in dup_reason else "duplicate"
                    cand_rec["reason"] = dup_reason
                    candidates_all.append(cand_rec)
                    round_rows_to_save.append(cand_rec)
                    self.memory.record_outcome(
                        family=family, candidate_id=cid, formula=parsed.formula, core_genes=list(parsed.core_genes),
                        accepted=False, reward=0.0, failure_taxonomy=cand_rec["failure_taxonomy"],
                        reason=dup_reason, persist=self.cfg.persist_memory,
                    )
                    continue

                # Gate 3 & Gate 4a: Pure single-factor inner evaluation (cached strictly by snapshot + split + canonical AST;
                # store ONLY lightweight scalar metrics in cache — never large (T,N) float arrays — to keep RAM < 1 GB!)
                s_key = f"{self.panel.snapshot_id}|{self.cfg.mining_split_tag}|{parsed.canonical}"
                cached_single = self._single_eval_cache.get(s_key)
                inner_mat = None
                full_z = None
                if cached_single is not None:
                    ev_base = cached_single
                else:
                    try:
                        inner_mat = dsl.evaluate(parsed, self._inner_dsl_data, mask_output=True)
                    except Exception as exc:
                        cand_rec["stage_reached"] = "compute"
                        cand_rec["failure_taxonomy"] = "compute_error"
                        cand_rec["reason"] = str(exc)
                        candidates_all.append(cand_rec)
                        round_rows_to_save.append(cand_rec)
                        continue

                    ev_base = self.evaluator.evaluate_factor(
                        cid,
                        inner_mat,
                        split_tag=self.cfg.mining_split_tag,
                        compute_neutral=False,
                        compute_marginal=False,  # mathematically exact short-circuit: compute J5 only if hard gates pass!
                        compute_all_horizons=False,
                        fast_mining_mode=True,
                        extra_pool_z=None,
                        extra_pool_dict=None,
                    )
                    self._single_eval_cache[s_key] = ev_base

                # Helper to lazily materialize standardized full_z only when needed (extra corr or surviving gates)
                def _get_full_z() -> np.ndarray:
                    nonlocal inner_mat, full_z
                    if full_z is None:
                        if inner_mat is None:
                            inner_mat = dsl.evaluate(parsed, self._inner_dsl_data, mask_output=True)
                        z_inner = dsl.cs_standardize_active(inner_mat, self.panel.active_mask.loc[inner_mat.index])
                        full_z = np.full((len(self.panel.dates), len(self.panel.securities)), np.nan, dtype=np.float32)
                        full_z[: len(z_inner)] = z_inner.to_numpy(dtype=np.float32)
                    return full_z

                # Check correlation against running accepted pool ONLY if base gates aren't already failed
                max_corr = float(ev_base["max_corr_library"])
                max_corr_with = str(ev_base["max_corr_with"])
                if (
                    accepted_z_map
                    and ev_base["leakage_passed"]
                    and ev_base["coverage_all"] >= C.MIN_COVERAGE
                    and not ev_base["coverage_bias_flag"]
                    and max_corr <= C.MAX_ABS_CORR
                ):
                    s_dt, e_dt = C.SPLIT_BOUNDS[self.cfg.mining_split_tag]
                    sp_mask = (self.panel.dates >= pd.Timestamp(s_dt)) & (self.panel.dates <= pd.Timestamp(e_dt))
                    c_extra, w_extra = self.evaluator.max_library_correlation(
                        _get_full_z().astype(np.float64), sp_mask, extra_pool=accepted_z_map, include_base=False
                    )
                    if c_extra > max_corr:
                        max_corr, max_corr_with = float(c_extra), str(w_extra)

                ev_res = dict(ev_base)
                ev_res["max_corr_library"] = max_corr
                ev_res["max_corr_with"] = max_corr_with

                obj_vec = {
                    "J1_cross_ic": ev_res["j1_cross_ic"],
                    "J2_topk_excess": ev_res["j2_topk_excess"],
                    "J3_downside_avoid": ev_res["j3_downside_avoid"],
                    "J4_net_efficiency": ev_res["j4_net_efficiency"],
                    "J5_marginal_synergy": ev_res["j5_marginal_synergy"],
                    "J6_regime_complement": ev_res["j6_regime_complement"],
                }
                cand_rec["objective_vector"] = obj_vec
                cand_rec["metrics"] = {
                    "rank_ic_aligned": ev_res["rank_ic_aligned"],
                    "rank_icir": ev_res["rank_icir"],
                    "effective_direction": ev_res["effective_direction"],
                    "nw_tstat": ev_res["nw_tstat"],
                    "nw_pvalue": ev_res["nw_pvalue"],
                    "topk_excess_ann": ev_res["topk_excess_ann"],
                    "topk_net_excess_ann": ev_res["topk_net_excess_ann"],
                    "topk_hit_rate": ev_res["topk_hit_rate"],
                    "net_sharpe": ev_res["net_sharpe"],
                    "turnover_mean": ev_res["turnover_mean"],
                    "downside_auc": ev_res["downside_auc"],
                    "coverage_all": ev_res["coverage_all"],
                    "coverage_gap": ev_res["coverage_gap"],
                    "max_corr_library": ev_res["max_corr_library"],
                    "max_corr_with": ev_res["max_corr_with"],
                    "marginal_ic_gain": ev_res["marginal_ic_gain"],
                    "marginal_topk_gain": ev_res["marginal_topk_gain"],
                    "subtree_sim_max": round(max_sim, 3),
                }

                # Hard Deterministic Gates (Coverage, Coverage Parity, Redundancy, Statistical Credibility)
                fail_tax, fail_reason = "", ""
                if not ev_res["leakage_passed"]:
                    fail_tax, fail_reason = "leakage_fail", "failed zero-leakage sanity check"
                elif ev_res["coverage_all"] < C.MIN_COVERAGE:
                    fail_tax, fail_reason = "low_coverage", f"coverage {ev_res['coverage_all']:.2%} < {C.MIN_COVERAGE:.0%}"
                elif ev_res["coverage_bias_flag"]:
                    fail_tax, fail_reason = "coverage_bias", f"core99 vs non99 coverage gap {ev_res['coverage_gap']:.2%} > {C.MAX_SUBGROUP_COVERAGE_GAP:.0%}"
                elif ev_res["max_corr_library"] > C.MAX_ABS_CORR:
                    fail_tax, fail_reason = "high_corr", f"|corr|={ev_res['max_corr_library']:.2f} > {C.MAX_ABS_CORR:.2f} with {ev_res['max_corr_with']}"
                elif ev_res["nw_pvalue"] > 0.10 and self.cfg.mode == "single_ic":
                    fail_tax, fail_reason = "nw_insignificant", f"Newey-West p={ev_res['nw_pvalue']:.4f} > 0.10"
                elif self.cfg.mode == "pareto" and (
                    ev_res["nw_pvalue"] > 0.20 and ev_res["topk_net_excess_ann"] <= 0.0 and ev_res["downside_auc"] <= 0.515
                ):
                    fail_tax, fail_reason = "weak_multi_signal", (
                        f"neither NW-significant (p={ev_res['nw_pvalue']:.3f}) nor positive Top-K net ({ev_res['topk_net_excess_ann']:+.2%}) / tail-avoid ({ev_res['downside_auc']:.3f})"
                    )
                elif self.cfg.mode == "pareto" and ev_res["turnover_mean"] > 0.92 and ev_res["net_sharpe"] < 0.30:
                    fail_tax, fail_reason = "high_turnover", f"excessive turnover {ev_res['turnover_mean']:.2f} with low net Sharpe {ev_res['net_sharpe']:.2f}"

                if fail_tax:
                    cand_rec["stage_reached"] = "statistical_gate"
                    cand_rec["failure_taxonomy"] = fail_tax
                    cand_rec["reason"] = fail_reason
                    candidates_all.append(cand_rec)
                    round_rows_to_save.append(cand_rec)
                    self.memory.record_outcome(
                        family=family, candidate_id=cid, formula=parsed.formula, core_genes=list(parsed.core_genes),
                        accepted=False, reward=0.0, failure_taxonomy=fail_tax, reason=fail_reason,
                        persist=self.cfg.persist_memory,
                    )
                    continue

                # Gate 4b: Compute conditional marginal Ridge pool synergy ONLY for survivors when Pareto/J5/J6 is active!
                fz_surv = _get_full_z()
                if self.cfg.mode == "pareto" or any(o in ("J5_marginal_synergy", "J6_regime_complement") for o in self.active_objectives):
                    marginal = self.evaluator._marginal_pool_synergy(
                        fz_surv.astype(np.float64),
                        int(ev_res["effective_direction"]),
                        self.cfg.horizon,
                        extra_pool_z=list(accepted_z_map.values()),
                    )
                    j5_val = float(marginal["marginal_ic_gain"] * 25.0 + marginal["marginal_topk_net_gain"] * 2.0)
                    worst_ortho = min(
                        marginal["ortho_ic_high_vol"],
                        marginal["ortho_ic_low_vol"],
                        marginal["ortho_ic_bear"],
                        marginal["ortho_ic_bull"],
                    )
                    j6_val = float(worst_ortho * 10.0 + marginal["stress_pool_ic_gain"] * 25.0)
                    cand_rec["objective_vector"]["J5_marginal_synergy"] = round(j5_val, 5)
                    cand_rec["objective_vector"]["J6_regime_complement"] = round(j6_val, 5)
                    cand_rec["metrics"]["marginal_ic_gain"] = marginal["marginal_ic_gain"]
                    cand_rec["metrics"]["marginal_topk_gain"] = marginal["marginal_topk_net_gain"]

                # Candidate passed deterministic statistical & independence gates!
                cand_rec["stage_reached"] = "pareto_pool"
                cand_rec["status"] = "accepted"
                accepted_pool.append(cand_rec)
                accepted_formulas.append((cid, parsed.formula))
                for cg in parsed.core_genes:
                    core_gene_counts[cg] = core_gene_counts.get(cg, 0) + 1

                # Add to running accepted z-pool so subsequent candidates must bring marginal synergy
                accepted_z_map[cid] = fz_surv

                # Re-rank Pareto frontier & compute strictly monotonic Hypervolume Improvement ΔHV reward
                pareto_front = rank_candidates_pareto(accepted_pool, self.active_objectives)
                new_hv = compute_hypervolume(
                    extract_objective_matrix(accepted_pool, self.active_objectives),
                    ref_point=hv_ref,
                    upper_point=hv_upper,
                )
                delta_hv = max(0.0, new_hv - prev_hv)
                prev_hv = max(prev_hv, new_hv)

                # Update candidate rank & crowding in accepted_pool
                rank_lookup = {c["candidate_id"]: (c["pareto_rank"], c["crowding_distance"]) for c in pareto_front}
                for a in accepted_pool:
                    a["pareto_rank"], a["crowding_distance"] = rank_lookup[a["candidate_id"]]
                cand_rec["pareto_rank"], cand_rec["crowding_distance"] = rank_lookup[cid]

                # Reward signal for UCB1 bandit: ΔHV + small bonus for Front-0 entry
                reward = (
                    float(obj_vec["J1_cross_ic"])
                    if self.cfg.mode == "single_ic"
                    else float(delta_hv * 5.0 + (0.15 if cand_rec["pareto_rank"] == 0 else 0.02))
                )
                self.memory.record_outcome(
                    family=family, candidate_id=cid, formula=parsed.formula, core_genes=list(parsed.core_genes),
                    accepted=True, reward=reward, persist=self.cfg.persist_memory,
                )
                candidates_all.append(cand_rec)
                round_rows_to_save.append(cand_rec)

            # Persist batch of round candidates & checkpoint
            if round_rows_to_save and self.cfg.persist_run_records:
                self.registry.upsert_rows(
                    "mining_candidates",
                    [
                        {
                            "candidate_id": r["candidate_id"],
                            "run_id": r["run_id"],
                            "round_idx": r["round_idx"],
                            "family": r["family"],
                            "hypothesis": r["hypothesis"],
                            "formula": r["formula"],
                            "canonical_ast": r["canonical_ast"],
                            "core_gene_hash": r["core_gene_hash"],
                            "repair_count": r["repair_count"],
                            "stage_reached": r["stage_reached"],
                            "status": r["status"],
                            "failure_taxonomy": r["failure_taxonomy"],
                            "reason": r["reason"],
                            "objective_vector_json": json.dumps(r["objective_vector"]),
                            "pareto_rank": r["pareto_rank"],
                            "crowding_distance": r["crowding_distance"],
                            "metrics_json": json.dumps(r["metrics"]),
                            "created_at": r["created_at"],
                        }
                        for r in round_rows_to_save
                    ],
                    key_cols=["candidate_id"],
                )

            last_completed_round = r_idx
            self._save_run_state(
                run_id, "running", last_completed_round, candidates_all, accepted_pool, pareto_front,
                tokens_used, cost_cny, started_at, time.time() - t0,
            )

        # Post-run Benjamini-Hochberg FDR adjustment across ALL evaluated candidates (honest multiple-testing control!)
        eval_cands = [c for c in candidates_all if c.get("metrics") and "nw_pvalue" in c["metrics"]]
        if eval_cands:
            pvals = [float(c["metrics"]["nw_pvalue"]) for c in eval_cands]
            qvals, _ = apply_bh_fdr(pvals, alpha=C.FDR_ADMISSION_ALPHA)
            for c, qv in zip(eval_cands, qvals):
                c["metrics"]["fdr_qvalue"] = round(float(qv), 5)

        # Final Pareto ranking & diverse subset selection (up to max_selected_factors)
        pareto_front = rank_candidates_pareto(accepted_pool, self.active_objectives) if accepted_pool else []
        selected_subset = (
            select_pareto_subset(accepted_pool, self.active_objectives, max_k=self.cfg.max_selected_factors)
            if accepted_pool
            else []
        )

        # Register accepted Pareto factors into Unified Factor Library & cache full-horizon values
        if self.cfg.register_accepted and selected_subset:
            full_dsl_data = self.panel.dsl_data()
            for idx, c in enumerate(selected_subset, start=1):
                fid = f"ai_{self.cfg.ablation_tag}_{idx:02d}"
                c["factor_id"] = fid
                self.registry.register_factor(
                    factor_id=fid,
                    name=f"AI {self.cfg.ablation_tag} #{idx} ({c['family']})",
                    category="ai_mined",
                    formula=c["formula"],
                    economic_logic=c["hypothesis"],
                    data_sources=["prices_daily", "fundamentals_pit", "filings_pit", "macro_pit"],
                    coverage_scope="sp500_pit_full",
                    generation_mode=f"ai_{self.cfg.proposer_mode}_{self.cfg.mode}",
                    horizon_days=self.cfg.horizon,
                    direction=int(c["metrics"].get("effective_direction", 1)),
                    lifecycle_state="Validated" if c["pareto_rank"] == 0 else "Candidate",
                    mining_run_id=run_id,
                    dsl_parseable=True,
                )
                # Compute full-timeline matrix (strictly backward-looking) and save to cache
                full_mat = dsl.evaluate(c["formula"], full_dsl_data, mask_output=True)
                self.registry.save_factor_value(self.panel.universe_id, self.panel.snapshot_id, fid, full_mat)

        final_hv = (
            compute_hypervolume(
                extract_objective_matrix(accepted_pool, self.active_objectives),
                ref_point=hv_ref,
                upper_point=hv_upper,
            )
            if accepted_pool
            else 0.0
        )
        final_run = self._save_run_state(
            run_id, status, last_completed_round,
            candidates_all, accepted_pool, pareto_front, tokens_used, cost_cny, started_at, time.time() - t0, stop_reason,
        )

        # Failure taxonomy summary
        fail_summary: dict[str, int] = {}
        for c in candidates_all:
            if c["status"] != "accepted":
                ft = c.get("failure_taxonomy") or "other"
                fail_summary[ft] = fail_summary.get(ft, 0) + 1

        return {
            "run_id": run_id,
            "status": status,
            "stop_reason": stop_reason,
            "ablation_tag": self.cfg.ablation_tag,
            "mode": self.cfg.mode,
            "proposer_mode": self.cfg.proposer_mode,
            "llm_model": self.cfg.llm_model if self.cfg.proposer_mode == "llm" else None,
            "llm_model_version": self.cfg.llm_model_version if self.cfg.proposer_mode == "llm" else None,
            "objectives": list(self.active_objectives),
            "universe_id": self.panel.universe_id,
            "snapshot_id": self.panel.snapshot_id,
            "mining_cutoff_date": self.cfg.mining_cutoff_date,
            "candidates_evaluated": len(candidates_all),
            "accepted_count": len(accepted_pool),
            "pareto_front_size": sum(1 for c in pareto_front if c.get("pareto_rank") == 0),
            "hypervolume": round(final_hv, 5),
            "tokens_used": tokens_used,
            "cost_cny": round(cost_cny, 4),
            "runtime_s": round(time.time() - t0, 2),
            "failure_taxonomy": fail_summary,
            "selected_subset": selected_subset,
            "accepted_pool": accepted_pool,
            "candidates_all": candidates_all,
            "pareto_front": pareto_front[:15],
            "memory_snapshot": self.memory.snapshot_dict(),
            "run_row": final_run,
        }
