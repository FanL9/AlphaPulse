"""Prompts and structured-output schemas of the Factor Research Agent.

The context given to the LLM follows the advice of the LLM alpha-mining literature:
the factor language and its limits, the existing factors with their validation IC (so the
model knows what already works), Alpha101 examples, the last results with their failure
reasons, short lessons kept across rounds (FAMA's chain of experience), a small set of
diverse earlier candidates as examples (FAMA's cross-sample selection) and the most
over-used subtrees, which are off-limits (frequent subtree avoidance, "Alpha Jungle").
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from . import config as C
from . import dsl
from .evaluator import ACTIVE_FIELDS, FUNDAMENTAL_LIBRARY, LIBRARY

# A few formulas from Kakushadze (2016), "101 Formulaic Alphas", rewritten in the factor language.
ALPHA101_EXAMPLES = {
    "Alpha#3": "-1 * ts_corr(rank(open), rank(volume), 10)",
    "Alpha#6": "-1 * ts_corr(open, volume, 10)",
    "Alpha#12": "sign(delta(volume, 1)) * (-1 * delta(close, 1))",
    "Alpha#41": "sqrt(high * low) - vwap",
    "Alpha#101": "(close - open) / ((high - low) + 0.001)",
}

NON_FORMULA_FACTORS = {
    "rsi_14": "14-day relative strength index",
    "resid_ret_20d": "20-day return net of beta times the market return",
    "lm_negative": "share of negative words in the latest 10-K/10-Q (Loughran-McDonald dictionary)",
    "lm_positive": "share of positive words in the latest 10-K/10-Q",
    "lm_uncertainty": "share of uncertainty words in the latest 10-K/10-Q",
    "lm_litigious": "share of litigious words in the latest 10-K/10-Q",
    "lm_net_tone": "(positive - negative) / (positive + negative) words",
    "lm_neg_change": "change in the negative-word share versus the previous filing of the same type",
    "days_since_filing": "trading days since the latest 10-K/10-Q",
    "n_8k_30d": "number of 8-K filings in the last 30 days",
}

# the research families used to diversify the plan (diversified planning initialisation, QuantaAlpha)
FAMILIES = ["liquidity and trading activity", "volatility and risk", "intraday and overnight price paths",
            "price-volume interaction", "market and sector relative behaviour", "higher moments and tails",
            "short-term reversal and overreaction", "trend quality and persistence", "price levels and anchors",
            "volume shocks and attention", "filings and news: price or volume reactions around SEC filings",
            "filings and news: text tone combined with market behaviour"]


# version 5: families that use the point-in-time fundamentals, plus the price and filing families that came
# closest in earlier runs
FAMILIES_V5 = ["value combined with price trends (value among recent winners or losers)",
               "quality and profitability relative to sector peers",
               "earnings news and post-announcement drift (earnings changes and the price reaction to them)",
               "investment and financing (asset growth, share issuance, buybacks, dividends)",
               "fundamentals relative to their own history (changes and time-series z-scores)",
               "valuation relative to sector peers",
               "balance-sheet risk (leverage, cash cushion) combined with market risk",
               "filings and news: text tone combined with fundamentals or prices",
               "short-term reversal conditioned on fundamentals",
               "liquidity and attention conditioned on fundamentals"]


def system_prompt_for(ev, threshold: float = 0.0) -> str:
    """System prompt of the configured agent version."""
    return system_prompt_v5(ev, threshold) if C.V5 else system_prompt(ev.library_ic(), threshold)


def system_prompt_v5(ev, threshold: float = 0.0) -> str:
    def row(name, ic, definition):
        mean = sum(ic) / len(ic) if ic else 0.0
        return f"  {name:22s} mean IC {mean:+.4f}  by year {ic}  = {definition}"

    base = ev.library_ic()
    defs = {**LIBRARY, **NON_FORMULA_FACTORS, **ev.definitions}
    return f"""You are a quantitative researcher searching for new alpha factors.

Universe: 99 large US stocks (S&P 500 members, 9 per GICS sector), daily data.
Target: the stock's return over the next 5 trading days. A factor is useful when its cross-sectional ranking of the
stocks on a day is correlated with their next 5-day returns (Rank IC), consistently across the validation years
2019, 2020, 2021, 2022, 2023. Typical useful |IC| values are only 0.01-0.03.

Factors are written in a small formula language. Only the following is available:
{dsl.grammar_help(ACTIVE_FIELDS)}

Fundamental fields are point-in-time (a number is used only from the day after the filing that first reported it)
and change about once a quarter, so they are step functions in time: ts_std over a few days is 0, delay(x, 63) is
roughly the previous quarter and delay(x, 252) a year earlier, ts_zscore(x, 252) compares a value with its own past.
Ratios of two fundamentals or of a fundamental to mcap are comparable across stocks; raw dollar amounts are not.

The model in production is a ridge regression on these 32 factors, with their validation Rank IC by year (do not
rediscover them or variants with other windows; a new factor must add information they do not contain):
{chr(10).join(row(n, base[n], defs.get(n, '')) for n in base)}

Known fundamental factors from the literature, also counted as existing factors (a new factor must differ from them
in structure and have mean |rank correlation| <= {C.MAX_ABS_CORR} with each). Adding them to the model did not help
out of sample. Note how the value factors flip sign in 2022 (the value rally) and the quality and growth factors in
2022 too, which makes them fail the stability check on their own:
{chr(10).join(row(n, ic, FUNDAMENTAL_LIBRARY[n]) for n, ic in ev.reference_ic().items())}

A candidate is accepted only if it passes all of these checks, in order:
  syntax: valid in the formula language and within its limits
  originality: subtree similarity to known factors and every earlier candidate <= {C.MAX_SIMILARITY:.0%}. Windows and
            numbers are ignored, so changing only a window or a constant counts as the same formula.
  coverage: defined on at least {C.MIN_COVERAGE:.0%} of stock-days (revenue is missing for most banks, so a formula
            that needs revenue is close to this limit)
  redundancy: mean |rank correlation| with every existing and known factor <= {C.MAX_ABS_CORR}
  stability: the validation Rank IC has the same sign in at least {C.MIN_SIGN_FOLDS} of the 5 years and |mean IC| >= {C.MIN_ABS_IC}
  increment: adding it to the production ridge (fixed, deterministic) must raise the model's 5-year mean Rank IC by
             more than {threshold:.4f} (more than 95% of random formulas that pass the checks above achieve) and
             improve it in at least {C.MIN_GAIN_FOLDS} of the 5 years.
The sign of a factor does not matter for the model, but a clear economic story does.

Guidelines: start from an economic mechanism; keep formulas short; combine different kinds of information. Earlier
runs with price, volume and filing-text fields found no single factor that passed: the production factors already
span most of that information. The fundamentals are new: the documented anomalies (value, quality, investment,
earnings momentum) are weak and regime-dependent in 99 large stocks on their own, so the promising directions are
interactions and conditioning, for example value or quality among stocks with a particular recent price path,
fundamentals compared within the sector (sector_neutral), changes of fundamentals rather than levels, and earnings
news combined with how the price reacted (post-earnings-announcement drift)."""


def system_prompt(library_ic: dict[str, list[float]], threshold: float = 0.0) -> str:
    years = "2019, 2020, 2021, 2022, 2023"

    def row(name):
        ic = library_ic.get(name, [])
        mean = sum(ic) / len(ic) if ic else 0.0
        definition = NON_FORMULA_FACTORS.get(name) or LIBRARY.get(name, "")
        return f"  {name:18s} mean IC {mean:+.4f}  by year {ic}  = {definition}"

    return f"""You are a quantitative researcher searching for new alpha factors.

Universe: 99 large US stocks (S&P 500 members, 9 per GICS sector), daily data.
Target: the stock's return over the next 5 trading days. A factor is useful when its cross-sectional ranking of the
stocks on a day is correlated with their next 5-day returns (Rank IC), consistently across the validation years
{years}. Typical useful |IC| values are only 0.01-0.03.

Factors are written in a small formula language. Only the following is available:
{dsl.grammar_help()}

The 24 factors that already exist, with their validation Rank IC by year (do not rediscover them or variants of
them with other windows; a new factor must add information they do not contain):
{chr(10).join(row(n) for n in library_ic)}

Examples of the style of formula expected (from "101 Formulaic Alphas"):
{chr(10).join(f"  {k}: {v}" for k, v in ALPHA101_EXAMPLES.items())}

A candidate is accepted only if it passes all of these checks, in order:
  syntax: valid in the formula language and within its limits
  originality: subtree similarity to known factors and every earlier candidate <= {C.MAX_SIMILARITY:.0%}. Windows and
            numbers are ignored, so changing only a window or a constant counts as the same formula.
  coverage: defined on at least {C.MIN_COVERAGE:.0%} of stock-days (avoid ranks of variables that never change,
            e.g. correlations with rank(volume) are undefined for a stock that is always the most traded)
  redundancy: mean |rank correlation| with every existing factor <= {C.MAX_ABS_CORR}
  stability: the validation Rank IC has the same sign in at least {C.MIN_SIGN_FOLDS} of the 5 years and |mean IC| >= {C.MIN_ABS_IC}
  increment: adding it to a fixed LightGBM model that already uses the 24 factors must raise the model's 5-year
             mean Rank IC by more than {threshold:.4f} (more than 95% of random formulas that pass the checks above
             achieve), improve it in at least {C.MIN_GAIN_FOLDS} of the 5 years and be positive for at least
             {C.MIN_GAIN_SEEDS} of the model's 5 random seeds.
The sign of a factor does not matter for the model, but a clear economic story does.

Guidelines: start from an economic mechanism (investor behaviour, liquidity, risk, information flow); keep formulas
short (simple factors generalise better); a factor that is only a transformation of past returns is usually
redundant with the return and volatility factors above, so combine different information (volume, ranges, the open,
the market, the sector, the filings); change direction when a line of ideas keeps failing.
In earlier runs, pure price/volume ideas (illiquidity, semideviation, skewness, overnight gaps, close location,
volume shocks) rarely beat the threshold: the 24 factors already span most of that information. The filing fields
are the least exploited source: the tone fields alone are already factors, but how prices and volume react around
filings and 8-K events, or tone combined with market behaviour, is not covered by any existing factor."""


# ----------------------------------------------------------------------------- schemas
class Direction(BaseModel):
    family: str = Field(description="research family, e.g. 'liquidity and trading activity'")
    idea: str = Field(description="one sentence: the mechanism to investigate")


class PlanOut(BaseModel):
    directions: list[Direction] = Field(description=f"exactly {C.PLAN_SIZE} different research directions")


class HypothesisOut(BaseModel):
    hypothesis: str = Field(description="One sentence: the market mechanism that should predict 5-day returns")
    rationale: str = Field(description="Why this mechanism should exist and how it differs from earlier attempts")


class FormulaItem(BaseModel):
    name: str = Field(description="short snake_case name")
    formula: str = Field(description="formula in the factor language")
    explanation: str = Field(description="how the formula implements the hypothesis")


class FormulasOut(BaseModel):
    formulas: list[FormulaItem] = Field(description="the requested number of different formulas")


class ReflectionOut(BaseModel):
    diagnosis: str = Field(description="What the evaluation results show about the hypothesis and the formulas")
    next_step: str = Field(description="Concrete advice for the next round (keep, refine or change direction)")
    lesson: str = Field(description="One short general lesson about this universe worth remembering, or ''")


# ----------------------------------------------------------------------------- context blocks
def _metrics(m: dict) -> str:
    keys = ("fold_ic", "sign_folds", "ic_t", "max_corr", "max_corr_with", "judge_gain", "judge_gain_folds",
            "judge_gain_seeds")
    return ", ".join(f"{k}={m[k]}" for k in keys if k in m)


def result_line(h: dict) -> str:
    return f"  [{h['status']} at {h['stage']}] {h['formula']} -> {h['reason'] or 'accepted'} ({_metrics(h['metrics'])})"


def context(history: list[dict], accepted: list[dict], lessons: list[str], forbidden: list[str],
            examples: list[dict], limit: int = 8) -> str:
    lines = [f"Accepted factors so far ({len(accepted)}):"]
    lines += [f"  {a['name']} = {a['formula']} ({_metrics(a['metrics'])})" for a in accepted] or ["  none"]
    lines.append(f"Candidates evaluated so far: {len(history)}. The most recent {min(limit, len(history))}:")
    lines += [result_line(h) for h in history[-limit:]] or ["  none"]
    if examples:
        lines.append("Diverse earlier candidates that predicted returns (for inspiration, do not copy):")
        lines += [result_line(h) for h in examples]
    if lessons:
        lines.append("Lessons learned so far:")
        lines += [f"  - {x}" for x in lessons]
    if forbidden:
        lines.append("Over-used sub-expressions that new formulas must NOT contain (windows ignored):")
        lines += [f"  {f}" for f in forbidden]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- prompts
def plan_prompt(ctx: str, n: int) -> str:
    return (f"{ctx}\n\nPlan the next research directions. Give exactly {n} directions, each from a different "
            f"family where possible (families: {', '.join(FAMILIES_V5 if C.V5 else FAMILIES)}). Prefer mechanisms "
            "that use information the "
            "existing factors do not use, and avoid directions that already failed.")


def explore_prompt(round_no: int, direction: dict, ctx: str, reflection: str) -> str:
    return (f"Research round {round_no} (explore).\n\n{ctx}\n\nAdvice from the last reflection: "
            f"{reflection or 'none'}\n\nResearch direction for this round ({direction['family']}): "
            f"{direction['idea']}\nState ONE precise, testable hypothesis within this direction.")


def mutate_prompt(round_no: int, parent: dict, ctx: str) -> str:
    return (f"Research round {round_no} (refine a promising candidate).\n\n{ctx}\n\n"
            f"Parent candidate (hypothesis: {parent['hypothesis']}):\n{result_line(parent)}\n\n"
            "It predicts returns but failed one check. Find the step that caused the failure (e.g. too correlated "
            "with an existing factor -> remove the shared component or condition it on other information; IC sign "
            "unstable -> condition on a regime or use a more robust transform; no gain for the model -> add the "
            "information the existing factors lack) and state ONE revised hypothesis that keeps what works.")


def crossover_prompt(round_no: int, a: dict, b: dict, ctx: str) -> str:
    return (f"Research round {round_no} (combine two candidates).\n\n{ctx}\n\n"
            f"Parent A (hypothesis: {a['hypothesis']}):\n{result_line(a)}\n"
            f"Parent B (hypothesis: {b['hypothesis']}):\n{result_line(b)}\n\n"
            "Both carry some predictive information. State ONE hypothesis that combines the strongest parts of "
            "the two mechanisms into a single factor idea (for example one conditions the other).")


def formula_prompt(mode: str, hypothesis: str, rationale: str, ctx: str, parents: list[dict], k: int) -> str:
    extra = ""
    if parents:
        extra = "Parent formulas to build on (a new formula must differ in structure, not only in windows):\n" + \
                "\n".join(f"  {p['formula']}" for p in parents) + "\n\n"
    return (f"Hypothesis: {hypothesis}\nRationale: {rationale}\n\n{ctx}\n\n{extra}"
            f"Write exactly {k} formulas that test this hypothesis. They must differ from each other in structure "
            "(not just in windows or constants), use only the fields and operators of the language, stay within "
            "its node and depth limits, and not repeat an earlier candidate.")


def repair_prompt(hypothesis: str, failed: list[dict], forbidden: list[str]) -> str:
    lines = [f"Hypothesis: {hypothesis}", "These formulas were rejected before evaluation:"]
    lines += [f"  {f['formula']}\n    -> {f['error']}" for f in failed]
    if forbidden:
        lines.append("Remember that these sub-expressions are not allowed: " + "; ".join(forbidden))
    lines.append(f"Write exactly {len(failed)} corrected replacement formulas, one for each, that fix the problem "
                 "while still testing the hypothesis. Changing only a window or a constant does not make a "
                 "formula original; change its structure.")
    return "\n".join(lines)


def reflection_prompt(hypothesis: str, results: list[dict], n_accepted: int) -> str:
    lines = [f"Hypothesis tested: {hypothesis}", "Results of this round:"]
    lines += [f"  {r['name']}:\n{result_line(r)}" for r in results] or ["  no formula could be evaluated"]
    lines.append(f"Accepted factors so far: {n_accepted}.")
    lines.append("Diagnose why the formulas passed or failed and advise the next round.")
    return "\n".join(lines)
