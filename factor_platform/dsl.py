"""Upgraded Safe AST Formula DSL for Point-in-Time Dynamic Universes.

Security & Anti-Leakage Guarantees:
1. Strict `ast.parse(..., mode="eval")` against explicit field & operator whitelists;
   NO `exec`, NO attribute access, NO arbitrary Python code execution.
2. All time-series operators are strictly backward-looking; `delay`/`delta` require integer d >= 1.
3. Cross-sectional operators (`rank`, `cs_zscore`, `cs_demean`, `sector_neutral`) strictly apply
   the dynamic `active_mask` BEFORE cross-sectional aggregation so delisted or non-member stocks
   NEVER pollute cross-sectional ranks or means.
4. `sector_neutral(x)` operates on a 2D `(trade_date x security_id)` PIT sector matrix so historical
   GICS sector reclassifications (2016/2018/2023) are faithfully respected.
5. Extracts both subtree signatures (`subtrees`) and canonical Core-Gene fingerprints (`core_genes`)
   to prevent structural clustering (such as v5's repeated `cfo / assets` kernel variants).
"""
from __future__ import annotations

import ast
import hashlib
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_platform import config as C

# ------------------------------------------------------------------ Field Registry
PRICE_FIELDS: dict[str, str] = {
    "open": "split/dividend-adjusted open price",
    "high": "split/dividend-adjusted high price",
    "low": "split/dividend-adjusted low price",
    "close": "split/dividend-adjusted close price",
    "volume": "split-adjusted share volume",
    "vwap": "typical price (high + low + close) / 3",
    "returns": "1-day close-to-close return",
    "ret_overnight": "overnight return open_t / close_{t-1} - 1",
    "ret_intraday": "intraday return close_t / open_t - 1",
    "dollar_volume": "close * volume",
    "mkt_ret": "SPY daily market return",
}

FILING_EVENT_FIELDS: dict[str, str] = {
    "days_since_filing": "trading days since latest PIT 10-K/10-Q (available_trade_date <= t)",
    "n_8k_30d": "number of PIT 8-K filings in the last 30 calendar days",
    "has_amendment_180d": "indicator (0/1) of any 10-K/A or 10-Q/A restatement in last 180 days",
    "pead_car": "decayed 2-day abnormal return after PIT 8-K Item 2.02 / 10-Q/10-K release",
}

# Explicitly tracked as core99_text_subset (cannot silently enter sp500_pit full mining without parity gate!)
FILING_TEXT_FIELDS: dict[str, str] = {
    "lm_negative": "Loughran-McDonald negative word share (core99 text subset)",
    "lm_positive": "Loughran-McDonald positive word share (core99 text subset)",
    "lm_uncertainty": "Loughran-McDonald uncertainty word share (core99 text subset)",
    "lm_net_tone": "Loughran-McDonald net tone (core99 text subset)",
    "lm_neg_change": "Change in LM negative tone vs previous filing (core99 text subset)",
}

FUNDAMENTAL_FIELDS: dict[str, str] = {
    "mcap": "PIT daily market capitalization (split-adjusted PIT shares * raw close)",
    "shares": "PIT split-adjusted common shares outstanding",
    "assets": "PIT total assets (balance sheet)",
    "equity": "PIT stockholders equity (balance sheet)",
    "cash": "PIT cash and cash equivalents (balance sheet)",
    "debt": "PIT long-term debt (balance sheet)",
    "revenue": "PIT trailing 12-month revenue (bi-temporal TTM)",
    "gross_profit": "PIT trailing 12-month gross profit (bi-temporal TTM)",
    "operating_income": "PIT trailing 12-month operating income (bi-temporal TTM)",
    "net_income": "PIT trailing 12-month net income (bi-temporal TTM)",
    "cfo": "PIT trailing 12-month operating cash flow (bi-temporal TTM)",
    "capex": "PIT trailing 12-month capital expenditures (bi-temporal TTM)",
    "dividends": "PIT trailing 12-month dividends paid (bi-temporal TTM)",
    "buybacks": "PIT trailing 12-month share buybacks (bi-temporal TTM)",
    "rd": "PIT trailing 12-month R&D expense (bi-temporal TTM)",
    "net_income_q": "PIT latest single-quarter net income",
    "net_income_q_lag4": "PIT single-quarter net income 4 quarters earlier",
    "revenue_q": "PIT latest single-quarter revenue",
    "revenue_q_lag4": "PIT single-quarter revenue 4 quarters earlier",
}

MACRO_FIELDS: dict[str, str] = {
    "vix": "PIT ALFRED VIX index level (broadcast across active stocks)",
    "term_spread": "PIT ALFRED 10Y-2Y Treasury spread (T10Y2Y)",
    "credit_spread": "PIT ALFRED US High-Yield OAS spread (BAMLH0A0HYM2)",
}

# Full-coverage PIT fields safe for sp500_pit & sector_top9_pit mining
PIT_FULL_FIELDS: dict[str, str] = {
    **PRICE_FIELDS,
    **FILING_EVENT_FIELDS,
    **FUNDAMENTAL_FIELDS,
    **MACRO_FIELDS,
}

# All recognized fields (including core99 text subset for legacy/explicit evaluation)
ALL_FIELDS: dict[str, str] = {**PIT_FULL_FIELDS, **FILING_TEXT_FIELDS}

ACTIVE_MASK_KEY = "__active_mask__"
SECTORS_2D_KEY = "__sectors_2d__"
SECTORS_CODES_KEY = "__sector_codes_2d__"

# ------------------------------------------------------------------ Operator Whitelists
TS_OPS: dict[str, tuple[int, int, str]] = {
    "delay": (1, 1, "value d trading days ago"),
    "delta": (1, 1, "x_t - x_{t-d}"),
    "ts_mean": (1, C.MIN_WINDOW, "rolling d-day mean"),
    "ts_std": (1, C.MIN_WINDOW, "rolling d-day standard deviation"),
    "ts_sum": (1, C.MIN_WINDOW, "rolling d-day sum"),
    "ts_min": (1, C.MIN_WINDOW, "rolling d-day minimum"),
    "ts_max": (1, C.MIN_WINDOW, "rolling d-day maximum"),
    "ts_rank": (1, C.MIN_WINDOW, "percentile rank of x_t within the last d days"),
    "ts_zscore": (1, C.MIN_WINDOW, "(x_t - rolling mean) / rolling std over d days"),
    "ts_skew": (1, 3, "rolling d-day skewness"),
    "ts_ema": (1, C.MIN_WINDOW, "exponentially weighted moving average (span d)"),
    "ts_argmax": (1, C.MIN_WINDOW, "normalized position (0..1) of rolling d-day max"),
    "ts_argmin": (1, C.MIN_WINDOW, "normalized position (0..1) of rolling d-day min"),
    "decay_linear": (1, C.MIN_WINDOW, "linearly weighted moving average over d days"),
    "ts_corr": (2, 3, "rolling d-day correlation of x and y"),
    "ts_cov": (2, 3, "rolling d-day covariance of x and y"),
}

CS_OPS: dict[str, str] = {
    "rank": "cross-sectional percentile rank (0..1) across active universe members on day t",
    "cs_zscore": "cross-sectional z-score across active universe members on day t",
    "cs_demean": "cross-sectional demeaned value across active universe members on day t",
    "sector_neutral": "subtract daily PIT GICS sector mean across active members on day t",
}

EW_OPS: dict[str, str] = {
    "abs": "|x|",
    "log": "sign(x) * log(1 + |x|)",
    "sign": "sign of x (-1, 0, +1)",
    "sqrt": "sign(x) * sqrt(|x|)",
}

EW2_OPS: dict[str, str] = {
    "min": "element-wise minimum of x and y",
    "max": "element-wise maximum of x and y",
}

BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
ALL_FUNCS = set(TS_OPS) | set(CS_OPS) | set(EW_OPS) | set(EW2_OPS)


# ------------------------------------------------------------------ Physical Dimensions (Unit Consistency)
# Strictly prevents nonsense unit-mixing like `high + vix` or `close - assets` and blocks raw
# unnormalized scale outputs (e.g., raw share price or raw USD net income) during factor mining.
FIELD_UNITS: dict[str, str] = {
    # Price & volume
    "open": "PRICE",
    "high": "PRICE",
    "low": "PRICE",
    "close": "PRICE",
    "vwap": "PRICE",
    "volume": "VOLUME",
    "dollar_volume": "DOLLAR_VOL",
    "returns": "RETURN",
    "ret_overnight": "RETURN",
    "ret_intraday": "RETURN",
    "mkt_ret": "RETURN",
    # Filing events & text
    "days_since_filing": "DAYS",
    "n_8k_30d": "COUNT",
    "has_amendment_180d": "DIMENSIONLESS",
    "pead_car": "RETURN",
    "lm_negative": "DIMENSIONLESS",
    "lm_positive": "DIMENSIONLESS",
    "lm_uncertainty": "DIMENSIONLESS",
    "lm_net_tone": "DIMENSIONLESS",
    "lm_neg_change": "DIMENSIONLESS",
    # Fundamentals (distinguishing extensive USD stocks/flows/shares)
    "mcap": "USD_STOCK",
    "assets": "USD_STOCK",
    "equity": "USD_STOCK",
    "cash": "USD_STOCK",
    "debt": "USD_STOCK",
    "shares": "SHARES",
    "revenue": "USD_FLOW",
    "gross_profit": "USD_FLOW",
    "operating_income": "USD_FLOW",
    "net_income": "USD_FLOW",
    "cfo": "USD_FLOW",
    "capex": "USD_FLOW",
    "dividends": "USD_FLOW",
    "buybacks": "USD_FLOW",
    "rd": "USD_FLOW",
    "net_income_q": "USD_FLOW",
    "net_income_q_lag4": "USD_FLOW",
    "revenue_q": "USD_FLOW",
    "revenue_q_lag4": "USD_FLOW",
    # Macro
    "vix": "VOL_POINTS",
    "term_spread": "SPREAD_PCT",
    "credit_spread": "SPREAD_PCT",
}

EXTENSIVE_SCALE_UNITS: frozenset[str] = frozenset(
    {"PRICE", "VOLUME", "DOLLAR_VOL", "USD_STOCK", "USD_FLOW", "SHARES", "UNSCALED_COMPOUND"}
)

DIMENSIONLESS_OUT_OPS: frozenset[str] = frozenset(
    {"rank", "cs_zscore", "ts_rank", "ts_zscore", "ts_corr", "ts_skew", "ts_argmax", "ts_argmin", "sign"}
)

UNIT_PRESERVING_OPS: frozenset[str] = frozenset(
    {"delay", "delta", "ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_ema", "decay_linear", "cs_demean", "sector_neutral", "abs"}
)


def _combine_add_sub(u1: str, u2: str, is_c1: bool, is_c2: bool, op_str: str) -> str:
    """Strict dimensional check for + and - (and 2-arg min/max)."""
    if u1 == u2:
        return u1
    # Numeric constants (e.g., `0` in `min(returns, 0)`, `0.001` smoothing eps, `1` in `close/delay(close,5) - 1`)
    if is_c1:
        return u2
    if is_c2:
        return u1
    # Dimensionless vs RETURN is only allowed if one is a pure dimensionless scalar; two series with distinct units are FORBIDDEN!
    raise FormulaError(f"dimensional mismatch: cannot combine '{u1}' and '{u2}' with '{op_str}'")


def _combine_mul(u1: str, u2: str, is_c1: bool, is_c2: bool) -> str:
    if is_c1 or u1 == "DIMENSIONLESS":
        return u2
    if is_c2 or u2 == "DIMENSIONLESS":
        return u1
    pair = frozenset((u1, u2))
    if pair == frozenset(("PRICE", "VOLUME")):
        return "DOLLAR_VOL"
    if pair == frozenset(("PRICE", "SHARES")):
        return "USD_STOCK"
    if u1 == "RETURN" and u2 == "RETURN":
        return "RETURN_SQ"
    # Multiplying two raw extensive scale quantities (e.g., USD_FLOW * USD_STOCK or PRICE * VOL_POINTS) is economically invalid
    if u1 in EXTENSIVE_SCALE_UNITS and u2 in EXTENSIVE_SCALE_UNITS:
        raise FormulaError(f"dimensional mismatch: cannot multiply extensive scale units '{u1}' and '{u2}'")
    if u1 in EXTENSIVE_SCALE_UNITS or u2 in EXTENSIVE_SCALE_UNITS:
        # e.g., `sign(returns) * volume` has sign=DIMENSIONLESS (handled above); `returns * volume` or `vix * volume` is unscaled
        if pair <= frozenset(("RETURN", "VOLUME", "DOLLAR_VOL", "LOG_SCALE")):
            return "UNSCALED_COMPOUND"
        raise FormulaError(f"dimensional mismatch: cannot multiply '{u1}' by '{u2}'")
    # Dimensionless-like interactions (e.g., RETURN * SPREAD_PCT or RETURN * LOG_SCALE)
    if u1 == "RETURN" or u2 == "RETURN":
        return "RETURN"
    return "DIMENSIONLESS"


def _combine_div(u1: str, u2: str, is_c1: bool, is_c2: bool) -> str:
    if is_c2 or u2 == "DIMENSIONLESS":
        return u1
    if u1 == u2:
        return "DIMENSIONLESS"
    if u1 == "DIMENSIONLESS" and u2 in ("RETURN", "VOL_POINTS", "SPREAD_PCT", "DAYS", "COUNT", "LOG_SCALE"):
        return "DIMENSIONLESS"
    if u1 == "RETURN_SQ" and u2 == "RETURN":
        return "RETURN"
    # Standard financial ratios: flow/stock (CFO/Assets, NI/MCap, Rev/Assets) or stock/flow (P/E, Assets/Rev)
    if {u1, u2} == {"USD_FLOW", "USD_STOCK"}:
        return "DIMENSIONLESS"
    if u1 == "USD_STOCK" and u2 == "SHARES":
        return "PRICE"
    if u1 == "USD_FLOW" and u2 == "SHARES":
        return "PRICE"
    if u1 == "DOLLAR_VOL" and u2 == "PRICE":
        return "VOLUME"
    if u1 == "DOLLAR_VOL" and u2 == "USD_STOCK":
        return "DIMENSIONLESS"
    if u1 == "VOLUME" and u2 == "SHARES":
        return "DIMENSIONLESS"
    if u1 == "RETURN" and u2 in ("DOLLAR_VOL", "LOG_SCALE", "VOL_POINTS", "SPREAD_PCT", "DAYS"):
        return "RETURN"
    if is_c1 and u2 in ("DAYS", "COUNT", "RETURN", "VOL_POINTS", "SPREAD_PCT", "LOG_SCALE"):
        return "DIMENSIONLESS"
    if is_c1 and u2 in EXTENSIVE_SCALE_UNITS:
        # e.g. `1 / mcap` — inverse scale, still scale-dependent unless ranked/logged
        return f"INV_{u2}"
    raise FormulaError(f"dimensional mismatch: cannot divide '{u1}' by '{u2}'")


def infer_dimension(node: ast.AST, *, forbid_raw_extensive_cs: bool = False) -> tuple[str, bool]:
    """Infer `(unit_str, is_scalar_constant)` for an AST expression, raising FormulaError on unit mismatch.

    When `forbid_raw_extensive_cs=True` (Phase 3C Track-H), cross-sectional operators
    (`rank`, `cs_zscore`, `cs_demean`, `sector_neutral`) are forbidden from directly wrapping
    unnormalized extensive scale quantities (e.g., raw `equity`, `rd`, `debt`, `mcap`, `log(mcap)`),
    preventing unintentional mega-cap size proxies.
    """
    if _is_number(node):
        return "DIMENSIONLESS", True
    if isinstance(node, ast.Name):
        return FIELD_UNITS.get(node.id, "DIMENSIONLESS"), False
    if isinstance(node, ast.UnaryOp):
        return infer_dimension(node.operand, forbid_raw_extensive_cs=forbid_raw_extensive_cs)
    if isinstance(node, ast.BinOp):
        u1, c1 = infer_dimension(node.left, forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        u2, c2 = infer_dimension(node.right, forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        op = BINOPS[type(node.op)]
        if op in ("+", "-"):
            return _combine_add_sub(u1, u2, c1, c2, op), (c1 and c2)
        if op == "*":
            return _combine_mul(u1, u2, c1, c2), (c1 and c2)
        if op == "/":
            return _combine_div(u1, u2, c1, c2), (c1 and c2)

    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    fn = node.func.id
    if fn in DIMENSIONLESS_OUT_OPS:
        # Still validate inner arguments recursively so `rank(high + vix)` is caught!
        n_args = TS_OPS[fn][0] if fn in TS_OPS else len(node.args)
        arg_units = [infer_dimension(a, forbid_raw_extensive_cs=forbid_raw_extensive_cs)[0] for a in node.args[:n_args]]
        if forbid_raw_extensive_cs and fn in ("rank", "cs_zscore"):
            u0 = arg_units[0]
            if u0 in EXTENSIVE_SCALE_UNITS or u0 == "LOG_SCALE" or u0.startswith("INV_"):
                raise FormulaError(
                    f"extensive scale leak: cannot apply cross-sectional '{fn}' directly to unnormalized '{u0}' "
                    "(normalize by a scale denominator first)"
                )
        return "DIMENSIONLESS", False
    if fn == "ts_cov":
        u1, _ = infer_dimension(node.args[0], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        u2, _ = infer_dimension(node.args[1], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        if u1 == "RETURN" and u2 == "RETURN":
            return "RETURN_SQ", False
        if u1 == u2 and u1 == "DIMENSIONLESS":
            return "DIMENSIONLESS", False
        return "UNSCALED_COMPOUND", False
    if fn in UNIT_PRESERVING_OPS:
        u, is_c = infer_dimension(node.args[0], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        if forbid_raw_extensive_cs and fn in ("cs_demean", "sector_neutral"):
            if u in EXTENSIVE_SCALE_UNITS or u == "LOG_SCALE" or u.startswith("INV_"):
                raise FormulaError(
                    f"extensive scale leak: cannot apply cross-sectional '{fn}' directly to unnormalized '{u}' "
                    "(normalize by a scale denominator first)"
                )
        return u, is_c
    if fn == "log":
        u, is_c = infer_dimension(node.args[0], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        return ("DIMENSIONLESS" if u == "DIMENSIONLESS" else "LOG_SCALE"), is_c
    if fn == "sqrt":
        u, is_c = infer_dimension(node.args[0], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        if u == "RETURN_SQ":
            return "RETURN", is_c
        return ("DIMENSIONLESS" if u == "DIMENSIONLESS" else u), is_c
    if fn in EW2_OPS:
        u1, c1 = infer_dimension(node.args[0], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        u2, c2 = infer_dimension(node.args[1], forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        return _combine_add_sub(u1, u2, c1, c2, fn), (c1 and c2)
    return "DIMENSIONLESS", False


class FormulaError(ValueError):
    """Raised when a formula violates syntax, safety, dimensional consistency, or complexity bounds."""


@dataclass(frozen=True)
class ParsedFormula:
    formula: str
    tree: ast.expr
    fields: frozenset[str]
    ops: frozenset[str]
    n_nodes: int
    depth: int
    max_window: int
    canonical: str
    core_gene_hash: str
    core_genes: frozenset[str]
    uses_core99_text: bool
    dimension: str = "DIMENSIONLESS"


def _is_number(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _int_const(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    raise FormulaError("window argument d must be a positive integer constant")


def _canon(node: ast.AST) -> str:
    """Canonical structural string with numeric constants replaced by C."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return "C"
    if isinstance(node, ast.UnaryOp):
        return f"neg({_canon(node.operand)})"
    if isinstance(node, ast.BinOp):
        a, b = _canon(node.left), _canon(node.right)
        op = BINOPS[type(node.op)]
        if op in "+*":
            a, b = sorted((a, b))
        return f"({a}{op}{b})"
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    args = [_canon(a) for a in node.args]
    if node.func.id in ("ts_corr", "ts_cov", "min", "max"):
        args[:2] = sorted(args[:2])
    return f"{node.func.id}({','.join(args)})"


def _extract_core_genes(tree: ast.expr) -> frozenset[str]:
    """Extract canonical economic kernels (strips cosmetic wrappers like rank/cs_zscore/sector_neutral/sign).

    Directly fixes the v5 flaw where `sector_neutral(rank(cfo/assets) * rank(X))` and
    `sector_neutral(rank(cfo/assets) * rank(Y))` bypassed Jaccard similarity despite sharing
    the exact same fundamental ratio kernel `cfo/assets`.
    """
    wrappers = {"rank", "cs_zscore", "cs_demean", "sector_neutral", "sign", "abs", "log", "sqrt"}
    kernels: set[str] = set()

    def strip_wrappers(n: ast.AST) -> ast.AST:
        cur = n
        while True:
            if isinstance(cur, ast.UnaryOp):
                cur = cur.operand
            elif isinstance(cur, ast.Call) and isinstance(cur.func, ast.Name) and cur.func.id in wrappers:
                cur = cur.args[0]
            else:
                return cur

    def leaf_fields(n: ast.AST) -> tuple[str, ...]:
        fs = sorted({x.id for x in ast.walk(n) if isinstance(x, ast.Name) and x.id in ALL_FIELDS})
        return tuple(fs)

    def walk(n: ast.AST) -> None:
        u = strip_wrappers(n)
        if isinstance(u, ast.BinOp):
            op = BINOPS[type(u.op)]
            lf = leaf_fields(u.left)
            rf = leaf_fields(u.right)
            if op == "/" and len(lf) == 1 and len(rf) == 1 and lf != rf:
                kernels.add(f"ratio:{lf[0]}/{rf[0]}")
            elif op in ("+", "-", "*") and len(lf) == 1 and len(rf) == 1 and lf != rf:
                a, b = sorted((lf[0], rf[0]))
                kernels.add(f"pair:{a}{op}{b}")
        elif isinstance(u, ast.Call) and isinstance(u.func, ast.Name) and u.func.id in TS_OPS:
            fn = u.func.id
            fset = leaf_fields(u)
            if 1 <= len(fset) <= 2:
                kernels.add(f"{fn}:{'+'.join(fset)}")
        for child in ast.iter_child_nodes(n):
            if isinstance(child, ast.expr):
                walk(child)

    walk(tree)
    if not kernels:
        fs = leaf_fields(tree)
        if fs:
            kernels.add("fields:" + "+".join(fs))
    return frozenset(kernels)


def parse(
    formula: str,
    allowed_fields: dict[str, str] | None = None,
    allow_core99_text: bool = True,
    check_dimensions: bool = True,
    require_scale_invariant: bool = False,
    forbid_raw_extensive_cs: bool = False,
) -> ParsedFormula:
    """Validate syntax, whitelist, complexity, zero-lookahead, and dimensional consistency."""
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("empty formula")
    clean = " ".join(formula.strip().split())
    try:
        tree = ast.parse(clean, mode="eval").body
    except SyntaxError as exc:
        raise FormulaError(f"syntax error: {exc.msg}") from None

    valid_fields = set(ALL_FIELDS if allowed_fields is None else allowed_fields)
    if not allow_core99_text:
        valid_fields -= set(FILING_TEXT_FIELDS)

    fields_used: set[str] = set()
    ops_used: set[str] = set()
    n_nodes = 0
    max_window = 0

    def walk(node: ast.AST) -> int:
        nonlocal n_nodes, max_window
        n_nodes += 1
        if n_nodes > C.MAX_AST_NODES:
            raise FormulaError(f"too complex: exceeds {C.MAX_AST_NODES} AST nodes")
        if _is_number(node):
            val = float(node.value)  # type: ignore[attr-defined]
            if not np.isfinite(val):
                raise FormulaError("non-finite numeric constant")
            return 1
        if isinstance(node, ast.Name):
            if node.id not in valid_fields:
                if node.id in FILING_TEXT_FIELDS and not allow_core99_text:
                    raise FormulaError(
                        f"field '{node.id}' belongs to core99_text_subset and is blocked to prevent coverage bias"
                    )
                raise FormulaError(f"unknown or disallowed field '{node.id}'")
            fields_used.add(node.id)
            return 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return 1 + walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            return 1 + max(walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.keywords:
                raise FormulaError("keyword arguments are not allowed in DSL")
            fn = node.func.id
            if fn not in ALL_FUNCS:
                raise FormulaError(f"unknown operator '{fn}'")
            ops_used.add(fn)
            if fn in TS_OPS:
                n_series, d_min, _ = TS_OPS[fn]
                if len(node.args) != n_series + 1:
                    raise FormulaError(f"'{fn}' takes {n_series} series argument(s) and integer window d")
                d = _int_const(node.args[-1])
                if d < d_min or d > C.MAX_WINDOW:
                    raise FormulaError(f"'{fn}' window {d} outside [{d_min}, {C.MAX_WINDOW}]")
                max_window = max(max_window, d)
                depths = [walk(a) for a in node.args[:-1]]
                n_nodes += 1
                return 1 + max(depths)
            expected = 2 if fn in EW2_OPS else 1
            if len(node.args) != expected:
                raise FormulaError(f"'{fn}' takes exactly {expected} argument(s)")
            return 1 + max(walk(a) for a in node.args)
        raise FormulaError(f"disallowed syntax element: {type(node).__name__}")

    depth = walk(tree)
    if depth > C.MAX_AST_DEPTH:
        raise FormulaError(f"too deeply nested: depth {depth} > {C.MAX_AST_DEPTH}")
    if not fields_used:
        raise FormulaError("formula must reference at least one data field")

    dim = "DIMENSIONLESS"
    if check_dimensions:
        dim, _ = infer_dimension(tree, forbid_raw_extensive_cs=forbid_raw_extensive_cs)
        if require_scale_invariant and (
            dim in EXTENSIVE_SCALE_UNITS
            or dim.startswith("INV_")
            or (forbid_raw_extensive_cs and dim == "LOG_SCALE")
        ):
            raise FormulaError(
                f"scale-dependent root output '{dim}': normalize via ratio, ts_zscore(), or ts_rank()"
            )

    canonical = _canon(tree)
    c_genes = _extract_core_genes(tree)
    cg_hash = hashlib.sha256("|".join(sorted(c_genes)).encode("utf-8")).hexdigest()[:12]
    return ParsedFormula(
        formula=clean,
        tree=tree,
        fields=frozenset(fields_used),
        ops=frozenset(ops_used),
        n_nodes=n_nodes,
        depth=depth,
        max_window=max_window,
        canonical=canonical,
        core_gene_hash=cg_hash,
        core_genes=c_genes,
        uses_core99_text=bool(fields_used & set(FILING_TEXT_FIELDS)),
        dimension=dim,
    )


# ------------------------------------------------------------------ Vectorized Evaluation Helpers
def _apply_mask(x: pd.DataFrame, mask: pd.DataFrame | None) -> pd.DataFrame:
    if mask is None:
        return x
    return x.where(mask)


def _decay_linear(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = np.arange(1, d + 1, dtype=np.float64)
    w /= w.sum()
    arr = x.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    if len(arr) >= d:
        from numpy.lib.stride_tricks import sliding_window_view

        win = sliding_window_view(arr, d, axis=0)  # (T-d+1, N, d)
        out[d - 1 :] = np.einsum("ijk,k->ij", win, w)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_arg_extrema(x: pd.DataFrame, d: int, is_max: bool) -> pd.DataFrame:
    arr = x.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    if len(arr) >= d:
        from numpy.lib.stride_tricks import sliding_window_view

        win = sliding_window_view(arr, d, axis=0)  # (T-d+1, N, d)
        valid = np.isfinite(win).sum(axis=-1) >= max(2, d // 2)
        if is_max:
            idx = np.argmax(np.where(np.isfinite(win), win, -np.inf), axis=-1)
        else:
            idx = np.argmin(np.where(np.isfinite(win), win, np.inf), axis=-1)
        pos = (idx.astype(np.float64) + 1.0) / float(d)
        pos = np.where(valid, pos, np.nan)
        out[d - 1 :] = pos
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _sector_neutral_2d(
    x: pd.DataFrame,
    sector_codes: np.ndarray | None,
    sectors_2d: pd.DataFrame | None,
    mask: pd.DataFrame | None,
) -> pd.DataFrame:
    """Fast vectorized 2D PIT sector demeaning strictly within active universe members."""
    xm = _apply_mask(x, mask)
    arr = xm.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)

    if sector_codes is None:
        if sectors_2d is None:
            # Fallback to cross-sectional demean if no sector matrix provided
            return xm.sub(xm.mean(axis=1), axis=0)
        flat = sectors_2d.reindex(index=x.index, columns=x.columns).fillna("UNKNOWN").to_numpy()
        _, inv = np.unique(flat, return_inverse=True)
        sector_codes = inv.reshape(flat.shape)

    n_codes = int(sector_codes.max()) + 1 if sector_codes.size else 0
    if n_codes == 0:
        return pd.DataFrame(out, index=x.index, columns=x.columns)

    # Row-wise bincount aggregation across active finite values (~35ms for 4263 x 706)
    for t in range(arr.shape[0]):
        row = arr[t]
        ok = np.isfinite(row)
        if ok.sum() < 2:
            continue
        codes = sector_codes[t, ok]
        vals = row[ok]
        sums = np.bincount(codes, weights=vals, minlength=n_codes)
        cnts = np.bincount(codes, minlength=n_codes)
        means = np.divide(sums, cnts, out=np.full(n_codes, np.nan), where=cnts > 0)
        out[t, ok] = vals - means[codes]
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _eval_node(node: ast.AST, data: dict[str, object]) -> pd.DataFrame | float:
    mask: pd.DataFrame | None = data.get(ACTIVE_MASK_KEY)  # type: ignore[assignment]
    if isinstance(node, ast.Constant):
        return float(node.value)  # type: ignore[arg-type]
    if isinstance(node, ast.Name):
        return data[node.id]  # type: ignore[return-value]
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, data)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval_node(node.left, data), _eval_node(node.right, data)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if isinstance(b, pd.DataFrame):
                return a / b.where(b.abs() > 1e-12)
            return a / b if abs(b) > 1e-12 else np.nan

    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    fn = node.func.id

    if fn in TS_OPS:
        d = int(node.args[-1].value)  # type: ignore[attr-defined]
        x = _eval_node(node.args[0], data)
        if not isinstance(x, pd.DataFrame):
            raise FormulaError(f"'{fn}' requires a time-series field, not a scalar")
        if fn == "delay":
            return x.shift(d)
        if fn == "delta":
            return x - x.shift(d)
        if fn == "ts_ema":
            return x.ewm(span=d, min_periods=max(2, d // 2), adjust=False).mean()
        if fn == "ts_argmax":
            return _ts_arg_extrema(x, d, is_max=True)
        if fn == "ts_argmin":
            return _ts_arg_extrema(x, d, is_max=False)
        if fn == "decay_linear":
            return _decay_linear(x, d)

        min_p = max(2, d // 2) if d >= 4 else d
        if fn == "ts_corr" or fn == "ts_cov":
            y = _eval_node(node.args[1], data)
            if not isinstance(y, pd.DataFrame):
                raise FormulaError(f"'{fn}' requires two series arguments")
            r = x.rolling(d, min_periods=min_p)
            return r.corr(y, pairwise=False) if fn == "ts_corr" else r.cov(y, pairwise=False)

        r = x.rolling(d, min_periods=min_p)
        if fn == "ts_mean":
            return r.mean()
        if fn == "ts_std":
            return r.std()
        if fn == "ts_sum":
            return r.sum()
        if fn == "ts_min":
            return r.min()
        if fn == "ts_max":
            return r.max()
        if fn == "ts_rank":
            return r.rank(pct=True)
        if fn == "ts_skew":
            return r.skew()
        if fn == "ts_zscore":
            sd = r.std()
            return (x - r.mean()) / sd.where(sd > 1e-12)

    if fn in CS_OPS:
        x = _eval_node(node.args[0], data)
        if not isinstance(x, pd.DataFrame):
            raise FormulaError(f"'{fn}' requires a cross-sectional matrix")
        xm = _apply_mask(x.replace([np.inf, -np.inf], np.nan), mask)
        if fn == "rank":
            return xm.rank(axis=1, pct=True)
        if fn == "cs_demean":
            return xm.sub(xm.mean(axis=1), axis=0)
        if fn == "cs_zscore":
            sd = xm.std(axis=1)
            return xm.sub(xm.mean(axis=1), axis=0).div(sd.where(sd > 1e-12), axis=0)
        if fn == "sector_neutral":
            return _sector_neutral_2d(
                xm,
                data.get(SECTORS_CODES_KEY),  # type: ignore[arg-type]
                data.get(SECTORS_2D_KEY),  # type: ignore[arg-type]
                mask,
            )

    if fn in EW2_OPS:
        a, b = _eval_node(node.args[0], data), _eval_node(node.args[1], data)
        if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
            return np.minimum(a, b) if fn == "min" else np.maximum(a, b)
        if isinstance(a, pd.DataFrame):
            return a.clip(upper=b) if fn == "min" else a.clip(lower=b)
        if isinstance(b, pd.DataFrame):
            return b.clip(upper=a) if fn == "min" else b.clip(lower=a)
        return min(a, b) if fn == "min" else max(a, b)

    x = _eval_node(node.args[0], data)
    if not isinstance(x, pd.DataFrame):
        if fn == "abs":
            return abs(x)
        if fn == "log":
            return float(np.sign(x) * np.log1p(abs(x)))
        if fn == "sign":
            return float(np.sign(x))
        if fn == "sqrt":
            return float(np.sign(x) * np.sqrt(abs(x)))
    if fn == "abs":
        return x.abs()
    if fn == "log":
        return np.sign(x) * np.log1p(x.abs())
    if fn == "sign":
        return np.sign(x)
    if fn == "sqrt":
        return np.sign(x) * np.sqrt(x.abs())
    raise FormulaError(f"unknown operator '{fn}'")


def evaluate(
    formula: str | ParsedFormula,
    data: dict[str, object],
    mask_output: bool = True,
) -> pd.DataFrame:
    """Evaluate a safe DSL formula on wide PIT matrices; non-finite values & inactive members become NaN."""
    p = formula if isinstance(formula, ParsedFormula) else parse(formula)
    out = _eval_node(p.tree, data)
    if not isinstance(out, pd.DataFrame):
        raise FormulaError("formula evaluates to a scalar constant")
    out = out.replace([np.inf, -np.inf], np.nan)
    if mask_output and ACTIVE_MASK_KEY in data:
        out = out.where(data[ACTIVE_MASK_KEY])  # type: ignore[arg-type]
    return out.astype(np.float32)


def cs_standardize_active(w: pd.DataFrame, active_mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cross-sectional 1%/99% winsorization & z-score STRICTLY on active universe members."""
    x = w.replace([np.inf, -np.inf], np.nan).astype(np.float64)
    if active_mask is not None:
        x = x.where(active_mask)
    lo = x.quantile(0.01, axis=1)
    hi = x.quantile(0.99, axis=1)
    c = x.clip(lo, hi, axis=0)
    mu = c.mean(axis=1)
    sd = c.std(axis=1)
    z = c.sub(mu, axis=0).div(sd.where(sd > 1e-12), axis=0)
    return z.astype(np.float32)


# ------------------------------------------------------------------ Similarity & Deduplication
def subtrees(formula: str | ParsedFormula) -> set[str]:
    p = formula if isinstance(formula, ParsedFormula) else parse(formula)
    out: set[str] = set()

    def walk(n: ast.AST) -> None:
        if isinstance(n, (ast.Name, ast.Constant)):
            return
        out.add(_canon(n))
        for ch in ast.iter_child_nodes(n):
            if isinstance(ch, ast.expr):
                walk(ch)

    walk(p.tree)
    out.add(_canon(p.tree))
    return out


def subtree_similarity(a: str | ParsedFormula, b: str | ParsedFormula) -> float:
    sa, sb = subtrees(a), subtrees(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def core_gene_overlap(a: str | ParsedFormula, b: str | ParsedFormula) -> float:
    pa = a if isinstance(a, ParsedFormula) else parse(a)
    pb = b if isinstance(b, ParsedFormula) else parse(b)
    if not (pa.core_genes | pb.core_genes):
        return 0.0
    return len(pa.core_genes & pb.core_genes) / len(pa.core_genes | pb.core_genes)


# ------------------------------------------------------------------ Grammar-Guided Random & Mutation Generator
WINDOWS = (3, 5, 10, 20, 40, 60, 120, 252)
SHORT_WINDOWS = (1, 2, 3, 5, 10, 20)


def random_formula(
    rng: random.Random,
    max_depth: int = 3,
    allowed_fields: dict[str, str] | None = None,
    prefer_fields: list[str] | None = None,
    forbid_raw_extensive_cs: bool = False,
) -> str:
    """Generate a guaranteed-valid random DSL formula (used for fair random baseline & evolutionary seeding)."""
    pool = list(PIT_FULL_FIELDS if allowed_fields is None else allowed_fields)
    if prefer_fields:
        valid_pref = [f for f in prefer_fields if f in pool]
    else:
        valid_pref = []
    # Scale denominators for Track-H random ratio leaves so random search generates rich normalized ratios
    usd_denoms = [f for f in ("assets", "mcap", "equity", "revenue") if f in pool]
    price_denoms = [f for f in ("close", "vwap", "open", "high", "low") if f in pool]

    def pick_field() -> str:
        f = rng.choice(valid_pref) if (valid_pref and rng.random() < 0.70) else rng.choice(pool)
        if forbid_raw_extensive_cs and rng.random() < 0.55:
            u = FIELD_UNITS.get(f, "DIMENSIONLESS")
            if u in ("USD_FLOW", "USD_STOCK") and usd_denoms:
                d = rng.choice(usd_denoms)
                if d != f:
                    return f"({f} / {d})"
            elif u == "PRICE" and price_denoms:
                d = rng.choice(price_denoms)
                if d != f:
                    return f"({f} / {d})"
            elif u == "VOLUME" and "shares" in pool:
                return f"({f} / shares)"
        return f

    def grow(depth: int) -> str:
        if depth >= max_depth or (depth > 0 and rng.random() < 0.28):
            return pick_field()
        kind = rng.random()
        if kind < 0.50:
            op = rng.choice(list(TS_OPS))
            d_min = TS_OPS[op][1]
            d = rng.choice(SHORT_WINDOWS) if op in ("delay", "delta") else rng.choice([w for w in WINDOWS if w >= d_min])
            if TS_OPS[op][0] == 2:
                return f"{op}({grow(depth + 1)}, {grow(depth + 1)}, {d})"
            return f"{op}({grow(depth + 1)}, {d})"
        if kind < 0.68:
            return f"{rng.choice(list(CS_OPS))}({grow(depth + 1)})"
        if kind < 0.78:
            return f"{rng.choice(list(EW_OPS))}({grow(depth + 1)})"
        if kind < 0.84:
            return f"{rng.choice(list(EW2_OPS))}({grow(depth + 1)}, {grow(depth + 1)})"
        return f"({grow(depth + 1)} {rng.choice(list(BINOPS.values()))} {grow(depth + 1)})"

    for _ in range(500 if forbid_raw_extensive_cs else 250):
        cand = grow(0)
        try:
            p = parse(
                cand,
                allowed_fields=allowed_fields or PIT_FULL_FIELDS,
                allow_core99_text=False,
                check_dimensions=True,
                require_scale_invariant=True,
                forbid_raw_extensive_cs=forbid_raw_extensive_cs,
            )
            if p.n_nodes >= 3:
                return p.formula
        except FormulaError:
            continue
    return "sector_neutral(rank(returns))"


def grammar_help(allowed_fields: dict[str, str] | None = None) -> str:
    fmap = PIT_FULL_FIELDS if allowed_fields is None else allowed_fields
    lines = ["Fields:"] + [f"  {k}: {v}" for k, v in fmap.items()]
    lines.append(f"Time-series operators (integer window d in {C.MIN_WINDOW}..{C.MAX_WINDOW}; delay/delta allow d >= 1):")
    for k, (n, _, desc) in TS_OPS.items():
        sig = f"{k}(x, y, d)" if n == 2 else f"{k}(x, d)"
        lines.append(f"  {sig}: {desc}")
    lines += ["Cross-sectional operators (active PIT members only):"] + [f"  {k}(x): {v}" for k, v in CS_OPS.items()]
    lines += ["Element-wise operators:"] + [f"  {k}(x): {v}" for k, v in EW_OPS.items()]
    lines += [f"  {k}(x, y): {v}" for k, v in EW2_OPS.items()]
    lines += [
        "Arithmetic: + - * / and unary minus.",
        f"Limits: <= {C.MAX_AST_NODES} nodes, depth <= {C.MAX_AST_DEPTH}, strictly backward-looking.",
    ]
    return "\n".join(lines)
