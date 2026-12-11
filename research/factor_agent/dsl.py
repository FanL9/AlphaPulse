"""A small formula language for alpha factors.

The Factor Research Agent writes factors as formula strings such as
``rank(ts_corr(close, volume, 20))``. This module parses a formula with Python's
``ast`` module, accepts only a whitelist of fields and operators, and evaluates
it on wide (date x ticker) price matrices.

Look-ahead is impossible by construction: every time-series operator only uses
the current and past rows, ``delay`` and ``delta`` require a positive lag, and
there is no operator that reads future values.
"""
from __future__ import annotations

import ast
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- grammar
FIELDS = {
    "open": "adjusted open price",
    "high": "adjusted high price",
    "low": "adjusted low price",
    "close": "adjusted close price",
    "vwap": "typical price (high + low + close) / 3",
    "volume": "adjusted share volume",
    "returns": "daily close-to-close return",
    "mkt_ret": "daily return of the S&P 500 ETF (SPY), same value for every stock",
    "ret_overnight": "open / previous close - 1 (overnight return)",
    "ret_intraday": "close / open - 1 (intraday return)",
    "dollar_volume": "close * volume (traded value)",
    # SEC filing fields, point-in-time: a 10-K/10-Q is usable from the day after its filing date and its
    # tone is missing when the latest periodic report is older than 200 days; 8-Ks filed before the day
    "lm_net_tone": "(positive - negative words) / words in the MD&A of the latest 10-K/10-Q",
    "lm_negative": "share of negative words (Loughran-McDonald) in the latest 10-K/10-Q",
    "lm_uncertainty": "share of uncertainty words in the latest 10-K/10-Q",
    "lm_neg_change": "change of the negative-word share versus the previous report of the same form",
    "days_since_filing": "calendar days since the latest 10-K/10-Q was filed",
    "n_8k_30d": "number of 8-K (material event) filings in the last 30 calendar days",
}
FILING_FIELDS = ("lm_net_tone", "lm_negative", "lm_uncertainty", "lm_neg_change", "days_since_filing", "n_8k_30d")

# Point-in-time fundamentals from the SEC XBRL company facts (added in agent version 5; research/factor_library/
# fundamentals.py): each number is taken from the filing that first reported it and is usable from the day after
# that filing; flows are trailing twelve months (TTM) built from the fiscal quarters. Values are in US dollars.
FUNDAMENTAL_FIELDS = {
    "mcap": "market value of equity (split-adjusted shares outstanding * unadjusted close)",
    "shares": "shares outstanding, split-adjusted",
    "assets": "total assets (latest balance sheet)",
    "equity": "stockholders' equity, i.e. book value (latest balance sheet)",
    "cash": "cash and cash equivalents (latest balance sheet)",
    "revenue": "revenue, TTM (missing for most banks)",
    "net_income": "net income, TTM",
    "cfo": "cash flow from operations, TTM",
    "capex": "capital expenditure, TTM (0 when not reported)",
    "dividends": "dividends paid, TTM (0 when not reported)",
    "buybacks": "share repurchases, TTM (0 when not reported)",
    "rd": "research and development expense, TTM (0 when not reported)",
    "net_income_q": "net income of the latest fiscal quarter",
    "net_income_q_lag4": "net income of the same fiscal quarter one year earlier",
}
ALL_FIELDS = {**FIELDS, **FUNDAMENTAL_FIELDS}       # the parser accepts every field; a run picks its own set

# name -> (number of series arguments, takes a window, description)
TS_OPS = {
    "ts_mean": (1, True, "rolling mean over the last d days"),
    "ts_std": (1, True, "rolling standard deviation"),
    "ts_sum": (1, True, "rolling sum"),
    "ts_min": (1, True, "rolling minimum"),
    "ts_max": (1, True, "rolling maximum"),
    "ts_rank": (1, True, "percentile rank of today's value within the last d days"),
    "ts_zscore": (1, True, "(x - rolling mean) / rolling std"),
    "ts_skew": (1, True, "rolling skewness"),
    "decay_linear": (1, True, "linearly weighted moving average, most recent day weighted most"),
    "delta": (1, True, "x minus its value d days ago"),
    "delay": (1, True, "value d days ago"),
    "ts_corr": (2, True, "rolling correlation of x and y"),
    "ts_cov": (2, True, "rolling covariance of x and y"),
}
CS_OPS = {
    "rank": "cross-sectional percentile rank across stocks on each day",
    "cs_zscore": "cross-sectional z-score across stocks on each day",
    "sector_neutral": "x minus the mean of x over the stock's GICS sector on each day (as IndNeutralize in Alpha101)",
}
EW_OPS = {
    "abs": "absolute value",
    "log": "sign(x) * log(1 + |x|)",
    "sign": "sign of x (-1, 0, 1)",
    "sqrt": "sign(x) * sqrt(|x|)",
}
EW2_OPS = {
    "min": "element-wise minimum of x and y",
    "max": "element-wise maximum of x and y",
}
BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}

MIN_WINDOW, MAX_WINDOW = 2, 252                # 252 trading days = one year
MAX_NODES, MAX_DEPTH = 30, 7
SECTORS = "__sectors__"                        # key of the ticker -> sector Series in the data dict


class FormulaError(ValueError):
    """Raised for a formula that is not valid in the factor language."""


@dataclass
class Parsed:
    formula: str
    tree: ast.AST
    n_nodes: int
    depth: int
    fields: set
    max_window: int


# ----------------------------------------------------------------------------- parsing
def _check(node: ast.AST, depth: int, info: dict) -> None:
    info["nodes"] += 1
    info["depth"] = max(info["depth"], depth)
    if isinstance(node, ast.Name):
        if node.id not in ALL_FIELDS:
            raise FormulaError(f"unknown field '{node.id}'; allowed fields: {', '.join(ALL_FIELDS)}")
        info["fields"].add(node.id)
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise FormulaError("only numeric constants are allowed")
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub):
            raise FormulaError("only unary minus is allowed")
        _check(node.operand, depth + 1, info)
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in BINOPS:
            raise FormulaError("only + - * / are allowed")
        _check(node.left, depth + 1, info)
        _check(node.right, depth + 1, info)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise FormulaError("calls must look like op(arg, ...) without keywords")
        name, args = node.func.id, node.args
        if name in TS_OPS:
            n_series, _, _ = TS_OPS[name]
            if len(args) != n_series + 1:
                raise FormulaError(f"{name} takes {n_series} series and a window: {name}(x{', y' if n_series == 2 else ''}, d)")
            d = args[-1]
            if not (isinstance(d, ast.Constant) and isinstance(d.value, int) and not isinstance(d.value, bool)):
                raise FormulaError(f"the window of {name} must be an integer constant")
            lo = 1 if name in ("delay", "delta") else MIN_WINDOW
            if not lo <= d.value <= MAX_WINDOW:
                raise FormulaError(f"the window of {name} must be between {lo} and {MAX_WINDOW}")
            info["max_window"] = max(info["max_window"], d.value)
            for a in args[:-1]:
                _check(a, depth + 1, info)
        elif name in CS_OPS or name in EW_OPS:
            if len(args) != 1:
                raise FormulaError(f"{name} takes exactly one argument")
            _check(args[0], depth + 1, info)
        elif name in EW2_OPS:
            if len(args) != 2:
                raise FormulaError(f"{name} takes exactly two arguments: {name}(x, y)")
            for a in args:
                _check(a, depth + 1, info)
        else:
            raise FormulaError(f"unknown operator '{name}'; allowed operators: "
                               f"{', '.join([*TS_OPS, *CS_OPS, *EW_OPS, *EW2_OPS])}")
    else:
        raise FormulaError(f"syntax element '{type(node).__name__}' is not allowed")


def _label(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.UnaryOp):
        return "-x"
    if isinstance(node, ast.BinOp):
        return BINOPS.get(type(node.op), "?")
    return node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else "?"


def _deepest_chain(node: ast.AST) -> list[str]:
    """Labels on the longest root-to-leaf path (window arguments ignored), for error messages."""
    if isinstance(node, ast.Call):
        kids = node.args[:-1] if isinstance(node.func, ast.Name) and node.func.id in TS_OPS else node.args
    elif isinstance(node, ast.BinOp):
        kids = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp):
        kids = [node.operand]
    else:
        kids = []
    best = max((_deepest_chain(k) for k in kids), key=len, default=[])
    return [_label(node)] + best


def parse(formula: str) -> Parsed:
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("empty formula")
    if len(formula) > 400:
        raise FormulaError("formula is too long")
    try:
        tree = ast.parse(formula.strip(), mode="eval").body
    except SyntaxError as e:
        raise FormulaError(f"syntax error: {e.msg}") from None
    info = {"nodes": 0, "depth": 0, "fields": set(), "max_window": 0}
    _check(tree, 1, info)
    if not info["fields"]:
        raise FormulaError("the formula must use at least one data field")
    if info["nodes"] > MAX_NODES:
        raise FormulaError(f"too complex: {info['nodes']} nodes (limit {MAX_NODES})")
    if info["depth"] > MAX_DEPTH:
        raise FormulaError(f"too deeply nested: depth {info['depth']} (limit {MAX_DEPTH}); deepest chain: "
                           f"{' > '.join(_deepest_chain(tree))}. Remove a level, e.g. drop a wrapper "
                           "such as rank or abs, or write a ratio of two series instead of nested ratios")
    return Parsed(formula.strip(), tree, info["nodes"], info["depth"], info["fields"], info["max_window"])


# ----------------------------------------------------------------------------- evaluation
def _decay_linear(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = np.arange(1, d + 1, dtype=float)
    w /= w.sum()
    out = sum(w[d - 1 - k] * x.shift(k) for k in range(d))
    return out


def _eval(node: ast.AST, data: dict[str, pd.DataFrame]):
    if isinstance(node, ast.Name):
        return data[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        return -_eval(node.operand, data)
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, data), _eval(node.right, data)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        b = b.where(b.abs() > 1e-12) if isinstance(b, pd.DataFrame) else (b if abs(b) > 1e-12 else np.nan)
        return a / b
    name, args = node.func.id, node.args
    if name in TS_OPS:
        d = args[-1].value
        x = _eval(args[0], data)
        if not isinstance(x, pd.DataFrame):
            raise FormulaError(f"{name} needs a data series, not a constant")
        r = x.rolling(d, min_periods=d)
        if name == "ts_mean":
            return r.mean()
        if name == "ts_std":
            return r.std()
        if name == "ts_sum":
            return r.sum()
        if name == "ts_min":
            return r.min()
        if name == "ts_max":
            return r.max()
        if name == "ts_rank":
            return r.rank(pct=True)
        if name == "ts_zscore":
            return (x - r.mean()) / r.std().where(lambda s: s > 1e-12)
        if name == "ts_skew":
            return r.skew()
        if name == "decay_linear":
            return _decay_linear(x, d)
        if name == "delta":
            return x - x.shift(d)
        if name == "delay":
            return x.shift(d)
        y = _eval(args[1], data)
        if not isinstance(y, pd.DataFrame):
            raise FormulaError(f"{name} needs two data series")
        if name == "ts_corr":
            return r.corr(y, pairwise=False)
        return r.cov(y, pairwise=False)
    if name in EW2_OPS:
        a, b = _eval(args[0], data), _eval(args[1], data)
        if not isinstance(a, pd.DataFrame) and not isinstance(b, pd.DataFrame):
            raise FormulaError(f"{name} needs at least one data series")
        if not isinstance(a, pd.DataFrame):
            a, b = b, a
        out = a.where(a <= b, b) if name == "min" else a.where(a >= b, b)
        return out.where(a.notna() & (b.notna() if isinstance(b, pd.DataFrame) else True))
    x = _eval(args[0], data)
    if not isinstance(x, pd.DataFrame):
        raise FormulaError(f"{name} needs a data series, not a constant")
    if name == "sector_neutral":
        sectors = data[SECTORS].reindex(x.columns)
        return x - x.T.groupby(sectors).transform("mean").T
    if name == "rank":
        return x.rank(axis=1, pct=True)
    if name == "cs_zscore":
        return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).where(lambda s: s > 1e-12), axis=0)
    if name == "abs":
        return x.abs()
    if name == "log":
        return np.sign(x) * np.log1p(x.abs())
    if name == "sign":
        return np.sign(x)
    if name == "sqrt":
        return np.sign(x) * np.sqrt(x.abs())
    raise FormulaError(f"unknown operator '{name}'")


def evaluate(formula: str | Parsed, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute a factor as a (date x ticker) matrix; infinities become NaN."""
    p = formula if isinstance(formula, Parsed) else parse(formula)
    out = _eval(p.tree, data)
    if not isinstance(out, pd.DataFrame):
        raise FormulaError("the formula evaluates to a constant")
    return out.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------- originality
def _canon(node: ast.AST) -> str:
    """Canonical string of a subtree with numeric constants replaced by C."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return "C"
    if isinstance(node, ast.UnaryOp):
        return f"neg({_canon(node.operand)})"
    if isinstance(node, ast.BinOp):
        a, b = _canon(node.left), _canon(node.right)
        op = BINOPS[type(node.op)]
        if op in "+*":                       # commutative: order does not matter
            a, b = sorted((a, b))
        return f"({a}{op}{b})"
    args = [_canon(a) for a in node.args]
    if node.func.id in ("ts_corr", "ts_cov", "min", "max"):  # symmetric in x and y
        args[:2] = sorted(args[:2])
    return f"{node.func.id}({','.join(args)})"


def subtrees(formula: str | Parsed) -> set[str]:
    p = formula if isinstance(formula, Parsed) else parse(formula)
    out = set()

    def walk(n):
        if isinstance(n, (ast.Name, ast.Constant)):
            return
        out.add(_canon(n))
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.expr):
                walk(c)
    walk(p.tree)
    out.add(_canon(p.tree))
    return out


def root_genes(formula: str | Parsed, min_ops: int = 2) -> set[str]:
    """Subtrees with at least ``min_ops`` operators, windows abstracted (the "root genes" of AutoAlpha,
    used for frequent subtree avoidance as in Shi et al. 2025, "Navigating the Alpha Jungle")."""
    return {t for t in subtrees(formula) if t.count("(") >= min_ops}


def similarity(a: str | Parsed, b: str | Parsed) -> float:
    """Jaccard similarity of the two formulas' subtree sets (windows ignored).

    1.0 means the same structure (e.g. ts_mean(close, 5) vs ts_mean(close, 20)).
    """
    sa, sb = subtrees(a), subtrees(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


# ----------------------------------------------------------------------------- random formulas
WINDOWS = [3, 5, 10, 20, 40, 60, 120]


def random_formula(rng: random.Random, max_depth: int = 3, fields: dict | None = None) -> str:
    """Random formula from the same grammar (used as a control group for the agent). `fields` defaults to the
    price and filing fields of agent versions 1-4, so that their random draws stay reproducible."""
    fields = list(FIELDS if fields is None else fields)

    def grow(depth):
        if depth >= max_depth or rng.random() < 0.25:
            return rng.choice(fields)
        kind = rng.random()
        if kind < 0.55:
            op = rng.choice(list(TS_OPS))
            d = rng.choice(WINDOWS)
            if op in ("delay", "delta"):
                d = rng.choice([1, 2, 3, 5, 10, 20])
            if TS_OPS[op][0] == 2:
                return f"{op}({grow(depth + 1)}, {grow(depth + 1)}, {d})"
            return f"{op}({grow(depth + 1)}, {d})"
        if kind < 0.7:
            return f"{rng.choice(list(CS_OPS))}({grow(depth + 1)})"
        if kind < 0.8:
            return f"{rng.choice(list(EW_OPS))}({grow(depth + 1)})"
        if kind < 0.85:
            return f"{rng.choice(list(EW2_OPS))}({grow(depth + 1)}, {grow(depth + 1)})"
        return f"({grow(depth + 1)} {rng.choice(list(BINOPS.values()))} {grow(depth + 1)})"

    while True:
        f = grow(0)
        try:
            p = parse(f)
            if p.n_nodes >= 3:
                return p.formula
        except FormulaError:
            continue


def grammar_help(fields: dict | None = None) -> str:
    """Description of the language, used in the LLM prompt."""
    lines = ["Fields:"] + [f"  {k}: {v}" for k, v in (FIELDS if fields is None else fields).items()]
    lines += ["Time-series operators (d = integer window in days, "
              f"{MIN_WINDOW}..{MAX_WINDOW}; delay/delta allow d >= 1):"]
    for k, (n, _, desc) in TS_OPS.items():
        sig = f"{k}(x, y, d)" if n == 2 else f"{k}(x, d)"
        lines.append(f"  {sig}: {desc}")
    lines += ["Cross-sectional operators:"] + [f"  {k}(x): {v}" for k, v in CS_OPS.items()]
    lines += ["Element-wise operators:"] + [f"  {k}(x): {v}" for k, v in EW_OPS.items()]
    lines += [f"  {k}(x, y): {v}" for k, v in EW2_OPS.items()]
    lines += ["Arithmetic: + - * / with numbers or series; unary minus.",
              f"Limits: at most {MAX_NODES} nodes and nesting depth {MAX_DEPTH} (every operator, field and "
              "number counts as a node; a field inside one operator is depth 2). There is no conditional "
              "operator (use sign, min or max) and no way to read future values."]
    return "\n".join(lines)
