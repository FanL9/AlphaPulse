"""Configuration, temporal split boundaries, and objective constants for Phase 3."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAKE_ROOT = Path(os.getenv("PIT_LAKE_ROOT", str(ROOT / "data" / "lake")))
FACTOR_ROOT = LAKE_ROOT / "features" / "factor_platform"
FACTOR_VALUES_DIR = FACTOR_ROOT / "factor_values"
FACTOR_META_DIR = FACTOR_ROOT / "factor_meta"
FACTOR_SIGNALS_DIR = FACTOR_ROOT / "factor_signals"
FACTOR_REPORTS_DIR = FACTOR_ROOT / "reports"
PANEL_CACHE_DIR = FACTOR_ROOT / "panel_cache"

# ------------------------------------------------------------------ Strict Nested Temporal Governance
# Corrected per user directive:
#   - 2010: Warm-up buffer for 252-day rolling windows (never scored)
#   - 2011-2021: Inner factor mining & discovery (5-fold Purged Expanding CV: 2017..2021)
#   - 2022-2023: Outer model/subset selection & bear-market stress test (untouched during mining)
#   - 2024-2026-12-14: Retrospective validation ONLY (2024-2026 H2 was already observed in Phases 1-2!)
#   - > 2026-12-14: Independent forward validation (shadow ledger populated only by future post-freeze data)
WARMUP_START = "2010-01-04"
WARMUP_END = "2010-12-31"

INNER_MINING_START = "2011-01-03"
INNER_MINING_END = "2021-12-31"
INNER_CV_VAL_YEARS: tuple[int, ...] = (2017, 2018, 2019, 2020, 2021)

OUTER_SELECTION_START = "2022-01-03"
OUTER_SELECTION_END = "2023-12-29"

RETROSPECTIVE_START = "2024-01-02"
RETROSPECTIVE_END = "2026-12-14"

INDEPENDENT_FORWARD_START = "2026-12-15"

SPLIT_BOUNDS: dict[str, tuple[str, str | None]] = {
    "inner_mining_cv": (INNER_MINING_START, INNER_MINING_END),
    "outer_selection_2022_2023": (OUTER_SELECTION_START, OUTER_SELECTION_END),
    "retrospective_validation_2024_2026": (RETROSPECTIVE_START, RETROSPECTIVE_END),
    "independent_forward_validation": (INDEPENDENT_FORWARD_START, None),
}

# ------------------------------------------------------------------ Multi-Objective Definitions
ALL_OBJECTIVES: tuple[str, ...] = (
    "J1_cross_ic",
    "J2_topk_excess",
    "J3_downside_avoid",
    "J4_net_efficiency",
    "J5_marginal_synergy",
    "J6_regime_complement",
)

# Default 4D Pareto optimization suite approved by user (all 6 remain computed & selectable)
DEFAULT_PARETO_OBJECTIVES: tuple[str, ...] = (
    "J2_topk_excess",
    "J3_downside_avoid",
    "J4_net_efficiency",
    "J5_marginal_synergy",
)

OBJECTIVE_META: dict[str, dict[str, str]] = {
    "J1_cross_ic": {
        "label": "Cross-Sectional Predictive Power",
        "short": "Cross IC",
        "description": "Sign-aligned Rank ICIR penalized by cross-fold standard error (LCB).",
    },
    "J2_topk_excess": {
        "label": "Top-K Long Selection Alpha",
        "short": "Top-K Alpha",
        "description": "Annualized Top-K excess return over active equal-weight benchmark scaled by sqrt(hit rate).",
    },
    "J3_downside_avoid": {
        "label": "Downside Tail Risk Avoidance",
        "short": "Tail Avoid",
        "description": "Left-tail crash discrimination (AUC - 0.5 for bottom-decile drawdowns) + Bottom-K avoidance.",
    },
    "J4_net_efficiency": {
        "label": "Low-Turnover Net Efficiency",
        "short": "Net Sharpe",
        "description": "Net-of-cost Top-K Sharpe ratio after 10 bps commission + 5 bps slippage per side.",
    },
    "J5_marginal_synergy": {
        "label": "Conditional Marginal Pool Synergy",
        "short": "Pool Synergy",
        "description": "Incremental Ridge judge gain (Top-K net + IC blend) of orthogonalized candidate over existing pool.",
    },
    "J6_regime_complement": {
        "label": "Regime-Conditional Complementarity",
        "short": "Regime Comp",
        "description": "Worst-regime orthogonal IC floor plus stress-regime (high-VIX / bear) pool improvement.",
    },
}

# ------------------------------------------------------------------ Portfolio & Evaluation Defaults
PRIMARY_UNIVERSE = "sp500_pit"
SECONDARY_UNIVERSE = "sector_top9_pit"
LEGACY_UNIVERSE = "fixed_99"

DEFAULT_HORIZON = 5
EVAL_HORIZONS: tuple[int, ...] = (1, 5, 10, 20, 60)

# Retain Top-12 as cross-phase control; Top-15 and Top-20 as expansion experiments
CONTROL_TOP_K = 12
EXPANSION_TOP_KS: tuple[int, ...] = (15, 20)
DEFAULT_REBALANCE_PERIOD = 5
DEFAULT_FEE_BPS_PER_SIDE = 10.0
DEFAULT_SLIPPAGE_BPS_PER_SIDE = 5.0
TOTAL_ONE_WAY_COST_BPS = DEFAULT_FEE_BPS_PER_SIDE + DEFAULT_SLIPPAGE_BPS_PER_SIDE  # 15 bps/side = 30 bps RT
DEFAULT_MAX_SINGLE_WEIGHT = 0.10
DEFAULT_MAX_SECTOR_WEIGHT = 0.30

# ------------------------------------------------------------------ AST DSL & Statistical Gates
MAX_AST_NODES = 30
MAX_AST_DEPTH = 7
MIN_WINDOW = 2
MAX_WINDOW = 252

MAX_SUBTREE_SIMILARITY = 0.75
MAX_CORE_GENE_COUNT = 2
MAX_ABS_CORR = 0.65
MIN_COVERAGE = 0.75
MAX_SUBGROUP_COVERAGE_GAP = 0.25  # Prevent core99 vs non_core99 systematic data bias

FDR_PRESCREEN_ALPHA = 0.15
FDR_ADMISSION_ALPHA = 0.10
NW_MAXLAGS = 5
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_BLOCK_LEN = 10

# ------------------------------------------------------------------ Lifecycle & Categories
LIFECYCLE_STATES: tuple[str, ...] = (
    "Candidate",
    "Evaluating",
    "Validated",
    "Monitoring",
    "Degraded",
    "Retired",
)

FACTOR_CATEGORIES: tuple[str, ...] = (
    "price_volume",
    "momentum_reversal",
    "volatility_liquidity",
    "fundamental_valuation",
    "quality_growth",
    "filing_sentiment",
    "sector_regime",
    "qlib_alpha158",
    "qlib_alpha360",
    "ai_mined",
    "custom",
)

# Qlib engine internal URL
QLIB_ENGINE_URL = os.getenv("QLIB_ENGINE_URL", "http://127.0.0.1:8002").rstrip("/")
SEED = 42

# Phase 3C Part 2 Factor Mining LLM Configuration (DeepSeek Official API)
# Model name `deepseek-flash` serves DeepSeek V4.1 Flash 1214 (`DeepSeek-V4.1-Flash-1214`).
FACTOR_MINING_LLM_MODEL = os.getenv("FACTOR_MINING_LLM_MODEL", "deepseek-flash")
FACTOR_MINING_LLM_MODEL_VERSION = os.getenv("FACTOR_MINING_LLM_MODEL_VERSION", "DeepSeek-V4.1-Flash-1214")
FACTOR_MINING_LLM_REPAIR_MODEL = os.getenv("FACTOR_MINING_LLM_REPAIR_MODEL", "deepseek-flash")


def ensure_factor_dirs() -> None:
    for d in (
        FACTOR_ROOT,
        FACTOR_VALUES_DIR,
        FACTOR_META_DIR,
        FACTOR_SIGNALS_DIR,
        FACTOR_REPORTS_DIR,
        PANEL_CACHE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
