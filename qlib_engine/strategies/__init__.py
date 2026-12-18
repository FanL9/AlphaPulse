"""Qlib-native portfolio construction strategies and hard weight constraints."""
from __future__ import annotations

from .constraints import WeightConstraintResult, assert_weight_constraints, project_long_only_weights
from .portfolio_strategies import (
    AlphaPulseOrderGenerator,
    AlphaPulseTopkDropoutStrategy,
    AlphaPulseWeightStrategy,
    EqualWeightUniverseStrategy,
    SPYBuyHoldStrategy,
)
from .registry import STRATEGY_CATALOG, build_strategy

__all__ = [
    "WeightConstraintResult",
    "project_long_only_weights",
    "assert_weight_constraints",
    "AlphaPulseOrderGenerator",
    "AlphaPulseWeightStrategy",
    "AlphaPulseTopkDropoutStrategy",
    "EqualWeightUniverseStrategy",
    "SPYBuyHoldStrategy",
    "STRATEGY_CATALOG",
    "build_strategy",
]
