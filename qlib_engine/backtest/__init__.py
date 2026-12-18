"""Native Microsoft Qlib backtest execution, analytics, and legacy cross-validation."""
from __future__ import annotations

from .analytics import build_backtest_report, compute_signal_metrics
from .cross_validate import run_legacy_cross_validation
from .runner import QlibBacktestOutput, ensure_qlib_initialized, run_qlib_backtest

__all__ = [
    "QlibBacktestOutput",
    "ensure_qlib_initialized",
    "run_qlib_backtest",
    "build_backtest_report",
    "compute_signal_metrics",
    "run_legacy_cross_validation",
]
