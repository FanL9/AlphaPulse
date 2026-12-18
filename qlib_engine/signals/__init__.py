"""Unified signal loading and offline/online alignment (including dynamic CAPM auditing)."""
from __future__ import annotations

from .alignment import (
    SIGNAL_MODES,
    apply_signal_mode,
    audit_dynamic_capm_impact,
    compute_point_in_time_beta_60d,
    compute_point_in_time_spy_drift_5d,
)
from .loader import MODEL_CATALOG, get_model_catalog, load_signal_panel, list_available_models

__all__ = [
    "SIGNAL_MODES",
    "MODEL_CATALOG",
    "get_model_catalog",
    "list_available_models",
    "load_signal_panel",
    "apply_signal_mode",
    "audit_dynamic_capm_impact",
    "compute_point_in_time_spy_drift_5d",
    "compute_point_in_time_beta_60d",
]
