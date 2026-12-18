"""Qlib REG_US data adaptation, incremental sync, manifest versioning, and extensible feature bridges."""
from __future__ import annotations

from .adapter import QlibUSDataAdapter, build_qlib_us_data, sync_qlib_us_data
from .feature_bridge import (
    FeatureRegistry,
    PointInTimeFeatureSource,
    PointInTimeUniverseProvider,
    StaticLeadersUniverseProvider,
)
from .manifest import DatasetManifest, load_manifest, save_manifest

__all__ = [
    "QlibUSDataAdapter",
    "build_qlib_us_data",
    "sync_qlib_us_data",
    "DatasetManifest",
    "load_manifest",
    "save_manifest",
    "PointInTimeFeatureSource",
    "PointInTimeUniverseProvider",
    "StaticLeadersUniverseProvider",
    "FeatureRegistry",
]
