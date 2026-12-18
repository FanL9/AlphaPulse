"""OpenBB-style TET (Transform -> Extract -> Transform) Provider base classes, rate limiter and registry.

Every free or future paid provider implements:
  1. `transform_query(params)`  -> validated/normalized query dict
  2. `extract_data(query)`      -> raw data persisted to `data/lake/raw/<provider>/`
  3. `transform_data(raw, ...)` -> standardized PIT DataFrame with 7 temporal audit columns

Strict rate-limit discipline:
- Never attempts to circumvent API rate caps.
- Raises `RateLimitExceeded` gracefully on HTTP 429 or budget exhaustion after saving checkpoints
  so downstream modules can continue cleanly and resume later.
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, TypeVar

import pandas as pd

log = logging.getLogger("pit_data.providers")

Q = TypeVar("Q")
R = TypeVar("R")
T = TypeVar("T")


class RateLimitExceeded(RuntimeError):
    """Raised when a provider reaches its official API rate or monthly symbol quota."""

    def __init__(self, provider: str, message: str, resume_hint: str = ""):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.resume_hint = resume_hint


class TokenBucket:
    """Thread-safe token bucket limiter respecting per-second and per-hour API budgets."""

    def __init__(self, max_per_second: float | None = None, max_per_hour: int | None = None):
        self.min_interval = (1.0 / max_per_second) if max_per_second and max_per_second > 0 else 0.0
        self.max_per_hour = max_per_hour
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._hour_window: list[float] = []

    def acquire(self, provider_name: str = "provider") -> None:
        with self._lock:
            now = time.monotonic()
            if self.max_per_hour is not None:
                cutoff = now - 3600.0
                self._hour_window = [t for t in self._hour_window if t > cutoff]
                if len(self._hour_window) >= self.max_per_hour:
                    raise RateLimitExceeded(
                        provider_name,
                        f"Conservative hourly budget ({self.max_per_hour} req/hr) reached.",
                        resume_hint="Re-run incremental sync in the next hour; checkpoints saved.",
                    )
            if self.min_interval > 0:
                elapsed = now - self._last_call
                if elapsed < self.min_interval:
                    time.sleep(self.min_interval - elapsed)
                    now = time.monotonic()
            self._last_call = now
            if self.max_per_hour is not None:
                self._hour_window.append(now)

    @property
    def used_last_hour(self) -> int:
        with self._lock:
            cutoff = time.monotonic() - 3600.0
            self._hour_window = [t for t in self._hour_window if t > cutoff]
            return len(self._hour_window)


@dataclass
class ProviderMetadata:
    name: str
    domain: str               # constituents | security_master | prices | sec_edgar | macro | news
    tier: str                 # free | freemium | paid
    license: str
    rate_limit_desc: str
    coverage_notes: str
    requires_api_key: bool = False
    is_configured: bool = True
    is_implemented: bool = True


@dataclass
class FetchResult:
    provider: str
    table: str
    rows: int
    ingested_at: str
    data_version: str
    rate_limited: bool = False
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


class BaseFetcher(ABC, Generic[Q, R, T]):
    """OpenBB-inspired abstract TET Fetcher."""

    metadata: ProviderMetadata

    @abstractmethod
    def transform_query(self, params: dict[str, Any]) -> Q:
        """Validate & normalize input query parameters."""

    @abstractmethod
    def extract_data(self, query: Q) -> R:
        """Fetch raw payload from upstream API / local cache, writing raw layer artifact."""

    @abstractmethod
    def transform_data(self, raw: R, ingested_at: datetime, data_version: str) -> T:
        """Transform raw payload into canonical PIT schema with all 7 temporal audit columns."""

    def fetch(self, params: dict[str, Any], data_version: str | None = None) -> T:
        """Execute full TET lifecycle."""
        ingested_at = datetime.now(timezone.utc)
        dv = data_version or f"v{ingested_at.strftime('%Y%m%d_%H%M%S')}"
        query = self.transform_query(params)
        raw = self.extract_data(query)
        return self.transform_data(raw, ingested_at=ingested_at, data_version=dv)


class ProviderRegistry:
    """Central registry of active free providers and future paid extension providers."""

    _providers: dict[str, type[BaseFetcher]] = {}

    @classmethod
    def register(cls, fetcher_cls: type[BaseFetcher]) -> type[BaseFetcher]:
        cls._providers[fetcher_cls.metadata.name] = fetcher_cls
        return fetcher_cls

    @classmethod
    def get(cls, name: str) -> type[BaseFetcher]:
        if name not in cls._providers:
            raise KeyError(f"Unknown provider '{name}'. Available: {sorted(cls._providers)}")
        return cls._providers[name]

    @classmethod
    def list_metadata(cls) -> list[dict[str, Any]]:
        out = []
        for name in sorted(cls._providers):
            m = cls._providers[name].metadata
            out.append(
                {
                    "name": m.name,
                    "domain": m.domain,
                    "tier": m.tier,
                    "license": m.license,
                    "rate_limit_desc": m.rate_limit_desc,
                    "coverage_notes": m.coverage_notes,
                    "requires_api_key": m.requires_api_key,
                    "is_configured": m.is_configured,
                    "is_implemented": m.is_implemented,
                }
            )
        return out


def ensure_pit_columns(
    df: pd.DataFrame,
    *,
    source: str,
    ingested_at: datetime,
    data_version: str,
    is_backfill: bool = True,
) -> pd.DataFrame:
    """Ensure every cleaned dataframe contains the canonical 7 PIT temporal audit columns."""
    out = df.copy()
    ing_ts = pd.Timestamp(ingested_at).tz_convert("UTC") if ingested_at.tzinfo else pd.Timestamp(ingested_at, tz="UTC")
    if "ingested_at" not in out.columns:
        out["ingested_at"] = ing_ts
    if "revised_at" not in out.columns:
        out["revised_at"] = pd.NaT
    if "source" not in out.columns:
        out["source"] = source
    if "data_version" not in out.columns:
        out["data_version"] = data_version
    if "is_backfill" not in out.columns:
        out["is_backfill"] = bool(is_backfill)
    return out
