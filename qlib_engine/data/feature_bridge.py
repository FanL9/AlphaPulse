"""Extensible Point-in-Time data & universe interfaces for future AlphaPulse modules.

This module intentionally decouples future integrations (SEC XBRL financials,
FinRAG/news catalysts, Factor Research Agent DSL formulas, and Point-in-Time
historical S&P 500 membership tables) from the core Qlib backtest engine.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class FeatureSourceSpec:
    name: str
    category: str             # "fundamental" | "filing_sentiment" | "news" | "dsl_factor" | "custom"
    pit_rule: str             # e.g. "available_from <= trade_date (filing_date + 1 trading day)"
    fields: tuple[str, ...]
    description: str = ""


class PointInTimeFeatureSource(ABC):
    """Contract for external Point-in-Time feature providers bridged into Qlib workflows."""

    @property
    @abstractmethod
    def spec(self) -> FeatureSourceSpec:
        raise NotImplementedError

    @abstractmethod
    def load(
        self,
        instruments: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        as_of: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame indexed by MultiIndex `(datetime, instrument)` with strictly PIT values."""
        raise NotImplementedError


class PointInTimeUniverseProvider(ABC):
    """Contract for dynamic historical universe membership (to eliminate survivorship bias)."""

    @property
    @abstractmethod
    def has_survivorship_bias(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def members_on(self, trade_date: str | pd.Timestamp) -> list[str]:
        """Return active tradable tickers known on or before `trade_date`."""
        raise NotImplementedError

    @abstractmethod
    def sector_map(self) -> dict[str, str]:
        """Return ticker -> GICS sector mapping."""
        raise NotImplementedError


class StaticLeadersUniverseProvider(PointInTimeUniverseProvider):
    """Adapter around AlphaPulse's current static 99 S&P 500 sector-leaders universe.

    Explicitly flags `has_survivorship_bias = True` while enforcing true listing start dates
    so tickers are never considered tradable prior to their first real market bar.
    """

    def __init__(self, universe_csv: Path, instruments_txt: Path | None = None):
        self.universe_df = pd.read_csv(universe_csv)
        self.universe_df["ticker"] = self.universe_df["ticker"].astype(str).str.upper()
        self._equities = self.universe_df[self.universe_df.get("is_benchmark", False) != True].copy()  # noqa: E712
        self._sectors = dict(zip(self._equities["ticker"], self._equities["sector"].fillna("Unknown")))
        self._spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        if instruments_txt is not None and instruments_txt.exists():
            for line in instruments_txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    self._spans[parts[0].upper()] = (pd.Timestamp(parts[1]), pd.Timestamp(parts[2]))

    @property
    def has_survivorship_bias(self) -> bool:
        return True

    def members_on(self, trade_date: str | pd.Timestamp) -> list[str]:
        dt = pd.Timestamp(trade_date).tz_localize(None).normalize()
        if not self._spans:
            return sorted(self._equities["ticker"].tolist())
        return sorted(tk for tk, (s, e) in self._spans.items() if s <= dt <= e and tk in self._sectors)

    def sector_map(self) -> dict[str, str]:
        return dict(self._sectors)


class FeatureRegistry:
    """Central registry for mounting external PIT feature sources into future Qlib handlers."""

    def __init__(self) -> None:
        self._sources: dict[str, PointInTimeFeatureSource] = {}

    def register(self, source: PointInTimeFeatureSource) -> None:
        self._sources[source.spec.name] = source

    def list_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.spec.name,
                "category": s.spec.category,
                "pit_rule": s.spec.pit_rule,
                "fields": list(s.spec.fields),
                "description": s.spec.description,
            }
            for s in self._sources.values()
        ]

    def load_merged(
        self,
        names: list[str],
        instruments: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        as_of: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        frames = []
        for n in names:
            if n not in self._sources:
                raise KeyError(f"Unregistered feature source: {n}")
            df = self._sources[n].load(instruments, start_time, end_time, as_of=as_of)
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["datetime", "instrument"]))
        merged = pd.concat(frames, axis=1).sort_index()
        merged.index.names = ["datetime", "instrument"]
        return merged
