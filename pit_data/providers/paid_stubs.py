"""Extensible Provider adapters reserved for future paid institutional data feeds.

All stubs conform strictly to `BaseFetcher` (TET pattern) and register in `ProviderRegistry`
so upgrading from Option A (Free-first) to a commercial subscription (Tiingo Power, EODHD,
Norgate Data, Polygon/Massive) requires only setting the corresponding environment key without
changing any downstream storage, DuckDB query, DQ monitor, or Qlib backtest code.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from pit_data.config import EODHD_API_KEY, NORGATE_DATA_DIR, POLYGON_API_KEY, TIINGO_API_KEY, TIINGO_POWER_ENABLED
from pit_data.providers.base import BaseFetcher, ProviderMetadata, ProviderRegistry


@ProviderRegistry.register
class TiingoPowerPriceFetcher(BaseFetcher[dict[str, Any], pd.DataFrame, pd.DataFrame]):
    metadata = ProviderMetadata(
        name="tiingo_power_eod",
        domain="prices",
        tier="paid",
        license="Tiingo Power Commercial ($30/mo)",
        rate_limit_desc="5,000 req/hr, unlimited unique symbols/month",
        coverage_notes="Removes free 500 symbols/mo cap; supports permaTicker + delisted EOD.",
        requires_api_key=True,
        is_configured=bool(TIINGO_API_KEY and TIINGO_POWER_ENABLED),
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        if not (TIINGO_API_KEY and TIINGO_POWER_ENABLED):
            raise RuntimeError("Tiingo Power not enabled. Set TIINGO_API_KEY and TIINGO_POWER_ENABLED=1 in .env.")
        return dict(params)

    def extract_data(self, query: dict[str, Any]) -> pd.DataFrame:
        # Delegates to TiingoPriceFetcher with high hourly & unlimited symbol budgets
        from pit_data.providers.prices import TiingoDelistedPriceFetcher

        fetcher = TiingoDelistedPriceFetcher(hourly_budget=4500, monthly_symbol_budget=100000)
        return fetcher.extract_data(fetcher.transform_query(query))

    def transform_data(self, raw: pd.DataFrame, ingested_at: datetime, data_version: str) -> pd.DataFrame:
        return raw


@ProviderRegistry.register
class EODHDPriceFetcher(BaseFetcher[dict[str, Any], pd.DataFrame, pd.DataFrame]):
    metadata = ProviderMetadata(
        name="eodhd_delisted_eod",
        domain="prices",
        tier="paid",
        license="EODHD All-World (~$19.99/mo annual)",
        rate_limit_desc="100,000 req/day",
        coverage_notes="Explicit US delisted equities (`delisted=1`), splits, dividends and fundamentals.",
        requires_api_key=True,
        is_configured=bool(EODHD_API_KEY),
        is_implemented=False,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        if not EODHD_API_KEY:
            raise NotImplementedError("Set EODHD_API_KEY in .env to enable EODHD delisted provider.")
        return dict(params)

    def extract_data(self, query: dict[str, Any]) -> pd.DataFrame:
        raise NotImplementedError("EODHD adapter slot reserved for paid tier activation.")

    def transform_data(self, raw: pd.DataFrame, ingested_at: datetime, data_version: str) -> pd.DataFrame:
        return raw


@ProviderRegistry.register
class NorgateDataFetcher(BaseFetcher[dict[str, Any], pd.DataFrame, pd.DataFrame]):
    metadata = ProviderMetadata(
        name="norgate_platinum",
        domain="prices",
        tier="paid",
        license="Norgate Data Platinum (~$630/yr)",
        rate_limit_desc="Local Windows NDU database (unlimited local reads)",
        coverage_notes="Institutional gold standard: complete US delisted equities + PIT S&P 500 constituents back to 1990.",
        requires_api_key=True,
        is_configured=bool(NORGATE_DATA_DIR),
        is_implemented=False,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        if not NORGATE_DATA_DIR:
            raise NotImplementedError("Set NORGATE_DATA_DIR (with `norgatedata` package) to enable Norgate provider.")
        return dict(params)

    def extract_data(self, query: dict[str, Any]) -> pd.DataFrame:
        raise NotImplementedError("Norgate Data adapter slot reserved for paid tier activation.")

    def transform_data(self, raw: pd.DataFrame, ingested_at: datetime, data_version: str) -> pd.DataFrame:
        return raw


@ProviderRegistry.register
class PolygonPriceFetcher(BaseFetcher[dict[str, Any], pd.DataFrame, pd.DataFrame]):
    metadata = ProviderMetadata(
        name="polygon_massive_eod",
        domain="prices",
        tier="paid",
        license="Polygon.io / Massive ($29-$199/mo)",
        rate_limit_desc="Unlimited calls on paid plans; 5-20+ yr delisted history by tier",
        coverage_notes="Supports `active=false` delisted US equities, splits and dividends.",
        requires_api_key=True,
        is_configured=bool(POLYGON_API_KEY),
        is_implemented=False,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        if not POLYGON_API_KEY:
            raise NotImplementedError("Set POLYGON_API_KEY in .env to enable Polygon/Massive provider.")
        return dict(params)

    def extract_data(self, query: dict[str, Any]) -> pd.DataFrame:
        raise NotImplementedError("Polygon/Massive adapter slot reserved for paid tier activation.")

    def transform_data(self, raw: pd.DataFrame, ingested_at: datetime, data_version: str) -> pd.DataFrame:
        return raw
