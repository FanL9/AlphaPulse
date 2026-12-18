"""Free-first Point-in-Time Daily Equity Prices & Corporate Actions Providers.

Allocation strategy (Option A — 100% free, zero API limit circumvention):
1. Tier 0 — Local legacy cache (`data/raw/prices_tiingo.parquet`): 0 API calls for existing 100 tickers.
2. Tier 1 — `yfinance` batch fetcher: 0 Tiingo quota for all active S&P 500 constituents, demoted
   still-listed stocks (`index_removal`), and renamed stocks under their current ticker (`META`, `ELV`, etc.).
3. Tier 2 — `TiingoDelistedPriceFetcher`: allocates free Tiingo Starter quota (strict <= 44 req/hr,
   resumable checkpoints in DuckDB/Parquet) exclusively to genuinely delisted equities (`bankruptcy`
   first, then `merger_cash`/`unknown_delist`), using `permaTicker` for recycled symbols and OTC `Q`/`B`
   tickers where available. Gracefully stops on HTTP 429 and preserves all downloaded files.

Strict PIT rules:
- Prices are NEVER forward-filled past `delist_date` / last traded bar.
- Every bar carries exact NYSE `session_close_utc` (`event_time`) and `session_close_final_utc`
  (`published_at` / `available_from`).
- Corporate actions (`split`, `dividend`, `bankruptcy_delist`, `cash_merger`) are extracted cleanly.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from pit_data.calendar import session_close_final_utc, session_close_utc, trading_days
from pit_data.catalog import LakehouseCatalog
from pit_data.config import (
    LAKE_RAW,
    PIT_START_DATE,
    RAW_LEGACY,
    TIINGO_API_KEY,
    TIINGO_FREE_HOURLY_BUDGET,
    TIINGO_FREE_MONTHLY_SYMBOLS,
)
from pit_data.providers.base import (
    BaseFetcher,
    ProviderMetadata,
    ProviderRegistry,
    RateLimitExceeded,
    TokenBucket,
    ensure_pit_columns,
)
from pit_data.schemas import LifecycleStatus

log = logging.getLogger("pit_data.providers.prices")


def _session_timestamps_map(dates: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Vectorized lookup of exact NYSE close UTC & bar-final UTC for each trade_date."""
    uniq = sorted(pd.to_datetime(dates).dropna().dt.normalize().unique())
    ev_map: dict[pd.Timestamp, pd.Timestamp] = {}
    pub_map: dict[pd.Timestamp, pd.Timestamp] = {}
    for d in uniq:
        try:
            ev = session_close_utc(d)
            pub = session_close_final_utc(d)
        except ValueError:
            # Rare OTC/non-standard bar date fallback: 16:00 America/New_York
            ev = pd.Timestamp(d).tz_localize("America/New_York").replace(hour=16, minute=0).tz_convert("UTC")
            pub = ev + pd.Timedelta(minutes=20)
        ev_map[d] = ev
        pub_map[d] = pub
    norm = pd.to_datetime(dates).dt.normalize()
    return norm.map(ev_map), norm.map(pub_map)


def _standardize_price_frame(
    df: pd.DataFrame,
    *,
    security_id: str,
    ticker_at_date: str,
    source: str,
    delist_date: str | None,
    delist_reason: str,
    ingested_at: datetime,
    data_version: str,
    is_backfill: bool = True,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.tz_localize(None).dt.normalize()
    d = d[d["trade_date"] >= pd.Timestamp(PIT_START_DATE)]
    # Truncate strictly at delist_date if non-OTC merger delisted to avoid recycled garbage
    if delist_date and delist_reason in (LifecycleStatus.MERGER_CASH.value, LifecycleStatus.MERGER_STOCK.value):
        cutoff = pd.Timestamp(delist_date) + pd.Timedelta(days=5)
        d = d[d["trade_date"] <= cutoff]
    d = d.dropna(subset=["close"]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    d = d[d["close"] > 0]
    if d.empty:
        return pd.DataFrame()

    # Compute adj_factor safely (= adj_close / close); sanitize invalid values
    if "adj_close" not in d.columns or d["adj_close"].isna().all():
        d["adj_close"] = d["close"]
    factor = (d["adj_close"] / d["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    factor = factor.clip(lower=1e-6)
    d["adj_factor"] = factor
    for raw_c, adj_c in [("open", "adj_open"), ("high", "adj_high"), ("low", "adj_low")]:
        if raw_c not in d.columns:
            d[raw_c] = d["close"]
        if adj_c not in d.columns or d[adj_c].isna().all():
            d[adj_c] = d[raw_c] * factor
    if "volume" not in d.columns:
        d["volume"] = 0.0
    d["volume"] = d["volume"].fillna(0.0).clip(lower=0.0)
    if "adj_volume" not in d.columns or d["adj_volume"].isna().all():
        d["adj_volume"] = d["volume"]
    if "div_cash" not in d.columns:
        d["div_cash"] = 0.0
    d["div_cash"] = d["div_cash"].fillna(0.0)
    if "split_factor" not in d.columns:
        d["split_factor"] = 1.0
    d["split_factor"] = d["split_factor"].fillna(1.0).replace(0.0, 1.0)

    # Widen high/low to enclose open/close
    d["high"] = d[["open", "high", "close"]].max(axis=1)
    d["low"] = d[["open", "low", "close"]].min(axis=1)
    d["adj_high"] = d[["adj_open", "adj_high", "adj_close"]].max(axis=1)
    d["adj_low"] = d[["adj_open", "adj_low", "adj_close"]].min(axis=1)

    d["security_id"] = security_id
    d["ticker_at_date"] = ticker_at_date
    d["is_trading_halt"] = d["volume"] == 0
    d["is_delist_day"] = False
    d["delisting_return"] = np.nan
    d["delisting_return_status"] = "not_applicable"

    if delist_reason in (
        LifecycleStatus.BANKRUPTCY.value,
        LifecycleStatus.MERGER_CASH.value,
        LifecycleStatus.MERGER_STOCK.value,
        LifecycleStatus.UNKNOWN_DELIST.value,
    ):
        d.iloc[-1, d.columns.get_loc("is_delist_day")] = True
        if delist_reason == LifecycleStatus.BANKRUPTCY.value:
            # Honest disclosure: OTC tail captured if present, final liquidation payout unverified in free sources
            d.iloc[-1, d.columns.get_loc("delisting_return_status")] = "unverified_free_source"
        else:
            d.iloc[-1, d.columns.get_loc("delisting_return_status")] = "merger_last_bar_proxy"

    ev_s, pub_s = _session_timestamps_map(d["trade_date"])
    d["event_time"] = ev_s.values
    d["published_at"] = pub_s.values
    d["available_from"] = pub_s.values
    d["year"] = d["trade_date"].dt.year.astype(int)

    cols = [
        "security_id",
        "trade_date",
        "ticker_at_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "adj_volume",
        "div_cash",
        "split_factor",
        "adj_factor",
        "is_trading_halt",
        "is_delist_day",
        "delisting_return",
        "delisting_return_status",
        "event_time",
        "published_at",
        "available_from",
        "year",
    ]
    return ensure_pit_columns(
        d[cols],
        source=source,
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=is_backfill,
    )


@ProviderRegistry.register
class YFinanceActivePriceFetcher(BaseFetcher[dict[str, Any], dict[str, pd.DataFrame], pd.DataFrame]):
    metadata = ProviderMetadata(
        name="yfinance_eod",
        domain="prices",
        tier="free",
        license="Apache-2.0 (yfinance client; Yahoo Finance public market data)",
        rate_limit_desc="Batch chunks of 40 tickers with gentle spacing (zero Tiingo quota)",
        coverage_notes="Covers all ~503 active S&P 500 + ~120 demoted still-listed stocks + renamed tickers.",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "security_master": params["security_master"],
            "start_date": str(params.get("start_date", PIT_START_DATE)),
            "use_cache": bool(params.get("use_cache", True)),
            "chunk_size": int(params.get("chunk_size", 40)),
        }

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        sm: pd.DataFrame = query["security_master"]
        cache_dir = LAKE_RAW / "prices_yfinance_pit"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Target active & still-listed (demoted/renamed) equities
        active_sm = sm[sm["is_active"] == True].copy()  # noqa: E712
        todo_rows = []
        cached_frames: dict[str, pd.DataFrame] = {}

        for _, row in active_sm.iterrows():
            sid = str(row["security_id"])
            tk = str(row["current_ticker"])
            p = cache_dir / f"{sid}.parquet"
            if query["use_cache"] and p.exists() and p.stat().st_size > 200:
                try:
                    cached_frames[sid] = pd.read_parquet(p)
                    continue
                except Exception:
                    pass
            todo_rows.append((sid, tk))

        log.info("yfinance active price fetch: %d cached, %d to download", len(cached_frames), len(todo_rows))
        chunk_size = query["chunk_size"]
        for i in range(0, len(todo_rows), chunk_size):
            batch = todo_rows[i : i + chunk_size]
            tickers = [tk for _, tk in batch]
            try:
                hist = yf.download(
                    tickers,
                    start=query["start_date"],
                    auto_adjust=False,
                    actions=True,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
            except Exception as exc:
                log.warning("yfinance batch %d error: %s", i // chunk_size, exc)
                continue

            multi = isinstance(hist.columns, pd.MultiIndex)
            lvl0 = set(hist.columns.get_level_values(0)) if multi else set()
            for sid, tk in batch:
                try:
                    sub = hist[tk].copy() if (multi and tk in lvl0) else (hist.copy() if (not multi and len(batch) == 1) else pd.DataFrame())
                    if sub.empty or "Close" not in sub.columns:
                        continue
                    sub = sub.dropna(subset=["Close"]).reset_index()
                    dt_col = "Date" if "Date" in sub.columns else sub.columns[0]
                    out = pd.DataFrame(
                        {
                            "trade_date": pd.to_datetime(sub[dt_col]).dt.tz_localize(None),
                            "open": pd.to_numeric(sub["Open"], errors="coerce"),
                            "high": pd.to_numeric(sub["High"], errors="coerce"),
                            "low": pd.to_numeric(sub["Low"], errors="coerce"),
                            "close": pd.to_numeric(sub["Close"], errors="coerce"),
                            "adj_close": pd.to_numeric(sub.get("Adj Close", sub["Close"]), errors="coerce"),
                            "volume": pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0),
                            "div_cash": pd.to_numeric(sub.get("Dividends", 0.0), errors="coerce").fillna(0.0),
                            "split_factor": pd.to_numeric(sub.get("Stock Splits", 0.0), errors="coerce")
                            .fillna(0.0)
                            .replace(0.0, 1.0),
                        }
                    )
                    if not out.empty:
                        out.to_parquet(cache_dir / f"{sid}.parquet", index=False)
                        cached_frames[sid] = out
                except Exception as exc:
                    log.debug("yfinance parse skip %s (%s): %s", tk, sid, exc)
            time.sleep(0.5)

        return {"frames": cached_frames, "security_master": sm}

    def transform_data(self, raw: dict[str, Any], ingested_at: datetime, data_version: str) -> pd.DataFrame:
        sm = raw["security_master"].set_index("security_id").to_dict("index")
        parts = []
        for sid, df in raw["frames"].items():
            meta = sm.get(sid)
            if not meta:
                continue
            # yfinance returns split-adjusted OHLC & volume even when auto_adjust=False.
            # Recover true as-traded raw OHLCV by multiplying by cumulative FUTURE splits (> trade_date)
            # so yfinance matches Tiingo's unadjusted raw prices and PIT market cap is exact across splits.
            d = df.sort_values("trade_date").copy()
            sf = pd.to_numeric(d.get("split_factor", 1.0), errors="coerce").fillna(1.0).replace(0.0, 1.0)
            future_split_mult = sf.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
            for c in ("open", "high", "low", "close"):
                if c in d.columns:
                    d[c] = pd.to_numeric(d[c], errors="coerce") * future_split_mult
            if "volume" in d.columns:
                d["adj_volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
                d["volume"] = d["adj_volume"] / future_split_mult.clip(lower=1e-6)
            std = _standardize_price_frame(
                d,
                security_id=sid,
                ticker_at_date=str(meta["current_ticker"]),
                source="yfinance_eod",
                delist_date=meta.get("delist_date"),
                delist_reason=str(meta.get("delist_reason") or "active"),
                ingested_at=ingested_at,
                data_version=data_version,
                is_backfill=True,
            )
            if not std.empty:
                parts.append(std)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


@ProviderRegistry.register
class TiingoDelistedPriceFetcher(BaseFetcher[dict[str, Any], dict[str, Any], dict[str, Any]]):
    """Rate-limited, checkpointed Tiingo EOD fetcher focusing free quota on delisted equities."""

    metadata = ProviderMetadata(
        name="tiingo_eod",
        domain="prices",
        tier="freemium",
        license="Tiingo Starter Free (50 req/hr, 500 unique symbols/mo) or Power ($30/mo)",
        rate_limit_desc="Strict TokenBucket <= 44 req/hr; auto-checkpoint & graceful stop on HTTP 429",
        coverage_notes="Primary source for legacy 99+SPY cache AND historical delisted/bankrupt S&P 500 via permaTicker & OTC.",
        requires_api_key=True,
        is_configured=bool(TIINGO_API_KEY),
        is_implemented=True,
    )

    def __init__(
        self,
        hourly_budget: int | None = None,
        monthly_symbol_budget: int | None = None,
        catalog: LakehouseCatalog | None = None,
    ):
        self.hourly_budget = hourly_budget if hourly_budget is not None else TIINGO_FREE_HOURLY_BUDGET
        self.monthly_symbol_budget = (
            monthly_symbol_budget if monthly_symbol_budget is not None else TIINGO_FREE_MONTHLY_SYMBOLS
        )
        self.limiter = TokenBucket(max_per_second=1.5, max_per_hour=self.hourly_budget)
        self.catalog = catalog or LakehouseCatalog()

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "security_master": params["security_master"],
            "start_date": str(params.get("start_date", PIT_START_DATE)),
            "max_new_calls": int(params.get("max_new_calls", self.hourly_budget)),
            "use_cache": bool(params.get("use_cache", True)),
            "include_legacy_tiingo": bool(params.get("include_legacy_tiingo", True)),
        }

    def _resolve_perma_ticker(self, ticker: str, company_hint: str, headers: dict[str, str], perma_cache: dict[str, Any]) -> str | None:
        if ticker in perma_cache:
            return perma_cache[ticker]
        self.limiter.acquire("tiingo_search")
        r = requests.get(
            "https://api.tiingo.com/tiingo/utilities/search",
            params={"query": ticker, "includeDelisted": "true"},
            headers=headers,
            timeout=20,
        )
        if r.status_code == 429:
            raise RateLimitExceeded("tiingo_eod", "HTTP 429 on utilities/search")
        if r.status_code != 200:
            perma_cache[ticker] = None
            return None
        items = r.json() or []
        exact = [it for it in items if str(it.get("ticker", "")).upper() == ticker.upper() and it.get("assetType") == "Stock"]
        # Prefer inactive delisted match when resolving a recycled delisted stock
        delisted = [it for it in exact if it.get("isActive") is False]
        picked = delisted[0] if delisted else (exact[0] if exact else None)
        perma = picked.get("permaTicker") if picked else None
        perma_cache[ticker] = perma
        return perma

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        sm: pd.DataFrame = query["security_master"].copy()
        cache_dir = LAKE_RAW / "prices_tiingo_delisted"
        cache_dir.mkdir(parents=True, exist_ok=True)
        perma_cache_path = cache_dir / "perma_ticker_cache.json"
        perma_cache: dict[str, Any] = {}
        if perma_cache_path.exists():
            try:
                perma_cache = json.loads(perma_cache_path.read_text(encoding="utf-8"))
            except Exception:
                perma_cache = {}

        frames: dict[str, pd.DataFrame] = {}
        stats = {
            "legacy_loaded": 0,
            "delisted_cached": 0,
            "delisted_downloaded": 0,
            "delisted_not_found": 0,
            "rate_limited_remaining": 0,
            "rate_limited": False,
        }

        # 1. Load existing legacy Tiingo cache (zero API calls!)
        legacy_pq = RAW_LEGACY / "prices_tiingo.parquet"
        if query["include_legacy_tiingo"] and legacy_pq.exists():
            leg = pd.read_parquet(legacy_pq)
            leg["ticker"] = leg["ticker"].astype(str).str.upper().str.strip()
            tk_to_sid = dict(zip(sm["current_ticker"], sm["security_id"]))
            for tk, grp in leg.groupby("ticker"):
                sid = tk_to_sid.get(tk)
                if not sid:
                    continue
                frames[sid] = pd.DataFrame(
                    {
                        "trade_date": pd.to_datetime(grp["date"]).dt.tz_localize(None),
                        "open": grp["open"],
                        "high": grp["high"],
                        "low": grp["low"],
                        "close": grp["close"],
                        "adj_open": grp["adjOpen"],
                        "adj_high": grp["adjHigh"],
                        "adj_low": grp["adjLow"],
                        "adj_close": grp["adjClose"],
                        "volume": grp["volume"],
                        "adj_volume": grp["adjVolume"],
                        "div_cash": grp["divCash"],
                        "split_factor": grp["splitFactor"],
                    }
                )
                stats["legacy_loaded"] += 1

        # 2. Load any previously cached delisted Tiingo downloads
        checkpoints = self.catalog.load_checkpoints("tiingo_delisted_prices")
        delisted_sm = sm[(sm["is_active"] == False) & (sm["tiingo_catalog_overlap"] > 0)].copy()  # noqa: E712

        # Priority: bankruptcies FIRST (highest survivorship bias risk), then recent mergers/delistings
        delisted_sm["_prio"] = delisted_sm["delist_reason"].map(
            {
                LifecycleStatus.BANKRUPTCY.value: 0,
                LifecycleStatus.MERGER_CASH.value: 1,
                LifecycleStatus.MERGER_STOCK.value: 1,
                LifecycleStatus.UNKNOWN_DELIST.value: 2,
            }
        ).fillna(3)
        delisted_sm["_end_sort"] = pd.to_datetime(delisted_sm["delist_date"], errors="coerce").fillna(pd.Timestamp("2010-01-01"))
        delisted_sm = delisted_sm.sort_values(["_prio", "_end_sort"], ascending=[True, False])

        todo: list[dict[str, Any]] = []
        for _, r in delisted_sm.iterrows():
            sid = str(r["security_id"])
            if sid in frames:
                continue
            p = cache_dir / f"{sid}.parquet"
            if query["use_cache"] and p.exists() and p.stat().st_size > 200:
                frames[sid] = pd.read_parquet(p)
                stats["delisted_cached"] += 1
                continue
            cp = checkpoints.get(sid)
            if query["use_cache"] and cp and cp.get("status") == "not_found":
                stats["delisted_not_found"] += 1
                continue
            todo.append(r.to_dict())

        # 3. Respectfully download within budget (never bypass rate limits)
        if TIINGO_API_KEY and todo and query["max_new_calls"] > 0:
            headers = {"Content-Type": "application/json", "Authorization": f"Token {TIINGO_API_KEY}"}
            calls_made = 0
            for idx_item, item in enumerate(todo):
                if calls_made >= query["max_new_calls"]:
                    stats["rate_limited"] = True
                    stats["rate_limited_remaining"] = len(todo) - idx_item
                    break
                sid = str(item["security_id"])
                vendor_sym = str(item.get("vendor_symbol_tiingo") or item["current_ticker"])
                needs_perma = bool(item.get("needs_perma_ticker", False))
                try:
                    target_sym = vendor_sym
                    if needs_perma:
                        perma = self._resolve_perma_ticker(
                            vendor_sym, str(item.get("company_name") or ""), headers, perma_cache
                        )
                        calls_made += 1
                        if perma:
                            target_sym = perma
                    if calls_made >= query["max_new_calls"]:
                        stats["rate_limited"] = True
                        stats["rate_limited_remaining"] = len(todo) - idx_item
                        break

                    self.limiter.acquire("tiingo_eod")
                    calls_made += 1
                    url = f"https://api.tiingo.com/tiingo/daily/{target_sym}/prices"
                    r = requests.get(
                        url,
                        params={"startDate": query["start_date"]},
                        headers=headers,
                        timeout=25,
                    )
                    if r.status_code == 429:
                        stats["rate_limited"] = True
                        stats["rate_limited_remaining"] = len(todo) - idx_item
                        log.warning("Tiingo HTTP 429 at %s (%s); stopping cleanly and saving checkpoint.", vendor_sym, sid)
                        break
                    if r.status_code == 404 or not r.text.strip():
                        self.catalog.save_checkpoint("tiingo_delisted_prices", sid, "not_found", f"404 for {target_sym}")
                        stats["delisted_not_found"] += 1
                        continue
                    r.raise_for_status()
                    payload = r.json()
                    if not payload:
                        self.catalog.save_checkpoint("tiingo_delisted_prices", sid, "not_found", f"empty for {target_sym}")
                        stats["delisted_not_found"] += 1
                        continue
                    pdf = pd.DataFrame(payload)
                    out = pd.DataFrame(
                        {
                            "trade_date": pd.to_datetime(pdf["date"]).dt.tz_localize(None),
                            "open": pd.to_numeric(pdf["open"], errors="coerce"),
                            "high": pd.to_numeric(pdf["high"], errors="coerce"),
                            "low": pd.to_numeric(pdf["low"], errors="coerce"),
                            "close": pd.to_numeric(pdf["close"], errors="coerce"),
                            "adj_open": pd.to_numeric(pdf["adjOpen"], errors="coerce"),
                            "adj_high": pd.to_numeric(pdf["adjHigh"], errors="coerce"),
                            "adj_low": pd.to_numeric(pdf["adjLow"], errors="coerce"),
                            "adj_close": pd.to_numeric(pdf["adjClose"], errors="coerce"),
                            "volume": pd.to_numeric(pdf["volume"], errors="coerce").fillna(0.0),
                            "adj_volume": pd.to_numeric(pdf["adjVolume"], errors="coerce").fillna(0.0),
                            "div_cash": pd.to_numeric(pdf["divCash"], errors="coerce").fillna(0.0),
                            "split_factor": pd.to_numeric(pdf["splitFactor"], errors="coerce").fillna(1.0),
                        }
                    )
                    out.to_parquet(cache_dir / f"{sid}.parquet", index=False)
                    frames[sid] = out
                    self.catalog.save_checkpoint(
                        "tiingo_delisted_prices",
                        sid,
                        "ok",
                        f"{target_sym} ({len(out)} bars)",
                        extra={"target_sym": target_sym, "bars": len(out)},
                    )
                    stats["delisted_downloaded"] += 1
                except RateLimitExceeded as exc:
                    stats["rate_limited"] = True
                    stats["rate_limited_remaining"] = len(todo) - idx_item
                    log.warning("%s", exc)
                    break
                except Exception as exc:
                    log.warning("Tiingo fetch error for %s (%s): %s", vendor_sym, sid, exc)
                    self.catalog.save_checkpoint("tiingo_delisted_prices", sid, "error", str(exc)[:200])

            perma_cache_path.write_text(json.dumps(perma_cache, indent=2, sort_keys=True), encoding="utf-8")

        return {"frames": frames, "security_master": sm, "perma_cache": perma_cache, "stats": stats}

    def transform_data(self, raw: dict[str, Any], ingested_at: datetime, data_version: str) -> dict[str, Any]:
        sm = raw["security_master"].set_index("security_id").to_dict("index")
        parts = []
        for sid, df in raw["frames"].items():
            meta = sm.get(sid)
            if not meta:
                continue
            std = _standardize_price_frame(
                df,
                security_id=sid,
                ticker_at_date=str(meta["current_ticker"]),
                source="tiingo_eod",
                delist_date=meta.get("delist_date"),
                delist_reason=str(meta.get("delist_reason") or "active"),
                ingested_at=ingested_at,
                data_version=data_version,
                is_backfill=True,
            )
            if not std.empty:
                parts.append(std)
        prices_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return {"prices": prices_df, "perma_cache": raw["perma_cache"], "stats": raw["stats"]}


def extract_corporate_actions(
    prices_df: pd.DataFrame,
    security_master: pd.DataFrame,
    ingested_at: datetime,
    data_version: str,
) -> pd.DataFrame:
    """Build normalized `corporate_actions` table from splits, dividends, mergers & bankruptcies."""
    rows: list[dict[str, Any]] = []
    if not prices_df.empty:
        # Prefer Tiingo over yfinance when both exist for same (security_id, trade_date)
        p = prices_df.sort_values("source").drop_duplicates(["security_id", "trade_date"], keep="first")

        divs = p[p["div_cash"].fillna(0) > 0]
        for _, r in divs.iterrows():
            rows.append(
                {
                    "security_id": r["security_id"],
                    "ex_date": pd.Timestamp(r["trade_date"]).strftime("%Y-%m-%d"),
                    "action_type": "dividend",
                    "ratio_or_cash": float(r["div_cash"]),
                    "acquirer_security_id": None,
                    "delist_payout_usd": None,
                    "verified_status": "verified_exchange_feed",
                    "event_time": r["event_time"],
                    "published_at": r["published_at"],
                    "available_from": r["available_from"],
                }
            )

        splits = p[(p["split_factor"].fillna(1.0) - 1.0).abs() > 1e-4]
        for _, r in splits.iterrows():
            rows.append(
                {
                    "security_id": r["security_id"],
                    "ex_date": pd.Timestamp(r["trade_date"]).strftime("%Y-%m-%d"),
                    "action_type": "split",
                    "ratio_or_cash": float(r["split_factor"]),
                    "acquirer_security_id": None,
                    "delist_payout_usd": None,
                    "verified_status": "verified_exchange_feed",
                    "event_time": r["event_time"],
                    "published_at": r["published_at"],
                    "available_from": r["available_from"],
                }
            )

    if not security_master.empty:
        delisted = security_master[
            security_master["delist_reason"].isin(
                [
                    LifecycleStatus.BANKRUPTCY.value,
                    LifecycleStatus.MERGER_CASH.value,
                    LifecycleStatus.MERGER_STOCK.value,
                ]
            )
            & security_master["delist_date"].notna()
        ]
        for _, r in delisted.iterrows():
            dt_str = str(r["delist_date"])[:10]
            ev_ts = pd.Timestamp(dt_str, tz="UTC")
            atype = "bankruptcy_delist" if r["delist_reason"] == LifecycleStatus.BANKRUPTCY.value else "cash_merger"
            rows.append(
                {
                    "security_id": r["security_id"],
                    "ex_date": dt_str,
                    "action_type": atype,
                    "ratio_or_cash": None,
                    "acquirer_security_id": None,
                    "delist_payout_usd": None,
                    "verified_status": "unverified_payout_free_source",
                    "event_time": ev_ts,
                    "published_at": ev_ts,
                    "available_from": ev_ts,
                }
            )

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(["security_id", "ex_date", "action_type"], keep="first")
    return ensure_pit_columns(
        df.reset_index(drop=True),
        source="corporate_actions_consolidated",
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=True,
    )
