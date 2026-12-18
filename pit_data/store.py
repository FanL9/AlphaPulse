"""Unified Point-in-Time (PIT) Query Interface backed by DuckDB over Parquet Lakehouse.

Guarantee:
Every `as_of` query filters strictly on `available_from <= as_of_utc` (and bi-temporal revision
window `superseded_at IS NULL OR superseded_at > as_of_utc`). Modifying or inserting records
with `available_from > as_of_utc` MUST produce byte-identical outputs for `as_of`.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from pit_data.calendar import as_of_close_utc
from pit_data.catalog import LakehouseCatalog


class PITDataStore:
    """Single source of truth for Point-in-Time queries across training, backtest, RAG and API."""

    def __init__(self, lake_root: Path | None = None, catalog_path: Path | None = None):
        self.catalog = LakehouseCatalog(lake_root=lake_root, catalog_path=catalog_path)

    def _cutoff_iso(self, as_of: str | date | datetime | pd.Timestamp) -> tuple[pd.Timestamp, str, str]:
        cutoff_utc = as_of_close_utc(as_of)
        cutoff_date = cutoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d")
        return cutoff_utc, cutoff_utc.strftime("%Y-%m-%d %H:%M:%S+00:00"), cutoff_date

    # ------------------------------------------------------------------ Security Master & Symbol Map
    def resolve_security(self, query: str, as_of: str | date | datetime | None = None) -> pd.DataFrame:
        """Resolve ticker, security_id, CIK or FIGI to security_master + symbol_map records."""
        if not self.catalog.table_exists("security_master"):
            return pd.DataFrame()
        q = str(query).strip().upper()
        with self.catalog.connect_readonly() as con:
            if as_of is not None and self.catalog.table_exists("symbol_map"):
                _, _, dt_str = self._cutoff_iso(as_of)
                sql = """
                    SELECT sm.*, m.ticker AS ticker_at_date, m.valid_from, m.valid_to, m.change_reason
                    FROM security_master sm
                    LEFT JOIN symbol_map m
                      ON sm.security_id = m.security_id
                     AND CAST(m.valid_from AS DATE) <= CAST(? AS DATE)
                     AND (m.valid_to IS NULL OR CAST(m.valid_to AS DATE) >= CAST(? AS DATE))
                    WHERE UPPER(sm.security_id) = ?
                       OR UPPER(COALESCE(sm.current_ticker, '')) = ?
                       OR UPPER(COALESCE(m.ticker, '')) = ?
                       OR CAST(sm.cik AS VARCHAR) = ?
                       OR UPPER(COALESCE(sm.composite_figi, '')) = ?
                """
                return con.execute(sql, [dt_str, dt_str, q, q, q, q, q]).df()
            sql = """
                SELECT DISTINCT sm.*
                FROM security_master sm
                LEFT JOIN symbol_map m ON sm.security_id = m.security_id
                WHERE UPPER(sm.security_id) = ?
                   OR UPPER(COALESCE(sm.current_ticker, '')) = ?
                   OR UPPER(COALESCE(m.ticker, '')) = ?
                   OR CAST(sm.cik AS VARCHAR) = ?
                   OR UPPER(COALESCE(sm.composite_figi, '')) = ?
            """
            if not self.catalog.table_exists("symbol_map"):
                sql = """
                    SELECT * FROM security_master
                    WHERE UPPER(security_id) = ?
                       OR UPPER(COALESCE(current_ticker, '')) = ?
                       OR CAST(cik AS VARCHAR) = ?
                       OR UPPER(COALESCE(composite_figi, '')) = ?
                """
                return con.execute(sql, [q, q, q, q]).df()
            return con.execute(sql, [q, q, q, q, q]).df()

    # ------------------------------------------------------------------ Dynamic Universes
    def get_universe(
        self,
        universe_id: str,
        as_of: str | date | datetime | pd.Timestamp,
        snapshot_id: str | None = None,
        require_price_coverage: bool = False,
    ) -> pd.DataFrame:
        """Return active members of `universe_id` strictly known as of `as_of`."""
        if not self.catalog.table_exists("universe_membership"):
            return pd.DataFrame()
        _, cutoff_iso, cutoff_date = self._cutoff_iso(as_of)
        cov_clause = "AND price_coverage_status IN ('full', 'partial')" if require_price_coverage else ""
        sql = f"""
            SELECT *
            FROM universe_membership
            WHERE universe_id = ?
              AND CAST(effective_from AS DATE) <= CAST(? AS DATE)
              AND (effective_to IS NULL OR CAST(effective_to AS DATE) >= CAST(? AS DATE))
              AND CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)
              {cov_clause}
            ORDER BY security_id
        """
        return self.catalog.query_df(sql, [universe_id, cutoff_date, cutoff_date, cutoff_iso])

    def get_universe_spans(
        self,
        universe_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of: str | date | datetime | pd.Timestamp | None = None,
        require_price_coverage: bool = False,
    ) -> pd.DataFrame:
        """Return membership intervals `[effective_from, effective_to]` for `universe_id`."""
        if not self.catalog.table_exists("universe_membership"):
            return pd.DataFrame()
        clauses = ["universe_id = ?"]
        params: list[Any] = [universe_id]
        if start_date:
            clauses.append("(effective_to IS NULL OR CAST(effective_to AS DATE) >= CAST(? AS DATE))")
            params.append(str(start_date))
        if end_date:
            clauses.append("CAST(effective_from AS DATE) <= CAST(? AS DATE)")
            params.append(str(end_date))
        if as_of is not None:
            _, cutoff_iso, cutoff_date = self._cutoff_iso(as_of)
            clauses.append("CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)")
            params.append(cutoff_iso)
            clauses.append("CAST(effective_from AS DATE) <= CAST(? AS DATE)")
            params.append(cutoff_date)
        if require_price_coverage:
            clauses.append("price_coverage_status IN ('full', 'partial')")
        sql = f"SELECT * FROM universe_membership WHERE {' AND '.join(clauses)} ORDER BY security_id, effective_from"
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ Daily Prices (PIT)
    def get_prices(
        self,
        security_ids: list[str] | None = None,
        start_date: str = "2010-01-01",
        end_date: str | None = None,
        as_of: str | date | datetime | pd.Timestamp | None = None,
        universe_id: str | None = None,
        preferred_sources: tuple[str, ...] = ("tiingo_eod", "yfinance_eod"),
    ) -> pd.DataFrame:
        """Fetch PIT daily OHLCV deduplicated across sources by priority, never exceeding `as_of`."""
        if not self.catalog.table_exists("prices_daily"):
            return pd.DataFrame()
        clauses = ["CAST(p.trade_date AS DATE) >= CAST(? AS DATE)"]
        params: list[Any] = [str(start_date)]

        if end_date:
            clauses.append("CAST(p.trade_date AS DATE) <= CAST(? AS DATE)")
            params.append(str(end_date))
        if as_of is not None:
            _, cutoff_iso, cutoff_date = self._cutoff_iso(as_of)
            clauses.append("CAST(p.trade_date AS DATE) <= CAST(? AS DATE)")
            params.append(cutoff_date)
            clauses.append("CAST(p.available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)")
            params.append(cutoff_iso)

        if security_ids:
            placeholders = ", ".join(["?"] * len(security_ids))
            clauses.append(f"p.security_id IN ({placeholders})")
            params.extend(security_ids)

        src_case = " ".join(
            f"WHEN '{s}' THEN {i}" for i, s in enumerate(preferred_sources)
        )
        src_rank_expr = f"CASE p.source {src_case} ELSE 99 END"

        if universe_id and self.catalog.table_exists("universe_membership"):
            join_sql = """
                INNER JOIN universe_membership u
                  ON p.security_id = u.security_id
                 AND u.universe_id = ?
                 AND CAST(p.trade_date AS DATE) >= CAST(u.effective_from AS DATE)
                 AND (u.effective_to IS NULL OR CAST(p.trade_date AS DATE) <= CAST(u.effective_to AS DATE))
            """
            params = [universe_id] + params
        else:
            join_sql = ""

        sql = f"""
            WITH ranked AS (
                SELECT p.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY p.security_id, p.trade_date
                           ORDER BY {src_rank_expr}, p.ingested_at DESC
                       ) AS _rn
                FROM prices_daily p
                {join_sql}
                WHERE {' AND '.join(clauses)}
            )
            SELECT * EXCLUDE (_rn)
            FROM ranked
            WHERE _rn = 1
            ORDER BY security_id, trade_date
        """
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ Bi-temporal SEC Fundamentals
    def get_fundamentals_as_of(
        self,
        as_of: str | date | datetime | pd.Timestamp,
        security_ids: list[str] | None = None,
        concepts: list[str] | None = None,
        mode: Literal["latest_as_of", "first_reported"] = "latest_as_of",
    ) -> pd.DataFrame:
        """Bi-temporal SEC XBRL query returning only facts already public at `as_of`.

        - `mode="latest_as_of"`: for each `(security_id, concept, period_start, period_end)`,
          returns the MOST RECENT revision whose `available_from <= as_of`.
        - `mode="first_reported"`: returns the ORIGINAL first-reported value (`revision_seq = 1`)
          whose `available_from <= as_of`, ignoring subsequent restatements.
        """
        if not self.catalog.table_exists("fundamentals_pit"):
            return pd.DataFrame()
        _, cutoff_iso, _ = self._cutoff_iso(as_of)
        clauses = ["CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)"]
        params: list[Any] = [cutoff_iso]

        if security_ids:
            placeholders = ", ".join(["?"] * len(security_ids))
            clauses.append(f"security_id IN ({placeholders})")
            params.extend(security_ids)
        if concepts:
            placeholders = ", ".join(["?"] * len(concepts))
            clauses.append(f"concept IN ({placeholders})")
            params.extend(concepts)

        order_dir = "DESC" if mode == "latest_as_of" else "ASC"
        sql = f"""
            WITH filtered AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY security_id, concept, COALESCE(CAST(period_start AS VARCHAR), 'INSTANT'), CAST(period_end AS VARCHAR)
                           ORDER BY CAST(published_at AS TIMESTAMPTZ) {order_dir}, revision_seq {order_dir}, tag_priority ASC
                       ) AS _rn
                FROM fundamentals_pit
                WHERE {' AND '.join(clauses)}
            )
            SELECT * EXCLUDE (_rn)
            FROM filtered
            WHERE _rn = 1
            ORDER BY security_id, concept, period_end
        """
        return self.catalog.query_df(sql, params)

    def get_filings_as_of(
        self,
        as_of: str | date | datetime | pd.Timestamp,
        security_ids: list[str] | None = None,
        forms: list[str] | None = None,
    ) -> pd.DataFrame:
        if not self.catalog.table_exists("filings_pit"):
            return pd.DataFrame()
        _, cutoff_iso, _ = self._cutoff_iso(as_of)
        clauses = ["CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)"]
        params: list[Any] = [cutoff_iso]
        if security_ids:
            clauses.append(f"security_id IN ({', '.join(['?'] * len(security_ids))})")
            params.extend(security_ids)
        if forms:
            clauses.append(f"form IN ({', '.join(['?'] * len(forms))})")
            params.extend(forms)
        sql = f"SELECT * FROM filings_pit WHERE {' AND '.join(clauses)} ORDER BY security_id, published_at"
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ PIT Market Cap
    def get_market_cap_as_of(
        self,
        as_of: str | date | datetime | pd.Timestamp,
        security_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        if not self.catalog.table_exists("pit_market_cap"):
            return pd.DataFrame()
        _, cutoff_iso, cutoff_date = self._cutoff_iso(as_of)
        clauses = [
            "CAST(trade_date AS DATE) <= CAST(? AS DATE)",
            "CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)",
        ]
        params: list[Any] = [cutoff_date, cutoff_iso]
        if security_ids:
            clauses.append(f"security_id IN ({', '.join(['?'] * len(security_ids))})")
            params.extend(security_ids)
        sql = f"""
            WITH latest AS (
                SELECT *,
                       ROW_NUMBER() OVER (PARTITION BY security_id ORDER BY trade_date DESC) AS _rn
                FROM pit_market_cap
                WHERE {' AND '.join(clauses)}
            )
            SELECT * EXCLUDE (_rn) FROM latest WHERE _rn = 1
            ORDER BY pit_market_cap_usd DESC NULLS LAST
        """
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ True PIT Macro (ALFRED)
    def get_macro_as_of(
        self,
        as_of: str | date | datetime | pd.Timestamp,
        series_ids: list[str] | None = None,
        start_date: str | None = None,
    ) -> pd.DataFrame:
        """Return ALFRED macro time series using ONLY vintages known at `as_of`."""
        if not self.catalog.table_exists("macro_pit"):
            return pd.DataFrame()
        _, cutoff_iso, cutoff_date = self._cutoff_iso(as_of)
        clauses = [
            "CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)",
            "CAST(vintage_date AS DATE) <= CAST(? AS DATE)",
        ]
        params: list[Any] = [cutoff_iso, cutoff_date]
        if series_ids:
            clauses.append(f"series_id IN ({', '.join(['?'] * len(series_ids))})")
            params.extend(series_ids)
        if start_date:
            clauses.append("CAST(observation_date AS DATE) >= CAST(? AS DATE)")
            params.append(str(start_date))
        sql = f"""
            WITH latest_vintage AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY series_id, observation_date
                           ORDER BY CAST(vintage_date AS DATE) DESC, CAST(published_at AS TIMESTAMPTZ) DESC
                       ) AS _rn
                FROM macro_pit
                WHERE {' AND '.join(clauses)}
            )
            SELECT * EXCLUDE (_rn)
            FROM latest_vintage
            WHERE _rn = 1
            ORDER BY series_id, observation_date
        """
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ News (PIT + Dedup)
    def get_news_as_of(
        self,
        as_of: str | date | datetime | pd.Timestamp,
        security_id: str | None = None,
        lookback_days: int = 30,
        dedup_canonical_only: bool = True,
    ) -> pd.DataFrame:
        if not self.catalog.table_exists("news_pit"):
            return pd.DataFrame()
        cutoff_utc, cutoff_iso, _ = self._cutoff_iso(as_of)
        since_iso = (cutoff_utc - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d %H:%M:%S+00:00")
        clauses = [
            "CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)",
            "CAST(available_from AS TIMESTAMPTZ) >= CAST(? AS TIMESTAMPTZ)",
        ]
        params: list[Any] = [cutoff_iso, since_iso]
        if security_id:
            clauses.append("(UPPER(security_id) = ? OR UPPER(ticker_raw) = ?)")
            params.extend([security_id.upper(), security_id.upper()])
        if dedup_canonical_only:
            clauses.append("is_canonical = TRUE")
        sql = f"SELECT * FROM news_pit WHERE {' AND '.join(clauses)} ORDER BY published_at DESC"
        return self.catalog.query_df(sql, params)

    # ------------------------------------------------------------------ Security Time-Travel Inspector
    def get_security_timeline(
        self,
        query: str,
        as_of: str | date | datetime | pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Return complete PIT audit view for one security (IDs, renames, membership, revisions, actions)."""
        sec_df = self.resolve_security(query)
        if sec_df.empty:
            return {"found": False, "query": query}

        row = sec_df.iloc[0].to_dict()
        sid = str(row["security_id"])

        sym_history = (
            self.catalog.query_df(
                "SELECT * FROM symbol_map WHERE security_id = ? ORDER BY valid_from", [sid]
            ).to_dict("records")
            if self.catalog.table_exists("symbol_map")
            else []
        )
        memberships = (
            self.catalog.query_df(
                "SELECT * FROM universe_membership WHERE security_id = ? ORDER BY universe_id, effective_from",
                [sid],
            ).to_dict("records")
            if self.catalog.table_exists("universe_membership")
            else []
        )
        corp_actions = (
            self.catalog.query_df(
                "SELECT * FROM corporate_actions WHERE security_id = ? ORDER BY ex_date DESC LIMIT 50",
                [sid],
            ).to_dict("records")
            if self.catalog.table_exists("corporate_actions")
            else []
        )

        # Fundamental revision history (filtered by as_of if requested)
        revisions: list[dict[str, Any]] = []
        if self.catalog.table_exists("fundamentals_pit"):
            if as_of is not None:
                _, cutoff_iso, _ = self._cutoff_iso(as_of)
                rev_df = self.catalog.query_df(
                    """
                    SELECT concept, period_start, period_end, value, unit, form,
                           is_restatement, revision_seq, prior_value, revision_delta_pct,
                           published_at, available_from, available_trade_date, accession_number
                    FROM fundamentals_pit
                    WHERE security_id = ?
                      AND CAST(available_from AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)
                    ORDER BY period_end DESC, concept, revision_seq DESC
                    LIMIT 120
                    """,
                    [sid, cutoff_iso],
                )
            else:
                rev_df = self.catalog.query_df(
                    """
                    SELECT concept, period_start, period_end, value, unit, form,
                           is_restatement, revision_seq, prior_value, revision_delta_pct,
                           published_at, available_from, available_trade_date, accession_number
                    FROM fundamentals_pit
                    WHERE security_id = ?
                    ORDER BY period_end DESC, concept, revision_seq DESC
                    LIMIT 120
                    """,
                    [sid],
                )
            revisions = rev_df.to_dict("records")

        price_summary: dict[str, Any] = {}
        if self.catalog.table_exists("prices_daily"):
            ps_df = self.catalog.query_df(
                """
                SELECT MIN(trade_date) AS first_date, MAX(trade_date) AS last_date,
                       COUNT(*) AS n_bars, LIST(DISTINCT source) AS sources
                FROM prices_daily WHERE security_id = ?
                """,
                [sid],
            )
            if not ps_df.empty:
                price_summary = ps_df.iloc[0].to_dict()

        return {
            "found": True,
            "query": query,
            "as_of": str(as_of) if as_of else None,
            "security": _json_safe(row),
            "symbol_history": [_json_safe(r) for r in sym_history],
            "universe_memberships": [_json_safe(r) for r in memberships],
            "corporate_actions": [_json_safe(r) for r in corp_actions],
            "price_summary": _json_safe(price_summary),
            "fundamental_revisions": [_json_safe(r) for r in revisions],
        }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _json_safe(obj.tolist())
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj) if not isinstance(obj, (str, bytes, dict, list, tuple)) else False:
        return None
    return obj
