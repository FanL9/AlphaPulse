"""Unified Factor Library, Metadata Catalog, Parquet Value Cache, and Temporal-Isolated Memory.

Design:
- All metadata tables live as atomic Parquet files under `data/lake/features/factor_platform/factor_meta/`
  queried through ephemeral DuckDB connections (zero cross-container write-lock contention).
- Wide daily factor matrices `(trade_date x security_id, float32)` are cached per
  `(universe_id, snapshot_id, factor_id, version)` under `factor_values/` so snapshot updates
  automatically invalidate stale caches without deleting historical snapshots.
- `research_memory` strictly enforces `max_data_date <= cutoff_date` to guarantee that insights
  from outer-selection (`2022-2023`) or retrospective (`2024-2026`) windows can NEVER leak into
  inner factor mining (`2011-2021`).
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from filelock import FileLock

from factor_platform import config as C
from factor_platform import dsl


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_id(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(s))


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    tmp_p = Path(tmp)
    try:
        df.to_parquet(tmp_p, index=False, compression="zstd")
        os.replace(tmp_p, path)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return path


class FactorRegistry:
    """Unified metadata store, Parquet factor-value cache, and lifecycle/memory ledger."""

    META_TABLES: tuple[str, ...] = (
        "factor_registry",
        "factor_evaluations",
        "factor_correlations",
        "factor_lifecycle_events",
        "mining_runs",
        "mining_candidates",
        "research_memory",
        "forward_shadow_log",
    )

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else C.FACTOR_ROOT
        self.meta_dir = self.root / "factor_meta"
        self.values_dir = self.root / "factor_values"
        self.signals_dir = self.root / "factor_signals"
        self.reports_dir = self.root / "reports"
        for d in (self.meta_dir, self.values_dir, self.signals_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _table_path(self, table: str) -> Path:
        return self.meta_dir / f"{table}.parquet"

    def _lock(self, table: str) -> FileLock:
        return FileLock(str(self.meta_dir / f".{table}.lock"), timeout=30)

    def read_table(self, table: str) -> pd.DataFrame:
        p = self._table_path(table)
        if not p.exists() or p.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_parquet(p)

    def query_sql(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        con = duckdb.connect(":memory:")
        try:
            for tbl in self.META_TABLES:
                p = self._table_path(tbl)
                if p.exists() and p.stat().st_size > 0:
                    posix = str(p.resolve()).replace("\\", "/")
                    con.execute(f"CREATE VIEW {tbl} AS SELECT * FROM read_parquet('{posix}')")
            return con.execute(sql, params or []).df()
        finally:
            con.close()

    def upsert_rows(self, table: str, rows: list[dict[str, Any]], key_cols: list[str]) -> int:
        if not rows:
            return 0
        with self._lock(table):
            p = self._table_path(table)
            new_df = pd.DataFrame(rows)
            if p.exists() and p.stat().st_size > 0:
                old_df = pd.read_parquet(p)
                combined = pd.concat([old_df, new_df], ignore_index=True)
                combined = combined.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
            else:
                combined = new_df.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
            _atomic_write_parquet(combined, p)
            return len(combined)

    def append_rows(self, table: str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self._lock(table):
            p = self._table_path(table)
            new_df = pd.DataFrame(rows)
            if p.exists() and p.stat().st_size > 0:
                old_df = pd.read_parquet(p)
                combined = pd.concat([old_df, new_df], ignore_index=True)
            else:
                combined = new_df
            _atomic_write_parquet(combined, p)
            return len(combined)

    # ------------------------------------------------------------------ Factor Registration
    def register_factor(
        self,
        *,
        factor_id: str,
        name: str,
        category: str,
        formula: str,
        economic_logic: str,
        data_sources: list[str],
        coverage_scope: str = "sp500_pit_full",
        generation_mode: str = "builtin",
        horizon_days: int = C.DEFAULT_HORIZON,
        direction: int = 1,
        lifecycle_state: str = "Candidate",
        version: str = "1.0",
        parent_ids: list[str] | None = None,
        mining_run_id: str | None = None,
        is_lazy: bool = False,
        dsl_parseable: bool = True,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        canonical_ast = formula
        core_gene_hash = ""
        core_genes: list[str] = []
        if dsl_parseable:
            try:
                p = dsl.parse(formula, allow_core99_text=True)
                canonical_ast = p.canonical
                core_gene_hash = p.core_gene_hash
                core_genes = sorted(p.core_genes)
                if p.uses_core99_text:
                    coverage_scope = "core99_text_subset"
            except dsl.FormulaError:
                pass
        row = {
            "factor_id": factor_id,
            "version": version,
            "name": name,
            "category": category,
            "formula": formula,
            "canonical_ast": canonical_ast,
            "core_gene_hash": core_gene_hash,
            "core_genes_json": json.dumps(core_genes, ensure_ascii=False),
            "economic_logic": economic_logic,
            "data_sources_json": json.dumps(data_sources, ensure_ascii=False),
            "coverage_scope": coverage_scope,
            "generation_mode": generation_mode,
            "horizon_days": int(horizon_days),
            "direction": int(direction),
            "lifecycle_state": lifecycle_state,
            "parent_ids_json": json.dumps(parent_ids or [], ensure_ascii=False),
            "mining_run_id": mining_run_id or "",
            "is_lazy": bool(is_lazy),
            "created_at": now,
            "updated_at": now,
        }
        self.upsert_rows("factor_registry", [row], key_cols=["factor_id", "version"])
        return row

    def register_many(self, rows: list[dict[str, Any]]) -> int:
        return self.upsert_rows("factor_registry", rows, key_cols=["factor_id", "version"])

    def list_factors(
        self,
        category: str | None = None,
        lifecycle_state: str | None = None,
        coverage_scope: str | None = None,
        generation_mode: str | None = None,
        search: str | None = None,
        include_lazy: bool = True,
    ) -> pd.DataFrame:
        df = self.read_table("factor_registry")
        if df.empty:
            return df
        if not include_lazy and "is_lazy" in df.columns:
            df = df[~df["is_lazy"].fillna(False)]
        if category:
            df = df[df["category"] == category]
        if lifecycle_state:
            df = df[df["lifecycle_state"] == lifecycle_state]
        if coverage_scope:
            df = df[df["coverage_scope"] == coverage_scope]
        if generation_mode:
            df = df[df["generation_mode"] == generation_mode]
        if search:
            q = search.strip().lower()
            mask = (
                df["factor_id"].str.lower().str.contains(q, na=False)
                | df["name"].str.lower().str.contains(q, na=False)
                | df["formula"].str.lower().str.contains(q, na=False)
                | df["economic_logic"].str.lower().str.contains(q, na=False)
            )
            df = df[mask]
        return df.reset_index(drop=True)

    def get_factor(self, factor_id: str, version: str | None = None) -> dict[str, Any] | None:
        df = self.read_table("factor_registry")
        if df.empty:
            return None
        sub = df[df["factor_id"] == factor_id]
        if version is not None:
            sub = sub[sub["version"] == version]
        if sub.empty:
            return None
        return sub.iloc[-1].to_dict()

    def update_lifecycle_state(
        self,
        factor_id: str,
        new_state: str,
        *,
        version: str = "1.0",
        trigger_type: str = "manual",
        reason: str = "",
        health_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if new_state not in C.LIFECYCLE_STATES:
            raise ValueError(f"Invalid lifecycle_state '{new_state}', expected one of {C.LIFECYCLE_STATES}")
        cur = self.get_factor(factor_id, version=version)
        if cur is None:
            raise KeyError(f"Factor '{factor_id}' (v{version}) not found")
        old_state = str(cur.get("lifecycle_state", "Candidate"))
        cur["lifecycle_state"] = new_state
        cur["updated_at"] = utc_now_iso()
        self.upsert_rows("factor_registry", [cur], key_cols=["factor_id", "version"])

        evt = {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "factor_id": factor_id,
            "version": version,
            "from_state": old_state,
            "to_state": new_state,
            "trigger_type": trigger_type,
            "reason": reason,
            "health_metrics_json": json.dumps(health_metrics or {}, ensure_ascii=False),
            "created_at": utc_now_iso(),
        }
        self.append_rows("factor_lifecycle_events", [evt])
        return evt

    # ------------------------------------------------------------------ Parquet Factor Value Cache
    def value_cache_path(self, universe_id: str, snapshot_id: str, factor_id: str, version: str = "1.0") -> Path:
        return (
            self.values_dir
            / _safe_id(universe_id)
            / _safe_id(snapshot_id)
            / f"{_safe_id(factor_id)}__v{_safe_id(version)}.parquet"
        )

    def has_cached_value(self, universe_id: str, snapshot_id: str, factor_id: str, version: str = "1.0") -> bool:
        p = self.value_cache_path(universe_id, snapshot_id, factor_id, version)
        return p.exists() and p.stat().st_size > 0

    def save_factor_value(
        self,
        universe_id: str,
        snapshot_id: str,
        factor_id: str,
        wide_df: pd.DataFrame,
        version: str = "1.0",
    ) -> Path:
        p = self.value_cache_path(universe_id, snapshot_id, factor_id, version)
        out = wide_df.astype(np.float32).copy()
        out.index = pd.DatetimeIndex(out.index)
        out.index.name = "trade_date"
        _atomic_write_parquet(out.reset_index(), p)
        return p

    def load_factor_value(
        self,
        universe_id: str,
        snapshot_id: str,
        factor_id: str,
        version: str = "1.0",
    ) -> pd.DataFrame | None:
        p = self.value_cache_path(universe_id, snapshot_id, factor_id, version)
        if not p.exists() or p.stat().st_size == 0:
            return None
        df = pd.read_parquet(p)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df.set_index("trade_date").astype(np.float32)

    # ------------------------------------------------------------------ Evaluations & Correlations
    def save_evaluations(self, eval_rows: list[dict[str, Any]]) -> int:
        return self.upsert_rows(
            "factor_evaluations",
            eval_rows,
            key_cols=["factor_id", "version", "universe_id", "snapshot_id", "split_tag"],
        )

    def get_evaluations(
        self,
        universe_id: str = C.PRIMARY_UNIVERSE,
        split_tag: str | None = None,
        factor_id: str | None = None,
    ) -> pd.DataFrame:
        df = self.read_table("factor_evaluations")
        if df.empty:
            return df
        df = df[df["universe_id"] == universe_id]
        if split_tag:
            df = df[df["split_tag"] == split_tag]
        if factor_id:
            df = df[df["factor_id"] == factor_id]
        return df.reset_index(drop=True)

    def save_correlations(self, corr_rows: list[dict[str, Any]]) -> int:
        return self.upsert_rows(
            "factor_correlations",
            corr_rows,
            key_cols=["universe_id", "snapshot_id", "split_tag", "factor_a", "factor_b"],
        )

    # ------------------------------------------------------------------ Temporal-Isolated Research Memory
    def add_memory(
        self,
        *,
        universe_id: str,
        split_tag: str,
        max_data_date: str,
        family: str,
        pattern_type: str,
        core_genes: list[str],
        summary: str,
        evidence_ids: list[str],
        ucb_trials: int = 1,
        ucb_reward_sum: float = 0.0,
    ) -> dict[str, Any]:
        """Record an isolated research memory entry strictly tagged with `max_data_date`."""
        now = utc_now_iso()
        row = {
            "memory_id": f"mem_{uuid.uuid4().hex[:12]}",
            "universe_id": universe_id,
            "split_tag": split_tag,
            "max_data_date": str(pd.Timestamp(max_data_date).strftime("%Y-%m-%d")),
            "family": family,
            "pattern_type": pattern_type,
            "core_genes_json": json.dumps(sorted(set(core_genes)), ensure_ascii=False),
            "summary": summary,
            "evidence_ids_json": json.dumps(evidence_ids, ensure_ascii=False),
            "ucb_trials": int(ucb_trials),
            "ucb_reward_sum": float(ucb_reward_sum),
            "created_at": now,
            "updated_at": now,
        }
        self.append_rows("research_memory", [row])
        return row

    def query_memory(
        self,
        universe_id: str,
        cutoff_date: str,
        split_tag: str | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        """Strictly retrieve ONLY research memory created from data `<= cutoff_date`.

        Guarantees zero future-window leakage across mining vs outer-selection vs retrospective runs.
        """
        df = self.read_table("research_memory")
        if df.empty:
            return df
        cutoff_str = pd.Timestamp(cutoff_date).strftime("%Y-%m-%d")
        m = (df["universe_id"] == universe_id) & (df["max_data_date"] <= cutoff_str)
        if split_tag is not None:
            m &= df["split_tag"] == split_tag
        if family is not None:
            m &= df["family"] == family
        return df[m].reset_index(drop=True)

    # ------------------------------------------------------------------ Formula Deduplication Check
    def check_duplicate(
        self,
        formula: str,
        existing_formulas: list[tuple[str, str]],
        existing_core_gene_counts: dict[str, int] | None = None,
    ) -> tuple[bool, str, float]:
        """Return (is_duplicate, reason, max_similarity) against existing library / pool."""
        p = dsl.parse(formula, allow_core99_text=True)
        max_sim = 0.0
        most_sim_id = ""
        for fid, fstr in existing_formulas:
            try:
                pf = dsl.parse(fstr, allow_core99_text=True)
            except dsl.FormulaError:
                continue
            if p.canonical == pf.canonical:
                return True, f"identical canonical AST to '{fid}'", 1.0
            sim = dsl.subtree_similarity(p, pf)
            if sim > max_sim:
                max_sim = sim
                most_sim_id = fid
            if sim > C.MAX_SUBTREE_SIMILARITY:
                return True, f"subtree similarity {sim:.2f} > {C.MAX_SUBTREE_SIMILARITY:.2f} with '{fid}'", sim

        if existing_core_gene_counts:
            for cg in p.core_genes:
                if existing_core_gene_counts.get(cg, 0) >= C.MAX_CORE_GENE_COUNT:
                    return (
                        True,
                        f"core gene '{cg}' already appears {existing_core_gene_counts[cg]} times (cap={C.MAX_CORE_GENE_COUNT})",
                        max_sim,
                    )
        return False, "", max_sim
