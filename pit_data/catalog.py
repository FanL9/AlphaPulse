"""DuckDB Lakehouse Catalog, content-hashed Snapshots, Checkpoints and Cache Invalidation.

Architecture note (zero duplication + multi-container safety):
- Historical datasets live exclusively in Parquet under `data/lake/cleaned/<table>/`.
- DuckDB (`data/lake/catalog.duckdb`) exposes live SQL views directly over those Parquet files
  via `read_parquet(..., hive_partitioning=true, union_by_name=true)` without copying data.
- Metadata tables (`data_snapshots`, `data_quality_runs`, `data_quality_issues`,
  `ingestion_checkpoints`) are written atomically to Parquet and mirrored into `catalog.duckdb`
  under a cross-process file lock, while readers open ephemeral in-memory DuckDB connections
  attached to the same Parquet layer so `api`, `qlib-engine`, and `updater` containers never hit
  DuckDB write-lock contention.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import duckdb
import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock

from pit_data.config import CATALOG_PATH, LAKE_CLEANED, LAKE_RAW, LAKE_ROOT, ensure_lake_dirs

CLEANED_TABLES: tuple[str, ...] = (
    "security_master",
    "symbol_map",
    "universe_membership",
    "prices_daily",
    "corporate_actions",
    "filings_pit",
    "fundamentals_pit",
    "pit_market_cap",
    "pit_market_cap_v1",            # frozen forward strategies only
    "news_pit",
    "macro_pit",
    "data_snapshots",
    "data_quality_runs",
    "data_quality_issues",
    "ingestion_checkpoints",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_ts() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _posix(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def table_dir(table_name: str, cleaned_root: Path | None = None) -> Path:
    base = cleaned_root or LAKE_CLEANED
    return base / table_name


def table_parquet_files(table_name: str, cleaned_root: Path | None = None) -> list[Path]:
    d = table_dir(table_name, cleaned_root)
    if not d.exists():
        return []
    # `.tmp_*` is another process's unfinished write; it can also vanish between the listing and the stat
    out = []
    for p in d.rglob("*.parquet"):
        try:
            if not p.name.startswith(".tmp_") and p.is_file() and p.stat().st_size > 0:
                out.append(p)
        except OSError:
            continue
    return sorted(out)


def compute_table_hash(table_name: str, cleaned_root: Path | None = None) -> str:
    """Deterministic SHA-256 hash over all Parquet files of a table (path + size + bytes)."""
    files = table_parquet_files(table_name, cleaned_root)
    if not files:
        return "empty"
    h = hashlib.sha256()
    root = table_dir(table_name, cleaned_root)
    for f in files:
        rel = str(f.relative_to(root)).replace("\\", "/")
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        with open(f, "rb") as fp:
            while True:
                chunk = fp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()[:16]


def write_parquet_atomic(df: pd.DataFrame, target_path: Path) -> Path:
    """Atomically write a Parquet file via temp file + os.replace to prevent torn reads."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False, compression="snappy")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target_path


def write_cleaned_table(
    table_name: str,
    df: pd.DataFrame,
    partition_col: str | None = None,
    cleaned_root: Path | None = None,
    replace_existing: bool = True,
    validate: Callable[[pd.DataFrame], None] | None = None,
) -> dict[str, Any]:
    """Write a cleaned Lakehouse table (flat or year/key-partitioned Parquet).

    New files are staged outside the table folder, read back and checked (row count, plus `validate` when
    given) before any published file is touched. If publishing fails half-way, the old files are restored.
    `replace_existing=False` replaces only the partitions present in `df`.
    """
    ensure_lake_dirs()
    tdir = table_dir(table_name, cleaned_root)
    tdir.mkdir(parents=True, exist_ok=True)
    staging = tdir.parent / f".staging_{table_name}_{uuid.uuid4().hex[:8]}"
    try:
        staged = _stage_table(df, staging / "new", partition_col)
        n_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in staged)
        if n_rows != len(df):
            raise RuntimeError(f"Staged {table_name} has {n_rows} rows, expected {len(df)}; old files kept.")
        if validate is not None:
            validate(pd.concat([pq.ParquetFile(f).read().to_pandas() for f in staged], ignore_index=True))
        n_files = _publish_staged(staged, staging, tdir, remove_stale=replace_existing)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"table": table_name, "rows": int(len(df)), "files": n_files, "hash": compute_table_hash(table_name, cleaned_root)}


def _replace_with_retry(src: Path, dst: Path, attempts: int = 40) -> None:
    """`os.replace`, waiting for a reader that has the target open (Windows denies the swap meanwhile)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.25)


def _publish_staged(staged: list[Path], staging: Path, tdir: Path, remove_stale: bool) -> int:
    """Swap staged files into `tdir`; on any error put every already replaced or removed file back."""
    backup = staging / "old"
    targets = {f.relative_to(staging / "new"): f for f in staged}
    current = {f.relative_to(tdir) for f in tdir.rglob("*.parquet")}
    for rel in current if remove_stale else current & set(targets):
        (backup / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tdir / rel, backup / rel)
    touched: list[Path] = []
    try:
        for rel, src in targets.items():
            (tdir / rel).parent.mkdir(parents=True, exist_ok=True)
            touched.append(rel)
            _replace_with_retry(src, tdir / rel)
        for rel in (current - set(targets)) if remove_stale else ():
            touched.append(rel)
            _replace_with_retry(tdir / rel, staging / "stale.tmp")
    except BaseException:
        for rel in touched:
            if (backup / rel).exists():
                _replace_with_retry(backup / rel, tdir / rel)
            else:
                (tdir / rel).unlink(missing_ok=True)
        raise
    return len(targets)


def _stage_table(df: pd.DataFrame, tdir: Path, partition_col: str | None) -> list[Path]:
    written_files: list[Path] = []
    if partition_col and partition_col in df.columns and not df.empty:
        for part_val, grp in df.groupby(partition_col, dropna=False):
            pval = "unknown" if pd.isna(part_val) else str(part_val)
            safe_val = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in pval)
            out_path = tdir / f"{partition_col}={safe_val}" / "part-000.parquet"
            write_parquet_atomic(grp.reset_index(drop=True), out_path)
            written_files.append(out_path)
    else:
        out_path = tdir / "data.parquet"
        write_parquet_atomic(df.reset_index(drop=True), out_path)
        written_files.append(out_path)
    return written_files


def append_cleaned_row(table_name: str, row: dict[str, Any], key_col: str, cleaned_root: Path | None = None) -> None:
    """Upsert a single metadata row into a cleaned Parquet table atomically under file lock."""
    ensure_lake_dirs()
    tdir = table_dir(table_name, cleaned_root)
    tdir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(tdir / ".write.lock"), timeout=30)
    with lock:
        path = tdir / "data.parquet"
        new_df = pd.DataFrame([row])
        if path.exists() and path.stat().st_size > 0:
            old_df = pd.read_parquet(path)
            if key_col in old_df.columns:
                old_df = old_df[old_df[key_col] != row[key_col]]
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df
        write_parquet_atomic(combined, path)


class LakehouseCatalog:
    """Manages DuckDB SQL views over Parquet tables, Snapshots, Checkpoints & Cache Invalidation."""

    def __init__(self, lake_root: Path | None = None, catalog_path: Path | None = None):
        self.lake_root = Path(lake_root) if lake_root else LAKE_ROOT
        self.raw_root = self.lake_root / "raw"
        self.cleaned_root = self.lake_root / "cleaned"
        self.features_root = self.lake_root / "features"
        self.reports_root = self.lake_root / "reports"
        self.catalog_path = Path(catalog_path) if catalog_path else (self.lake_root / "catalog.duckdb")

    def _register_parquet_views(self, con: duckdb.DuckDBPyConnection) -> list[str]:
        """Attach SQL views for every existing cleaned Parquet table."""
        registered: list[str] = []
        for tbl in CLEANED_TABLES:
            files = table_parquet_files(tbl, self.cleaned_root)
            if not files:
                continue
            file_list_sql = ", ".join(f"'{_posix(f)}'" for f in files)
            con.execute(
                f"CREATE OR REPLACE VIEW {tbl} AS "
                f"SELECT * FROM read_parquet([{file_list_sql}], hive_partitioning=true, union_by_name=true)"
            )
            registered.append(tbl)
        return registered

    @contextmanager
    def connect_readonly(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """Lock-free analytical DuckDB connection reading Parquet directly (safe across containers)."""
        con = duckdb.connect(":memory:")
        try:
            con.execute("SET TimeZone='UTC'")
            self._register_parquet_views(con)
            yield con
        finally:
            con.close()

    def refresh_persistent_catalog(self) -> list[str]:
        """Rebuild SQL views inside persistent `catalog.duckdb` under a cross-process file lock."""
        self.lake_root.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.lake_root / ".catalog.lock"), timeout=30)
        with lock:
            con = duckdb.connect(str(self.catalog_path))
            try:
                con.execute("SET TimeZone='UTC'")
                views = self._register_parquet_views(con)
                con.execute(
                    "CREATE TABLE IF NOT EXISTS catalog_meta (key VARCHAR PRIMARY KEY, value VARCHAR, updated_at VARCHAR)"
                )
                con.execute(
                    "INSERT OR REPLACE INTO catalog_meta VALUES ('last_refresh_utc', ?, ?)",
                    [utc_now_iso(), utc_now_iso()],
                )
                con.execute(
                    "INSERT OR REPLACE INTO catalog_meta VALUES ('registered_views', ?, ?)",
                    [json.dumps(views), utc_now_iso()],
                )
                return views
            finally:
                con.close()

    def table_hashes(self) -> dict[str, str]:
        return {
            tbl: compute_table_hash(tbl, self.cleaned_root)
            for tbl in CLEANED_TABLES
            if table_parquet_files(tbl, self.cleaned_root)
        }

    def table_exists(self, table_name: str) -> bool:
        return bool(table_parquet_files(table_name, self.cleaned_root))

    def read_table(self, table_name: str) -> pd.DataFrame:
        files = table_parquet_files(table_name, self.cleaned_root)
        if not files:
            return pd.DataFrame()
        with self.connect_readonly() as con:
            return con.execute(f"SELECT * FROM {table_name}").df()

    def query_df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        with self.connect_readonly() as con:
            if params:
                return con.execute(sql, params).df()
            return con.execute(sql).df()

    # ------------------------------------------------------------------ Snapshots & Cache Invalidation
    def register_snapshot(
        self,
        as_of_cutoff: str,
        universe_versions: dict[str, Any] | None = None,
        dq_run_id: str | None = None,
        dq_status: str = "PENDING",
        qlib_data_version: str | None = None,
        coverage_summary: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Create and persist an immutable content-hashed Data Snapshot record."""
        hashes = self.table_hashes()
        # Exclude metadata tables from content digest so re-registering identical data yields identical content hash
        data_hashes = {
            k: v
            for k, v in hashes.items()
            if k not in ("data_snapshots", "data_quality_runs", "data_quality_issues", "ingestion_checkpoints")
        }
        digest = hashlib.sha256(json.dumps(data_hashes, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        day_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
        snapshot_id = f"snap_{day_tag}_{digest}"

        row = {
            "snapshot_id": snapshot_id,
            "created_at": utc_now_iso(),
            "as_of_cutoff": str(as_of_cutoff),
            "content_digest": digest,
            "universe_versions_json": json.dumps(universe_versions or {}, sort_keys=True),
            "table_hashes_json": json.dumps(data_hashes, sort_keys=True),
            "qlib_data_version": qlib_data_version or "",
            "dq_run_id": dq_run_id or "",
            "dq_status": dq_status,
            "coverage_summary_json": json.dumps(coverage_summary or {}, sort_keys=True),
            "notes": notes,
        }
        append_cleaned_row("data_snapshots", row, key_col="snapshot_id", cleaned_root=self.cleaned_root)
        self.refresh_persistent_catalog()
        return row

    def list_snapshots(self) -> list[dict[str, Any]]:
        df = self.read_table("data_snapshots")
        if df.empty:
            return []
        df = df.sort_values("created_at", ascending=False)
        out = []
        for _, r in df.iterrows():
            rec = r.to_dict()
            for jf in ("universe_versions_json", "table_hashes_json", "coverage_summary_json"):
                try:
                    rec[jf.replace("_json", "")] = json.loads(rec.get(jf) or "{}")
                except Exception:
                    rec[jf.replace("_json", "")] = {}
            out.append(rec)
        return out

    def get_snapshot(self, snapshot_id: str | None = None) -> dict[str, Any] | None:
        snaps = self.list_snapshots()
        if not snaps:
            return None
        if not snapshot_id or snapshot_id == "latest":
            return snaps[0]
        for s in snaps:
            if s["snapshot_id"] == snapshot_id:
                return s
        return None

    def check_cache_valid(self, cached_hashes: dict[str, str], required_tables: list[str]) -> tuple[bool, list[str]]:
        """Compare current cleaned table hashes against cached hashes; returns (is_valid, stale_tables)."""
        current = self.table_hashes()
        stale = [t for t in required_tables if current.get(t) != cached_hashes.get(t)]
        return (len(stale) == 0), stale

    # ------------------------------------------------------------------ Checkpoints (Resume Support)
    def save_checkpoint(
        self,
        job_name: str,
        item_key: str,
        status: str,
        detail: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        cid = f"{job_name}::{item_key}"
        append_cleaned_row(
            "ingestion_checkpoints",
            {
                "checkpoint_id": cid,
                "job_name": job_name,
                "item_key": item_key,
                "status": status,
                "detail": detail[:500],
                "extra_json": json.dumps(extra or {}),
                "updated_at": utc_now_iso(),
            },
            key_col="checkpoint_id",
            cleaned_root=self.cleaned_root,
        )

    def load_checkpoints(self, job_name: str) -> dict[str, dict[str, Any]]:
        df = self.read_table("ingestion_checkpoints")
        if df.empty:
            return {}
        sub = df[df["job_name"] == job_name]
        return {str(r["item_key"]): r.to_dict() for _, r in sub.iterrows()}
