"""FastAPI routes (/api/data/*) powering the AlphaPulse Data Center & PIT Data API."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel, Field

import pit_data.providers.paid_stubs  # noqa: F401
from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.providers.base import ProviderRegistry
from pit_data.quality import DataQualityMonitor
from pit_data.store import PITDataStore
from pit_data.universe import create_custom_universe_rows
from ops.jobs import queue, track

router = APIRouter(prefix="/api/data", tags=["Data Center (PIT Lakehouse)"])

_SYNC_LOCK = threading.Lock()
_SYNC_STATE: dict[str, Any] = {"running": False, "last_result": None, "last_error": None}


class CustomUniverseRequest(BaseModel):
    universe_id: str = Field(..., min_length=2, max_length=40, description="Name (auto-prefixed with custom_)")
    tickers: list[str] = Field(..., min_length=2, max_length=500)
    effective_from: str = "2010-01-01"
    effective_to: str | None = None


class SyncRequest(BaseModel):
    mode: str = Field("incremental", pattern="^(full|incremental|dq-only)$")
    tiingo_max_calls: int = Field(20, ge=0, le=50)


def _store() -> PITDataStore:
    return PITDataStore()


def _safe_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _safe_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_safe_json(v) for v in val]
    if hasattr(val, "tolist"):
        return _safe_json(val.tolist())
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.isoformat()
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    return val


@router.get("/overview")
def data_overview() -> dict[str, Any]:
    """High-level Lakehouse status: securities, universes, latest snapshot, freshness, DQ & bias summary."""
    cat = LakehouseCatalog()
    snap = cat.get_snapshot("latest")
    dq_path = cat.reports_root / "dq_latest.json"
    dq = json.loads(dq_path.read_text(encoding="utf-8")) if dq_path.exists() else {}
    cov_path = cat.reports_root / "coverage_audit.json"
    cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}

    counts: dict[str, Any] = {}
    with cat.connect_readonly() as con:
        existing = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        for tbl in (
            "security_master",
            "symbol_map",
            "universe_membership",
            "prices_daily",
            "corporate_actions",
            "filings_pit",
            "fundamentals_pit",
            "pit_market_cap",
            "macro_pit",
            "news_pit",
        ):
            if tbl in existing:
                counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            else:
                counts[tbl] = 0

        lifecycle_dist: dict[str, int] = {}
        if "security_master" in existing:
            for reason, cnt in con.execute(
                "SELECT delist_reason, COUNT(*) FROM security_master GROUP BY delist_reason ORDER BY COUNT(*) DESC"
            ).fetchall():
                lifecycle_dist[str(reason)] = int(cnt)

        price_range: dict[str, Any] = {}
        if "prices_daily" in existing:
            r = con.execute(
                "SELECT MIN(trade_date), MAX(trade_date), COUNT(DISTINCT security_id) FROM prices_daily"
            ).fetchone()
            price_range = {
                "start_date": str(pd.Timestamp(r[0]).date()) if r[0] else None,
                "end_date": str(pd.Timestamp(r[1]).date()) if r[1] else None,
                "unique_securities_with_prices": int(r[2] or 0),
            }

        restatement_count = 0
        if "fundamentals_pit" in existing:
            restatement_count = int(
                con.execute("SELECT SUM(CASE WHEN is_restatement THEN 1 ELSE 0 END) FROM fundamentals_pit").fetchone()[0]
                or 0
            )

    return _safe_json(
        {
            "lakehouse_ready": bool(counts.get("security_master", 0) > 0),
            "engine": "DuckDB + Parquet 3-Layer Lakehouse + MongoDB Online Store",
            "latest_snapshot": snap,
            "table_row_counts": counts,
            "price_range": price_range,
            "lifecycle_distribution": lifecycle_dist,
            "restatement_count": restatement_count,
            "dq_status": dq.get("overall_status", "UNKNOWN"),
            "dq_counts": dq.get("counts", {}),
            "dq_run_at": dq.get("run_at"),
            "freshness": (dq.get("checks") or {}).get("freshness", {}),
            "survivorship_bias_analysis": cov.get("survivorship_bias_analysis", {}),
            "sync_state": _SYNC_STATE,
        }
    )


@router.get("/sources")
def data_sources() -> dict[str, Any]:
    """List all registered OpenBB-style free & paid-extension providers with live checkpoint stats."""
    # Ensure all provider modules are imported so registry is complete
    import pit_data.providers.macro  # noqa: F401
    import pit_data.providers.news  # noqa: F401
    import pit_data.providers.prices  # noqa: F401
    import pit_data.providers.sec_edgar  # noqa: F401
    import pit_data.providers.security_master  # noqa: F401
    import pit_data.providers.sp500_constituents  # noqa: F401

    cat = LakehouseCatalog()
    cp = cat.load_checkpoints("tiingo_delisted_prices")
    cp_summary = {
        "total_logged": len(cp),
        "ok": sum(1 for v in cp.values() if v.get("status") == "ok"),
        "not_found": sum(1 for v in cp.values() if v.get("status") == "not_found"),
        "error": sum(1 for v in cp.values() if v.get("status") == "error"),
    }
    return {
        "providers": ProviderRegistry.list_metadata(),
        "tiingo_delisted_checkpoints": cp_summary,
        "table_hashes": cat.table_hashes(),
    }


@router.get("/snapshots")
def data_snapshots() -> dict[str, Any]:
    """Return all content-hashed Data Snapshots with bound universe versions and DQ statuses."""
    cat = LakehouseCatalog()
    return _safe_json({"snapshots": cat.list_snapshots()})


@router.get("/universes")
def list_universes() -> dict[str, Any]:
    """Summary of all available PIT universes (`fixed_99`, `sp500_pit`, `sector_top9_pit`, `custom_*`)."""
    cat = LakehouseCatalog()
    if not cat.table_exists("universe_membership"):
        return {"universes": []}
    with cat.connect_readonly() as con:
        rows = con.execute(
            """
            SELECT universe_id,
                   COUNT(DISTINCT security_id) AS unique_securities,
                   COUNT(*) AS membership_intervals,
                   MIN(effective_from) AS start_date,
                   SUM(CASE WHEN effective_to IS NULL THEN 1 ELSE 0 END) AS active_members,
                   SUM(CASE WHEN price_coverage_status IN ('full', 'partial') THEN 1 ELSE 0 END) AS covered_intervals,
                   SUM(CASE WHEN price_coverage_status IN ('missing_delisted', 'rate_limited') THEN 1 ELSE 0 END) AS missing_intervals
            FROM universe_membership
            GROUP BY universe_id
            ORDER BY universe_id
            """
        ).df()

    descriptions = {
        "fixed_99": "Static 99 S&P 500 leaders (2026 selection — survivorship-biased control baseline)",
        "sp500_pit": "Historical Dynamic S&P 500 (2010-present; tracks additions, removals, mergers, bankruptcies & GICS shifts)",
        "sector_top9_pit": "Quarterly PIT Top-9 per active GICS sector ranked strictly by Point-in-Time market cap",
    }
    out = []
    for _, r in rows.iterrows():
        uid = str(r["universe_id"])
        out.append(
            {
                **r.to_dict(),
                "has_survivorship_bias": uid == "fixed_99",
                "description": descriptions.get(uid, "Custom user-defined Point-in-Time universe"),
            }
        )
    return _safe_json({"universes": out})


@router.get("/universes/{universe_id}/history")
def universe_history(
    universe_id: str,
    as_of: str | None = Query(None, description="Optional YYYY-MM-DD date to list exact active members"),
    limit_changes: int = Query(150, ge=10, le=1000),
) -> dict[str, Any]:
    """Return historical member count timeline, sector evolution, recent changes & year-by-year coverage."""
    store = _store()
    cat = store.catalog
    if not cat.table_exists("universe_membership"):
        raise HTTPException(404, "Universe membership table not initialized.")

    spans = store.get_universe_spans(universe_id)
    if spans.empty:
        raise HTTPException(404, f"Universe '{universe_id}' not found.")

    spans["eff_s"] = pd.to_datetime(spans["effective_from"])
    spans["eff_e"] = pd.to_datetime(spans["effective_to"])

    # Quarterly timeline of member counts & coverage
    max_yr = int(spans["eff_s"].dt.year.max())
    timeline = []
    for yr in range(2010, max(max_yr, 2026) + 1):
        for md in ("01-15", "07-15"):
            dt = pd.Timestamp(f"{yr}-{md}")
            if dt > pd.Timestamp.now().normalize():
                continue
            act = spans[(spans["eff_s"] <= dt) & (spans["eff_e"].isna() | (spans["eff_e"] >= dt))]
            if act.empty:
                continue
            act_u = act.drop_duplicates("security_id")
            cov_n = int(act_u["price_coverage_status"].isin(["full", "partial"]).sum())
            timeline.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "total_members": int(len(act_u)),
                    "price_covered": cov_n,
                    "missing_members": int(len(act_u) - cov_n),
                    "coverage_pct": round(cov_n / max(len(act_u), 1) * 100.0, 2),
                    "sector_counts": act_u["sector_pit"].value_counts().to_dict(),
                }
            )

    # Notable additions & removals (newest first)
    removals = spans[spans["effective_to"].notna()].sort_values("effective_to", ascending=False).head(limit_changes)
    additions = spans[spans["effective_from"] > "2010-01-05"].sort_values("effective_from", ascending=False).head(limit_changes)

    cov_path = cat.reports_root / "coverage_audit.json"
    cov_audit = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}

    active_as_of = None
    if as_of:
        active_as_of = store.get_universe(universe_id, as_of=as_of).to_dict("records")

    return _safe_json(
        {
            "universe_id": universe_id,
            "timeline": timeline,
            "recent_removals": removals[
                [
                    "security_id",
                    "ticker_at_date",
                    "effective_from",
                    "effective_to",
                    "removal_reason",
                    "sector_pit",
                    "sector_source",
                    "price_coverage_status",
                ]
            ].to_dict("records"),
            "recent_additions": additions[
                [
                    "security_id",
                    "ticker_at_date",
                    "effective_from",
                    "effective_to",
                    "inclusion_reason",
                    "sector_pit",
                    "price_coverage_status",
                ]
            ].to_dict("records"),
            "coverage_by_year": cov_audit.get("coverage_by_year", []),
            "missing_stocks": cov_audit.get("missing_stocks", []),
            "survivorship_bias_analysis": cov_audit.get("survivorship_bias_analysis", {}),
            "active_as_of": active_as_of,
        }
    )


@router.post("/universes/custom")
def create_custom_universe(req: CustomUniverseRequest) -> dict[str, Any]:
    """Create and persist a custom PIT universe into `universe_membership`."""
    cat = LakehouseCatalog()
    sm = cat.read_table("security_master")
    prices = _store().get_prices(start_date="2010-01-01")
    if sm.empty:
        raise HTTPException(400, "Security master not initialized.")
    rows = create_custom_universe_rows(
        universe_id=req.universe_id,
        tickers_or_sids=req.tickers,
        security_master=sm,
        prices_df=prices,
        effective_from=req.effective_from,
        effective_to=req.effective_to,
    )
    if rows.empty:
        raise HTTPException(400, "None of the supplied tickers/security_ids matched security_master.")
    uid = str(rows["universe_id"].iloc[0])
    old = cat.read_table("universe_membership")
    if not old.empty:
        old = old[old["universe_id"] != uid]
        combined = pd.concat([old, rows], ignore_index=True)
    else:
        combined = rows
    write_cleaned_table("universe_membership", combined, cleaned_root=cat.cleaned_root)
    cat.refresh_persistent_catalog()
    return {"universe_id": uid, "members_added": int(len(rows)), "tickers": rows["ticker_at_date"].tolist()}


@router.get("/quality/latest")
def quality_latest() -> dict[str, Any]:
    """Latest 10-category Data Quality Monitor report and check statuses."""
    cat = LakehouseCatalog()
    dq_path = cat.reports_root / "dq_latest.json"
    if not dq_path.exists():
        raise HTTPException(404, "No DQ report generated yet.")
    return _safe_json(json.loads(dq_path.read_text(encoding="utf-8")))


@router.get("/quality/issues")
def quality_issues(
    severity: str | None = Query(None, pattern="^(CRITICAL|WARNING|INFO)$"),
    category: str | None = Query(None),
    limit: int = Query(200, ge=1, le=2000),
) -> dict[str, Any]:
    """Filterable table of detected Data Quality anomalies & leakage sentinel results."""
    cat = LakehouseCatalog()
    if not cat.table_exists("data_quality_issues"):
        return {"issues": [], "total": 0}
    clauses = []
    params: list[Any] = []
    if severity:
        clauses.append("severity = ?")
        params.append(severity)
    if category:
        clauses.append("category = ?")
        params.append(category)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    df = cat.query_df(f"SELECT * FROM data_quality_issues {where} ORDER BY severity, category LIMIT {int(limit)}", params)
    return _safe_json({"total": int(len(df)), "issues": df.to_dict("records")})


@router.post("/quality/run")
def run_quality_now() -> dict[str, Any]:
    """Execute a fresh 10-category Data Quality scan immediately."""
    cat = LakehouseCatalog()
    cov_path = cat.reports_root / "coverage_audit.json"
    cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}
    report = DataQualityMonitor(cat).run(coverage_audit=cov)
    return _safe_json(report)


@router.get("/security/{query}/timeline")
def security_timeline(
    query: str,
    as_of: str | None = Query(None, description="Optional YYYY-MM-DD Point-in-Time time-travel cutoff"),
) -> dict[str, Any]:
    """Inspect a security's permanent ID, rename history, universe membership, corporate actions & SEC restatements."""
    res = _store().get_security_timeline(query, as_of=as_of)
    if not res.get("found"):
        raise HTTPException(404, f"Security '{query}' not found in PIT security_master.")
    return _safe_json(res)


@router.get("/macro")
def macro_pit_query(
    as_of: str = Query(..., description="Point-in-Time cutoff YYYY-MM-DD"),
    series_id: str = Query("CPIAUCSL"),
    start_date: str = Query("2010-01-01"),
) -> dict[str, Any]:
    """Query ALFRED true PIT macro series strictly using vintages known on `as_of`."""
    df = _store().get_macro_as_of(as_of=as_of, series_ids=[series_id.upper()], start_date=start_date)
    return _safe_json({"series_id": series_id.upper(), "as_of": as_of, "rows": df.to_dict("records")})


@router.get("/comparison-report")
def universe_comparison_report() -> dict[str, Any]:
    """Return latest persisted fixed_99 vs sector_top9_pit vs sp500_pit comparison experiment report."""
    cat = LakehouseCatalog()
    p = cat.reports_root / "universe_comparison_report.json"
    if not p.exists():
        return {"ready": False, "message": "Universe comparison experiment not yet executed."}
    return _safe_json({"ready": True, **json.loads(p.read_text(encoding="utf-8"))})


@router.post("/sync")
def trigger_sync(req: SyncRequest, bg: BackgroundTasks) -> dict[str, Any]:
    """Launch background incremental PIT Lakehouse sync (rate-limit safe & resumable)."""
    with _SYNC_LOCK:
        if _SYNC_STATE["running"]:
            return {"accepted": False, "message": "A PIT Lakehouse sync is already running.", "state": _SYNC_STATE}
        _SYNC_STATE["running"] = True
        _SYNC_STATE["last_error"] = None

    need = 0.0 if req.mode == "dq-only" else 5.5
    job_id = queue("lake_rebuild", f"Lake sync from the Data Center ({req.mode})", need_gb=need, link="#/datacenter")

    def _run():
        from pit_data.pipeline import run_pit_pipeline

        try:
            with track("lake_rebuild", "", need_gb=need, job_id=job_id):
                res = run_pit_pipeline(mode=req.mode, tiingo_max_calls=req.tiingo_max_calls)
            with _SYNC_LOCK:
                _SYNC_STATE["last_result"] = _safe_json(res)
                _SYNC_STATE["running"] = False
        except Exception as exc:
            with _SYNC_LOCK:
                _SYNC_STATE["last_error"] = str(exc)
                _SYNC_STATE["running"] = False

    bg.add_task(_run)
    return {"accepted": True, "job_id": job_id, "mode": req.mode, "started_at": datetime.now(timezone.utc).isoformat()}
