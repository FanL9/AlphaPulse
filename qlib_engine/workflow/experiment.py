"""Qlib Workflow + MLflow Recorder integration for YAML-driven reproducible experiments.

Uses Microsoft Qlib's native `qlib.workflow.R` (backed by MLflow SQLite + file artifact store)
to track parameters, dataset version, model version, factor sets, survivorship-bias flags,
signal metrics, portfolio metrics, and full daily NAV/positions/trades artifacts.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from qlib.workflow import R

from ops.http_guard import safe_id
from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.evidence import build_evidence, compare_fingerprints
from qlib_engine.backtest.runner import ensure_qlib_initialized, run_qlib_backtest
from qlib_engine.signals.loader import MODEL_CATALOG, get_factor_lists
from qlib_engine.workflow.schema import ExperimentConfig


def _ensure_mlflow_ready() -> str:
    C.ensure_runtime_dirs()
    ensure_qlib_initialized()
    uri = C.mlflow_tracking_uri()
    R.set_uri(uri)
    mlflow.set_tracking_uri(uri)
    return uri


def _resolve_pit_lineage(cfg: ExperimentConfig) -> dict[str, Any]:
    """Attach active PIT Lakehouse snapshot_id, universe_version and dq_status to every experiment."""
    lineage = {
        "data_snapshot_id": cfg.data_snapshot_id or "",
        "universe_version": cfg.universe_version or cfg.universe,
        "dq_status": cfg.dq_status or "UNKNOWN",
        "has_survivorship_bias": cfg.universe in ("fixed_99", C.UNIVERSE_NAME),
    }
    try:
        from pit_data.catalog import LakehouseCatalog

        cat = LakehouseCatalog()
        snap = cat.get_snapshot(cfg.data_snapshot_id)
        if snap:
            lineage["data_snapshot_id"] = snap.get("snapshot_id", "")
            lineage["dq_status"] = snap.get("dq_status", "UNKNOWN")
            uvers = snap.get("universe_versions") or {}
            u_key = "fixed_99" if cfg.universe == C.UNIVERSE_NAME else cfg.universe
            if u_key in uvers:
                lineage["universe_version"] = f"{u_key}@{snap.get('content_digest', 'v1')}"
    except Exception:
        pass
    return lineage


def _flatten_params(cfg: ExperimentConfig, data_version: str, factor_count: int, lineage: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_name": cfg.run_name,
        "universe": cfg.universe,
        "universe_version": lineage.get("universe_version", cfg.universe),
        "data_snapshot_id": lineage.get("data_snapshot_id", ""),
        "dq_status": lineage.get("dq_status", "UNKNOWN"),
        "pit_mode": cfg.pit_mode,
        "data_version": data_version,
        "model_id": cfg.signal.model_id,
        "model_version": cfg.signal.model_version,
        "signal_mode": cfg.signal.signal_mode,
        "n_factors": factor_count,
        "strategy": cfg.strategy.name,
        "top_k": cfg.strategy.top_k,
        "n_drop": cfg.strategy.n_drop,
        "rebalance_period": cfg.strategy.rebalance_period,
        "rebalance_offset": cfg.strategy.rebalance_offset,
        "max_single_weight": cfg.strategy.max_single_weight,
        "max_sector_weight": cfg.strategy.max_sector_weight,
        "target_exposure": cfg.strategy.target_exposure,
        "fill_from_next_rank": cfg.strategy.fill_from_next_rank,
        "start_time": cfg.backtest.start_time,
        "end_time": cfg.backtest.end_time,
        "account": cfg.backtest.account,
        "benchmark": cfg.backtest.benchmark,
        "deal_price": cfg.backtest.deal_price,
        "open_cost_bps": cfg.backtest.open_cost_bps,
        "close_cost_bps": cfg.backtest.close_cost_bps,
        "slippage_bps": cfg.backtest.slippage_bps,
        "min_cost": cfg.backtest.min_cost,
        "trade_unit": str(cfg.backtest.trade_unit),
        "signal_shift_days": cfg.backtest.signal_shift_days,
        "has_survivorship_bias": bool(lineage.get("has_survivorship_bias", True)),
    }


def _saved_run(run_id: str) -> Path:
    """Folder of a recorded run. The id comes from a request, so it must not be able to name another folder."""
    if not safe_id(run_id):
        raise FileNotFoundError(f"Not a run id: {run_id!r}")
    return C.MLFLOW_ARTIFACT_DIR / "alphapulse_artifacts" / run_id


def _run_artifact_dir(run_id: str) -> Path:
    d = C.MLFLOW_ARTIFACT_DIR / "alphapulse_artifacts" / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_recorded_experiment(
    cfg: ExperimentConfig,
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
    progress_cb=None,
    evidence: bool = False,
) -> dict[str, Any]:
    """Execute a Qlib backtest inside a native `qlib.workflow.R` Recorder context and persist all artifacts.

    `evidence` adds the input fingerprints and the future-data check (about 1.5 times the backtest's own time).
    """
    _ensure_mlflow_ready()
    ensure_qlib_initialized(provider_uri=provider_uri)

    if progress_cb:
        progress_cb(10, "Initialized Qlib REG_US engine and MLflow Recorder")

    model_info = MODEL_CATALOG.get(cfg.signal.model_id, {})
    factor_lists = get_factor_lists()
    feature_set = model_info.get("feature_set", "custom")
    factors = factor_lists.get(feature_set, [])

    with R.start(experiment_name=cfg.experiment_name, recorder_name=cfg.run_name):
        recorder = R.get_recorder()
        run_id = str(recorder.id)

        if progress_cb:
            progress_cb(25, f"Running native Qlib backtest ({cfg.signal.model_id} · {cfg.strategy.name})")

        bt_out = run_qlib_backtest(cfg, provider_uri=provider_uri)

        if progress_cb:
            progress_cb(70, "Computing performance metrics, risk_analysis, holdings & cost attribution")

        report = build_backtest_report(bt_out)
        data_version = report["data_version"]

        # Log parameters & tags via Qlib Recorder (including PIT Lakehouse lineage)
        lineage = _resolve_pit_lineage(cfg)
        params = _flatten_params(cfg, data_version=data_version, factor_count=len(factors), lineage=lineage)
        R.log_params(**params)

        tags = {
            "alphapulse.managed": "true",
            "alphapulse.experiment_name": cfg.experiment_name,
            "alphapulse.run_name": cfg.run_name,
            "alphapulse.universe": cfg.universe,
            "alphapulse.universe_version": lineage["universe_version"],
            "alphapulse.data_snapshot_id": lineage["data_snapshot_id"],
            "alphapulse.dq_status": lineage["dq_status"],
            "alphapulse.model_id": cfg.signal.model_id,
            "alphapulse.model_label": model_info.get("label", cfg.signal.model_id),
            "alphapulse.feature_set": feature_set,
            "alphapulse.signal_mode": cfg.signal.signal_mode,
            "alphapulse.strategy": cfg.strategy.name,
            "alphapulse.data_version": data_version,
            "alphapulse.survivorship_bias": "static_99_leaders" if lineage["has_survivorship_bias"] else "pit_dynamic_reduced",
            **{f"user.{k}": str(v) for k, v in cfg.tags.items()},
        }
        R.set_tags(**tags)

        # Log all finite numeric metrics to Qlib/MLflow Recorder
        numeric_metrics = {
            k: float(v)
            for k, v in report["metrics"].items()
            if isinstance(v, (int, float)) and np.isfinite(float(v))
        }
        R.log_metrics(**numeric_metrics)

        if progress_cb:
            progress_cb(85, "Persisting NAV, holdings, trade blotter and resolved YAML artifacts")

        # Save structured artifacts both to MLflow Recorder & fast local artifact index
        art_dir = _run_artifact_dir(run_id)
        yaml_text = cfg.to_yaml_str()
        (art_dir / "config_resolved.yaml").write_text(yaml_text, encoding="utf-8")

        summary_payload = {
            "run_id": run_id,
            "experiment_name": cfg.experiment_name,
            "run_name": cfg.run_name,
            "description": cfg.description,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_version": data_version,
            "universe": cfg.universe,
            "universe_version": lineage["universe_version"],
            "data_snapshot_id": lineage["data_snapshot_id"],
            "dq_status": lineage["dq_status"],
            "model_id": cfg.signal.model_id,
            "model_label": model_info.get("label", cfg.signal.model_id),
            "model_version": cfg.signal.model_version,
            "feature_set": feature_set,
            "factors": factors,
            "signal_mode": cfg.signal.signal_mode,
            "strategy": cfg.strategy.name,
            "period": report["period"],
            "config": cfg.model_dump(mode="json"),
            "metrics": report["metrics"],
            "signal_metrics": report["signal_metrics"],
            "survivorship_bias": report["survivorship_bias"],
            "tags": cfg.tags,
        }
        (art_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        (art_dir / "rebalance_audit.json").write_text(
            json.dumps(report["rebalance_audit"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report["nav_df"].to_parquet(art_dir / "nav.parquet", index=False)
        report["positions_df"].to_parquet(art_dir / "positions.parquet", index=False)
        report["trades_df"].to_parquet(art_dir / "trades.parquet", index=False)

        # Also mirror key files inside MLflow native artifact store via Qlib Recorder
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "config_resolved.yaml").write_text(yaml_text, encoding="utf-8")
            (tp / "summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            recorder.log_artifact(str(tp / "config_resolved.yaml"))
            recorder.log_artifact(str(tp / "summary.json"))

        ev = _record_evidence(bt_out, art_dir, cfg, progress_cb) if evidence else None

        if progress_cb:
            progress_cb(100, f"Completed run {run_id}")

        return {
            **summary_payload,
            "yaml_config": yaml_text,
            "nav": report["nav_df"].to_dict(orient="records"),
            "rebalance_audit": report["rebalance_audit"],
            "evidence": ev,
        }


def _record_evidence(bt_out, art_dir: Path, cfg: ExperimentConfig, progress_cb=None) -> dict[str, Any]:
    """Save evidence.json next to the run. A check that breaks is reported as an error, it does not lose the backtest."""
    try:
        ev = build_evidence(bt_out, progress=(lambda i, n: progress_cb(88 + 11 * i // n, f"Checking for future data, day {i + 1} of {n}")) if progress_cb else None)
        original = cfg.tags.get("reproduced_from")
        if original:
            before = _read_evidence(_saved_run(original))
            ev["reproduction"] = {"of": original, **(compare_fingerprints(ev["fingerprints"], before["fingerprints"]) if before and before.get("fingerprints") else {"same": None})}
    except Exception as exc:
        ev = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    (art_dir / "evidence.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False), encoding="utf-8")
    return ev


def _read_evidence(art_dir: Path) -> dict[str, Any] | None:
    p = art_dir / "evidence.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def list_experiments(
    experiment_name: str | None = None,
    model_id: str | None = None,
    strategy: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query recorded experiments from MLflow + local summary index, sorted newest first."""
    _ensure_mlflow_ready()
    client = mlflow.tracking.MlflowClient()
    exps = client.search_experiments()
    exp_ids = [
        e.experiment_id
        for e in exps
        if e.lifecycle_stage == "active" and (experiment_name is None or e.name == experiment_name)
    ]
    if not exp_ids:
        return []

    runs = client.search_runs(
        experiment_ids=exp_ids,
        order_by=["attributes.start_time DESC"],
        max_results=max(limit * 3, 200),
    )

    out: list[dict[str, Any]] = []
    for r in runs:
        tags = r.data.tags or {}
        if tags.get("alphapulse.managed") != "true":
            continue
        if experiment_name is None and str(tags.get("alphapulse.experiment_name", "")).startswith("alphapulse_test"):
            continue                              # runs of the automated tests
        params = r.data.params or {}
        metrics = r.data.metrics or {}
        mid = params.get("model_id") or tags.get("alphapulse.model_id")
        strat = params.get("strategy") or tags.get("alphapulse.strategy")
        if model_id and mid != model_id:
            continue
        if strategy and strat != strategy:
            continue

        start_ms = r.info.start_time or 0
        created_iso = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).isoformat(timespec="seconds") if start_ms else ""

        # Read summary.json if present for rich tags & metadata
        art_sum = C.MLFLOW_ARTIFACT_DIR / "alphapulse_artifacts" / r.info.run_id / "summary.json"
        summary = json.loads(art_sum.read_text(encoding="utf-8")) if art_sum.exists() else {}

        out.append(
            {
                "run_id": r.info.run_id,
                "experiment_name": tags.get("alphapulse.experiment_name", ""),
                "run_name": tags.get("alphapulse.run_name", r.info.run_name or ""),
                "status": r.info.status,
                "created_at": summary.get("created_at") or created_iso,
                "data_version": params.get("data_version", ""),
                "universe": params.get("universe") or tags.get("alphapulse.universe", C.UNIVERSE_NAME),
                "universe_version": params.get("universe_version") or tags.get("alphapulse.universe_version", ""),
                "data_snapshot_id": params.get("data_snapshot_id") or tags.get("alphapulse.data_snapshot_id", ""),
                "dq_status": params.get("dq_status") or tags.get("alphapulse.dq_status", ""),
                "model_id": mid,
                "model_label": tags.get("alphapulse.model_label", mid),
                "model_version": params.get("model_version", ""),
                "feature_set": tags.get("alphapulse.feature_set", ""),
                "n_factors": int(float(params.get("n_factors", 0) or 0)),
                "signal_mode": params.get("signal_mode", "pure_alpha"),
                "strategy": strat,
                "top_k": int(float(params.get("top_k", 12) or 12)),
                "rebalance_period": int(float(params.get("rebalance_period", 5) or 5)),
                "rebalance_offset": int(float(params.get("rebalance_offset", 0) or 0)),
                "open_cost_bps": float(params.get("open_cost_bps", 10.0) or 0.0),
                "close_cost_bps": float(params.get("close_cost_bps", 10.0) or 0.0),
                "slippage_bps": float(params.get("slippage_bps", 5.0) or 0.0),
                "deal_price": params.get("deal_price", "open"),
                "max_single_weight": float(params.get("max_single_weight", 0.10) or 0.10),
                "max_sector_weight": float(params.get("max_sector_weight", 0.30) or 0.30),
                "evidence": (_read_evidence(art_sum.parent) or {}).get("status"),
                "tags": summary.get("tags", {}),
                "metrics": summary.get("metrics") or {k: round(float(v), 6) for k, v in metrics.items()},
            }
        )
        if len(out) >= limit:
            break
    return out


def get_experiment_detail(
    run_id: str,
    positions_limit: int = 200,
    trades_limit: int = 1000,
) -> dict[str, Any]:
    """Load complete experiment summary, YAML, NAV curve, holdings by date, and trade blotter."""
    art_dir = _saved_run(run_id)
    summary_file = art_dir / "summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"Experiment artifacts not found for run_id={run_id}")

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    yaml_text = (art_dir / "config_resolved.yaml").read_text(encoding="utf-8") if (art_dir / "config_resolved.yaml").exists() else ""
    audit = json.loads((art_dir / "rebalance_audit.json").read_text(encoding="utf-8")) if (art_dir / "rebalance_audit.json").exists() else []

    nav_df = pd.read_parquet(art_dir / "nav.parquet") if (art_dir / "nav.parquet").exists() else pd.DataFrame()
    pos_df = pd.read_parquet(art_dir / "positions.parquet") if (art_dir / "positions.parquet").exists() else pd.DataFrame()
    trd_df = pd.read_parquet(art_dir / "trades.parquet") if (art_dir / "trades.parquet").exists() else pd.DataFrame()

    # Build holdings lookup indexed by rebalance dates (plus latest date) so frontend stays snappy
    pos_dates: list[str] = []
    positions_by_date: dict[str, list[dict[str, Any]]] = {}
    if not pos_df.empty:
        all_pos_dates = sorted(pos_df["date"].unique().tolist())
        rebal_dates = [r["trade_date"] for r in audit if r.get("trade_date") in set(all_pos_dates)]
        picked = sorted(set(rebal_dates) | ({all_pos_dates[-1]} if all_pos_dates else set()))
        if len(picked) > positions_limit:
            step = max(1, len(picked) // positions_limit)
            picked = picked[::step]
            if all_pos_dates[-1] not in picked:
                picked.append(all_pos_dates[-1])
        pos_dates = picked
        sub_pos = pos_df[pos_df["date"].isin(picked)].sort_values(["date", "weight"], ascending=[True, False])
        for dt_str, grp in sub_pos.groupby("date", sort=True):
            positions_by_date[str(dt_str)] = grp.to_dict(orient="records")

    trades_records = trd_df.tail(trades_limit).to_dict(orient="records") if not trd_df.empty else []
    return {
        **summary,
        "yaml_config": yaml_text,
        "nav": nav_df.to_dict(orient="records") if not nav_df.empty else [],
        "position_dates": pos_dates,
        "positions_by_date": positions_by_date,
        "trades_total": int(len(trd_df)),
        "trades": trades_records,
        "rebalance_audit": audit,
        "evidence": _read_evidence(art_dir),
    }


def compare_experiments(run_ids: list[str]) -> dict[str, Any]:
    """Align daily NAV, drawdowns, cost curves, and KPI tables across multiple Recorder runs."""
    items = []
    nav_frames: dict[str, pd.DataFrame] = {}
    for rid in filter(safe_id, run_ids):
        art_dir = _saved_run(rid)
        if not (art_dir / "summary.json").exists():
            continue
        summary = json.loads((art_dir / "summary.json").read_text(encoding="utf-8"))
        nav_df = pd.read_parquet(art_dir / "nav.parquet")
        items.append(summary)
        nav_frames[rid] = nav_df.set_index("date")

    if not items:
        return {"runs": [], "dates": [], "series": {}, "benchmarks": {}, "correlation_matrix": {}}

    # Union of sorted dates across selected runs
    all_dates = sorted({d for df in nav_frames.values() for d in df.index.tolist()})
    series: dict[str, dict[str, Any]] = {}
    ret_cols: dict[str, pd.Series] = {}

    first_df = next(iter(nav_frames.values()))
    benchmarks = {
        "SPY": {
            "nav": [None if pd.isna(v) else round(float(v), 5) for v in first_df["spy_nav"].reindex(all_dates)],
            "drawdown": [None if pd.isna(v) else round(float(v), 5) for v in first_df["drawdown_spy"].reindex(all_dates)],
        },
        "EqualWeight99": {
            "nav": [None if pd.isna(v) else round(float(v), 5) for v in first_df["ew_nav"].reindex(all_dates)],
            "drawdown": [None if pd.isna(v) else round(float(v), 5) for v in first_df["drawdown_ew"].reindex(all_dates)],
        },
    }

    for summary in items:
        rid = summary["run_id"]
        df = nav_frames[rid].reindex(all_dates)
        series[rid] = {
            "run_name": summary["run_name"],
            "model_id": summary["model_id"],
            "model_label": summary.get("model_label", summary["model_id"]),
            "strategy": summary["strategy"],
            "signal_mode": summary.get("signal_mode", "pure_alpha"),
            "nav": [None if pd.isna(v) else round(float(v), 5) for v in df["nav_net"]],
            "drawdown": [None if pd.isna(v) else round(float(v), 5) for v in df["drawdown_net"]],
            "turnover": [None if pd.isna(v) else round(float(v), 5) for v in df["turnover_one_way"]],
            "cum_commission_usd": [None if pd.isna(v) else round(float(v), 2) for v in df["cum_commission_usd"]],
            "cum_slippage_usd": [None if pd.isna(v) else round(float(v), 2) for v in df["cum_slippage_usd"]],
        }
        ret_cols[summary["run_name"] or rid[:8]] = df["daily_ret_net"]

    ret_df = pd.DataFrame(ret_cols).dropna(how="all")
    corr_dict = ret_df.corr().round(4).to_dict() if ret_df.shape[1] >= 2 else {}

    return {
        "runs": items,
        "dates": all_dates,
        "series": series,
        "benchmarks": benchmarks,
        "correlation_matrix": corr_dict,
    }


def reproduce_experiment(run_id: str, provider_uri: Path | str = C.QLIB_PROVIDER_URI, progress_cb=None, evidence: bool = False) -> dict[str, Any]:
    """Re-run a historical experiment verbatim from its persisted resolved YAML config."""
    art_dir = _saved_run(run_id)
    yaml_file = art_dir / "config_resolved.yaml"
    if not yaml_file.exists():
        raise FileNotFoundError(f"Resolved YAML config not found for run_id={run_id}")
    raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    cfg = ExperimentConfig.model_validate(raw)
    cfg.tags["reproduced_from"] = run_id
    cfg.run_name = f"{cfg.run_name}_repro"
    return run_recorded_experiment(cfg, provider_uri=provider_uri, progress_cb=progress_cb, evidence=evidence)
