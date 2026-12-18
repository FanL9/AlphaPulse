"""Phase 5: do SEC earnings events (and news) add stock-selection value?  (run in `.venv`, LLM cost 0)

Stage 1 — Earnings event data (SEC XBRL `fundamentals_pit` + `filings_pit`, no new downloads)
  * Bi-temporal feature versions (original disclosure + every revision) -> Lakehouse parquet.
  * Disclosure-timing audit: re-derives each filing's earliest NYSE session from the SEC acceptance time.
  * Consensus surprise is NOT computed: the Lakehouse has no point-in-time consensus estimates.

Stage 2 — Paired model arms on identical samples (sp500_pit, Ridge, Dev-selected alpha from Phase 4)
  * `p5_ridge|base32`            : 32 canonical factors
  * `p5_ridge|base32_earnings`   : 32 factors + 4 pre-registered earnings event features
  Same panel, same active mask, same targets, same purged expanding annual refits (eval years 2022..2026),
  same prediction cells (the union is masked to the intersection). Ridge is deterministic, so a single
  fit replaces the 5-seed average used for the LightGBM arms in Phase 4.

Stage 3 — News snapshot: dedup, PIT ticker mapping, availability checks, coverage, and an earnings-news
  event study verified against SEC filings. The snapshot only starts 2026-08, so no news arm is trained.

Outputs
  data/lake/features/earnings_events/<snapshot>/earnings_feature_versions.parquet
  data/lake/features/factor_platform/factor_signals/signals_sp500_pit_p5_ridge_{base32,base32_earnings}.parquet
  data/qlib/benchmarks/phase5_event_training_manifest.json
Qlib backtests: `.venv-qlib\\Scripts\\python -m qlib_engine.benchmarks.run_phase5_event_comparison`.

Usage:
  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase5_event_study
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from factor_platform import event_features as ev
from factor_platform.builtin_factors import FACTOR_SET_ENHANCED_32, _compute_non_dsl_builtins
from factor_platform.evaluator import _simulate_topk_period_returns, newey_west_mean_test, row_spearman
from factor_platform.phase4_models import RIDGE_GRID, _cs_z_np, _fit_and_predict_single_model
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.registry import FactorRegistry, _atomic_write_parquet
from pit_data import news_events as ne

log = logging.getLogger("factor_platform.phase5_event_study")

ROOT = C.ROOT
LAKE = C.LAKE_ROOT
BENCH_DIR = ROOT / "data" / "qlib" / "benchmarks"
MANIFEST_PATH = BENCH_DIR / "phase5_event_training_manifest.json"
PHASE4_MANIFEST = BENCH_DIR / "phase4_model_training_manifest.json"
EVENT_DIR = LAKE / "features" / "earnings_events"

UNIVERSE_ID = "sp500_pit"
HORIZON = 5
EVAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)
DEV_WINDOW = ("2022-01-03", "2023-12-29")
RETRO_WINDOW = ("2024-01-02", "2026-12-14")
ARMS: dict[str, dict[str, Any]] = {
    "base32": {"label": "Ridge · Base32", "extra": []},
    "base32_earnings": {"label": "Ridge · Base32 + Earnings events", "extra": list(ev.FEATURE_IDS)},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(LAKE / "cleaned" / name / "data.parquet")


def _ridge_params() -> dict[str, Any]:
    """Reuse the Phase 4 Dev-selected Ridge alpha (no retuning here)."""
    if PHASE4_MANIFEST.exists():
        m = json.loads(PHASE4_MANIFEST.read_text(encoding="utf-8"))
        sel = m.get("dev_hyperparameter_tuning", {}).get("ridge", {}).get("selected_params")
        if sel:
            return dict(sel)
    return dict(RIDGE_GRID[1])


def load_base32_z(panel: PITWidePanel, registry: FactorRegistry) -> dict[str, np.ndarray]:
    """Canonical Base32 factors, cross-sectionally standardized on active members (Phase 4 logic)."""
    am = panel.active_mask
    dsl_data = panel.dsl_data()
    non_dsl: dict[str, pd.DataFrame] | None = None
    z: dict[str, np.ndarray] = {}
    for fid in FACTOR_SET_ENHANCED_32:
        meta = registry.get_factor(fid) or {}
        cached = registry.load_factor_value(panel.universe_id, panel.snapshot_id, fid)
        if cached is not None and len(cached.index) and pd.Timestamp(cached.index.max()) >= panel.dates[-1]:
            mat = cached.reindex(index=panel.dates, columns=panel.securities)
        else:
            if fid in {"pv_rsi_14", "pv_resid_ret_20d", "vl_idio_vol_20d"}:
                if non_dsl is None:
                    non_dsl = _compute_non_dsl_builtins(panel)
                mat = non_dsl[fid]
            else:
                mat = dsl.evaluate(str(meta["formula"]), dsl_data, mask_output=True)
            registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mat)
        z[fid] = dsl.cs_standardize_active(mat.reindex(index=panel.dates, columns=panel.securities), am).to_numpy(dtype=np.float32)
    return z


# --------------------------------------------------------------------------------------- earnings
def build_earnings_stage(panel: PITWidePanel) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    t0 = time.time()
    fund = _read_table("fundamentals_pit")
    filings = _read_table("filings_pit")
    acc_sessions = ev.sec_acceptance_sessions(filings)
    facts = ev.prepare_fact_rows(fund, panel.securities, acceptance_sessions=acc_sessions)
    n_delayed = int(facts["avail_delayed"].sum())
    versions = ev.build_earnings_feature_versions(facts, min_date="2010-06-01", n_jobs=8)
    out_dir = EVENT_DIR / panel.snapshot_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ver_path = out_dir / "earnings_feature_versions.parquet"
    _atomic_write_parquet(versions, ver_path)

    mats = ev.feature_versions_to_panel(versions, panel.dates, panel.securities)
    am = panel.active_mask.to_numpy(dtype=bool)
    years = panel.dates.year
    cov: dict[str, dict[str, float]] = {}
    for fid in ev.FEATURE_IDS:
        a = np.isfinite(mats[fid].to_numpy()) & am
        cov[fid] = {str(y): round(float(a[years == y].sum() / max(am[years == y].sum(), 1)), 4) for y in range(2011, 2027)}

    timing = ev.audit_disclosure_timing(fund[fund["concept"].isin(ev.EVENT_CONCEPTS)], filings)
    timing["effective_rule"] = "avail = max(stored available_trade_date, NYSE session re-derived from SEC acceptance time)"
    timing["fact_rows_delayed_by_rule"] = n_delayed
    rev = ev.revision_summary(fund, versions)
    # Example of a retained restatement chain for the report (original disclosure + revisions)
    example = None
    rv = versions[versions["is_revision"]]
    if not rv.empty:
        s, q = rv.iloc[0]["security_id"], rv.iloc[0]["quarter_end"]
        chain = versions[(versions["security_id"] == s) & (versions["quarter_end"] == q)]
        example = json.loads(chain.drop(columns=["source_accessions"]).to_json(orient="records", date_format="iso"))
    info = {
        "feature_spec": ev.EARNINGS_FEATURE_SPEC,
        "feature_spec_sha256": ev.feature_spec_sha256(),
        "versions_path": str(ver_path),
        "n_fact_rows_used": int(len(facts)),
        "timing_audit": timing,
        "revisions": rev,
        "revision_chain_example": example,
        "active_coverage_by_year": cov,
        "consensus_available": False,
        "consensus_note": (
            "No point-in-time analyst consensus is stored in the Lakehouse (free sources only), so earnings "
            "surprise vs consensus is not computed. ev_earn_sue is a seasonal-random-walk surprise built only "
            "from the company's own reported history."
        ),
        "runtime_s": round(time.time() - t0, 1),
    }
    log.info("Earnings stage: %d feature versions (%d revisions) in %.1fs", len(versions), rev["revision_versions"], info["runtime_s"])
    return mats, info


def feature_ic_table(panel: PITWidePanel, z: dict[str, np.ndarray], fids: list[str]) -> dict[str, Any]:
    ret = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
    years = panel.dates.year
    out: dict[str, Any] = {}
    for fid in fids:
        ic = row_spearman(z[fid].astype(np.float64), ret)
        by_year = {}
        for y in range(2012, 2027):
            v = ic[(years == y) & np.isfinite(ic)]
            by_year[str(y)] = round(float(v.mean()), 5) if len(v) > 20 else None
        pre = ic[(panel.dates < pd.Timestamp("2022-01-01")) & np.isfinite(ic)]
        t_pre, p_pre, _ = newey_west_mean_test(pre[::HORIZON], maxlags=4)
        out[fid] = {
            "ic_2012_2021_mean": round(float(pre.mean()), 5) if len(pre) else None,
            "ic_2012_2021_nw_t": round(t_pre, 2),
            "ic_by_year": by_year,
        }
    return out


# ------------------------------------------------------------------------------------ signals
def train_arms(panel: PITWidePanel, z: dict[str, np.ndarray], params: dict[str, Any]) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}
    for arm, spec in ARMS.items():
        fids = list(FACTOR_SET_ENHANCED_32) + spec["extra"]
        t0 = time.time()
        p = _fit_and_predict_single_model(
            model_family="ridge", params=params, panel=panel, z_mats=z, fids=fids, eval_years=EVAL_YEARS, seed=3001
        )
        preds[arm] = _cs_z_np(p)
        log.info("Trained %s (%d features) in %.1fs", arm, len(fids), time.time() - t0)
    common = np.logical_and.reduce([np.isfinite(p) for p in preds.values()])
    for arm in preds:
        preds[arm] = np.where(common, preds[arm], np.nan)
    return preds


def export_signals(panel: PITWidePanel, registry: FactorRegistry, preds: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    ret = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float32)
    am = panel.active_mask.to_numpy(dtype=bool)
    tick = [panel.security_to_ticker.get(s, s) for s in panel.securities]
    arms: dict[str, dict[str, Any]] = {}
    for arm, mat in preds.items():
        ti, si = np.nonzero(am & np.isfinite(mat))
        cand = f"p5_ridge|{arm}"
        df = pd.DataFrame(
            {
                "date": panel.dates[ti],
                "ticker": [tick[j] for j in si],
                "security_id": [panel.securities[j] for j in si],
                "candidate": cand,
                "pred": mat[ti, si].astype(np.float32),
                "actual": ret[ti, si],
            }
        )
        path = registry.signals_dir / f"signals_{panel.universe_id}_p5_ridge_{arm}.parquet"
        _atomic_write_parquet(df, path)
        arms[arm] = {
            "label": ARMS[arm]["label"],
            "candidate_id": cand,
            "signals_file": str(path),
            "n_rows": int(len(df)),
            "first_signal_date": str(df["date"].min().date()),
            "last_signal_date": str(df["date"].max().date()),
            "features": list(FACTOR_SET_ENHANCED_32) + ARMS[arm]["extra"],
        }
    return arms


def signal_diagnostics(panel: PITWidePanel, preds: dict[str, np.ndarray]) -> dict[str, Any]:
    ret = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
    years = panel.dates.year
    sec = panel.sector_codes_2d
    ics = {arm: row_spearman(p, ret) for arm, p in preds.items()}
    out: dict[str, Any] = {"by_arm": {}, "paired_ic": {}}
    windows = {"dev_2022_2023": DEV_WINDOW, "retro_2024_2026": RETRO_WINDOW}
    for arm, ic in ics.items():
        rec: dict[str, Any] = {"ic_by_year": {}}
        for y in EVAL_YEARS:
            v = ic[(years == y) & np.isfinite(ic)]
            rec["ic_by_year"][str(y)] = round(float(v.mean()), 5) if len(v) else None
        for wname, (a, b) in windows.items():
            m = (panel.dates >= pd.Timestamp(a)) & (panel.dates <= pd.Timestamp(b))
            v = ic[m & np.isfinite(ic)]
            idx = np.flatnonzero(m)
            sims = [
                _simulate_topk_period_returns(
                    preds[arm][idx], ret[idx], k=12, rebalance_period=HORIZON, offset=o,
                    one_way_cost_bps=C.TOTAL_ONE_WAY_COST_BPS, sector_codes=sec[idx], top=True,
                )
                for o in range(HORIZON)
            ]
            rec[wname] = {
                "rank_ic_mean": round(float(v.mean()), 5),
                "rank_ic_ir": round(float(v.mean() / v.std()), 4) if v.std() > 0 else None,
                "quick_top12_net_sharpe_mean5": round(float(np.mean([s["net_sharpe"] for s in sims])), 4),
                "quick_top12_net_ann_mean5": round(float(np.mean([s["net_ann"] for s in sims])), 5),
            }
        out["by_arm"][arm] = rec
    d = ics["base32_earnings"] - ics["base32"]
    for wname, (a, b) in windows.items():
        m = (panel.dates >= pd.Timestamp(a)) & (panel.dates <= pd.Timestamp(b)) & np.isfinite(d)
        v = d[m]
        t, p, _ = newey_west_mean_test(v, maxlags=HORIZON * 2)
        out["paired_ic"][wname] = {
            "mean_ic_diff": round(float(v.mean()), 5),
            "nw_t": round(t, 2),
            "nw_p": round(p, 4),
            "share_days_positive": round(float(np.mean(v > 0)), 3),
            "n_days": int(len(v)),
        }
    out["pred_corr_mean"] = round(
        float(np.nanmean(_row_corr(preds["base32"], preds["base32_earnings"]))), 4
    )
    return out


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & np.isfinite(b)
    out = np.full(a.shape[0], np.nan)
    for t in range(a.shape[0]):
        if ok[t].sum() > 20:
            out[t] = np.corrcoef(a[t, ok[t]], b[t, ok[t]])[0, 1]
    return out


def phase4_reproduction_check(preds: dict[str, np.ndarray], panel: PITWidePanel) -> dict[str, Any]:
    """Correlate the Phase 5 Base32 Ridge with the existing Phase 4 Ridge Base32 signal file."""
    p = C.FACTOR_SIGNALS_DIR / f"signals_{UNIVERSE_ID}_p42_ridge_base32.parquet"
    if not p.exists():
        return {"available": False}
    old = pd.read_parquet(p, columns=["date", "security_id", "pred"])
    old["date"] = pd.to_datetime(old["date"])
    w = old.pivot_table(index="date", columns="security_id", values="pred").reindex(index=panel.dates, columns=panel.securities)
    c = _row_corr(w.to_numpy(dtype=np.float64), preds["base32"])
    m = (panel.dates <= pd.Timestamp(RETRO_WINDOW[1])) & np.isfinite(c)
    return {
        "available": True,
        "phase4_file": str(p),
        "mean_daily_corr": round(float(np.mean(c[m])), 5) if m.any() else None,
        "min_daily_corr": round(float(np.min(c[m])), 5) if m.any() else None,
        "note": "Phase 4 used an older Lakehouse snapshot; small differences come from data revisions only.",
    }


# ------------------------------------------------------------------------------------------ news
def news_stage(panel: PITWidePanel, ev_versions_path: str | None) -> dict[str, Any]:
    raw = _read_table("news_pit")
    symbol_map = _read_table("symbol_map")
    sm = _read_table("security_master")
    filings = _read_table("filings_pit")

    dd, dedup_audit = ne.dedup_news(raw)
    mapped, map_audit = ne.validate_mapping(dd, symbol_map, sm)
    avail, av_audit = ne.validate_availability(mapped)
    pub = pd.to_datetime(avail["published_at"], utc=True)

    am = panel.active_mask
    last_day = am.index[am.index <= pd.Timestamp(RETRO_WINDOW[1])][-1]
    active_now = set(am.columns[am.loc[last_day].to_numpy(dtype=bool)])
    covered = set(avail["security_id"])
    per_sec = avail.groupby("security_id").size()
    coverage = {
        "first_published": str(pub.min()),
        "last_published": str(pub.max()),
        "n_items_clean": int(len(avail)),
        "n_securities": int(len(covered)),
        "sp500_pit_active_on": str(last_day.date()),
        "sp500_pit_active_count": int(len(active_now)),
        "sp500_pit_active_covered": int(len(active_now & covered)),
        "sp500_pit_active_coverage_pct": round(100.0 * len(active_now & covered) / max(len(active_now), 1), 2),
        "items_per_security_median": float(per_sec.median()) if len(per_sec) else 0.0,
        "items_by_month": {str(k): int(v) for k, v in pub.dt.tz_convert(None).dt.to_period("M").value_counts().sort_index().items()},
        "publishers": {str(k): int(v) for k, v in avail["publisher"].value_counts().head(8).items()},
        "overlap_with_backtest_windows": {
            "dev_2022_2023_trading_days": 0,
            "retro_2024_2026_trading_days_with_news": int(
                len(set(avail["available_trade_date"]) & set(panel.dates[(panel.dates >= pd.Timestamp(RETRO_WINDOW[0])) & (panel.dates <= pd.Timestamp(RETRO_WINDOW[1]))]))
            ),
        },
    }

    # Verifiable event class: earnings-results headlines confirmed by an SEC filing within [-3, +1] sessions
    from pit_data.calendar import trading_days

    sessions = trading_days("2026-01-01", "2027-03-31")
    earn = avail[avail["headline"].map(ne.classify_earnings_news)].copy()
    earn = ne.verify_against_sec(earn, filings, sessions)
    verified = earn[earn["sec_verified"]]
    events = ne.first_event_per_cluster(verified, sessions)

    px = _price_wide(panel)
    peers = sorted(covered)
    car = ne.event_returns(events, px["adj_open"], px["adj_close"], px["spy_open"], px["spy_close"], peers=peers)
    if not car.empty:
        car = car.merge(events[["news_id", "headline", "sec_form", "sec_session_offset", "n_headlines"]], on="news_id", how="left")
    summ: dict[str, Any] = {}
    if not car.empty:
        cl = car["event_session"]
        pos = car["reaction_ar_day0"] > 0
        neg = ~pos & car["reaction_ar_day0"].notna()
        for h in (1, 5):
            for bench, col in (("vs_spy", f"car_open_{h}d"), ("vs_peer_ew", f"car_peer_{h}d")):
                summ[f"all_{h}d_{bench}"] = ne.summarize_car(car[col], cl)
                summ[f"after_positive_day0_{h}d_{bench}"] = ne.summarize_car(car.loc[pos, col], cl[pos])
                summ[f"after_negative_day0_{h}d_{bench}"] = ne.summarize_car(car.loc[neg, col], cl[neg])
        summ["day0_reaction_vs_spy"] = ne.summarize_car(car["reaction_ar_day0"], cl)
        # Placebo: the same stocks over random non-event sessions in the same months (vs the same peer pool)
        summ["placebo_5d_vs_peer_ew"] = _placebo(events, px, peers, sessions)
    return {
        "dedup": dedup_audit,
        "mapping": map_audit,
        "availability": av_audit,
        "coverage": coverage,
        "event_class": {
            "definition": "Earnings-results headline (regex, previews excluded) with an SEC 8-K/10-Q/10-K available within [-3,+1] NYSE sessions of the news session",
            "candidate_headlines": int(len(earn)),
            "sec_verified_headlines": int(len(verified)),
            "verification_rate": round(float(len(verified) / max(len(earn), 1)), 3),
            "verified_by_form": {str(k): int(v) for k, v in verified["sec_form"].value_counts().items()},
            "distinct_events": int(len(events)),
            "distinct_securities": int(events["security_id"].nunique()) if len(events) else 0,
            "timing": "signal at close of news session T, entry open T+1, exit open T+1+h; abnormal vs SPY and vs equal-weight news-covered peers",
            "returns": summ,
            "sample_events": json.loads(car.head(15).to_json(orient="records")) if not car.empty else [],
        },
        "decision": (
            "News history covers only 2026-08..2026-12 (no overlap with Dev 2022-2023 and ~4 months of the 2024-2026 "
            "retrospective window), so no news arm is trained or backtested. Re-run once >= 2 years of PIT news exist."
        ),
        "label": "retrospective (snapshot backfilled from vendor APIs; published_at taken as availability)",
    }


def _placebo(events: pd.DataFrame, px: dict[str, Any], peers: list[str], sessions: pd.DatetimeIndex, n_draws: int = 5) -> dict[str, Any]:
    """Same securities, random sessions inside the event window, excluding +-10 sessions around real events."""
    if events.empty:
        return {"n": 0}
    rng = np.random.default_rng(20261218)
    o = px["adj_open"]
    lo, hi = pd.Timestamp(events["available_trade_date"].min()), pd.Timestamp(events["available_trade_date"].max())
    days = o.index[(o.index >= lo) & (o.index <= hi)]
    rows = []
    for r in events.itertuples(index=False):
        ev_pos = o.index.searchsorted(pd.Timestamp(r.available_trade_date))
        allowed = [d for d in days if abs(o.index.get_loc(d) - ev_pos) > 10]
        if not allowed:
            continue
        for d in rng.choice(np.array(allowed, dtype="datetime64[ns]"), size=min(n_draws, len(allowed)), replace=False):
            rows.append({"news_id": f"{r.news_id}_p", "security_id": r.security_id, "available_trade_date": pd.Timestamp(d)})
    pl = pd.DataFrame(rows)
    car = ne.event_returns(pl, o, px["adj_close"], px["spy_open"], px["spy_close"], horizons=(5,), peers=peers)
    return ne.summarize_car(car["car_peer_5d"], car["event_session"]) if not car.empty else {"n": 0}


def _price_wide(panel: PITWidePanel) -> dict[str, Any]:
    from pit_data.store import PITDataStore

    store = PITDataStore()
    px = store.catalog.query_df(
        """SELECT security_id, CAST(trade_date AS DATE) AS d, adj_open, adj_close FROM prices_daily
           WHERE CAST(trade_date AS DATE) >= DATE '2026-06-01'"""
    )
    px["d"] = pd.to_datetime(px["d"])
    o = px.pivot_table(index="d", columns="security_id", values="adj_open").sort_index()
    c = px.pivot_table(index="d", columns="security_id", values="adj_close").reindex(o.index)
    spy = store.resolve_security("SPY")
    spy_sid = str(spy["security_id"].iloc[0]) if not spy.empty else "SEC_SPY"
    return {"adj_open": o, "adj_close": c, "spy_open": o[spy_sid], "spy_close": c[spy_sid]}


# ------------------------------------------------------------------------------------------ main
def run(skip_news: bool = False) -> dict[str, Any]:
    t0 = time.time()
    registry = FactorRegistry()
    end_date = "2026-12-17"
    panel = build_pit_panel(UNIVERSE_ID, end_date=end_date, market_cap_version="v1")
    log.info("Panel %s: %s..%s, %d securities", panel.snapshot_id, panel.dates[0].date(), panel.dates[-1].date(), len(panel.securities))

    z = load_base32_z(panel, registry)
    ev_mats, earn_info = build_earnings_stage(panel)
    for fid in ev.FEATURE_IDS:
        z[fid] = dsl.cs_standardize_active(ev_mats[fid], panel.active_mask).to_numpy(dtype=np.float32)
    feat_ic = feature_ic_table(panel, z, list(ev.FEATURE_IDS))

    params = _ridge_params()
    preds = train_arms(panel, z, params)
    arms = export_signals(panel, registry, preds)
    diag = signal_diagnostics(panel, preds)
    repro = phase4_reproduction_check(preds, panel)
    del z
    gc.collect()

    news = {"skipped": True} if skip_news else news_stage(panel, earn_info.get("versions_path"))
    manifest = {
        "generated_at": _now_iso(),
        "runtime_s": round(time.time() - t0, 1),
        "llm_budget_spent_cny": 0.0,
        "label": "retrospective validation (2022-2026 data were already seen in Phases 1-4)",
        "protocol": {
            "universe": UNIVERSE_ID,
            "lakehouse_snapshot_id": panel.snapshot_id,
            "panel_date_range": [str(panel.dates[0].date()), str(panel.dates[-1].date())],
            "model": "Ridge (Phase 4 Dev-selected alpha; alpha scales with n_features/32 as in Phase 4)",
            "ridge_params": params,
            "walk_forward": "expanding annual refit from 2011-01-03, 5-trading-day purge before each eval year 2022..2026",
            "target": "5-day execution return T+1 open -> T+6 open, daily demeaned and 1/99% winsorized",
            "same_sample_rule": "both arms predict exactly the same (date, security) cells",
            "dev_window": list(DEV_WINDOW),
            "retro_window": list(RETRO_WINDOW),
        },
        "earnings": earn_info,
        "earnings_feature_ic": feat_ic,
        "arms": arms,
        "signal_diagnostics": diag,
        "phase4_reproduction": repro,
        "news": news,
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
    log.info("Phase 5 training manifest -> %s (%.1fs)", MANIFEST_PATH, manifest["runtime_s"])
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="AlphaPulse Phase 5 earnings/news event study (signals + diagnostics)")
    ap.add_argument("--skip-news", action="store_true")
    args = ap.parse_args()
    m = run(skip_news=args.skip_news)
    d = m["signal_diagnostics"]
    for w in ("dev_2022_2023", "retro_2024_2026"):
        b, e = d["by_arm"]["base32"][w], d["by_arm"]["base32_earnings"][w]
        print(f"{w}: IC base32={b['rank_ic_mean']:.4f} +earn={e['rank_ic_mean']:.4f} | paired {d['paired_ic'][w]}")


if __name__ == "__main__":
    main()
