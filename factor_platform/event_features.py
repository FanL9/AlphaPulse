"""Phase 5: Point-in-Time earnings event features built from SEC XBRL (`fundamentals_pit`).

Pre-registered feature set (frozen before any backtest was run; see `EARNINGS_FEATURE_SPEC`):

  ev_earn_sue        Seasonal-random-walk standardized unexpected earnings:
                     (NI_q - NI_{q-4}) / std(NI_k - NI_{k-4}) over the previous 4..8 quarters.
                     This is "earnings YoY change" scaled by the firm's own history. It is NOT an
                     analyst-consensus surprise.
  ev_rev_accel       Revenue growth acceleration: g_q - g_{q-1}, with g_k = Rev_k / Rev_{k-4} - 1.
  ev_cfo_yoy         Operating cash-flow YoY change scaled by total assets:
                     (CFO_q - CFO_{q-4}) / Assets (latest balance sheet at or before quarter end).
  ev_earn_sue_fresh  ev_earn_sue * exp(-age / 21), age = NYSE trading days since the quarter's first
                     disclosure. Captures the post-announcement window only.

Timing rules (zero look-ahead):
  * Every XBRL fact carries `available_trade_date`, derived in Phase 2 from the SEC acceptance timestamp
    through `pit_data.calendar.classify_disclosure` (after-hours / weekend / holiday -> next NYSE session).
    `audit_disclosure_timing` re-derives it from `filings_pit.acceptance_datetime_utc` and reports mismatches.
  * Features are recomputed on every "knowledge date" (every date on which a relevant fact or revision
    became available) using ONLY the latest version of each fact with `avail <= knowledge date`. The
    original filing and each later restatement therefore produce separate, timestamped feature versions
    (`build_earnings_feature_versions`), and a restatement never changes any value before its own date.
  * Quarterly flows come from direct ~90-day facts or from fiscal-YTD differencing (Q2 = H1 - Q1, ...,
    Q4 = FY - 9M); a derived quarter is only known once both of its inputs are known.

Earnings surprise vs consensus is computed only by `consensus_surprise`, which refuses any consensus
estimate that was not available strictly before the announcement. No consensus source exists in the
Lakehouse today, so the study reports `consensus_available = False` and does not build that feature.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

EVENT_CONCEPTS: tuple[str, ...] = ("net_income", "revenue", "cfo", "assets")
FLOW_EVENT_CONCEPTS: tuple[str, ...] = ("net_income", "revenue", "cfo")
FEATURE_IDS: tuple[str, ...] = ("ev_earn_sue", "ev_rev_accel", "ev_cfo_yoy", "ev_earn_sue_fresh")

SUE_MIN_HISTORY = 4
SUE_MAX_HISTORY = 8
FRESH_HALF_LIFE_DAYS = 21.0
MAX_EVENT_AGE_DAYS = 126  # a quarter's features expire ~6 months after first disclosure
SUE_CLIP = 10.0
REV_ACCEL_CLIP = 1.0
CFO_YOY_CLIP = 0.5

EARNINGS_FEATURE_SPEC: dict[str, Any] = {
    "version": "phase5_earnings_v1",
    "features": {
        "ev_earn_sue": "(NI_q - NI_{q-4}) / std(NI_k - NI_{k-4}, previous 4..8 quarters), clipped to +-10",
        "ev_rev_accel": "(Rev_q/Rev_{q-4} - 1) - (Rev_{q-1}/Rev_{q-5} - 1), lagged revenue > 0, clipped to +-1",
        "ev_cfo_yoy": "(CFO_q - CFO_{q-4}) / Assets_latest, clipped to +-0.5",
        "ev_earn_sue_fresh": "ev_earn_sue * exp(-age/21), age = NYSE trading days since first disclosure of quarter q",
    },
    "quarter_derivation": "direct 75-108 day facts, else fiscal-YTD differencing within the same period_start",
    "lag4_window_days": [345, 385],
    "prev_quarter_window_days": [75, 108],
    "max_event_age_trading_days": MAX_EVENT_AGE_DAYS,
    "pit_rule": "latest version with available_trade_date <= knowledge date; restatements create new versions",
    "consensus_surprise": "not built: no point-in-time consensus estimates in the Lakehouse",
}


def feature_spec_sha256() -> str:
    return hashlib.sha256(json.dumps(EARNINGS_FEATURE_SPEC, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------- inputs
def sec_acceptance_sessions(filings_df: pd.DataFrame) -> pd.Series:
    """Earliest NYSE session per accession, re-derived from the SEC acceptance timestamp."""
    from pit_data.calendar import classify_disclosure

    fl = filings_df.dropna(subset=["acceptance_datetime_utc"]).drop_duplicates("accession_number")
    days = [classify_disclosure(ts)[2] for ts in fl["acceptance_datetime_utc"]]
    return pd.Series(pd.to_datetime(days).normalize(), index=fl["accession_number"].astype(str).to_numpy())


def prepare_fact_rows(
    fund_df: pd.DataFrame,
    securities: list[str] | None = None,
    acceptance_sessions: pd.Series | None = None,
) -> pd.DataFrame:
    """Normalize raw `fundamentals_pit` rows to the columns the event builder needs.

    With `acceptance_sessions` (from `sec_acceptance_sessions`), a fact's availability becomes the LATER of
    the stored `available_trade_date` and the session re-derived from the SEC acceptance timestamp, so a
    data-entry inconsistency can only delay a fact, never make it visible early.
    """
    f = fund_df[fund_df["concept"].isin(EVENT_CONCEPTS)].copy()
    if securities is not None:
        f = f[f["security_id"].isin(set(securities))]
    f["avail"] = pd.to_datetime(f["available_trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["avail_delayed"] = False
    if acceptance_sessions is not None and "accession_number" in f.columns:
        acc_day = pd.to_datetime(f["accession_number"].astype(str).map(acceptance_sessions))
        later = acc_day > f["avail"]
        f.loc[later, "avail"] = acc_day[later]
        f["avail_delayed"] = later.fillna(False).astype(bool)
    f["p_end"] = pd.to_datetime(f["period_end"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["p_start"] = pd.to_datetime(f["period_start"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["val"] = pd.to_numeric(f["value"], errors="coerce")
    if "revision_seq" not in f.columns:
        f["revision_seq"] = 1
    if "accession_number" not in f.columns:
        f["accession_number"] = ""
    if "form" not in f.columns:
        f["form"] = ""
    f = f.dropna(subset=["security_id", "avail", "p_end", "val"])
    flow = f["concept"].isin(FLOW_EVENT_CONCEPTS)
    f["dur"] = (f["p_end"] - f["p_start"]).dt.days
    f = f[~flow | (f["p_start"].notna() & f["dur"].between(75, 385))]
    cols = ["security_id", "concept", "p_start", "p_end", "dur", "val", "avail", "revision_seq", "accession_number", "form", "avail_delayed"]
    return f[cols].sort_values(["security_id", "avail", "revision_seq"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------ quarter algebra
HISTORY_WINDOW_DAYS = 365 * 5  # enough for 8 prior YoY differences plus their own lag-4 quarters


def latest_versions(rows: pd.DataFrame, knowledge_date: pd.Timestamp, presorted: bool = False) -> pd.DataFrame:
    """Latest known version of every `(concept, period_start, period_end)` fact as of `knowledge_date`."""
    sub = rows[rows["avail"] <= knowledge_date]
    if sub.empty:
        return sub
    if not presorted:
        sub = sub.sort_values(["avail", "revision_seq"], kind="mergesort")
    return sub.drop_duplicates(["concept", "p_start", "p_end"], keep="last")


_DAY = np.timedelta64(1, "D")


def _derive_q_np(p_start: np.ndarray, p_end: np.ndarray, dur: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numpy core of `derive_quarters`. Dates are int64 day numbers; returns sorted `(p_end_days, values)`."""
    out: dict[int, float] = {}
    direct = (dur >= 75) & (dur <= 108)
    for pe, v in zip(p_end[direct], val[direct]):
        out[int(pe)] = float(v)
    if len(p_end) > 1:
        order = np.lexsort((p_end, p_start))
        ps, pe, du, vv = p_start[order], p_end[order], dur[order], val[order]
        for k in range(1, len(ps)):
            if ps[k] != ps[k - 1] or du[k] < 160:
                continue
            gap = pe[k] - pe[k - 1]
            if 75 <= gap <= 108 and int(pe[k]) not in out:
                out[int(pe[k])] = float(vv[k] - vv[k - 1])
    if not out:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    keys = np.array(sorted(out), dtype=np.int64)
    vals = np.array([out[k] for k in keys], dtype=np.float64)
    # Collapse near-duplicate period ends (52/53-week fiscal calendars), keeping the later one
    keep = np.ones(len(keys), dtype=bool)
    keep[:-1] = np.diff(keys) >= 30
    return keys[keep], vals[keep]


def _days(x: pd.Series) -> np.ndarray:
    return (x.to_numpy(dtype="datetime64[ns]").astype("datetime64[D]")).astype(np.int64)


def derive_quarters(flow_rows: pd.DataFrame) -> pd.DataFrame:
    """Single-quarter values `(p_end, val)` for ONE flow concept from latest-version facts.

    Direct ~90-day facts win; otherwise Q_k = YTD_k - YTD_{k-1} inside the same fiscal-year `p_start`.
    """
    if flow_rows.empty:
        return pd.DataFrame(columns=["p_end", "val"])
    keys, vals = _derive_q_np(
        _days(flow_rows["p_start"]), _days(flow_rows["p_end"]), flow_rows["dur"].to_numpy(dtype=np.int64),
        flow_rows["val"].to_numpy(dtype=np.float64),
    )
    return pd.DataFrame({"p_end": pd.to_datetime(keys.astype("datetime64[D]")), "val": vals})


def _lookup_np(keys: np.ndarray, vals: np.ndarray, p_end: int, lo_days: int, hi_days: int) -> float:
    d = p_end - keys
    m = np.flatnonzero((d >= lo_days) & (d <= hi_days))
    return float(vals[m[-1]]) if len(m) else float("nan")


def _quarters_by_concept(latest: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    conc = latest["concept"].to_numpy()
    ps, pe = _days(latest["p_start"]), _days(latest["p_end"])
    du = latest["dur"].fillna(0).to_numpy(dtype=np.int64)
    vv = latest["val"].to_numpy(dtype=np.float64)
    for c in FLOW_EVENT_CONCEPTS:
        m = conc == c
        out[c] = _derive_q_np(ps[m], pe[m], du[m], vv[m]) if m.any() else (np.empty(0, np.int64), np.empty(0))
    m = conc == "assets"
    out["assets"] = (pe[m], vv[m]) if m.any() else (np.empty(0, np.int64), np.empty(0))
    return out


def _features_from_quarters(qs: dict[str, tuple[np.ndarray, np.ndarray]], q_end: int) -> dict[str, float]:
    res = {"ev_earn_sue": np.nan, "ev_rev_accel": np.nan, "ev_cfo_yoy": np.nan}

    k_ni, v_ni = qs["net_income"]
    if len(k_ni) and (k_ni == q_end).any():
        sel = k_ni <= q_end
        hk, hv = k_ni[sel], v_ni[sel]
        diffs: list[tuple[int, float]] = []
        for pe, v in zip(hk, hv):
            lag = _lookup_np(hk, hv, int(pe), 345, 385)
            if np.isfinite(lag):
                diffs.append((int(pe), float(v) - lag))
        if diffs and diffs[-1][0] == q_end:
            prior = np.array([d for _, d in diffs[:-1]][-SUE_MAX_HISTORY:], dtype=np.float64)
            if len(prior) >= SUE_MIN_HISTORY:
                sd = float(np.std(prior, ddof=1))
                if sd > 1e-9:
                    res["ev_earn_sue"] = float(np.clip(diffs[-1][1] / sd, -SUE_CLIP, SUE_CLIP))

    k_rv, v_rv = qs["revenue"]
    if len(k_rv) and (k_rv == q_end).any():
        r_q = float(v_rv[k_rv == q_end][-1])
        r_q4 = _lookup_np(k_rv, v_rv, q_end, 345, 385)
        prev = np.flatnonzero(((q_end - k_rv) >= 75) & ((q_end - k_rv) <= 108))
        if np.isfinite(r_q4) and r_q4 > 0 and len(prev):
            pe_prev, r_p = int(k_rv[prev[-1]]), float(v_rv[prev[-1]])
            r_p4 = _lookup_np(k_rv, v_rv, pe_prev, 345, 385)
            if np.isfinite(r_p4) and r_p4 > 0:
                accel = (r_q / r_q4 - 1.0) - (r_p / r_p4 - 1.0)
                res["ev_rev_accel"] = float(np.clip(accel, -REV_ACCEL_CLIP, REV_ACCEL_CLIP))

    k_cf, v_cf = qs["cfo"]
    if len(k_cf) and (k_cf == q_end).any():
        c_q = float(v_cf[k_cf == q_end][-1])
        c_q4 = _lookup_np(k_cf, v_cf, q_end, 345, 385)
        k_as, v_as = qs["assets"]
        ok = k_as <= q_end
        if np.isfinite(c_q4) and ok.any():
            a = float(v_as[ok][np.argmax(k_as[ok])])
            if a > 0:
                res["ev_cfo_yoy"] = float(np.clip((c_q - c_q4) / a, -CFO_YOY_CLIP, CFO_YOY_CLIP))
    return res


def compute_quarter_features(latest: pd.DataFrame, q_end: pd.Timestamp) -> dict[str, float]:
    """Earnings / revenue / CFO features for quarter `q_end` from one latest-version fact set."""
    q_day = int(np.datetime64(pd.Timestamp(q_end).normalize(), "D").astype(np.int64))
    return _features_from_quarters(_quarters_by_concept(latest), q_day)


# ------------------------------------------------------------------------------- versioned features
def _security_feature_versions(sid: str, rows: pd.DataFrame, min_date: pd.Timestamp | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    flows = rows[rows["concept"].isin(("net_income", "revenue"))]
    if flows.empty:
        return out
    # First disclosure of each quarter end = earliest filing that reported any NI/revenue fact ending there
    fd = flows.sort_values(["avail", "revision_seq"], kind="mergesort").drop_duplicates("p_end", keep="first")
    fd_pe, fd_av = _days(fd["p_end"]), _days(fd["avail"])
    fd_acc, fd_form = fd["accession_number"].astype(str).to_numpy(), fd["form"].astype(str).to_numpy()

    knowledge_dates = np.sort(rows["avail"].unique())
    if min_date is not None:
        earlier = knowledge_dates[knowledge_dates < np.datetime64(min_date)]
        later = knowledge_dates[knowledge_dates >= np.datetime64(min_date)]
        knowledge_dates = np.concatenate([earlier[-1:], later])
    rows = rows.sort_values(["avail", "revision_seq"], kind="mergesort").reset_index(drop=True)
    p_end_d, avail_d = _days(rows["p_end"]), _days(rows["avail"])
    prev_key: tuple | None = None
    for kd in knowledge_dates:
        kd = pd.Timestamp(kd)
        kd_d = int(np.datetime64(kd, "D").astype(np.int64))
        window = rows[(avail_d <= kd_d) & (p_end_d >= kd_d - HISTORY_WINDOW_DAYS)]
        latest = window.drop_duplicates(["concept", "p_start", "p_end"], keep="last")
        qs = _quarters_by_concept(latest)
        ends = [int(qs[c][0].max()) for c in ("net_income", "revenue") if len(qs[c][0])]
        if not ends:
            continue
        q_end = max(ends)
        feats = _features_from_quarters(qs, q_end)
        # Event identity: first disclosure of a NI/revenue fact ending within 30 days of q_end
        near = np.flatnonzero(np.abs(fd_pe - q_end) <= 30)
        if not len(near):
            continue
        i_ev = near[np.argmin(fd_av[near])]
        event_d = int(fd_av[i_ev])
        key = (q_end, event_d, *[None if not np.isfinite(feats[k]) else round(feats[k], 10) for k in sorted(feats)])
        if key == prev_key:
            continue
        prev_key = key
        source_acc = sorted(set(rows.loc[avail_d == kd_d, "accession_number"].astype(str)))
        out.append(
            {
                "security_id": sid,
                "knowledge_date": kd,
                "quarter_end": pd.Timestamp(np.datetime64(q_end, "D")),
                "event_date": pd.Timestamp(np.datetime64(event_d, "D")),
                "first_accession": str(fd_acc[i_ev]),
                "first_form": str(fd_form[i_ev]),
                "is_revision": bool(kd_d > event_d),
                "source_accessions": ",".join(source_acc[:6]),
                **feats,
            }
        )
    return out


def build_earnings_feature_versions(
    facts: pd.DataFrame,
    min_date: str | pd.Timestamp | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Bi-temporal earnings feature versions, one row per `(security_id, knowledge_date)` change.

    `facts` must come from `prepare_fact_rows`. The original disclosure (`is_revision = False`) and every
    later revision that changed a feature value (`is_revision = True`) are all retained.
    """
    md = pd.Timestamp(min_date) if min_date is not None else None
    groups = [(sid, g) for sid, g in facts.groupby("security_id", sort=True)]
    if n_jobs and n_jobs > 1 and len(groups) > 8:
        from joblib import Parallel, delayed

        parts = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_security_feature_versions)(sid, g, md) for sid, g in groups)
    else:
        parts = [_security_feature_versions(sid, g, md) for sid, g in groups]
    rows = [r for p in parts for r in p]
    cols = [
        "security_id", "knowledge_date", "quarter_end", "event_date", "first_accession", "first_form",
        "is_revision", "source_accessions", "ev_earn_sue", "ev_rev_accel", "ev_cfo_yoy",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols].sort_values(["security_id", "knowledge_date"]).reset_index(drop=True)


def feature_versions_to_panel(
    versions: pd.DataFrame,
    dates: pd.DatetimeIndex,
    securities: list[str],
    max_age: int = MAX_EVENT_AGE_DAYS,
) -> dict[str, pd.DataFrame]:
    """Map feature versions onto a `(dates x securities)` panel strictly as-of each trading date."""
    n_t, n_s = len(dates), len(securities)
    sec_idx = {s: j for j, s in enumerate(securities)}
    mats = {k: np.full((n_t, n_s), np.nan, dtype=np.float64) for k in FEATURE_IDS}
    age_mat = np.full((n_t, n_s), np.nan, dtype=np.float64)
    if versions is None or versions.empty:
        return {k: pd.DataFrame(v, index=dates, columns=securities, dtype=np.float32) for k, v in mats.items()}
    dates_ns = dates.to_numpy(dtype="datetime64[ns]")
    pos = np.arange(n_t)
    for sid, g in versions.groupby("security_id", sort=False):
        j = sec_idx.get(sid)
        if j is None:
            continue
        g = g.sort_values("knowledge_date")
        k_pos = np.searchsorted(dates_ns, g["knowledge_date"].to_numpy(dtype="datetime64[ns]"), side="left")
        e_pos = np.searchsorted(dates_ns, g["event_date"].to_numpy(dtype="datetime64[ns]"), side="left")
        # Index of the version in force on each date (-1 = none yet)
        which = np.full(n_t, -1, dtype=np.int64)
        for i, kp in enumerate(k_pos):
            if kp < n_t:
                which[kp:] = i
        live = which >= 0
        if not live.any():
            continue
        w = which[live]
        age = pos[live] - e_pos[w]
        ok = age <= max_age
        rows_t = pos[live][ok]
        w = w[ok]
        age = age[ok]
        for k in ("ev_earn_sue", "ev_rev_accel", "ev_cfo_yoy"):
            mats[k][rows_t, j] = g[k].to_numpy(dtype=np.float64)[w]
        mats["ev_earn_sue_fresh"][rows_t, j] = mats["ev_earn_sue"][rows_t, j] * np.exp(-age / FRESH_HALF_LIFE_DAYS)
        age_mat[rows_t, j] = age
    out = {k: pd.DataFrame(v, index=dates, columns=securities, dtype=np.float32) for k, v in mats.items()}
    out["ev_age_days"] = pd.DataFrame(age_mat, index=dates, columns=securities, dtype=np.float32)
    return out


# ---------------------------------------------------------------------------------- timing / audits
def audit_disclosure_timing(fund_df: pd.DataFrame, filings_df: pd.DataFrame, sample: int | None = None) -> dict[str, Any]:
    """Re-derive each XBRL fact's earliest NYSE session from the SEC acceptance timestamp and compare."""
    from pit_data.calendar import classify_disclosure

    acc = fund_df[["accession_number", "available_trade_date", "published_at"]].drop_duplicates("accession_number")
    fl = filings_df[["accession_number", "acceptance_datetime_utc", "disclosure_session", "available_trade_date"]].drop_duplicates(
        "accession_number"
    )
    m = acc.merge(fl, on="accession_number", how="left", suffixes=("", "_filing"))
    has_acc = m["acceptance_datetime_utc"].notna()
    chk = m[has_acc]
    if sample is not None and len(chk) > sample:
        chk = chk.sample(sample, random_state=0)
    recomputed = [classify_disclosure(ts)[2].strftime("%Y-%m-%d") for ts in chk["acceptance_datetime_utc"]]
    match = (np.array(recomputed) == chk["available_trade_date"].astype(str).to_numpy())
    early = (pd.to_datetime(chk["available_trade_date"]).to_numpy() < pd.to_datetime(pd.Series(recomputed)).to_numpy())
    sessions = m.loc[has_acc, "disclosure_session"].value_counts().to_dict()
    no_acc = m[~has_acc]
    return {
        "n_accessions": int(len(m)),
        "n_with_sec_acceptance_timestamp": int(has_acc.sum()),
        "n_checked": int(len(chk)),
        "n_match_recomputed_nyse_session": int(match.sum()),
        "n_mismatch": int((~match).sum()),
        "n_stored_earlier_than_recomputed": int(early.sum()),
        "disclosure_sessions": {str(k): int(v) for k, v in sessions.items()},
        "n_without_acceptance_timestamp": int(len(no_acc)),
        "fallback_rule_without_timestamp": "filing date at 21:00 UTC (after the NYSE close) -> next session",
        "first_avail_without_timestamp": str(no_acc["available_trade_date"].min()) if len(no_acc) else None,
        "last_avail_without_timestamp": str(no_acc["available_trade_date"].max()) if len(no_acc) else None,
    }


def revision_summary(fund_df: pd.DataFrame, versions: pd.DataFrame) -> dict[str, Any]:
    f = fund_df[fund_df["concept"].isin(EVENT_CONCEPTS)]
    restated = f[f["is_restatement"].fillna(False).astype(bool)] if "is_restatement" in f.columns else f.iloc[0:0]
    return {
        "event_concept_facts": int(len(f)),
        "event_concept_restated_facts": int(len(restated)),
        "restated_by_concept": {str(k): int(v) for k, v in restated["concept"].value_counts().items()},
        "median_abs_revision_pct": float(np.nanmedian(np.abs(restated["revision_delta_pct"]))) if len(restated) else None,
        "restated_facts_note": (
            "Most restated comparatives arrive inside the next periodic filing, so they enter the NEW quarter's "
            "event from that filing's session; revision_versions counts stand-alone amendments that changed an "
            "already-disclosed quarter's features."
        ),
        "feature_versions": int(len(versions)),
        "original_disclosure_versions": int((~versions["is_revision"]).sum()) if len(versions) else 0,
        "revision_versions": int(versions["is_revision"].sum()) if len(versions) else 0,
        "securities_with_events": int(versions["security_id"].nunique()) if len(versions) else 0,
        "quarters_covered": int(versions[["security_id", "quarter_end"]].drop_duplicates().shape[0]) if len(versions) else 0,
    }


def consensus_surprise(
    actual: float,
    announcement_utc: pd.Timestamp,
    consensus: pd.DataFrame | None,
) -> float:
    """Actual minus the latest consensus estimate published STRICTLY before the announcement.

    `consensus` needs columns `available_from` (UTC) and `estimate`. Returns NaN when no estimate was
    available in time, so a surprise can never be computed from an estimate formed after the event.
    """
    if consensus is None or consensus.empty or not np.isfinite(actual):
        return float("nan")
    ts = pd.Timestamp(announcement_utc)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    av = pd.to_datetime(consensus["available_from"], utc=True)
    ok = consensus[av < ts]
    if ok.empty:
        return float("nan")
    est = float(ok.loc[pd.to_datetime(ok["available_from"], utc=True).idxmax(), "estimate"])
    return float(actual - est)
