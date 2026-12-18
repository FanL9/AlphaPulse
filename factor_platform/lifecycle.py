"""Factor Lifecycle Management, Continuous Health Monitoring, and Independent Forward Shadow Ledger.

State Machine:
    Candidate -> Evaluating -> Validated -> Monitoring -> Degraded -> Retired

Guarantees:
- Never deletes failed, degraded, or retired factors; permanently records full audit trail
  in `factor_lifecycle_events.parquet`.
- Continuously monitors rolling IC decay, turnover anomalies, correlation drift, and
  regime-specific breakdowns.
- Independent forward validation (`> 2026-12-14`) logs daily frozen factor signals into
  `forward_shadow_log.parquet` WITHOUT ever auto-replacing the production serving model.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.evaluator import FactorEvaluationEngine, newey_west_mean_test, row_spearman
from factor_platform.pit_panel import PITWidePanel
from factor_platform.registry import FactorRegistry, utc_now_iso

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "Candidate": {"Evaluating", "Retired"},
    "Evaluating": {"Validated", "Retired", "Candidate"},
    "Validated": {"Monitoring", "Degraded", "Retired"},
    "Monitoring": {"Degraded", "Retired", "Validated"},
    "Degraded": {"Monitoring", "Retired"},
    "Retired": {"Candidate"},  # explicit manual re-open only
}


class FactorLifecycleManager:
    """Monitors factor health across rolling windows and manages deterministic state transitions."""

    def __init__(self, registry: FactorRegistry):
        self.registry = registry

    def transition(
        self,
        factor_id: str,
        to_state: str,
        *,
        version: str = "1.0",
        trigger_type: str = "health_monitor",
        reason: str = "",
        health_metrics: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        cur = self.registry.get_factor(factor_id, version=version)
        if cur is None:
            raise KeyError(f"Factor '{factor_id}' v{version} not found")
        from_state = str(cur.get("lifecycle_state", "Candidate"))
        if from_state == to_state:
            return {"factor_id": factor_id, "from_state": from_state, "to_state": to_state, "noop": True}
        if not force and to_state not in ALLOWED_TRANSITIONS.get(from_state, set()):
            raise ValueError(f"Invalid transition {from_state} -> {to_state} for {factor_id}")
        return self.registry.update_lifecycle_state(
            factor_id,
            to_state,
            version=version,
            trigger_type=trigger_type,
            reason=reason,
            health_metrics=health_metrics,
        )

    def diagnose_factor_health(
        self,
        factor_id: str,
        raw_mat: pd.DataFrame,
        panel: PITWidePanel,
        peer_mats: dict[str, pd.DataFrame] | None = None,
        horizon: int = C.DEFAULT_HORIZON,
    ) -> dict[str, Any]:
        """Compute rolling IC decay, turnover drift, correlation drift, and regime failure diagnostics."""
        am = panel.active_mask
        z_df = dsl.cs_standardize_active(raw_mat.reindex(index=panel.dates, columns=panel.securities), am)
        z_arr = z_df.to_numpy(dtype=np.float64)
        ret_arr = panel.fwd_ret_exec[horizon].to_numpy(dtype=np.float64)

        # Baseline window: 2011-2021 (inner); Recent monitoring window: last 252 trading days
        inner_m = (panel.dates >= pd.Timestamp(C.INNER_MINING_START)) & (panel.dates <= pd.Timestamp(C.INNER_MINING_END))
        ic_all = row_spearman(z_arr, ret_arr)
        ic_base = ic_all[inner_m]
        ic_base = ic_base[np.isfinite(ic_base)]
        base_mean = float(ic_base.mean()) if len(ic_base) else 0.0
        sign = 1.0 if base_mean >= 0 else -1.0

        ic_aligned = ic_all * sign
        recent_252 = ic_aligned[-252:]
        recent_252_v = recent_252[np.isfinite(recent_252)]
        recent_504 = ic_aligned[-504:]
        recent_504_v = recent_504[np.isfinite(recent_504)]

        base_abs = abs(base_mean)
        rec_252_mean = float(recent_252_v.mean()) if len(recent_252_v) else 0.0
        rec_504_mean = float(recent_504_v.mean()) if len(recent_504_v) else 0.0
        nw_t_504, nw_p_504, _ = newey_west_mean_test(recent_504, maxlags=max(horizon, 5))

        # Rolling IC decay ratio
        decay_ratio = (rec_252_mean / base_abs) if base_abs > 1e-4 else 1.0

        # Turnover anomaly: compare recent 60d vs baseline lag-1 autocorrelation (1 - autocorr proxy)
        ac_base = row_spearman(z_arr[inner_m][1::5], z_arr[inner_m][:-1:5])
        ac_rec = row_spearman(z_arr[-120:][1::2], z_arr[-120:][:-1:2])
        to_base = float(1.0 - np.nanmean(ac_base)) if np.isfinite(ac_base).any() else 0.5
        to_rec = float(1.0 - np.nanmean(ac_rec)) if np.isfinite(ac_rec).any() else 0.5
        turnover_spike_ratio = to_rec / max(to_base, 0.05)

        # Correlation drift vs peer monitoring factors (recent 252d vs inner baseline)
        max_corr_base, max_corr_recent, drift_peer = 0.0, 0.0, ""
        if peer_mats:
            for pid, pmat in peer_mats.items():
                if pid == factor_id:
                    continue
                pz = dsl.cs_standardize_active(pmat.reindex(index=panel.dates, columns=panel.securities), am).to_numpy(dtype=np.float64)
                cb = row_spearman(z_arr[inner_m][::10], pz[inner_m][::10])
                cr = row_spearman(z_arr[-252:][::5], pz[-252:][::5])
                vb = abs(float(np.nanmean(cb))) if np.isfinite(cb).any() else 0.0
                vr = abs(float(np.nanmean(cr))) if np.isfinite(cr).any() else 0.0
                if vr > max_corr_recent:
                    max_corr_recent = vr
                    max_corr_base = vb
                    drift_peer = pid

        # Regime failure check over recent 504d
        hv = panel.regime_high_vol.to_numpy(dtype=bool)[-504:]
        br = panel.regime_bear.to_numpy(dtype=bool)[-504:]
        hv_ic = float(np.nanmean(recent_504[hv])) if hv.any() and np.isfinite(recent_504[hv]).any() else 0.0
        bear_ic = float(np.nanmean(recent_504[br])) if br.any() and np.isfinite(recent_504[br]).any() else 0.0

        alerts: list[str] = []
        recommended_state = "Monitoring"
        if base_abs >= 0.005 and rec_504_mean < -0.002 and nw_p_504 > 0.15:
            alerts.append(f"Persistent IC sign reversal over 504d ({rec_504_mean:+.4f} vs baseline {base_abs:+.4f})")
            recommended_state = "Retired"
        elif base_abs >= 0.005 and decay_ratio < 0.40:
            alerts.append(f"Rolling 252d IC decayed >60% ({rec_252_mean:+.4f} vs baseline {base_abs:+.4f})")
            recommended_state = "Degraded"

        if turnover_spike_ratio > 1.50 and to_rec > 0.25:
            alerts.append(f"Turnover proxy spiked {turnover_spike_ratio:.2f}x ({to_rec:.3f} vs baseline {to_base:.3f})")
            if recommended_state == "Monitoring":
                recommended_state = "Degraded"

        if max_corr_recent > 0.75 and (max_corr_recent - max_corr_base) > 0.15:
            alerts.append(f"Correlation drift vs '{drift_peer}': {max_corr_base:.2f} -> {max_corr_recent:.2f}")
            if recommended_state == "Monitoring":
                recommended_state = "Degraded"

        if hv_ic < -0.008 or bear_ic < -0.008:
            alerts.append(f"Stress-regime weakness (high_vol IC={hv_ic:+.4f}, bear IC={bear_ic:+.4f})")

        health_status = "CRITICAL" if recommended_state == "Retired" else ("WARN" if alerts else "HEALTHY")
        return {
            "factor_id": factor_id,
            "health_status": health_status,
            "recommended_state": recommended_state,
            "baseline_abs_ic": round(base_abs, 5),
            "recent_252d_ic": round(rec_252_mean, 5),
            "recent_504d_ic": round(rec_504_mean, 5),
            "recent_504d_nw_p": round(nw_p_504, 5),
            "ic_decay_ratio": round(decay_ratio, 3),
            "turnover_spike_ratio": round(turnover_spike_ratio, 3),
            "max_corr_recent": round(max_corr_recent, 4),
            "corr_drift_peer": drift_peer,
            "high_vol_recent_ic": round(hv_ic, 5),
            "bear_recent_ic": round(bear_ic, 5),
            "alerts": alerts,
            "checked_at": utc_now_iso(),
        }

    def run_health_audit(
        self,
        panel: PITWidePanel,
        factor_mats: dict[str, pd.DataFrame],
        apply_transitions: bool = False,
    ) -> dict[str, Any]:
        """Run full health audit across factors, generating a queryable health report."""
        reports = []
        transitions = []
        for fid, mat in factor_mats.items():
            diag = self.diagnose_factor_health(fid, mat, panel, peer_mats=factor_mats)
            meta = self.registry.get_factor(fid)
            cur_state = str(meta["lifecycle_state"]) if meta else "Candidate"
            diag["current_state"] = cur_state
            reports.append(diag)
            if apply_transitions and meta is not None and cur_state in ("Validated", "Monitoring", "Degraded"):
                rec = diag["recommended_state"]
                if rec != cur_state and rec in ALLOWED_TRANSITIONS.get(cur_state, set()):
                    evt = self.transition(
                        fid,
                        rec,
                        trigger_type="health_monitor",
                        reason="; ".join(diag["alerts"]) or "Automated health check",
                        health_metrics=diag,
                    )
                    transitions.append(evt)

        summary = {
            "universe_id": panel.universe_id,
            "snapshot_id": panel.snapshot_id,
            "checked_at": utc_now_iso(),
            "total_checked": len(reports),
            "healthy": sum(r["health_status"] == "HEALTHY" for r in reports),
            "warn": sum(r["health_status"] == "WARN" for r in reports),
            "critical": sum(r["health_status"] == "CRITICAL" for r in reports),
            "transitions_applied": len(transitions),
            "factors": reports,
        }
        out_path = self.registry.reports_dir / f"health_report_{panel.universe_id}.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    def log_forward_shadow_snapshot(
        self,
        factor_id: str,
        raw_mat: pd.DataFrame,
        panel: PITWidePanel,
        top_k: int = C.CONTROL_TOP_K,
        version: str = "1.0",
    ) -> dict[str, Any]:
        """Log frozen signal snapshot for post-freeze `independent_forward_validation` (never touches prod model)."""
        am = panel.active_mask
        z = dsl.cs_standardize_active(raw_mat.reindex(index=panel.dates, columns=panel.securities), am)
        last_dt = panel.dates[-1]
        row = z.iloc[-1].dropna()
        top_sids = list(row.sort_values(ascending=False).head(top_k).index)
        top_tickers = [panel.security_to_ticker.get(s, s) for s in top_sids]
        checksum = hashlib.sha256(
            "|".join(f"{s}:{row[s]:.5f}" for s in sorted(row.index)).encode("utf-8")
        ).hexdigest()[:16]
        split_tag = (
            "independent_forward_validation"
            if last_dt >= pd.Timestamp(C.INDEPENDENT_FORWARD_START)
            else "retrospective_validation_2024_2026"
        )
        rec = {
            "log_date": last_dt.strftime("%Y-%m-%d"),
            "universe_id": panel.universe_id,
            "factor_id": factor_id,
            "version": version,
            "split_tag": split_tag,
            "signal_checksum": checksum,
            "n_active": int(len(row)),
            "topk_tickers_json": json.dumps(top_tickers),
            "realized_5d_ic": float("nan"),
            "realized_5d_topk_excess": float("nan"),
            "logged_at": utc_now_iso(),
        }
        self.registry.upsert_rows(
            "forward_shadow_log",
            [rec],
            key_cols=["log_date", "universe_id", "factor_id", "version"],
        )
        return rec
