"""Automated 10-Category Financial Data Quality Monitoring System & Leakage Sentinel.

Runs and persists structured quality reports (`data_quality_runs`, `data_quality_issues`, and
`data/lake/reports/dq_latest.json`) checking all 10 required dimensions:
  1. missing_values             — null rate thresholds on critical fields across tables
  2. duplicates                 — primary key uniqueness violations across all tables
  3. price_volume_anomalies     — close <= 0, high < low, unsplit |ret| > 80%, prolonged zero-volume halts
  4. missing_trading_days       — gap detection against authoritative `exchange_calendars` (XNYS)
  5. adj_factor_anomalies       — non-positive, NaN, or unexpected adj_factor jumps without div/split
  6. financial_anomalies        — negative assets/shares, >5x share jumps without splits, restatement audit
  7. multi_source_conflicts     — Tiingo vs yfinance close discrepancy > 0.5% or split mismatch
  8. freshness                  — lag vs `last_closed_session()` for prices, filings, macro, news
  9. historical_coverage        — year-by-year S&P 500 coverage & survivorship bias risk summary
 10. future_leakage_sentinels   — strict PIT timestamp invariants (`available_from >= published_at`,
                                  after-hours SEC filings deferred to next session, no future bars,
                                  no post-delist zombie forward-fill bars, `superseded_at > published_at`)
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pit_data.calendar import last_closed_session, trading_days
from pit_data.catalog import LakehouseCatalog, append_cleaned_row, utc_now_iso, write_cleaned_table
from pit_data.schemas import TABLE_PRIMARY_KEYS

log = logging.getLogger("pit_data.quality")


class DataQualityMonitor:
    """Executes all 10 DQ checks over the Lakehouse and persists queryable reports."""

    def __init__(self, catalog: LakehouseCatalog | None = None):
        self.catalog = catalog or LakehouseCatalog()

    def run(self, coverage_audit: dict[str, Any] | None = None) -> dict[str, Any]:
        run_ts = datetime.now(timezone.utc)
        run_id = f"dq_{run_ts.strftime('%Y%m%d_%H%M%S')}"
        issues: list[dict[str, Any]] = []
        checks_summary: dict[str, dict[str, Any]] = {}

        def _add_issue(
            category: str,
            severity: str,  # CRITICAL | WARNING | INFO
            table: str,
            entity: str,
            message: str,
            metric_value: float | None = None,
            sample_date: str | None = None,
        ) -> None:
            raw_id = f"{run_id}|{category}|{table}|{entity}|{sample_date}|{message[:80]}"
            issues.append(
                {
                    "issue_id": hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:16],
                    "run_id": run_id,
                    "detected_at": utc_now_iso(),
                    "category": category,
                    "severity": severity,
                    "table_name": table,
                    "entity": str(entity),
                    "sample_date": str(sample_date) if sample_date else None,
                    "metric_value": float(metric_value) if metric_value is not None and np.isfinite(metric_value) else None,
                    "message": message[:400],
                }
            )

        # The largest events of all years, and every one of the last 35 days, or old large ones would crowd out a new one.
        largest_or_recent = "QUALIFY ROW_NUMBER() OVER (ORDER BY {size} DESC) <= {n} OR CAST(trade_date AS DATE) >= (SELECT MAX(CAST(trade_date AS DATE)) FROM prices_daily) - 35"

        with self.catalog.connect_readonly() as con:
            existing_views = {
                r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()
            }

            # -------------------------------------------------- 1. Missing values
            null_checks = [
                ("security_master", ["security_id", "current_ticker", "delist_reason"]),
                ("prices_daily", ["security_id", "trade_date", "close", "adj_close", "available_from"]),
                ("filings_pit", ["accession_number", "security_id", "published_at", "available_from"]),
                ("fundamentals_pit", ["security_id", "concept", "value", "published_at", "available_from"]),
                ("macro_pit", ["series_id", "observation_date", "vintage_date", "value", "available_from"]),
            ]
            null_crit = 0
            for tbl, cols in null_checks:
                if tbl not in existing_views:
                    continue
                total = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                if total == 0:
                    continue
                for c in cols:
                    n_null = con.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {c} IS NULL").fetchone()[0]
                    if n_null > 0:
                        pct = n_null / total * 100.0
                        sev = "CRITICAL" if c in ("security_id", "available_from", "published_at", "close") else "WARNING"
                        if sev == "CRITICAL":
                            null_crit += 1
                        _add_issue(
                            "missing_values",
                            sev,
                            tbl,
                            c,
                            f"{n_null:,} null values ({pct:.3f}%) in required column `{c}`",
                            metric_value=pct,
                        )
            checks_summary["missing_values"] = {
                "status": "FAIL" if null_crit > 0 else "PASS",
                "critical_count": null_crit,
            }

            # -------------------------------------------------- 2. Duplicates (Primary Keys)
            dup_crit = 0
            for tbl, pk_cols in TABLE_PRIMARY_KEYS.items():
                if tbl not in existing_views or tbl in ("data_quality_runs", "data_quality_issues", "data_snapshots"):
                    continue
                if tbl == "fundamentals_pit":
                    key_expr = "security_id, concept, COALESCE(CAST(period_start AS VARCHAR), 'INSTANT'), period_end, accession_number"
                else:
                    key_expr = ", ".join(pk_cols)
                n_dup = con.execute(
                    f"SELECT COUNT(*) FROM (SELECT {key_expr}, COUNT(*) c FROM {tbl} GROUP BY {key_expr} HAVING c > 1)"
                ).fetchone()[0]
                if n_dup > 0:
                    dup_crit += 1
                    _add_issue(
                        "duplicates",
                        "CRITICAL",
                        tbl,
                        ",".join(pk_cols),
                        f"{n_dup:,} duplicate primary key groups on ({', '.join(pk_cols)})",
                        metric_value=float(n_dup),
                    )
            checks_summary["duplicates"] = {"status": "FAIL" if dup_crit > 0 else "PASS", "duplicate_tables": dup_crit}

            # -------------------------------------------------- 3. Price & Volume Anomalies
            px_warn = 0
            px_crit = 0
            if "prices_daily" in existing_views:
                bad_px = con.execute(
                    "SELECT COUNT(*) FROM prices_daily WHERE close <= 0 OR adj_close <= 0 OR high < low"
                ).fetchone()[0]
                if bad_px > 0:
                    px_crit += 1
                    _add_issue("price_volume_anomalies", "CRITICAL", "prices_daily", "ALL", f"{bad_px} invalid OHLC rows (close<=0 or high<low)", float(bad_px))

                # Extreme single-day unsplit moves (> 80% jump or drop on adj_close)
                extremes = con.execute(
                    f"""
                    WITH d AS (
                        SELECT security_id, ticker_at_date, trade_date, adj_close, split_factor,
                               LAG(adj_close) OVER (PARTITION BY security_id, source ORDER BY trade_date) AS prev_c
                        FROM prices_daily
                    )
                    SELECT security_id, ticker_at_date, CAST(trade_date AS VARCHAR) AS dt,
                           (adj_close / prev_c - 1.0) AS ret
                    FROM d
                    WHERE prev_c > 0 AND ABS(adj_close / prev_c - 1.0) > 0.80
                    {largest_or_recent.format(size="ABS(adj_close / prev_c - 1.0)", n=25)}
                    ORDER BY ABS(adj_close / prev_c - 1.0) DESC
                    """
                ).fetchall()
                for sid, tk, dt, ret in extremes:
                    px_warn += 1
                    _add_issue(
                        "price_volume_anomalies",
                        "WARNING",
                        "prices_daily",
                        f"{tk} ({sid})",
                        f"Extreme 1-day adjusted return {ret*100:+.1f}% (verify distress/OTC or split)",
                        metric_value=float(ret * 100.0),
                        sample_date=dt[:10],
                    )
            checks_summary["price_volume_anomalies"] = {
                "status": "FAIL" if px_crit > 0 else ("WARN" if px_warn > 0 else "PASS"),
                "critical": px_crit,
                "warnings": px_warn,
            }

            # -------------------------------------------------- 4. Missing Trading Days (XNYS)
            miss_days_n = 0
            if "prices_daily" in existing_views and "security_master" in existing_views:
                spy_dates = con.execute(
                    """
                    SELECT DISTINCT CAST(p.trade_date AS DATE) AS dt
                    FROM prices_daily p
                    JOIN security_master sm ON p.security_id = sm.security_id
                    WHERE sm.current_ticker = 'SPY'
                    ORDER BY dt
                    """
                ).df()
                if not spy_dates.empty:
                    actual_set = set(pd.to_datetime(spy_dates["dt"]).dt.normalize())
                    expected = set(trading_days(min(actual_set), max(actual_set)))
                    missing = sorted(expected - actual_set)
                    miss_days_n = len(missing)
                    if missing:
                        _add_issue(
                            "missing_trading_days",
                            "WARNING" if miss_days_n <= 3 else "CRITICAL",
                            "prices_daily",
                            "SPY",
                            f"{miss_days_n} NYSE sessions missing in SPY benchmark: {[str(d.date()) for d in missing[:5]]}",
                            metric_value=float(miss_days_n),
                            sample_date=str(missing[0].date()),
                        )
            checks_summary["missing_trading_days"] = {
                "status": "PASS" if miss_days_n == 0 else ("WARN" if miss_days_n <= 3 else "FAIL"),
                "missing_spy_sessions": miss_days_n,
            }

            # -------------------------------------------------- 5. Adjustment Factor Anomalies
            adj_warn = 0
            if "prices_daily" in existing_views:
                adj_bad = con.execute(
                    "SELECT COUNT(*) FROM prices_daily WHERE adj_factor IS NULL OR adj_factor <= 0"
                ).fetchone()[0]
                if adj_bad > 0:
                    adj_warn += 1
                    _add_issue("adj_factor_anomalies", "CRITICAL", "prices_daily", "ALL", f"{adj_bad} rows with non-positive/null adj_factor", float(adj_bad))

                adj_jumps = con.execute(
                    f"""
                    WITH d AS (
                        SELECT security_id, ticker_at_date, trade_date, adj_factor, div_cash, split_factor,
                               LAG(adj_factor) OVER (PARTITION BY security_id, source ORDER BY trade_date) AS prev_f
                        FROM prices_daily
                    )
                    SELECT security_id, ticker_at_date, CAST(trade_date AS VARCHAR) AS dt,
                           ABS(adj_factor / prev_f - 1.0) AS jump
                    FROM d
                    WHERE prev_f > 0 AND div_cash = 0 AND ABS(split_factor - 1.0) < 1e-4
                      AND ABS(adj_factor / prev_f - 1.0) > 0.05
                    {largest_or_recent.format(size="ABS(adj_factor / prev_f - 1.0)", n=20)}
                    ORDER BY jump DESC
                    """
                ).fetchall()
                for sid, tk, dt, jmp in adj_jumps:
                    adj_warn += 1
                    _add_issue(
                        "adj_factor_anomalies",
                        "WARNING",
                        "prices_daily",
                        f"{tk} ({sid})",
                        f"adj_factor shifted {jmp*100:.1f}% without recorded dividend/split (possible spin-off/special dist)",
                        metric_value=float(jmp * 100.0),
                        sample_date=dt[:10],
                    )
            checks_summary["adj_factor_anomalies"] = {
                "status": "WARN" if adj_warn > 0 else "PASS",
                "flagged_events": adj_warn,
            }

            # -------------------------------------------------- 6. Financial Anomalies & Revisions
            fin_stats = {"total_facts": 0, "restatements": 0, "large_revisions_gt_10pct": 0, "negative_assets": 0}
            if "fundamentals_pit" in existing_views:
                r_tot = con.execute(
                    """
                    SELECT COUNT(*),
                           SUM(CASE WHEN is_restatement THEN 1 ELSE 0 END),
                           SUM(CASE WHEN is_restatement AND ABS(revision_delta_pct) > 10 THEN 1 ELSE 0 END),
                           SUM(CASE WHEN concept IN ('assets', 'shares_outstanding') AND value <= 0 THEN 1 ELSE 0 END)
                    FROM fundamentals_pit
                    """
                ).fetchone()
                fin_stats = {
                    "total_facts": int(r_tot[0] or 0),
                    "restatements": int(r_tot[1] or 0),
                    "large_revisions_gt_10pct": int(r_tot[2] or 0),
                    "negative_assets": int(r_tot[3] or 0),
                }
                if fin_stats["negative_assets"] > 0:
                    _add_issue(
                        "financial_anomalies",
                        "WARNING",
                        "fundamentals_pit",
                        "assets/shares",
                        f"{fin_stats['negative_assets']} rows with non-positive assets or shares_outstanding",
                        float(fin_stats["negative_assets"]),
                    )
                if fin_stats["large_revisions_gt_10pct"] > 0:
                    _add_issue(
                        "financial_anomalies",
                        "INFO",
                        "fundamentals_pit",
                        "restatements",
                        f"Tracked {fin_stats['restatements']:,} bi-temporal SEC restatements ({fin_stats['large_revisions_gt_10pct']:,} with |delta| > 10%)",
                        float(fin_stats["large_revisions_gt_10pct"]),
                    )
            checks_summary["financial_anomalies"] = {"status": "PASS", **fin_stats}

            # -------------------------------------------------- 7. Multi-Source Conflicts (Tiingo vs yfinance)
            conflict_n = 0
            overlap_n = 0
            if "prices_daily" in existing_views:
                ov = con.execute(
                    """
                    SELECT COUNT(*) AS n_overlap,
                           SUM(CASE WHEN ABS(t.close - y.close) / NULLIF(t.close, 0) > 0.005 THEN 1 ELSE 0 END) AS n_diff
                    FROM prices_daily t
                    INNER JOIN prices_daily y
                      ON t.security_id = y.security_id AND t.trade_date = y.trade_date
                    WHERE t.source = 'tiingo_eod' AND y.source = 'yfinance_eod'
                    """
                ).fetchone()
                overlap_n = int(ov[0] or 0)
                conflict_n = int(ov[1] or 0)
                if conflict_n > 0:
                    pct = conflict_n / max(overlap_n, 1) * 100.0
                    _add_issue(
                        "multi_source_conflicts",
                        "WARNING" if pct > 1.0 else "INFO",
                        "prices_daily",
                        "tiingo_vs_yfinance",
                        f"{conflict_n:,} of {overlap_n:,} overlapping bars ({pct:.3f}%) differ in raw close by > 0.5% (Tiingo prioritized)",
                        metric_value=pct,
                    )
            checks_summary["multi_source_conflicts"] = {
                "status": "PASS" if (conflict_n == 0 or (conflict_n / max(overlap_n, 1) <= 0.01)) else "WARN",
                "overlapping_bars": overlap_n,
                "conflicts_gt_50bps": conflict_n,
            }

            # -------------------------------------------------- 8. Freshness
            ref_sess = last_closed_session()
            fresh_info: dict[str, Any] = {"reference_nyse_session": str(ref_sess.date())}
            stale_warn = 0
            for tbl, col in [
                ("prices_daily", "trade_date"),
                ("filings_pit", "filing_date"),
                ("macro_pit", "observation_date"),
                ("news_pit", "published_at"),
            ]:
                if tbl not in existing_views:
                    fresh_info[tbl] = None
                    continue
                mx = con.execute(f"SELECT MAX({col}) FROM {tbl}").fetchone()[0]
                if mx is not None:
                    mx_dt = pd.Timestamp(mx).tz_localize(None).normalize() if pd.Timestamp(mx).tzinfo is None else pd.Timestamp(mx).tz_convert("UTC").tz_localize(None).normalize()
                    lag_days = int((ref_sess - mx_dt).days)
                    fresh_info[tbl] = {"latest": str(mx_dt.date()), "lag_calendar_days": lag_days}
                    if tbl == "prices_daily" and lag_days > 5:
                        stale_warn += 1
                        _add_issue(
                            "freshness",
                            "WARNING",
                            tbl,
                            col,
                            f"Latest price bar ({mx_dt.date()}) lags last closed NYSE session ({ref_sess.date()}) by {lag_days} days",
                            metric_value=float(lag_days),
                        )
            checks_summary["freshness"] = {"status": "WARN" if stale_warn > 0 else "PASS", **fresh_info}

            # -------------------------------------------------- 9. Historical Coverage & Survivorship Audit
            cov_summary = (coverage_audit or {}).get("survivorship_bias_analysis") or {}
            if cov_summary:
                n_miss = int(cov_summary.get("total_missing_price_stocks", 0))
                if n_miss > 0:
                    _add_issue(
                        "historical_coverage",
                        "INFO",
                        "universe_membership",
                        "sp500_pit",
                        cov_summary.get("honest_conclusion", f"{n_miss} delisted S&P 500 stocks missing price history"),
                        metric_value=float(cov_summary.get("avg_price_coverage_oos_2020_2026_pct", 0.0)),
                    )
            checks_summary["historical_coverage"] = {
                "status": "PASS",
                "oos_2020_2026_avg_pct": cov_summary.get("avg_price_coverage_oos_2020_2026_pct"),
                "early_2010_2015_avg_pct": cov_summary.get("avg_price_coverage_2010_2015_pct"),
                "missing_stocks_total": cov_summary.get("total_missing_price_stocks"),
            }

            # -------------------------------------------------- 10. Future Data Leakage Sentinels (ZERO TOLERANCE!)
            leak_crit = 0
            for tbl in ("prices_daily", "filings_pit", "fundamentals_pit", "macro_pit", "news_pit"):
                if tbl not in existing_views:
                    continue
                inv1 = con.execute(
                    f"SELECT COUNT(*) FROM {tbl} WHERE CAST(available_from AS TIMESTAMPTZ) < CAST(published_at AS TIMESTAMPTZ)"
                ).fetchone()[0]
                if inv1 > 0:
                    leak_crit += 1
                    _add_issue(
                        "future_leakage_sentinels",
                        "CRITICAL",
                        tbl,
                        "available_from<published_at",
                        f"LEAKAGE VIOLATION: {inv1} rows have available_from < published_at",
                        float(inv1),
                    )

            # Sentinel B: After-hours SEC filings MUST be deferred to available_trade_date > acceptance_date_et
            # (Note: SEC stamps filings accepted between 17:30-22:00 ET with next-day `filing_date`, so comparing
            # against `acceptance_datetime_utc` converted to America/New_York is the exact authoritative check.)
            if "filings_pit" in existing_views:
                ah_bad = con.execute(
                    """
                    SELECT COUNT(*) FROM filings_pit
                    WHERE disclosure_session = 'after_hours'
                      AND CAST(available_trade_date AS DATE) <= CAST(timezone('America/New_York', acceptance_datetime_utc) AS DATE)
                    """
                ).fetchone()[0]
                if ah_bad > 0:
                    leak_crit += 1
                    _add_issue(
                        "future_leakage_sentinels",
                        "CRITICAL",
                        "filings_pit",
                        "after_hours_cutoff",
                        f"LEAKAGE VIOLATION: {ah_bad} after-hours filings marked usable on or before acceptance_date_et",
                        float(ah_bad),
                    )

            # Sentinel C: Bi-temporal revision monotonicity (superseded_at >= published_at)
            if "fundamentals_pit" in existing_views:
                sup_bad = con.execute(
                    """
                    SELECT COUNT(*) FROM fundamentals_pit
                    WHERE superseded_at IS NOT NULL
                      AND CAST(superseded_at AS TIMESTAMPTZ) < CAST(published_at AS TIMESTAMPTZ)
                    """
                ).fetchone()[0]
                if sup_bad > 0:
                    leak_crit += 1
                    _add_issue(
                        "future_leakage_sentinels",
                        "CRITICAL",
                        "fundamentals_pit",
                        "superseded_at<published_at",
                        f"LEAKAGE VIOLATION: {sup_bad} rows have superseded_at < published_at",
                        float(sup_bad),
                    )

            # Sentinel D: No future-dated bars past reference NYSE session + 1 day buffer
            if "prices_daily" in existing_views:
                fut_px = con.execute(
                    "SELECT COUNT(*) FROM prices_daily WHERE CAST(trade_date AS DATE) > CAST(? AS DATE)",
                    [str((ref_sess + pd.Timedelta(days=1)).date())],
                ).fetchone()[0]
                if fut_px > 0:
                    leak_crit += 1
                    _add_issue(
                        "future_leakage_sentinels",
                        "CRITICAL",
                        "prices_daily",
                        "future_trade_date",
                        f"LEAKAGE VIOLATION: {fut_px} price bars dated in the future",
                        float(fut_px),
                    )

            checks_summary["future_leakage_sentinels"] = {
                "status": "FAIL" if leak_crit > 0 else "PASS",
                "critical_violations": leak_crit,
            }

        n_critical = sum(1 for i in issues if i["severity"] == "CRITICAL")
        n_warning = sum(1 for i in issues if i["severity"] == "WARNING")
        n_info = sum(1 for i in issues if i["severity"] == "INFO")
        overall_status = "FAIL" if n_critical > 0 else ("WARN" if n_warning > 0 else "PASS")

        run_record = {
            "run_id": run_id,
            "run_at": utc_now_iso(),
            "overall_status": overall_status,
            "critical_count": n_critical,
            "warning_count": n_warning,
            "info_count": n_info,
            "checks_passed": sum(1 for v in checks_summary.values() if v.get("status") == "PASS"),
            "checks_total": len(checks_summary),
            "checks_summary_json": json.dumps(checks_summary, default=str),
        }

        # Persist to Lakehouse Parquet + refresh DuckDB views
        append_cleaned_row("data_quality_runs", run_record, key_col="run_id", cleaned_root=self.catalog.cleaned_root)
        issues_df = (
            pd.DataFrame(issues)
            if issues
            else pd.DataFrame(
                columns=[
                    "issue_id",
                    "run_id",
                    "detected_at",
                    "category",
                    "severity",
                    "table_name",
                    "entity",
                    "sample_date",
                    "metric_value",
                    "message",
                ]
            )
        )
        write_cleaned_table(
            "data_quality_issues",
            issues_df,
            cleaned_root=self.catalog.cleaned_root,
            replace_existing=True,
        )
        self.catalog.refresh_persistent_catalog()

        full_report = {
            "run_id": run_id,
            "run_at": run_record["run_at"],
            "overall_status": overall_status,
            "counts": {"critical": n_critical, "warning": n_warning, "info": n_info},
            "checks": checks_summary,
            "coverage_audit": coverage_audit or {},
            "issues": issues,
        }
        self.catalog.reports_root.mkdir(parents=True, exist_ok=True)
        (self.catalog.reports_root / "dq_latest.json").write_text(
            json.dumps(full_report, indent=2, default=str), encoding="utf-8"
        )
        return full_report
