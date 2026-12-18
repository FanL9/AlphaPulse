"""Audit and publish the corrected `pit_market_cap` table.

  python -m pit_data.market_cap_audit             # compare only: current lake table against a fresh version 2 build
  python -m pit_data.market_cap_audit --publish   # also save both snapshots, write version 2, keep version 1 for the frozen strategies

Outputs: `data/lake/reports/market_cap_v2_audit.json`, `market_cap_v2_changes.csv`, and on publish the two snapshots
under `data/lake/snapshots/pit_market_cap/`.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from pit_data.catalog import LakehouseCatalog, write_cleaned_table, write_parquet_atomic
from pit_data.market_cap import OK_FLAGS, build_pit_market_cap
from pit_data.price_store import price_write_lock

KEY = ["security_id", "trade_date"]
CHANGE = 1.25


def runs(flagged: pd.DataFrame) -> pd.DataFrame:
    """Collapse consecutive days of one security with the same kind of change into one row."""
    f = flagged.sort_values(KEY)
    new = (f["security_id"] != f["security_id"].shift()) | (f["kind"] != f["kind"].shift()) | ((f["pos"] - f["pos"].shift()) > 1)
    g = f.groupby(new.cumsum())
    return g.agg(ticker=("ticker", "first"), security_id=("security_id", "first"), kind=("kind", "first"), first_day=("trade_date", "min"), last_day=("trade_date", "max"), days=("trade_date", "size"),
                 old_cap_usd=("old", "median"), new_cap_usd=("new", "median"), quality_flag=("quality_flag", lambda s: s.mode().iat[0]), basis=("shares_basis", lambda s: s.mode().iat[0] if s.notna().any() else None),
                 filing=("shares_filing_accession", "last")).reset_index(drop=True)


def compare(old: pd.DataFrame, new: pd.DataFrame, tickers: dict[str, str], members: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    j = old[KEY + ["pit_market_cap_usd"]].rename(columns={"pit_market_cap_usd": "old"}).merge(
        new[KEY + ["pit_market_cap_usd", "quality_flag", "shares_basis", "shares_filing_accession"]].rename(columns={"pit_market_cap_usd": "new"}), on=KEY, how="outer")
    j = j.sort_values(KEY).reset_index(drop=True)
    j["pos"], j["ticker"] = j.groupby("security_id").cumcount(), j["security_id"].map(tickers)
    ratio = j["new"] / j["old"]
    later = j["trade_date"] > old["trade_date"].max()                  # sessions the old table had not reached yet
    j["kind"] = np.select([later, j["old"].notna() & j["new"].isna(), j["old"].isna() & j["new"].notna(), ratio > 100, ratio < 0.01, ratio > CHANGE, ratio < 1 / CHANGE],
                          ["", "withdrawn", "added", "old_too_small_100x", "old_too_large_100x", "raised", "lowered"], default="")
    j["member"] = False
    for m in members.itertuples():
        j.loc[(j["security_id"] == m.security_id) & (j["trade_date"] >= m.start) & (j["trade_date"] <= m.end), "member"] = True
    both = ratio.dropna()
    count = lambda mask: {"rows": int(mask.sum()), "securities": int(j.loc[mask, "security_id"].nunique()), "sp500_member_rows": int((mask & j["member"]).sum())}
    return {
        "rows_old": int(j["old"].notna().sum()), "rows_new": int(j["new"].notna().sum()),
        "within_5_percent": float(both.between(0.95, 1.05).mean()), **{k: count(j["kind"] == k) for k in ("withdrawn", "added", "old_too_small_100x", "old_too_large_100x", "raised", "lowered")},
        "quality_flags": new["quality_flag"].value_counts().to_dict(), "basis": new["shares_basis"].value_counts().to_dict(),
    }, runs(j[j["kind"] != ""])


def check_against_spy(table: pd.DataFrame, catalog: LakehouseCatalog) -> list[dict[str, Any]]:
    """Independent check: SPY holds each company in proportion to its float, so SPY shares / our shares must be similar for all."""
    from pit_data.providers import spy_holdings as spy

    sm = catalog.read_table("security_master").set_index("security_id")
    out = []
    for f in spy.load_index():
        bars = catalog.query_df("SELECT security_id, close FROM prices_daily WHERE CAST(trade_date AS DATE) = CAST(? AS DATE)", [f["report_date"]]).drop_duplicates("security_id")
        bars["code"], bars["company_name"] = bars["security_id"].map(sm["current_ticker"]), bars["security_id"].map(sm["company_name"])
        held, _ = spy.match_to_members(spy.parse_holdings(spy.NPORT_DIR / f["file"]), bars)
        ours = table[table["trade_date"] == pd.Timestamp(f["report_date"])].set_index("security_id")["pit_shares_split_adj"]
        held = held[~held["code"].isin(["GOOG", "GOOGL", "FOX", "FOXA", "NWS", "NWSA"])]                  # one count for two classes
        r = (held.set_index("security_id")["shares"] / ours.reindex(held["security_id"])).dropna()
        r = r / r.median()
        bad = r[(r > 2) | (r < 0.1)]
        out.append({"report_date": f["report_date"], "compared": int(len(r)), "no_count": int(len(held) - len(r)), "out_of_line": {sm.at[s, "current_ticker"]: round(float(v), 6) for s, v in bad.items()}})
    return out


def run(publish: bool) -> dict[str, Any]:
    cat, now = LakehouseCatalog(), datetime.now(timezone.utc)
    version = f"mcap2_{now:%Y%m%d_%H%M%S}"
    with price_write_lock(cat.lake_root):
        has_v1 = cat.table_exists("pit_market_cap_v1")
        old = cat.read_table("pit_market_cap_v1" if has_v1 else "pit_market_cap")
        sm, um = cat.read_table("security_master"), cat.read_table("universe_membership")
        new = build_pit_market_cap(cat.read_table("prices_daily"), cat.read_table("fundamentals_pit"), sm, now, version)
        um = um[um["universe_id"] == "sp500_pit"].assign(start=lambda d: pd.to_datetime(d["effective_from"]), end=lambda d: pd.to_datetime(d["effective_to"]).fillna(pd.Timestamp("2099-12-31")))
        tickers = dict(zip(sm["security_id"], sm["current_ticker"]))
        summary, changes = compare(old, new, tickers, um)
        ok = new[new["quality_flag"].isin(OK_FLAGS)]
        if ok["pit_market_cap_usd"].isna().any() or new.duplicated(KEY).any() or len(ok) < 0.95 * len(old):
            raise RuntimeError("version 2 failed its own checks; nothing published")
        report = {"generated_at": now.isoformat(timespec="seconds"), "data_version": version, "published": publish, "summary": summary,
                  "spy_share_check": {"old": check_against_spy(old, cat), "new": check_against_spy(new, cat)}}
        cat.reports_root.mkdir(parents=True, exist_ok=True)
        changes.sort_values(["last_day", "days"], ascending=False).to_csv(cat.reports_root / "market_cap_v2_changes.csv", index=False, encoding="utf-8-sig")
        if publish:
            folder = cat.lake_root / "snapshots" / "pit_market_cap"
            before, after = folder / "v1_before_fix.parquet", folder / f"{version}.parquet"
            if not before.exists():                                    # the first original is never replaced
                write_parquet_atomic(old, before)
            write_parquet_atomic(new, after)
            if not has_v1:
                write_cleaned_table("pit_market_cap_v1", old, cleaned_root=cat.cleaned_root)
            write_cleaned_table("pit_market_cap", new, cleaned_root=cat.cleaned_root)
            prev = cat.get_snapshot("latest") or {}
            snap = cat.register_snapshot(
                as_of_cutoff=prev.get("as_of_cutoff"), universe_versions=prev.get("universe_versions"), dq_run_id=prev.get("dq_run_id"), dq_status=prev.get("dq_status", "WARN"),
                qlib_data_version=prev.get("qlib_data_version"), coverage_summary=prev.get("coverage_summary"), notes=f"pit_market_cap version 2 ({version}); version 1 kept as pit_market_cap_v1 for the frozen strategies")
            report |= {"snapshot_before": prev.get("snapshot_id"), "snapshot_after": snap["snapshot_id"], "files": [str(before), str(after)]}
        (cat.reports_root / "market_cap_v2_audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--publish", action="store_true")
    print(json.dumps(run(ap.parse_args().publish), indent=2, default=str))
