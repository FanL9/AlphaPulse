"""Safe, append-only incremental forward bar sync for closed NYSE sessions (> current Lakehouse max date).

Strict Point-in-Time Guarantees:
  1. Official history (`yfinance_eod`, `tiingo_eod`) is never changed. A bar this sync stored earlier is corrected only
     when the vendor later publishes a split or dividend for it; the original and the corrected bar are both kept in
     `data/lake/revisions/prices_daily_revisions.jsonl`.
  2. Strictly enforces `trade_date <= last_closed_session()` (NEVER ingests partial intraday bars
     for an open NYSE session as closing prices).
  3. Marks newly ingested forward bars with `is_backfill = False` and true `ingested_at = now_utc`.
  4. Chains `adj_factor` from the last trusted bar (`pit_data.adjustments`): splits cause no jump and every dividend
     counts once, also when Yahoo publishes it a day late.
  5. An adjusted move of 30% or more on the newest session is held back until the next session confirms it, because it
     usually is a split the vendor has not published yet.

Usage:
  D:\\DataMining\\.venv\\Scripts\\python.exe -m pit_data.sync_forward_bars
  D:\\DataMining\\.venv\\Scripts\\python.exe -m pit_data.sync_forward_bars --recheck   # check stored bars again without new sessions
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from pit_data.adjustments import SUSPECT_MOVE, clean_vendor_frame, forward_chain, needs_revision
from pit_data.calendar import last_closed_session
from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.price_store import FORWARD_SUFFIX, align_dtypes, price_validator, price_write_lock, verified_bar_mask
from pit_data.providers.prices import _session_timestamps_map

log = logging.getLogger("pit_data.sync_forward_bars")

LOOKBACK_DAYS = 21          # stored forward bars this recent are checked again for late splits and dividends
REVISED_COLS = ["open", "high", "low", "close", "volume", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume",
                "div_cash", "split_factor", "adj_factor"]


def revision_log_path(lake_root: Path) -> Path:
    return Path(lake_root) / "revisions" / "prices_daily_revisions.jsonl"


def read_revisions(lake_root: Path) -> list[dict[str, Any]]:
    path = revision_log_path(lake_root)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def record_revisions(lake_root: Path, entries: list[dict[str, Any]]) -> int:
    """Append original/corrected pairs; an entry identical to the latest one for that bar is not repeated."""
    latest = {(e["security_id"], e["trade_date"]): e["corrected"] for e in read_revisions(lake_root)}
    fresh = [e for e in entries if latest.get((e["security_id"], e["trade_date"])) != e["corrected"]]
    if fresh:
        path = revision_log_path(lake_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fp:
            fp.writelines(json.dumps(e) + "\n" for e in fresh)
    return len(fresh)


def _yf_symbol(ticker: str) -> str:
    return str(ticker).upper().strip().replace(".", "-")


def _last_complete_session(prices: pd.DataFrame, active_sids: set[str], spy_sids: set[str], min_coverage: float = 0.95) -> pd.Timestamp:
    """Latest lake date with SPY and >= 95% of the active members, so a half-filled day is fetched again."""
    latest = pd.Timestamp(prices["trade_date"].max()).normalize()
    recent = prices[(prices["trade_date"] > latest - pd.Timedelta(days=30)) & prices["security_id"].astype(str).isin(active_sids)]
    have = recent.groupby("trade_date")["security_id"].agg(lambda s: set(s.astype(str)))
    for d in sorted(have.index, reverse=True):
        if len(have[d]) >= min_coverage * len(active_sids) and spy_sids <= have[d]:
            return pd.Timestamp(d)
    return latest


def sync_forward_closed_bars(lake_root: Path | None = None, chunk_size: int = 80, recheck: bool = False) -> dict[str, Any]:
    """Append closed bars while holding the price writer lock, so a rebuild can never overwrite them."""
    cat = LakehouseCatalog(lake_root=lake_root)
    with price_write_lock(cat.lake_root):
        return _sync_locked(cat, chunk_size, recheck)


def _bars_for_security(
    vendor: pd.DataFrame, stored: pd.DataFrame, target_max: pd.Timestamp, older_splits: float = 1.0
) -> tuple[list[tuple[pd.Timestamp, pd.Series]], list[tuple[pd.Timestamp, pd.Series, pd.Series, str]], dict[str, Any] | None]:
    """New bars, corrections of earlier forward bars, and a problem note for one security."""
    shared = stored.index.intersection(vendor.index)
    if shared.empty:
        return [], [], {"date": None, "problem": "no common day with the lake"}
    official = shared[~stored.loc[shared, "_fwd"]]
    anchor = official[-1] if len(official) else shared[0]
    forward = stored[stored["_fwd"]]
    basis = 1.0 if len(official) else older_splits * float(forward.loc[forward.index <= anchor, "split_factor"].prod())
    chain = forward_chain(vendor, anchor, float(stored.at[anchor, "close"]), float(stored.at[anchor, "adj_factor"]), basis)
    if chain.problem:
        return [], [], {"date": str(target_max.date()), "problem": chain.problem}

    revised = []
    for dt, old in forward[forward.index > anchor].iterrows():
        if dt in chain.bars.index:
            new = chain.bars.loc[dt]
            reason = needs_revision(old, new)
            if reason:
                if reason != "price_basis":                      # prices stay as first stored; only the adjustment changes
                    new = new.copy()
                    new[["open", "high", "low", "close", "volume"]] = old[["open", "high", "low", "close", "volume"]].astype(float)
                    for c in ("open", "high", "low", "close"):
                        new[f"adj_{c}"] = new[c] * new["adj_factor"]
                revised.append((dt, old, new, reason))

    fresh = chain.bars[(chain.bars.index > stored.index[-1]) & (chain.bars.index <= target_max)]
    problem = None
    if len(fresh) and fresh.index[-1] == target_max and abs(fresh["total_return"].iloc[-1]) >= SUSPECT_MOVE:
        problem = {"date": str(target_max.date()), "problem": f"unconfirmed {fresh['total_return'].iloc[-1]:+.0%} move; waiting for the next session"}
        fresh = fresh.iloc[:-1]
    return list(fresh.iterrows()), revised, problem


def _apply_revisions(prices: pd.DataFrame, revisions: list[dict[str, Any]], now_utc: datetime) -> pd.DataFrame:
    out = prices.copy()
    key = pd.MultiIndex.from_arrays([out["security_id"].astype(str), out["trade_date"], out["source"].astype(str)])
    for e in revisions:
        at = key.get_indexer_for([(e["security_id"], pd.Timestamp(e["trade_date"]), e["source"])])
        idx = out.index[at[at >= 0]]
        out.loc[idx, REVISED_COLS] = [e["corrected"][c] for c in REVISED_COLS]
        out.loc[idx, "revised_at"] = pd.Timestamp(now_utc).tz_localize(None)
    return out


def _sync_locked(cat: LakehouseCatalog, chunk_size: int, recheck: bool) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    data_version = f"v{now_utc.strftime('%Y%m%d_%H%M%S')}_fwd"

    prices = cat.read_table("prices_daily")
    sm = cat.read_table("security_master")
    um = cat.read_table("universe_membership")

    if prices.empty or sm.empty:
        raise RuntimeError("PIT Lakehouse missing prices_daily or security_master.")

    prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.tz_localize(None).dt.normalize()
    lake_max = pd.Timestamp(prices["trade_date"].max()).normalize()
    target_max = pd.Timestamp(last_closed_session()).tz_localize(None).normalize()

    # Active sp500_pit members + SPY benchmark
    sp_active = um[
        (um["universe_id"] == "sp500_pit")
        & (um["effective_to"].isna() | (pd.to_datetime(um["effective_to"]) >= lake_max))
    ]
    active_sids = set(sp_active["security_id"].astype(str).unique())
    spy_sids = set(sm.loc[sm["current_ticker"].astype(str).str.upper() == "SPY", "security_id"].astype(str))
    active_sids |= spy_sids
    existing_max = _last_complete_session(prices, active_sids, spy_sids)

    if target_max <= existing_max and not recheck:
        log.info("No new closed NYSE sessions beyond %s (last_closed_session=%s).", existing_max.date(), target_max.date())
        return {
            "updated": False,
            "existing_max_date": existing_max.strftime("%Y-%m-%d"),
            "last_closed_session": target_max.strftime("%Y-%m-%d"),
            "new_dates": [],
            "new_rows": 0,
        }

    sm_sub = sm[sm["security_id"].astype(str).isin(active_sids)].copy()
    sid_to_tk = dict(zip(sm_sub["security_id"].astype(str), sm_sub["current_ticker"].astype(str).str.upper()))
    yf_to_sid = {_yf_symbol(tk): sid for sid, tk in sid_to_tk.items()}
    yf_tickers = sorted(yf_to_sid.keys())

    # Recent stored bars per security; official sources win when a day has more than one
    since = existing_max - pd.Timedelta(days=LOOKBACK_DAYS)
    recent = prices[prices["security_id"].astype(str).isin(active_sids) & (prices["trade_date"] >= since)].copy()
    recent["_fwd"] = recent["source"].astype(str).str.endswith(FORWARD_SUFFIX)
    recent = recent.sort_values(["trade_date", "_fwd", "source"]).drop_duplicates(["security_id", "trade_date"], keep="first")
    stored_by_sid = {str(sid): g.set_index("trade_date") for sid, g in recent.groupby("security_id")}
    older_fwd = prices[(prices["trade_date"] < since) & prices["source"].astype(str).str.endswith(FORWARD_SUFFIX)]
    older_splits = older_fwd.groupby(older_fwd["security_id"].astype(str))["split_factor"].prod().to_dict()

    # The fetch runs to today, beyond the last wanted bar, so that later splits are known and can be undone
    fetch_start = since.strftime("%Y-%m-%d")
    fetch_end = (pd.Timestamp(now_utc).tz_localize(None).normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    log.info(
        "Fetching closed forward bars (%s .. %s] for %d active securities via yfinance...",
        existing_max.strftime("%Y-%m-%d"),
        target_max.strftime("%Y-%m-%d"),
        len(yf_tickers),
    )

    new_records: list[dict[str, Any]] = []
    revisions: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    for i in range(0, len(yf_tickers), chunk_size):
        batch = yf_tickers[i : i + chunk_size]
        try:
            raw = yf.download(
                batch,
                start=fetch_start,
                end=fetch_end,
                auto_adjust=False,
                actions=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as exc:
            log.warning("yfinance batch %d failed: %s", i, exc)
            continue
        if raw is None or raw.empty:
            continue

        is_multi = isinstance(raw.columns, pd.MultiIndex)
        for ytk in batch:
            sid = yf_to_sid[ytk]
            try:
                vendor = clean_vendor_frame(raw[ytk] if is_multi else raw)
            except KeyError:
                continue
            stored = stored_by_sid.get(sid)
            if vendor.empty or stored is None:
                continue
            new_rows, revised, problem = _bars_for_security(vendor, stored, target_max, older_splits.get(sid, 1.0))
            if problem:
                held.append({"ticker": sid_to_tk[sid], **problem})
            for dt, b in new_rows:
                new_records.append(
                    {
                        "security_id": sid,
                        "trade_date": dt,
                        "ticker_at_date": sid_to_tk[sid],
                        **{c: float(b[c]) for c in REVISED_COLS},
                        "is_trading_halt": bool(b["volume"] <= 0),
                        "is_delist_day": False,
                        "delisting_return": np.nan,
                        "delisting_return_status": "none",
                        "year": int(dt.year),
                        "ingested_at": now_utc,
                        "revised_at": pd.NaT,
                        "source": "yfinance_forward",
                        "data_version": data_version,
                        "is_backfill": False,
                    }
                )
            for dt, old, new, reason in revised:
                revisions.append(
                    {
                        "security_id": sid, "ticker": sid_to_tk[sid], "trade_date": dt.strftime("%Y-%m-%d"), "reason": reason,
                        "detected_at_utc": now_utc.isoformat(timespec="seconds"), "source": str(old["source"]),
                        "original_data_version": str(old["data_version"]),
                        "original": {c: float(old[c]) for c in REVISED_COLS}, "corrected": {c: float(new[c]) for c in REVISED_COLS},
                    }
                )
    for h in held:
        log.warning("Held back %s", h)

    if not new_records and not revisions:
        log.warning("No new closed bars downloaded for (%s .. %s].", existing_max.date(), target_max.date())
        return {
            "updated": False,
            "existing_max_date": existing_max.strftime("%Y-%m-%d"),
            "last_closed_session": target_max.strftime("%Y-%m-%d"),
            "new_dates": [],
            "new_rows": 0,
            "revised_bars": [],
            "held_back": held,
        }

    if revisions:                        # the originals are on disk before any bar changes
        record_revisions(cat.lake_root, revisions)
        prices = _apply_revisions(prices, revisions, now_utc)
    if new_records:
        new_df = pd.DataFrame(new_records)
        ev, pub = _session_timestamps_map(new_df["trade_date"])
        new_df["event_time"] = ev
        new_df["published_at"] = pub
        new_df["available_from"] = pub
        new_df = align_dtypes(new_df, prices)
        new_df = new_df[verified_bar_mask(new_df)]
    else:
        new_df = prices.iloc[:0]

    # Only the year partitions with new or corrected bars are rewritten
    years = set(new_df["year"]) | {int(e["trade_date"][:4]) for e in revisions}
    combined = pd.concat([prices[prices["year"].isin(years)], new_df], ignore_index=True)
    combined = combined.drop_duplicates(["security_id", "trade_date", "source"], keep="first").reset_index(drop=True)
    write_cleaned_table(
        "prices_daily", combined, partition_col="year", cleaned_root=cat.cleaned_root,
        replace_existing=False, validate=price_validator(),
    )
    cat.refresh_persistent_catalog()

    new_dates = sorted(new_df["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    # Register a new Lakehouse snapshot preserving previous DQ & coverage metadata
    prev_snap = cat.get_snapshot(None) or {}
    univ_versions = {
        uid: {
            "unique_securities": int(g["security_id"].nunique()),
            "intervals": int(len(g)),
        }
        for uid, g in um.groupby("universe_id")
    }
    snap = cat.register_snapshot(
        as_of_cutoff=new_dates[-1] if new_dates else lake_max.strftime("%Y-%m-%d"),
        universe_versions=univ_versions,
        dq_run_id=prev_snap.get("dq_run_id", "forward_append"),
        dq_status=prev_snap.get("dq_status", "WARN"),
        coverage_summary=prev_snap.get("coverage_summary") or {},
        notes=f"Forward bar sync: +{len(new_df)} rows across {new_dates}; {len(revisions)} earlier forward bars corrected for splits/dividends",
    )
    snap_id = snap["snapshot_id"] if isinstance(snap, dict) else str(snap)
    res = {
        "updated": True,
        "snapshot_id": snap_id,
        "previous_max_date": existing_max.strftime("%Y-%m-%d"),
        "new_max_date": new_dates[-1] if new_dates else lake_max.strftime("%Y-%m-%d"),
        "new_dates": new_dates,
        "new_rows": int(len(new_df)),
        "securities_updated": int(new_df["security_id"].nunique()),
        "data_version": data_version,
        "revised_bars": [{"ticker": e["ticker"], "trade_date": e["trade_date"], "reason": e["reason"],
                          "adj_factor": [e["original"]["adj_factor"], e["corrected"]["adj_factor"]]} for e in revisions],
        "held_back": held,
    }
    log.info("Forward sync complete: %s", res)
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Append closed NYSE bars and correct late splits and dividends")
    ap.add_argument("--recheck", action="store_true", help="Check stored forward bars again even without a new session")
    res = sync_forward_closed_bars(recheck=ap.parse_args().recheck)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
