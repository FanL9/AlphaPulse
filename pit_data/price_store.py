"""Safe writes of `prices_daily`, shared by the Lakehouse rebuild and the daily forward sync.

Rules:
  1. One writer at a time: `price_write_lock` is a cross-process, re-entrant file lock per lake.
  2. A rebuild never loses newer data: verified bars that the rebuilt frame does not cover are carried over.
  3. New partitions are staged, read back and validated before they replace the old ones (`write_cleaned_table`).
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
from filelock import FileLock

from pit_data.calendar import last_closed_session, trading_days

log = logging.getLogger("pit_data.price_store")

PRICE_KEY = ["security_id", "trade_date", "source"]
BAR_KEY = ["security_id", "trade_date"]
FORWARD_SUFFIX = "_forward"
LOCK_TIMEOUT_S = 1800
_ADJ_COLS = ["adj_open", "adj_high", "adj_low", "adj_close", "adj_factor"]


class PriceValidationError(RuntimeError):
    """The staged price partitions are not safe to publish; the old partitions stay in place."""


@contextmanager
def price_write_lock(lake_root: Path | str, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Exclusive price writer lock for one lake (re-entrant within a thread). Raises `filelock.Timeout`."""
    root = Path(lake_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".prices_write.lock"), is_singleton=True).acquire(timeout=timeout):
        yield


def _last_closed() -> pd.Timestamp:
    return pd.Timestamp(last_closed_session()).tz_localize(None).normalize()


def _norm_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()


def align_dtypes(df: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    """Give `df` the columns and dtypes of `like` (timestamps are converted through UTC)."""
    out = df.reindex(columns=like.columns).copy()
    for c, dt in like.dtypes.items():
        if out[c].dtype == dt:
            continue
        if pd.api.types.is_datetime64_any_dtype(dt):
            v = pd.to_datetime(out[c], utc=True)
            out[c] = (v if getattr(dt, "tz", None) is not None else v.dt.tz_localize(None)).astype(dt)
        else:
            out[c] = out[c].astype(dt)
    return out


def verified_bar_mask(df: pd.DataFrame) -> pd.Series:
    """True for complete, positive, internally consistent bars of NYSE sessions that have closed."""
    d = _norm_dates(df["trade_date"])
    if d.notna().any():
        sessions = trading_days(d.min(), min(d.max(), _last_closed()))
        on_session = d.isin(sessions)
    else:
        on_session = pd.Series(False, index=df.index)
    px = df[["open", "high", "low", "close", "adj_close", "adj_factor"]].apply(pd.to_numeric, errors="coerce")
    tol = 1e-6 * px["close"].abs()
    return (
        df["security_id"].notna() & df["source"].notna() & on_session
        & np.isfinite(px).all(axis=1) & (px > 0).all(axis=1)
        & (px["high"] + tol >= px[["open", "close"]].max(axis=1))
        & (px["low"] - tol <= px[["open", "close"]].min(axis=1))
    )


def drop_unclosed_bars(df: pd.DataFrame) -> pd.DataFrame:
    """A fresh vendor download can contain today's unfinished bar; it must not enter the lake as a close."""
    if df.empty:
        return df
    return df[_norm_dates(df["trade_date"]) <= _last_closed()].reset_index(drop=True)


def _factor_by_bar(df: pd.DataFrame) -> pd.Series:
    """One adj_factor per (security, date); official sources win over forward bars."""
    d = df[[*PRICE_KEY, "adj_factor"]].assign(_fwd=df["source"].astype(str).str.endswith(FORWARD_SUFFIX))
    return d.sort_values(["_fwd", "source"]).drop_duplicates(BAR_KEY, keep="first").set_index(BAR_KEY)["adj_factor"]


def carry_over_newer_bars(rebuilt: pd.DataFrame, existing: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge into `rebuilt` the verified bars of `existing` that the rebuild does not cover.

    The cutoff is per security, because one rebuild can mix cached histories with fresh downloads. A bar is
    carried over when its (security, date) is absent from the rebuild and it is either newer than that
    security's last rebuilt bar or came from the daily forward sync. Adjusted prices are re-anchored when the
    rebuild changed the security's adjustment basis. Duplicates are removed on the table's primary key.
    """
    stats: dict[str, Any] = {"carried_rows": 0, "carried_dates": [], "rejected_rows": 0, "reanchored_securities": 0}
    if rebuilt.empty:
        raise PriceValidationError("The rebuild produced no price rows; keeping the existing partitions.")
    new = rebuilt.copy()
    new["trade_date"] = _norm_dates(new["trade_date"])
    if existing.empty:
        return new.drop_duplicates(PRICE_KEY, keep="last").reset_index(drop=True), stats

    old = existing.copy()
    old["trade_date"] = _norm_dates(old["trade_date"])
    cutoff = old["security_id"].map(new.groupby("security_id")["trade_date"].max())
    is_forward = old["source"].astype(str).str.endswith(FORWARD_SUFFIX)
    wanted = old[(old["trade_date"] > cutoff) | is_forward]
    covered = pd.MultiIndex.from_frame(wanted[BAR_KEY]).isin(pd.MultiIndex.from_frame(new[BAR_KEY].drop_duplicates()))
    wanted = wanted[~covered]
    if not wanted.empty:
        ok = verified_bar_mask(wanted)
        stats["rejected_rows"] = int((~ok).sum())
        if stats["rejected_rows"]:
            log.warning("Not carrying over %d unverified bars: %s", stats["rejected_rows"], wanted.loc[~ok, PRICE_KEY].head(5).to_dict("records"))
        wanted = wanted[ok]
    if not wanted.empty:
        wanted = align_dtypes(wanted, new)
        sids = wanted["security_id"].unique()
        first = wanted.groupby("security_id")["trade_date"].min()
        both = pd.concat(
            [_factor_by_bar(new[new["security_id"].isin(sids)]).rename("new"), _factor_by_bar(old[old["security_id"].isin(sids)]).rename("old")],
            axis=1, join="inner",
        ).reset_index()
        both = both[both["trade_date"] < both["security_id"].map(first)].sort_values("trade_date").drop_duplicates("security_id", keep="last")
        ratio = (both["new"] / both["old"]).set_axis(both["security_id"])
        ratio = ratio[np.isfinite(ratio) & (ratio > 0) & ((ratio - 1.0).abs() > 1e-9)]
        if len(ratio):
            k = wanted["security_id"].map(ratio).fillna(1.0).to_numpy(dtype=float)
            wanted[_ADJ_COLS] = wanted[_ADJ_COLS].mul(k, axis=0)
        stats.update(
            carried_rows=int(len(wanted)),
            carried_dates=sorted(wanted["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist()),
            reanchored_securities=int(len(ratio)),
        )
        new = pd.concat([new, wanted], ignore_index=True)
    return new.drop_duplicates(PRICE_KEY, keep="last").reset_index(drop=True), stats


def price_validator(must_contain: pd.DataFrame | None = None) -> Callable[[pd.DataFrame], None]:
    """Build the check that staged price partitions must pass before they replace the published ones."""

    def _check(staged: pd.DataFrame) -> None:
        if staged.empty:
            raise PriceValidationError("no rows")
        d = _norm_dates(staged["trade_date"])
        keys = staged[PRICE_KEY].assign(trade_date=d)
        problems = {
            "null keys": int(keys.isna().any(axis=1).sum()),
            "duplicate keys": int(keys.duplicated().sum()),
            "bars after the last closed session": int((d > _last_closed()).sum()),
            "non-positive closes": int((~(staged["close"] > 0) | ~(staged["adj_close"] > 0)).sum()),
            "rows in the wrong year partition": int((staged["year"].astype(int) != d.dt.year).sum()),
        }
        if must_contain is not None and not must_contain.empty:
            want = pd.MultiIndex.from_frame(must_contain[BAR_KEY].assign(trade_date=_norm_dates(must_contain["trade_date"])))
            problems["missing newer bars"] = int((~want.isin(pd.MultiIndex.from_frame(keys[BAR_KEY]))).sum())
        bad = {k: v for k, v in problems.items() if v}
        if bad:
            raise PriceValidationError(f"Staged prices_daily rejected: {bad}")

    return _check


def newer_verified_bars(rebuilt: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Keys of verified `existing` bars newer than each security's last bar in `rebuilt` (must survive a rebuild)."""
    if existing.empty:
        return existing
    last = rebuilt.assign(trade_date=_norm_dates(rebuilt["trade_date"])).groupby("security_id")["trade_date"].max()
    newer = existing[_norm_dates(existing["trade_date"]) > existing["security_id"].map(last)]
    return newer[verified_bar_mask(newer)] if not newer.empty else newer
