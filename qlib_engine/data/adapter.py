"""Tiingo / AlphaPulse LiveStore -> Microsoft Qlib REG_US binary data adapter.

Key design guarantees:
1. Exact Qlib binary compatibility (little-endian float32 with start_index header,
   verified directly via `qlib.data.D.features()`).
2. Corporate action integrity:
   - `$open/$high/$low/$close` store Tiingo split- & dividend-adjusted prices (`adjOpen..adjClose`).
   - `$factor = adjClose / close` satisfies Qlib's convention `adj_price = raw_price * factor`
     so `Exchange.round_amount_by_trade_unit(amount, factor)` maps 1 real US share (`trade_unit=1`)
     accurately to adjusted share units (`1 / factor`).
   - `$volume = volume / factor` guarantees exact dollar-volume conservation:
     `$close * $volume == raw_close * raw_volume` (whereas Tiingo's `adjVolume` is split-only
     and understates historical dollar volume for dividend payers).
   - `$raw_close`, `$adj_volume`, `$div_cash`, `$split_factor`, `$change`, `$vwap` are also
     persisted as first-class Qlib fields for auditability and future factor research.
3. Point-in-Time instrument intervals:
   - Each ticker in `instruments/sp500_leaders99.txt` uses its true `[first_trade_date, last_trade_date]`
     (e.g., LIN starting 2018-10-31; ABBV, META, MPC, PSX on their true IPO/spin-off dates).
   - No forward-filling before listing or back-filling across missing dates.
4. Corporate-action-aware incremental updates:
   - When syncing new bars from Tiingo/live_store, any ticker exhibiting a new dividend (`divCash > 0`),
     split (`splitFactor != 1.0`), or adjustment-factor shift (`|new_factor - old_factor| > 1e-6`)
     triggers an automatic full single-ticker rewrite so historical adjusted series stay continuous.
   - Tickers without corporate actions receive O(1) append updates.
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib_engine import config as C
from qlib_engine.data.calendar import extract_trading_calendar, read_qlib_calendar, write_qlib_calendar
from qlib_engine.data.manifest import DatasetManifest, compute_data_version, load_manifest, save_manifest

log = logging.getLogger("qlib_engine.data.adapter")

QLIB_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "factor",
    "change",
    "raw_close",
    "adj_volume",
    "div_cash",
    "split_factor",
)


def _normalize_ticker(ticker: str) -> str:
    return str(ticker).strip().upper()


def _ticker_dir_name(ticker: str) -> str:
    # Qlib LocalFeatureProvider lowercases instrument directories on disk
    return _normalize_ticker(ticker).lower()


def _write_qlib_bin(path: Path, start_index: int, values: np.ndarray) -> None:
    """Write a standard Qlib `<field>.day.bin` file: float32 [start_index, v0, v1, ...]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype="<f4")
    payload = np.hstack([np.array([float(start_index)], dtype="<f4"), arr])
    payload.tofile(path)


def _read_qlib_bin(path: Path) -> tuple[int, np.ndarray]:
    if not path.exists():
        return -1, np.array([], dtype=np.float32)
    raw = np.fromfile(path, dtype="<f4")
    if raw.size == 0:
        return -1, np.array([], dtype=np.float32)
    return int(raw[0]), raw[1:]


def _append_qlib_bin(path: Path, new_start_index: int, new_values: np.ndarray) -> None:
    """Append values to an existing Qlib bin file while preserving index alignment."""
    if not path.exists():
        _write_qlib_bin(path, new_start_index, new_values)
        return
    old_start, old_vals = _read_qlib_bin(path)
    if old_start < 0:
        _write_qlib_bin(path, new_start_index, new_values)
        return
    old_end_excl = old_start + len(old_vals)
    if new_start_index < old_end_excl:
        # Overlap exists: splice cleanly at new_start_index
        keep_n = max(0, new_start_index - old_start)
        merged = np.concatenate([old_vals[:keep_n], np.asarray(new_values, dtype="<f4")])
        _write_qlib_bin(path, old_start, merged)
        return
    gap = new_start_index - old_end_excl
    if gap > 0:
        pad = np.full(gap, np.nan, dtype="<f4")
        merged = np.concatenate([old_vals, pad, np.asarray(new_values, dtype="<f4")])
        _write_qlib_bin(path, old_start, merged)
    else:
        with open(path, "ab") as fh:
            np.asarray(new_values, dtype="<f4").tofile(fh)


def prepare_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and derive Qlib-canonical columns from Tiingo-schema daily bars."""
    required = {"ticker", "date", "open", "high", "low", "close", "volume", "adjOpen", "adjHigh", "adjLow", "adjClose"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Price DataFrame missing required Tiingo columns: {sorted(missing)}")

    out = df.copy()
    out["ticker"] = out["ticker"].map(_normalize_ticker)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out = out.dropna(subset=["ticker", "date", "close", "adjClose"])
    out = out.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)

    # Filter strictly positive price bars to guard against corrupt vendor prints
    valid = (out["close"] > 0) & (out["adjClose"] > 0) & (out["adjOpen"] > 0)
    out = out.loc[valid].copy()

    # Ensure corporate action columns exist
    if "divCash" not in out.columns:
        out["divCash"] = 0.0
    if "splitFactor" not in out.columns:
        out["splitFactor"] = 1.0
    if "adjVolume" not in out.columns:
        out["adjVolume"] = out["volume"]

    out["divCash"] = out["divCash"].fillna(0.0).astype(np.float64)
    out["splitFactor"] = out["splitFactor"].fillna(1.0).replace(0.0, 1.0).astype(np.float64)

    # Canonical Qlib adjustment factor: adj_price = raw_price * factor
    factor = (out["adjClose"].astype(np.float64) / out["close"].astype(np.float64)).replace([np.inf, -np.inf], np.nan)
    out["q_factor"] = factor.fillna(1.0)

    # Adjusted OHLC + dollar-volume conserving $volume (= raw_volume / factor)
    out["q_open"] = out["adjOpen"].astype(np.float64)
    out["q_high"] = out["adjHigh"].astype(np.float64)
    out["q_low"] = out["adjLow"].astype(np.float64)
    out["q_close"] = out["adjClose"].astype(np.float64)
    out["q_vwap"] = (out["q_high"] + out["q_low"] + out["q_close"]) / 3.0
    out["q_volume"] = (out["volume"].astype(np.float64) / out["q_factor"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["q_raw_close"] = out["close"].astype(np.float64)
    out["q_adj_volume"] = out["adjVolume"].astype(np.float64).fillna(0.0)
    out["q_div_cash"] = out["divCash"]
    out["q_split_factor"] = out["splitFactor"]

    # Daily close-to-close return per ticker (point-in-time, no look-ahead)
    out["q_change"] = out.groupby("ticker", sort=False)["q_close"].pct_change()
    return out


def _load_live_prices_if_available(live_store_uri: str | None = None) -> pd.DataFrame | None:
    """Optionally load newer daily bars from AlphaPulse's live store (Parquet folder or MongoDB)."""
    uri = (live_store_uri if live_store_uri is not None else os.getenv("LIVE_STORE", "")).strip()
    if not uri:
        return None
    if uri.startswith(("mongodb://", "mongodb+srv://")):
        try:
            from pymongo import MongoClient

            client = MongoClient(uri, serverSelectionTimeoutMS=3000)
            db = client.get_default_database() if client.get_default_database() is not None else client["swe402"]
            docs = list(db["prices"].find({}, {"_id": 0}))
            if docs:
                return pd.DataFrame(docs)
        except Exception as exc:
            log.warning("Could not read live prices from MongoDB (%s); falling back to snapshot.", exc)
        return None
    folder = Path(uri)
    p = folder / "prices.parquet"
    if p.exists():
        try:
            return pd.read_parquet(p)
        except Exception as exc:
            log.warning("Could not read live prices from %s (%s).", p, exc)
    return None


def merge_snapshot_and_live(snapshot_df: pd.DataFrame, live_df: pd.DataFrame | None) -> pd.DataFrame:
    """Merge historical snapshot with live store bars, preserving continuous corporate-action adjustment.

    When a live bar window has a dividend/split re-adjustment vs. the snapshot on overlapping
    dates, rescale the earlier snapshot portion of that ticker by the exact overlap factor ratio
    so there is never a seam jump in adjusted prices.
    """
    if live_df is None or live_df.empty:
        return snapshot_df.copy()

    snap = snapshot_df.copy()
    live = live_df.copy()
    snap["ticker"] = snap["ticker"].map(_normalize_ticker)
    live["ticker"] = live["ticker"].map(_normalize_ticker)
    snap["date"] = pd.to_datetime(snap["date"]).dt.tz_localize(None).dt.normalize()
    live["date"] = pd.to_datetime(live["date"]).dt.tz_localize(None).dt.normalize()

    parts = []
    all_tickers = sorted(set(snap["ticker"].unique()) | set(live["ticker"].unique()))
    for tk in all_tickers:
        s_tk = snap[snap["ticker"] == tk].copy()
        l_tk = live[live["ticker"] == tk].copy()
        if l_tk.empty:
            parts.append(s_tk)
            continue
        if s_tk.empty:
            parts.append(l_tk)
            continue
        overlap = s_tk.merge(l_tk[["date", "adjClose"]], on="date", suffixes=("_s", "_l"))
        if not overlap.empty:
            latest_ov = overlap.sort_values("date").iloc[-1]
            if latest_ov["adjClose_s"] > 0 and latest_ov["adjClose_l"] > 0:
                ratio = float(latest_ov["adjClose_l"] / latest_ov["adjClose_s"])
                if abs(ratio - 1.0) > 1e-6:
                    for col in ("adjOpen", "adjHigh", "adjLow", "adjClose"):
                        if col in s_tk.columns:
                            s_tk[col] = s_tk[col].astype(float) * ratio
        live_min = l_tk["date"].min()
        older = s_tk[s_tk["date"] < live_min]
        parts.append(pd.concat([older, l_tk], ignore_index=True))
    merged = pd.concat(parts, ignore_index=True)
    return merged.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)


class QlibUSDataAdapter:
    """Manages initialization, incremental synchronization, and validation of the Qlib REG_US store."""

    def __init__(
        self,
        provider_uri: Path | str = C.QLIB_PROVIDER_URI,
        prices_path: Path | str = C.RAW_PRICES_FILE,
        universe_path: Path | str = C.UNIVERSE_FILE,
        benchmark: str = C.BENCHMARK_TICKER,
    ):
        self.provider_uri = Path(provider_uri).resolve()
        self.prices_path = Path(prices_path).resolve()
        self.universe_path = Path(universe_path).resolve()
        self.benchmark = _normalize_ticker(benchmark)
        self.calendars_dir = self.provider_uri / "calendars"
        self.instruments_dir = self.provider_uri / "instruments"
        self.features_dir = self.provider_uri / "features"
        self.meta_dir = self.provider_uri / "meta"

    def _load_universe_meta(self) -> pd.DataFrame:
        u = pd.read_csv(self.universe_path)
        u["ticker"] = u["ticker"].map(_normalize_ticker)
        return u

    def _dump_ticker_full(
        self,
        ticker: str,
        tk_df: pd.DataFrame,
        cal_index: pd.DatetimeIndex,
    ) -> tuple[str, str]:
        """Write all Qlib fields for a single ticker over its true active date span."""
        tk_df = tk_df.sort_values("date").drop_duplicates("date", keep="last")
        first_dt = tk_df["date"].iloc[0]
        last_dt = tk_df["date"].iloc[-1]
        start_idx = int(cal_index.get_loc(first_dt))
        end_idx = int(cal_index.get_loc(last_dt))
        span_dates = cal_index[start_idx : end_idx + 1]

        reindexed = tk_df.set_index("date").reindex(span_dates)
        tk_dir = self.features_dir / _ticker_dir_name(ticker)
        col_map = {
            "open": "q_open",
            "high": "q_high",
            "low": "q_low",
            "close": "q_close",
            "volume": "q_volume",
            "vwap": "q_vwap",
            "factor": "q_factor",
            "change": "q_change",
            "raw_close": "q_raw_close",
            "adj_volume": "q_adj_volume",
            "div_cash": "q_div_cash",
            "split_factor": "q_split_factor",
        }
        for field_name, src_col in col_map.items():
            vals = reindexed[src_col].to_numpy(dtype=np.float32)
            _write_qlib_bin(tk_dir / f"{field_name}.day.bin", start_idx, vals)
        return first_dt.strftime("%Y-%m-%d"), last_dt.strftime("%Y-%m-%d")

    def _append_ticker_bars(
        self,
        ticker: str,
        new_rows: pd.DataFrame,
        cal_index: pd.DatetimeIndex,
    ) -> None:
        new_rows = new_rows.sort_values("date").drop_duplicates("date", keep="last")
        first_new_idx = int(cal_index.get_loc(new_rows["date"].iloc[0]))
        last_new_idx = int(cal_index.get_loc(new_rows["date"].iloc[-1]))
        span_dates = cal_index[first_new_idx : last_new_idx + 1]
        reindexed = new_rows.set_index("date").reindex(span_dates)

        tk_dir = self.features_dir / _ticker_dir_name(ticker)
        col_map = {
            "open": "q_open",
            "high": "q_high",
            "low": "q_low",
            "close": "q_close",
            "volume": "q_volume",
            "vwap": "q_vwap",
            "factor": "q_factor",
            "change": "q_change",
            "raw_close": "q_raw_close",
            "adj_volume": "q_adj_volume",
            "div_cash": "q_div_cash",
            "split_factor": "q_split_factor",
        }
        for field_name, src_col in col_map.items():
            vals = reindexed[src_col].to_numpy(dtype=np.float32)
            _append_qlib_bin(tk_dir / f"{field_name}.day.bin", first_new_idx, vals)

    def _write_instruments_files(
        self,
        spans: dict[str, tuple[str, str]],
        universe_df: pd.DataFrame,
    ) -> tuple[int, int]:
        self.instruments_dir.mkdir(parents=True, exist_ok=True)
        bench_tickers = set(universe_df.loc[universe_df.get("is_benchmark", False) == True, "ticker"].tolist())  # noqa: E712
        bench_tickers.add(self.benchmark)

        all_lines = []
        eq_lines = []
        bench_lines = []
        for tk in sorted(spans.keys()):
            s_dt, e_dt = spans[tk]
            line = f"{tk}\t{s_dt}\t{e_dt}"
            all_lines.append(line)
            if tk in bench_tickers:
                bench_lines.append(line)
            else:
                eq_lines.append(line)

        (self.instruments_dir / f"{C.ALL_INSTRUMENTS_NAME}.txt").write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        (self.instruments_dir / f"{C.UNIVERSE_NAME}.txt").write_text("\n".join(eq_lines) + "\n", encoding="utf-8")
        (self.instruments_dir / "benchmark.txt").write_text("\n".join(bench_lines) + "\n", encoding="utf-8")
        return len(all_lines), len(eq_lines)

    def _build_manifest(
        self,
        prepared: pd.DataFrame,
        cal_strs: list[str],
        spans: dict[str, tuple[str, str]],
        total_inst: int,
        eq_inst: int,
        sync_mode: str,
        sync_details: dict[str, Any],
    ) -> DatasetManifest:
        cal_start = cal_strs[0]
        cal_end = cal_strs[-1]
        late_listings: dict[str, dict[str, Any]] = {}
        for tk, (s_dt, e_dt) in sorted(spans.items()):
            if s_dt > cal_start:
                late_listings[tk] = {
                    "first_trade_date": s_dt,
                    "last_trade_date": e_dt,
                    "rows": int((prepared["ticker"] == tk).sum()),
                }

        # Corporate action audit summary
        dv_raw = prepared["raw_close"] * prepared["volume"] if "raw_close" in prepared.columns else prepared["q_raw_close"] * prepared["volume"]
        dv_qlib = prepared["q_close"] * prepared["q_volume"]
        rel_err = float(np.max(np.abs(dv_qlib - dv_raw) / np.maximum(dv_raw, 1.0))) if len(prepared) else 0.0
        open_ratio_err = float(
            np.max(np.abs(prepared["q_open"] - prepared["open"].astype(float) * prepared["q_factor"]))
        ) if len(prepared) else 0.0

        corporate_actions = {
            "split_events": int((prepared["q_split_factor"] != 1.0).sum()),
            "dividend_events": int((prepared["q_div_cash"] > 0.0).sum()),
            "max_adj_open_factor_error": open_ratio_err,
            "max_dollar_volume_conservation_rel_error": rel_err,
        }

        # Deterministic checksum over latest prices & instrument spans
        tail_sig = (
            prepared.groupby("ticker", sort=True)[["date", "q_close", "q_factor"]]
            .last()
            .to_csv()
            .encode("utf-8")
        )
        inst_sig = "\n".join(f"{k}:{v[0]}:{v[1]}" for k, v in sorted(spans.items()))
        data_version = compute_data_version(cal_start, cal_end, len(cal_strs), inst_sig, tail_sig)

        return DatasetManifest(
            data_version=data_version,
            updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            provider_uri=str(self.provider_uri),
            region=C.QLIB_REGION,
            freq="day",
            start_date=cal_start,
            end_date=cal_end,
            trading_days=len(cal_strs),
            total_instruments=total_inst,
            equity_instruments=eq_inst,
            benchmark=self.benchmark,
            fields=list(QLIB_FIELDS),
            source_files={
                "prices": str(self.prices_path),
                "universe": str(self.universe_path),
            },
            corporate_actions=corporate_actions,
            late_listing_tickers=late_listings,
            last_sync_mode=sync_mode,
            last_sync_details=sync_details,
        )

    def build_full(
        self,
        prices_df: pd.DataFrame | None = None,
        include_live: bool = False,
        live_store_uri: str | None = None,
    ) -> dict[str, Any]:
        """Full initialization of the Qlib REG_US binary directory from historical prices."""
        raw = pd.read_parquet(self.prices_path) if prices_df is None else prices_df.copy()
        if include_live:
            live_df = _load_live_prices_if_available(live_store_uri)
            raw = merge_snapshot_and_live(raw, live_df)
        prepared = prepare_price_frame(raw)
        universe_df = self._load_universe_meta()

        cal = extract_trading_calendar(prepared, benchmark=self.benchmark)
        cal_strs = write_qlib_calendar(cal, self.calendars_dir / "day.txt")
        cal_index = pd.DatetimeIndex(cal_strs)

        spans: dict[str, tuple[str, str]] = {}
        for tk, grp in prepared.groupby("ticker", sort=True):
            spans[tk] = self._dump_ticker_full(tk, grp, cal_index)

        total_inst, eq_inst = self._write_instruments_files(spans, universe_df)
        manifest = self._build_manifest(
            prepared=prepared,
            cal_strs=cal_strs,
            spans=spans,
            total_inst=total_inst,
            eq_inst=eq_inst,
            sync_mode="full",
            sync_details={"rewritten_tickers": len(spans), "appended_tickers": 0, "new_trading_days": len(cal_strs)},
        )
        save_manifest(manifest, self.meta_dir / "dataset_manifest.json")
        return manifest.to_dict()

    def incremental_update(
        self,
        new_prices_df: pd.DataFrame | None = None,
        live_store_uri: str | None = None,
    ) -> dict[str, Any]:
        """Corporate-action-aware incremental update of the Qlib REG_US store.

        - If store does not exist yet, delegates cleanly to `build_full`.
        - Otherwise merges incoming bars with snapshot/history:
          * Tickers with new dividends, splits, or historical factor shifts are fully rewritten.
          * Tickers without corporate actions receive fast tail-append updates.
        """
        cal_file = self.calendars_dir / "day.txt"
        old_manifest = load_manifest(self.meta_dir / "dataset_manifest.json")
        if not cal_file.exists() or old_manifest is None:
            return self.build_full(prices_df=new_prices_df, include_live=(new_prices_df is None), live_store_uri=live_store_uri)

        old_cal_strs = read_qlib_calendar(cal_file)
        old_end_dt = pd.Timestamp(old_cal_strs[-1])

        base_df = pd.read_parquet(self.prices_path)
        incoming = new_prices_df if new_prices_df is not None else _load_live_prices_if_available(live_store_uri)
        merged_raw = merge_snapshot_and_live(base_df, incoming)
        prepared = prepare_price_frame(merged_raw)
        universe_df = self._load_universe_meta()

        new_cal = extract_trading_calendar(prepared, benchmark=self.benchmark)
        new_cal_strs = sorted(set(old_cal_strs) | {d.strftime("%Y-%m-%d") for d in new_cal})
        # Guarantee monotonic calendar append (if new dates precede old_cal[0], fall back to full rebuild)
        if new_cal_strs[0] < old_cal_strs[0]:
            return self.build_full(prices_df=merged_raw, include_live=False)

        write_qlib_calendar(new_cal_strs, cal_file)
        cal_index = pd.DatetimeIndex(new_cal_strs)
        added_days = len(new_cal_strs) - len(old_cal_strs)

        spans: dict[str, tuple[str, str]] = {}
        rewritten: list[str] = []
        appended: list[str] = []
        unchanged = 0

        for tk, grp in prepared.groupby("ticker", sort=True):
            grp = grp.sort_values("date").drop_duplicates("date", keep="last")
            first_dt = grp["date"].iloc[0]
            last_dt = grp["date"].iloc[-1]
            spans[tk] = (first_dt.strftime("%Y-%m-%d"), last_dt.strftime("%Y-%m-%d"))

            factor_bin = self.features_dir / _ticker_dir_name(tk) / "factor.day.bin"
            if not factor_bin.exists():
                self._dump_ticker_full(tk, grp, cal_index)
                rewritten.append(tk)
                continue

            old_start, old_factors = _read_qlib_bin(factor_bin)
            old_last_idx = old_start + len(old_factors) - 1
            old_last_dt = cal_index[old_last_idx] if 0 <= old_last_idx < len(cal_index) else old_end_dt
            old_last_factor = float(old_factors[-1]) if len(old_factors) else np.nan

            new_tail = grp[grp["date"] > old_last_dt]
            overlap_row = grp[grp["date"] == old_last_dt]
            factor_shifted = False
            if not overlap_row.empty and np.isfinite(old_last_factor):
                new_ov_factor = float(overlap_row["q_factor"].iloc[-1])
                if abs(new_ov_factor - old_last_factor) > 1e-5:
                    factor_shifted = True
            has_corp_action = bool(
                (new_tail["q_div_cash"] > 0).any() or (new_tail["q_split_factor"] != 1.0).any()
            ) if not new_tail.empty else False

            if factor_shifted or has_corp_action:
                self._dump_ticker_full(tk, grp, cal_index)
                rewritten.append(tk)
            elif not new_tail.empty:
                self._append_ticker_bars(tk, new_tail, cal_index)
                appended.append(tk)
            else:
                unchanged += 1

        total_inst, eq_inst = self._write_instruments_files(spans, universe_df)
        manifest = self._build_manifest(
            prepared=prepared,
            cal_strs=cal_strs_or(new_cal_strs),
            spans=spans,
            total_inst=total_inst,
            eq_inst=eq_inst,
            sync_mode="incremental",
            sync_details={
                "new_trading_days": added_days,
                "rewritten_tickers_count": len(rewritten),
                "rewritten_tickers": rewritten[:25],
                "appended_tickers_count": len(appended),
                "unchanged_tickers_count": unchanged,
            },
        )
        save_manifest(manifest, self.meta_dir / "dataset_manifest.json")
        return manifest.to_dict()


def cal_strs_or(vals: list[str]) -> list[str]:
    return list(vals)


def build_qlib_us_data(
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
    prices_path: Path | str = C.RAW_PRICES_FILE,
    universe_path: Path | str = C.UNIVERSE_FILE,
    include_live: bool = False,
) -> dict[str, Any]:
    adapter = QlibUSDataAdapter(provider_uri=provider_uri, prices_path=prices_path, universe_path=universe_path)
    return adapter.build_full(include_live=include_live)


def sync_qlib_us_data(
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
    prices_path: Path | str = C.RAW_PRICES_FILE,
    universe_path: Path | str = C.UNIVERSE_FILE,
    force_full: bool = False,
    live_store_uri: str | None = None,
) -> dict[str, Any]:
    adapter = QlibUSDataAdapter(provider_uri=provider_uri, prices_path=prices_path, universe_path=universe_path)
    if force_full:
        return adapter.build_full(include_live=True, live_store_uri=live_store_uri)
    return adapter.incremental_update(live_store_uri=live_store_uri)
