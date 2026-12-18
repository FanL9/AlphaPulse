"""Bridge connecting AlphaPulse PIT Lakehouse (DuckDB/Parquet) to Microsoft Qlib REG_US.

Key capabilities:
1. Exports ALL PIT securities (`prices_daily`) into collision-free Qlib REG_US binary format:
   - Unambiguous active/legacy symbols keep their clean ticker code (e.g., `AAPL`, `MSFT`, `SPY`)
     so 100% of Phase 1 experiments, YAML configs, and 14/14 unit tests stay byte-compatible.
   - Recycled historical tickers or delisted collisions get deterministic disambiguated Qlib codes
     (e.g., `MON__2018`, `SIVB__2023`) stored in `meta/qlib_code_map.json`.
   - Prices are NEVER forward-filled past `delist_date` / final traded bar.
2. Materializes native Qlib multi-span `instruments/*.txt` files for ALL universes:
   - `instruments/fixed_99.txt` (and legacy alias `sp500_leaders99.txt`)
   - `instruments/sp500_pit.txt` (true multi-interval S&P 500 membership 2010-present)
   - `instruments/sector_top9_pit.txt` (quarterly PIT market-cap ranked top-9 per active PIT sector)
   - `instruments/custom_*.txt` (any user-defined custom PIT universe)
3. Implements `LakehousePITUniverseProvider(PointInTimeUniverseProvider)` honoring dynamic dates,
   PIT sector transitions (2016/2018/2023), and honest survivorship/coverage metadata.
4. Supports snapshot hash verification & automatic cache invalidation when Lakehouse tables change.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pit_data.catalog import LakehouseCatalog
from pit_data.store import PITDataStore
from qlib_engine import config as C
from qlib_engine.data.adapter import QLIB_FIELDS, _ticker_dir_name, _write_qlib_bin
from qlib_engine.data.calendar import write_qlib_calendar
from qlib_engine.data.feature_bridge import PointInTimeUniverseProvider
from qlib_engine.data.manifest import DatasetManifest, compute_data_version, load_manifest, save_manifest

log = logging.getLogger("qlib_engine.data.pit_bridge")


def assign_qlib_codes(security_master: pd.DataFrame) -> dict[str, str]:
    """Deterministically assign collision-free Qlib instrument codes for every `security_id`.

    - Active/unique tickers retain their clean uppercase ticker (e.g. `AAPL`, `SPY`, `META`).
    - When two economic entities share a ticker (recycled symbols like Monsanto `MON` vs SPAC),
      the active entity keeps `MON` (if active) and historical delisted entities receive
      `<TICKER>__<DELIST_YEAR>` (or `<TICKER>__<SID_SUFFIX>`).
    """
    sm = security_master.copy()
    sm["_active_rank"] = (~sm["is_active"].astype(bool)).astype(int)
    sm = sm.sort_values(["current_ticker", "_active_rank", "security_id"])

    used: set[str] = set()
    sid_to_code: dict[str, str] = {}
    for _, r in sm.iterrows():
        sid = str(r["security_id"])
        tk = str(r["current_ticker"]).upper().strip()
        if tk not in used:
            code = tk
        else:
            yr = str(r.get("delist_date") or r.get("ipo_date") or "HIST")[:4]
            cand = f"{tk}__{yr}"
            if cand in used:
                cand = f"{tk}__{sid[-6:]}"
            code = cand
        used.add(code)
        sid_to_code[sid] = code
    return sid_to_code


def sync_lakehouse_to_qlib(
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
    lake_root: Path | None = None,
    snapshot_id: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Materialize PIT Lakehouse cleaned tables into Qlib REG_US binaries + dynamic instruments."""
    uri = Path(provider_uri)
    cal_dir = uri / "calendars"
    inst_dir = uri / "instruments"
    feat_dir = uri / "features"
    meta_dir = uri / "meta"
    for d in (cal_dir, inst_dir, feat_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    store = PITDataStore(lake_root=lake_root)
    cat = store.catalog
    snap = cat.get_snapshot(snapshot_id)
    snap_id = snap["snapshot_id"] if snap else "unsnapshotted"
    current_hashes = cat.table_hashes()

    bridge_meta_path = meta_dir / "pit_bridge_state.json"
    if not force and bridge_meta_path.exists():
        try:
            old_state = json.loads(bridge_meta_path.read_text(encoding="utf-8"))
            is_valid, stale = cat.check_cache_valid(
                old_state.get("table_hashes", {}),
                ["security_master", "prices_daily", "universe_membership"],
            )
            if is_valid and old_state.get("snapshot_id") == snap_id:
                log.info("Qlib PIT binary cache is fresh for snapshot %s (0 stale tables).", snap_id)
                return {**old_state, "cache_hit": True}
            log.info("Qlib PIT cache invalidated due to changed tables: %s", stale)
        except Exception:
            pass

    sm = cat.read_table("security_master")
    um = cat.read_table("universe_membership")
    prices = store.get_prices(start_date="2010-01-01")
    if sm.empty or prices.empty:
        raise RuntimeError("PIT Lakehouse has no security_master or prices_daily; run `python -m pit_data.pipeline` first.")

    sid_to_code = assign_qlib_codes(sm)
    code_to_sid = {v: k for k, v in sid_to_code.items()}

    # Build authoritative NYSE trading calendar from SPY (fallback to union of all trade dates)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.tz_localize(None).dt.normalize()
    spy_sid = code_to_sid.get("SPY")
    if spy_sid and (prices["security_id"] == spy_sid).any():
        cal_dates = sorted(prices.loc[prices["security_id"] == spy_sid, "trade_date"].unique())
    else:
        cal_dates = sorted(prices["trade_date"].unique())
    cal_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal_dates]
    write_qlib_calendar(cal_strs, cal_dir / "day.txt")
    cal_index = pd.DatetimeIndex(cal_strs)
    cal_pos = {d: i for i, d in enumerate(cal_index)}

    # Dump each security strictly within [first_trade_date, last_trade_date] (NO post-delist forward-fill!)
    spans_by_code: dict[str, tuple[str, str]] = {}
    n_dumped = 0
    for sid, grp in prices.groupby("security_id", sort=False):
        code = sid_to_code.get(str(sid))
        if not code:
            continue
        g = grp.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        g = g[g["trade_date"].isin(cal_pos)]
        if g.empty:
            continue
        first_dt = g["trade_date"].iloc[0]
        last_dt = g["trade_date"].iloc[-1]
        start_idx = cal_pos[first_dt]
        end_idx = cal_pos[last_dt]
        local_cal = cal_index[start_idx : end_idx + 1]
        re = g.set_index("trade_date").reindex(local_cal)

        # Compute Qlib canonical fields (exact dollar volume conservation: $close * $volume == raw_close * raw_vol)
        factor = re["adj_factor"].astype(float)
        adj_c = re["adj_close"].astype(float)
        adj_o = re["adj_open"].astype(float)
        adj_h = re["adj_high"].astype(float)
        adj_l = re["adj_low"].astype(float)
        raw_v = re["volume"].astype(float)
        q_vol = raw_v / factor.replace(0, np.nan)
        q_vwap = (adj_o + adj_h + adj_l + adj_c) / 4.0
        q_change = adj_c.pct_change(fill_method=None)

        tdir = feat_dir / _ticker_dir_name(code)
        field_arrays = {
            "open": adj_o.to_numpy(dtype=np.float32),
            "high": adj_h.to_numpy(dtype=np.float32),
            "low": adj_l.to_numpy(dtype=np.float32),
            "close": adj_c.to_numpy(dtype=np.float32),
            "volume": q_vol.to_numpy(dtype=np.float32),
            "vwap": q_vwap.to_numpy(dtype=np.float32),
            "factor": factor.to_numpy(dtype=np.float32),
            "change": q_change.to_numpy(dtype=np.float32),
            "raw_close": re["close"].astype(float).to_numpy(dtype=np.float32),
            "adj_volume": re["adj_volume"].astype(float).to_numpy(dtype=np.float32),
            "div_cash": re["div_cash"].fillna(0.0).astype(float).to_numpy(dtype=np.float32),
            "split_factor": re["split_factor"].fillna(1.0).astype(float).to_numpy(dtype=np.float32),
        }
        for fname in QLIB_FIELDS:
            _write_qlib_bin(tdir / f"{fname}.day.bin", start_idx, field_arrays[fname])

        spans_by_code[code] = (first_dt.strftime("%Y-%m-%d"), last_dt.strftime("%Y-%m-%d"))
        n_dumped += 1

    # Write instruments/all.txt + instruments/<universe_id>.txt for EVERY universe in universe_membership
    all_lines = [f"{code}\t{s}\t{e}" for code, (s, e) in sorted(spans_by_code.items())]
    (inst_dir / "all.txt").write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    univ_counts: dict[str, int] = {}
    if not um.empty:
        for uid, gu in um.groupby("universe_id"):
            lines = []
            covered_codes = set()
            for _, r in gu.iterrows():
                code = sid_to_code.get(str(r["security_id"]))
                if not code or code not in spans_by_code:
                    continue
                px_s, px_e = spans_by_code[code]
                eff_s = max(str(r["effective_from"])[:10], px_s)
                raw_e = str(r["effective_to"])[:10] if pd.notna(r.get("effective_to")) and r.get("effective_to") else px_e
                eff_e = min(raw_e, px_e)
                if eff_e >= eff_s:
                    lines.append(f"{code}\t{eff_s}\t{eff_e}")
                    covered_codes.add(code)
            lines = sorted(set(lines))
            (inst_dir / f"{uid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            univ_counts[str(uid)] = len(covered_codes)

        # Keep Phase 1 alias `sp500_leaders99.txt` synced with `fixed_99.txt` for 100% backward compatibility!
        fixed_file = inst_dir / "fixed_99.txt"
        if fixed_file.exists():
            (inst_dir / f"{C.UNIVERSE_NAME}.txt").write_text(fixed_file.read_text(encoding="utf-8"), encoding="utf-8")

    # Persist code mapping & bridge state for cache invalidation
    (meta_dir / "qlib_code_map.json").write_text(
        json.dumps({"sid_to_code": sid_to_code, "code_to_sid": code_to_sid}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    inst_sig = "|".join(f"{k}:{s}:{e}" for k, (s, e) in sorted(spans_by_code.items()))
    dv = compute_data_version(
        start_date=cal_strs[0],
        end_date=cal_strs[-1],
        trading_days=len(cal_strs),
        instruments_signature=inst_sig,
        checksum_bytes=json.dumps(current_hashes, sort_keys=True).encode("utf-8"),
    )
    late_listing = {
        code: {"first_trade_date": s, "last_trade_date": e}
        for code, (s, e) in sorted(spans_by_code.items())
        if s > cal_strs[0]
    }
    manifest = DatasetManifest(
        data_version=dv,
        updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provider_uri=str(uri.resolve()),
        region="REG_US",
        freq="day",
        start_date=cal_strs[0],
        end_date=cal_strs[-1],
        trading_days=len(cal_strs),
        total_instruments=n_dumped,
        equity_instruments=max(0, n_dumped - (1 if "SPY" in spans_by_code else 0)),
        benchmark="SPY",
        fields=list(QLIB_FIELDS),
        source_files={"pit_lakehouse": str(cat.lake_root), "snapshot_id": snap_id},
        corporate_actions={"source": "pit_lakehouse_corporate_actions", "snapshot_id": snap_id},
        late_listing_tickers=late_listing,
        survivorship_bias={
            **dict(C.SURVIVORSHIP_BIAS_DISCLOSURE),
            "pit_lakehouse_snapshot": snap_id,
            "pit_universes_available": sorted(univ_counts.keys()),
            "pit_compliance": (
                f"PIT Lakehouse snapshot {snap_id}: supports dynamic `sp500_pit` ({univ_counts.get('sp500_pit', 0)} covered), "
                f"`sector_top9_pit` ({univ_counts.get('sector_top9_pit', 0)} covered), and legacy `fixed_99` control "
                f"({univ_counts.get('fixed_99', 0)} static). Residual free-tier delisted coverage gaps disclosed in Data Center."
            ),
        },
        last_sync_mode="pit_lakehouse_sync",
        last_sync_details={
            "snapshot_id": snap_id,
            "dq_status": snap.get("dq_status") if snap else "UNKNOWN",
            "universes": univ_counts,
        },
    )
    save_manifest(manifest, meta_dir / "dataset_manifest.json")

    state = {
        "snapshot_id": snap_id,
        "qlib_data_version": dv,
        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "table_hashes": current_hashes,
        "instruments_dumped": n_dumped,
        "universes": univ_counts,
        "cache_hit": False,
    }
    bridge_meta_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    log.info("Synced PIT Lakehouse snapshot %s -> Qlib (%d instruments, universes=%s)", snap_id, n_dumped, univ_counts)
    return state


class LakehousePITUniverseProvider(PointInTimeUniverseProvider):
    """Dynamic Point-in-Time universe & sector provider reading from PIT Lakehouse."""

    def __init__(
        self,
        universe_id: str,
        provider_uri: Path | str = C.QLIB_PROVIDER_URI,
        lake_root: Path | None = None,
    ):
        self.universe_id = "fixed_99" if universe_id == C.UNIVERSE_NAME else universe_id
        self.uri = Path(provider_uri)
        self.catalog = LakehouseCatalog(lake_root=lake_root)

        code_map_path = self.uri / "meta" / "qlib_code_map.json"
        if code_map_path.exists():
            self._sid_to_code: dict[str, str] = json.loads(code_map_path.read_text(encoding="utf-8")).get("sid_to_code", {})
        else:
            sm = self.catalog.read_table("security_master")
            self._sid_to_code = assign_qlib_codes(sm) if not sm.empty else {}

        um = self.catalog.read_table("universe_membership")
        self._spans = um[um["universe_id"] == self.universe_id].copy() if not um.empty else pd.DataFrame()
        if not self._spans.empty:
            self._spans["code"] = self._spans["security_id"].map(self._sid_to_code).fillna(self._spans["ticker_at_date"])
            self._spans["eff_s"] = pd.to_datetime(self._spans["effective_from"])
            self._spans["eff_e"] = pd.to_datetime(self._spans["effective_to"]).fillna(pd.Timestamp("2099-12-31"))

    @property
    def has_survivorship_bias(self) -> bool:
        return self.universe_id in ("fixed_99", C.UNIVERSE_NAME)

    def members_on(self, trade_date: str | pd.Timestamp) -> list[str]:
        if self._spans.empty:
            return []
        dt = pd.Timestamp(trade_date).tz_localize(None).normalize()
        sub = self._spans[(self._spans["eff_s"] <= dt) & (self._spans["eff_e"] >= dt)]
        return sorted(sub["code"].dropna().astype(str).unique().tolist())

    def sector_map_on(self, trade_date: str | pd.Timestamp) -> dict[str, str]:
        if self._spans.empty:
            return {}
        dt = pd.Timestamp(trade_date).tz_localize(None).normalize()
        sub = self._spans[(self._spans["eff_s"] <= dt) & (self._spans["eff_e"] >= dt)]
        return dict(zip(sub["code"].astype(str), sub["sector_pit"].fillna("Unknown").astype(str)))

    def sector_map(self) -> dict[str, str]:
        """Latest-interval sector map per code (backward-compatible signature)."""
        if self._spans.empty:
            return {}
        latest = self._spans.sort_values("eff_s").drop_duplicates("code", keep="last")
        return dict(zip(latest["code"].astype(str), latest["sector_pit"].fillna("Unknown").astype(str)))

    def all_codes(self) -> list[str]:
        if self._spans.empty:
            return []
        return sorted(self._spans["code"].dropna().astype(str).unique().tolist())
