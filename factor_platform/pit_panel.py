"""Point-in-Time Wide Panel Builder for Dynamic Universes.

Bridges Phase 2's `PITDataStore` (DuckDB 2.0 + Parquet Lakehouse) to Phase 3's vectorized
factor computation, evaluation, and multi-objective mining engine.

Core Guarantees:
1. OS-independent reads via `PITDataStore` / `LakehouseCatalog` (no stale container paths).
2. Strict `active_mask`: `(trade_date x security_id)` boolean matrix that is True ONLY when
   `security_id` is an active member of `universe_id` on `trade_date` AND has an observed
   non-delisted price bar (zero zombie post-delisting fill).
3. True 2D PIT sector matrix (`sectors_2d`) reflecting historical 2016/2018/2023 GICS changes.
4. True bi-temporal TTM & single-quarter fundamental panel across all 18 concepts in
   `fundamentals_pit`, aligned strictly on `available_trade_date <= trade_date` (respecting
   historical restatements published on/before `trade_date` and NEVER leaking future revisions).
5. Explicit coverage-scope tagging: distinguishes full-universe PIT fields (`sp500_pit_full`)
   from legacy 99-stock LM filing tone (`core99_text_subset`) to prevent systematic bias.
6. Multi-horizon forward returns (`1, 5, 10, 20, 60` trading days) aligned to realistic
   T+1 open execution (`open_{t+1+h} / open_{t+1} - 1`) AND close-to-close reference returns.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from pit_data.catalog import LakehouseCatalog
from pit_data.store import PITDataStore

log = logging.getLogger("factor_platform.pit_panel")

FLOW_CONCEPTS: tuple[str, ...] = (
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "rd",
    "cfo",
    "capex",
    "dividends",
    "buybacks",
)

STOCK_CONCEPTS: tuple[str, ...] = (
    "assets",
    "current_assets",
    "liabilities",
    "current_liabilities",
    "equity",
    "cash",
    "long_term_debt",
)


@dataclass
class PITWidePanel:
    universe_id: str
    snapshot_id: str
    start_date: str
    end_date: str
    dates: pd.DatetimeIndex
    securities: list[str]
    security_to_ticker: dict[str, str]
    core99_mask: np.ndarray  # bool array (len(securities),)
    active_mask: pd.DataFrame  # (dates x securities) bool
    sectors_2d: pd.DataFrame  # (dates x securities) str
    sector_codes_2d: np.ndarray  # (T, N) int32
    sector_vocab: list[str]
    fields: dict[str, pd.DataFrame]  # all DSL fields (dates x securities, float32)
    raw_close: pd.DataFrame
    split_factor: pd.DataFrame
    fwd_ret_exec: dict[int, pd.DataFrame]  # T+1 open -> T+1+h open (primary zero-leakage target)
    fwd_ret_close: dict[int, pd.DataFrame]  # T close -> T+h close (Alphalens reference)
    regime_high_vol: pd.Series  # bool indexed by dates (expanding median VIX, zero lookahead)
    regime_bear: pd.Series  # bool indexed by dates (SPY < 200d SMA, zero lookahead)
    style_factors: dict[str, pd.DataFrame]  # z_beta, z_size, z_vol, z_mom (dates x securities)
    field_coverage_scope: dict[str, str] = field(default_factory=dict)

    def dsl_data(self, end_date: str | pd.Timestamp | None = None) -> dict[str, object]:
        """Return dict ready for `dsl.evaluate(...)`, optionally truncated strictly to `<= end_date`."""
        if end_date is None:
            d: dict[str, object] = dict(self.fields)
            d[dsl.ACTIVE_MASK_KEY] = self.active_mask
            d[dsl.SECTORS_2D_KEY] = self.sectors_2d
            d[dsl.SECTORS_CODES_KEY] = self.sector_codes_2d
            return d
        ts = pd.Timestamp(end_date)
        idx = self.dates <= ts
        d = {k: v.loc[idx] for k, v in self.fields.items()}
        d[dsl.ACTIVE_MASK_KEY] = self.active_mask.loc[idx]
        d[dsl.SECTORS_2D_KEY] = self.sectors_2d.loc[idx]
        d[dsl.SECTORS_CODES_KEY] = self.sector_codes_2d[idx]
        return d

    def slice_dates(self, start: str | None = None, end: str | None = None) -> pd.DatetimeIndex:
        m = np.ones(len(self.dates), dtype=bool)
        if start is not None:
            m &= self.dates >= pd.Timestamp(start)
        if end is not None:
            m &= self.dates <= pd.Timestamp(end)
        return self.dates[m]


def _build_bitemporal_fundamentals(
    fund_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    securities: list[str],
    pit_mode: str = "latest_as_of",
) -> dict[str, pd.DataFrame]:
    """Build true Point-in-Time bi-temporal TTM flows, quarterly flows, and balance-sheet wide matrices.

    Rules:
    - Every observation becomes usable ONLY on `available_trade_date` (exact NYSE calendar date after
      UTC `acceptance_datetime_utc` / session rules from Phase 2).
    - `pit_mode == 'latest_as_of'`: when a company later restates a prior period, the original value
      remains in effect until the restatement's `available_trade_date`, from which day onward the
      restated value takes effect (true bi-temporal knowledge!).
    - `pit_mode == 'first_reported'`: keeps only the first filing for each `(security_id, concept, period_start, period_end)`.
    - Quarterly flows are computed via fiscal-year YTD differencing (`Q1=YTD1`, `Q2=YTD2-YTD1`, ..., `Q4=FY-YTD3`)
      or direct standalone ~90-day rows, then summed over 4 consecutive quarters for TTM.
    """
    empty = {k: pd.DataFrame(np.nan, index=dates, columns=securities, dtype=np.float32) for k in dsl.FUNDAMENTAL_FIELDS if k != "mcap"}
    if fund_df.empty:
        return empty

    f = fund_df.copy()
    f["avail"] = pd.to_datetime(f["available_trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["p_end"] = pd.to_datetime(f["period_end"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["p_start"] = pd.to_datetime(f["period_start"], errors="coerce").dt.tz_localize(None).dt.normalize()
    f["pub"] = pd.to_datetime(f["published_at"], errors="coerce", utc=True)
    f["val"] = pd.to_numeric(f["value"], errors="coerce")
    f = f.dropna(subset=["security_id", "concept", "avail", "p_end", "val"])
    f = f[f["security_id"].isin(securities)]
    if f.empty:
        return empty

    # Sort strictly by availability time
    f = f.sort_values(["security_id", "concept", "avail", "pub"])

    def _pivot_asof(series_df: pd.DataFrame, val_col: str) -> pd.DataFrame:
        if series_df.empty:
            return pd.DataFrame(np.nan, index=dates, columns=securities, dtype=np.float32)
        sub = series_df.dropna(subset=[val_col]).sort_values(["avail", "p_end"])
        w = sub.pivot_table(index="avail", columns="security_id", values=val_col, aggfunc="last")
        union_idx = w.index.union(dates).sort_values()
        return w.reindex(union_idx).ffill().reindex(index=dates, columns=securities).astype(np.float32)

    out: dict[str, pd.DataFrame] = {}

    # 1. Balance-sheet stock concepts (point-in-time instant values)
    stock_df = f[f["concept"].isin(STOCK_CONCEPTS)].copy()
    if pit_mode == "first_reported":
        stock_df = stock_df.drop_duplicates(["security_id", "concept", "p_end"], keep="first")
    for concept in ("assets", "equity", "cash", "long_term_debt"):
        sub = stock_df[stock_df["concept"] == concept]
        target_name = "debt" if concept == "long_term_debt" else concept
        out[target_name] = _pivot_asof(sub, "val")

    # 2. Shares outstanding
    sh_df = f[f["concept"] == "shares_outstanding"].copy()
    if pit_mode == "first_reported":
        sh_df = sh_df.drop_duplicates(["security_id", "p_end"], keep="first")
    out["shares"] = _pivot_asof(sh_df, "val")

    # 3. Flow concepts: build quarterly & TTM strictly honoring `avail`
    flow_df = f[f["concept"].isin(FLOW_CONCEPTS)].copy()
    flow_df["dur"] = (flow_df["p_end"] - flow_df["p_start"]).dt.days
    flow_df = flow_df[flow_df["dur"].between(75, 385)].copy()
    if pit_mode == "first_reported":
        flow_df = flow_df.drop_duplicates(["security_id", "concept", "p_start", "p_end"], keep="first")

    # Separate annual (~365d), standalone quarterly (~90d), and YTD (~180d, ~270d)
    # To remain strictly fast & bi-temporal across 685 securities:
    # Prefer direct ~365d annual rows and ~90d standalone quarterly rows; derive missing Q4 = FY - YTD3
    q_rows: list[pd.DataFrame] = []
    ttm_rows: list[pd.DataFrame] = []

    for concept in FLOW_CONCEPTS:
        c = flow_df[flow_df["concept"] == concept]
        if c.empty:
            continue
        # Direct ~90d quarterly filings (most modern XBRL 10-Q rows provide direct 3-month periods!)
        q_direct = c[c["dur"].between(75, 108)].copy()
        # Direct ~365d annual filings
        fy_direct = c[c["dur"].between(345, 385)].copy()
        # Derive Q4 = FY - YTD3 (~255-285d) where same (security_id, p_start) exists
        ytd3 = c[c["dur"].between(250, 290)][["security_id", "p_start", "val", "avail"]].rename(
            columns={"val": "ytd3_val", "avail": "ytd3_avail"}
        )
        if not fy_direct.empty and not ytd3.empty:
            ytd3_dedup = ytd3.sort_values("ytd3_avail").drop_duplicates(["security_id", "p_start"], keep="last")
            q4_m = fy_direct.merge(ytd3_dedup, on=["security_id", "p_start"], how="inner")
            q4_m["val"] = q4_m["val"] - q4_m["ytd3_val"]
            q4_m["avail"] = np.maximum(q4_m["avail"], q4_m["ytd3_avail"])
            q4_m = q4_m[["security_id", "concept", "p_end", "avail", "val"]]
            q_all = pd.concat([q_direct[["security_id", "concept", "p_end", "avail", "val"]], q4_m], ignore_index=True)
        else:
            q_all = q_direct[["security_id", "concept", "p_end", "avail", "val"]].copy()

        q_all = q_all.sort_values(["security_id", "p_end", "avail"])
        # Keep latest reported version per (security_id, p_end, avail)
        q_all = q_all.drop_duplicates(["security_id", "p_end", "avail"], keep="last")
        q_rows.append(q_all)

        # Compute TTM per security strictly by stepping forward in `avail`
        # Fast vectorized approach on deduplicated per-(security_id, p_end) timeline:
        # For each (security_id), sort by p_end and take rolling 4-quarter sum where max gap <= 125d,
        # setting TTM availability = cummax(avail) across the 4 quarters!
        q_latest_per_end = q_all.sort_values(["security_id", "p_end", "avail"]).drop_duplicates(
            ["security_id", "p_end"], keep="last"
        )
        if not q_latest_per_end.empty:
            g = q_latest_per_end.sort_values(["security_id", "p_end"]).copy()
            gap = g.groupby("security_id")["p_end"].diff().dt.days
            ok_step = gap.between(65, 130)
            g["ttm_val"] = g.groupby("security_id")["val"].transform(lambda s: s.rolling(4, min_periods=4).sum())
            g["consec"] = ok_step.groupby(g["security_id"]).transform(lambda s: s.rolling(3, min_periods=3).sum())
            g["avail_ns"] = g["avail"].astype("datetime64[ns]").astype("int64")
            ttm_avail_ns = g.groupby("security_id")["avail_ns"].transform(lambda s: s.rolling(4, min_periods=4).max())
            g["ttm_avail"] = pd.to_datetime(ttm_avail_ns, unit="ns")
            ttm_q = g[g["consec"] == 3][["security_id", "concept", "p_end", "ttm_avail", "ttm_val"]].rename(
                columns={"ttm_avail": "avail", "ttm_val": "val"}
            )
            # Combine with direct 10-K FY rows so banks/annual-only filers still have clean TTM coverage
            fy_sub = fy_direct[["security_id", "concept", "p_end", "avail", "val"]].copy()
            ttm_combined = pd.concat([fy_sub, ttm_q], ignore_index=True)
            ttm_rows.append(ttm_combined)
        elif not fy_direct.empty:
            ttm_rows.append(fy_direct[["security_id", "concept", "p_end", "avail", "val"]].copy())

    ttm_df = pd.concat(ttm_rows, ignore_index=True) if ttm_rows else pd.DataFrame()
    q_df = pd.concat(q_rows, ignore_index=True) if q_rows else pd.DataFrame()

    # Map TTM flow concepts to DSL field names
    for concept in ("revenue", "gross_profit", "operating_income", "net_income", "cfo", "capex", "dividends", "buybacks", "rd"):
        sub = ttm_df[ttm_df["concept"] == concept] if not ttm_df.empty else pd.DataFrame()
        out[concept] = _pivot_asof(sub, "val")

    # Fill gross_profit fallback = revenue - cost_of_revenue where gross_profit is missing
    if not ttm_df.empty:
        cor = _pivot_asof(ttm_df[ttm_df["concept"] == "cost_of_revenue"], "val")
        out["gross_profit"] = out["gross_profit"].fillna(out["revenue"] - cor)

    # Zero-fill optional cash-flow items (capex, dividends, buybacks, rd) only where cfo is known
    has_cfo = out["cfo"].notna()
    for opt in ("capex", "dividends", "buybacks", "rd"):
        out[opt] = out[opt].fillna(0.0).where(has_cfo).astype(np.float32)

    # Single-quarter earnings & revenue plus 4-quarter lag (strictly PIT!)
    for concept in ("net_income", "revenue"):
        sub = q_df[q_df["concept"] == concept].copy() if not q_df.empty else pd.DataFrame()
        if sub.empty:
            out[f"{concept}_q"] = pd.DataFrame(np.nan, index=dates, columns=securities, dtype=np.float32)
            out[f"{concept}_q_lag4"] = pd.DataFrame(np.nan, index=dates, columns=securities, dtype=np.float32)
            continue
        sub = sub.sort_values(["security_id", "p_end", "avail"]).drop_duplicates(["security_id", "p_end"], keep="last")
        sub["lag4"] = sub.groupby("security_id")["val"].shift(4)
        out[f"{concept}_q"] = _pivot_asof(sub, "val")
        out[f"{concept}_q_lag4"] = _pivot_asof(sub, "lag4")

    return out


def _build_filing_event_fields(
    filings_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    securities: list[str],
    abn2: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build full-universe PIT SEC filing cadence, amendment, and PEAD features."""
    n_t, n_s = len(dates), len(securities)
    sec_idx = {s: j for j, s in enumerate(securities)}
    days_since = np.full((n_t, n_s), np.nan, dtype=np.float32)
    n_8k_30d = np.zeros((n_t, n_s), dtype=np.float32)
    has_amend_180d = np.zeros((n_t, n_s), dtype=np.float32)
    pead_car = np.zeros((n_t, n_s), dtype=np.float32)

    if not filings_df.empty:
        fl = filings_df.copy()
        fl["avail"] = pd.to_datetime(fl["available_trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        fl = fl.dropna(subset=["security_id", "avail"])
        fl = fl[fl["security_id"].isin(sec_idx)]
        dates_ns = dates.to_numpy(dtype="datetime64[ns]")
        abn2_arr = abn2.to_numpy(dtype=np.float64)

        for sid, g in fl.groupby("security_id"):
            j = sec_idx[sid]
            forms = g["form"].fillna("").astype(str).str.upper()
            avails = g["avail"].to_numpy(dtype="datetime64[ns]")

            # 10-K / 10-Q days_since_filing
            p_mask = forms.isin(["10-K", "10-Q", "10-K/A", "10-Q/A"]).to_numpy()
            if p_mask.any():
                ev_idx = np.unique(np.searchsorted(dates_ns, np.sort(avails[p_mask]), side="left"))
                ev_idx = ev_idx[(ev_idx >= 0) & (ev_idx < n_t)]
                if len(ev_idx):
                    last_i = np.full(n_t, -1, dtype=np.int32)
                    for ei in ev_idx:
                        last_i[ei:] = ei
                    valid = last_i >= 0
                    days_since[valid, j] = (np.arange(n_t)[valid] - last_i[valid]).astype(np.float32)

            # 8-K count in rolling 30 calendar days (~21 trading days) + PEAD CAR
            k_mask = forms.isin(["8-K", "8-K/A"]).to_numpy()
            if k_mask.any():
                ev_idx = np.searchsorted(dates_ns, np.sort(avails[k_mask]), side="left")
                ev_idx = ev_idx[(ev_idx >= 0) & (ev_idx < n_t)]
                if len(ev_idx):
                    counts = np.bincount(ev_idx, minlength=n_t).astype(np.float32)
                    cs = np.cumsum(counts)
                    win = 21
                    roll = cs.copy()
                    roll[win:] = cs[win:] - cs[:-win]
                    n_8k_30d[:, j] = roll

            # PEAD CAR around 10-Q / 10-K / 8-K release (exponentially decayed half-life ~15 trading days)
            e_mask = (p_mask | k_mask)
            if e_mask.any():
                ev_idx = np.unique(np.searchsorted(dates_ns, np.sort(avails[e_mask]), side="left"))
                ev_idx = ev_idx[(ev_idx >= 0) & (ev_idx < n_t)]
                if len(ev_idx):
                    last_i = np.full(n_t, -1, dtype=np.int32)
                    last_c = np.zeros(n_t, dtype=np.float64)
                    for ei in ev_idx:
                        last_i[ei:] = ei
                        val = abn2_arr[ei, j]
                        if np.isfinite(val):
                            last_c[ei:] = val
                    age = np.arange(n_t) - last_i
                    valid = (last_i >= 0) & (age >= 0) & (age <= 60)
                    pead_car[valid, j] = (last_c[valid] * np.exp(-age[valid] / 15.0)).astype(np.float32)

            # Amendments in last 180 calendar days (~126 trading days)
            a_mask = g.get("is_amendment", pd.Series(False, index=g.index)).fillna(False).astype(bool).to_numpy() | forms.str.endswith("/A").to_numpy()
            if a_mask.any():
                ev_idx = np.unique(np.searchsorted(dates_ns, np.sort(avails[a_mask]), side="left"))
                ev_idx = ev_idx[(ev_idx >= 0) & (ev_idx < n_t)]
                if len(ev_idx):
                    counts = np.bincount(ev_idx, minlength=n_t).astype(np.float32)
                    cs = np.cumsum(counts)
                    win = 126
                    roll = cs.copy()
                    roll[win:] = cs[win:] - cs[:-win]
                    has_amend_180d[:, j] = (roll > 0).astype(np.float32)

    return {
        "days_since_filing": pd.DataFrame(days_since, index=dates, columns=securities, dtype=np.float32),
        "n_8k_30d": pd.DataFrame(n_8k_30d, index=dates, columns=securities, dtype=np.float32),
        "has_amendment_180d": pd.DataFrame(has_amend_180d, index=dates, columns=securities, dtype=np.float32),
        "pead_car": pd.DataFrame(pead_car, index=dates, columns=securities, dtype=np.float32),
    }


def _load_core99_lm_fields(
    dates: pd.DatetimeIndex,
    securities: list[str],
    ticker_to_sec: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Load legacy Loughran-McDonald filing tone columns (explicitly tagged as core99_text_subset)."""
    path = C.ROOT / "data" / "processed" / "model_dataset.parquet"
    out = {k: pd.DataFrame(np.nan, index=dates, columns=securities, dtype=np.float32) for k in dsl.FILING_TEXT_FIELDS}
    if not path.exists():
        return out
    cols = ["date", "ticker"] + [c for c in dsl.FILING_TEXT_FIELDS]
    try:
        df = pd.read_parquet(path, columns=cols)
    except Exception:
        return out
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["security_id"] = df["ticker"].map(ticker_to_sec)
    df = df.dropna(subset=["security_id"])
    for c in dsl.FILING_TEXT_FIELDS:
        w = df.pivot_table(index="date", columns="security_id", values=c, aggfunc="last")
        out[c] = w.reindex(index=dates, columns=securities).astype(np.float32)
    return out


def build_pit_panel(
    universe_id: str = C.PRIMARY_UNIVERSE,
    start_date: str = C.WARMUP_START,
    end_date: str = C.RETROSPECTIVE_END,
    pit_mode: str = "latest_as_of",
    use_cache: bool = True,
    lake_root: Path | None = None,
    market_cap_version: str = "v2",
    market_cap: pd.DataFrame | None = None,
) -> PITWidePanel:
    """Build or load cached Point-in-Time wide panel for `universe_id`.

    `market_cap_version="v1"` is for the frozen forward strategies and the reports they came from. It gets its own
    cache name, so factor values of the two versions never mix.
    `market_cap` (rows like `pit_market_cap`) replaces the stored table, for callers that need days the table does not
    have yet; such a panel is never cached.
    """
    use_cache = use_cache and market_cap is None
    if market_cap_version not in ("v1", "v2"):
        raise ValueError(f"Unknown market cap version {market_cap_version!r}")
    C.ensure_factor_dirs()
    store = PITDataStore(lake_root=lake_root)
    snap = store.catalog.get_snapshot("latest")
    snapshot_id = str(snap.get("snapshot_id", "unknown")) if snap else "unknown"
    mcap_table = "pit_market_cap"
    if market_cap_version == "v1":
        snapshot_id, mcap_table = f"{snapshot_id}_mcv1", "pit_market_cap_v1"

    cache_key = hashlib.sha256(
        f"{universe_id}|{snapshot_id}|{start_date}|{end_date}|{pit_mode}|v1".encode("utf-8")
    ).hexdigest()[:14]
    cache_path = C.PANEL_CACHE_DIR / f"panel_{universe_id}_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        try:
            with open(cache_path, "rb") as fp:
                cached = pickle.load(fp)
            if isinstance(cached, PITWidePanel) and cached.snapshot_id == snapshot_id:
                return cached
        except Exception as exc:
            log.warning("Panel cache load failed (%s), rebuilding...", exc)

    # 1. Load universe membership spans & security master
    spans = store.get_universe_spans(universe_id, start_date=start_date, end_date=end_date)
    if spans.empty:
        raise ValueError(f"No membership spans found for universe '{universe_id}'")

    fixed99_spans = store.get_universe_spans(C.LEGACY_UNIVERSE)
    core99_sids = set(fixed99_spans["security_id"].unique()) if not fixed99_spans.empty else set()

    sm = store.catalog.query_df("SELECT security_id, current_ticker, wiki_sector FROM security_master")
    sec_to_ticker = dict(zip(sm["security_id"], sm["current_ticker"].fillna(sm["security_id"])))
    sec_to_fallback_sector = dict(zip(sm["security_id"], sm["wiki_sector"].fillna("UNKNOWN")))
    ticker_to_sec = {v: k for k, v in sec_to_ticker.items()}

    # 2. Load PIT prices for all candidate securities + SPY benchmark
    univ_sids = sorted(spans["security_id"].unique())
    spy_sid = ticker_to_sec.get("SPY", "SEC_SPY")
    px = store.catalog.query_df(
        """
        SELECT security_id, CAST(trade_date AS DATE) AS trade_date,
               open, high, low, close, volume, adj_open, adj_high, adj_low, adj_close, adj_volume, split_factor
        FROM prices_daily
        WHERE CAST(trade_date AS DATE) >= CAST(? AS DATE)
          AND CAST(trade_date AS DATE) <= CAST(? AS DATE)
        ORDER BY trade_date, security_id
        """,
        [start_date, end_date],
    )
    px["trade_date"] = pd.to_datetime(px["trade_date"]).dt.tz_localize(None).dt.normalize()

    # Separate SPY market benchmark
    spy_px = px[px["security_id"] == spy_sid].drop_duplicates("trade_date", keep="last").set_index("trade_date").sort_index()
    if spy_px.empty:
        # Fallback by ticker via symbol_map
        spy_sids = store.resolve_security("SPY")
        if not spy_sids.empty:
            spy_sid = str(spy_sids["security_id"].iloc[0])
            spy_px = px[px["security_id"] == spy_sid].drop_duplicates("trade_date", keep="last").set_index("trade_date").sort_index()

    eq_px = px[px["security_id"].isin(univ_sids)].copy()
    securities = sorted(eq_px["security_id"].unique())
    dates = pd.DatetimeIndex(sorted(eq_px["trade_date"].unique()))
    if len(dates) == 0 or len(securities) == 0:
        raise ValueError(f"Empty price panel for universe '{universe_id}'")

    def _wide(col: str) -> pd.DataFrame:
        return eq_px.pivot_table(index="trade_date", columns="security_id", values=col, aggfunc="last").reindex(
            index=dates, columns=securities
        )

    open_ = _wide("adj_open").astype(np.float64)
    high = _wide("adj_high").astype(np.float64)
    low = _wide("adj_low").astype(np.float64)
    close = _wide("adj_close").astype(np.float64)
    volume = _wide("adj_volume").astype(np.float64)
    raw_close = _wide("close").astype(np.float64)
    split_factor = _wide("split_factor").fillna(1.0).astype(np.float64)

    # 3. Build strict active_mask AND 2D PIT sector matrix from membership spans
    n_t, n_s = len(dates), len(securities)
    sec_pos = {s: j for j, s in enumerate(securities)}
    active_arr = np.zeros((n_t, n_s), dtype=bool)
    sec_2d_arr = np.full((n_t, n_s), "UNKNOWN", dtype=object)
    dates_ns = dates.to_numpy(dtype="datetime64[ns]")

    for row in spans.itertuples(index=False):
        sid = row.security_id
        if sid not in sec_pos:
            continue
        j = sec_pos[sid]
        s_dt = np.datetime64(pd.Timestamp(row.effective_from).normalize(), "ns")
        e_raw = getattr(row, "effective_to", None)
        if e_raw is None or pd.isna(e_raw):
            e_dt = dates_ns[-1]
        else:
            e_dt = np.datetime64(pd.Timestamp(e_raw).normalize(), "ns")
        i0 = int(np.searchsorted(dates_ns, s_dt, side="left"))
        i1 = int(np.searchsorted(dates_ns, e_dt, side="right"))
        if i1 > i0:
            active_arr[i0:i1, j] = True
            sec_val = getattr(row, "sector_pit", None)
            if not sec_val or pd.isna(sec_val):
                sec_val = sec_to_fallback_sector.get(sid, "UNKNOWN")
            sec_2d_arr[i0:i1, j] = str(sec_val)

    # Intersect membership with actual observed price bar (never include zombie delisted days!)
    has_bar = np.isfinite(close.to_numpy()) & (close.to_numpy() > 0)
    active_arr &= has_bar
    active_mask = pd.DataFrame(active_arr, index=dates, columns=securities)
    sectors_2d = pd.DataFrame(sec_2d_arr, index=dates, columns=securities)
    sector_vocab_arr, inv_codes = np.unique(sec_2d_arr.astype(str), return_inverse=True)
    sector_codes_2d = inv_codes.reshape((n_t, n_s)).astype(np.int32)
    sector_vocab = [str(s) for s in sector_vocab_arr]

    # 4. Derived price/volume fields & SPY benchmark
    returns = close.pct_change(fill_method=None)
    ret_overnight = open_ / close.shift(1) - 1.0
    ret_intraday = close / open_ - 1.0
    vwap = (high + low + close) / 3.0
    dollar_volume = close * volume

    spy_close = spy_px["adj_close"].reindex(dates).ffill()
    spy_ret = spy_close.pct_change(fill_method=None)
    mkt_ret = pd.DataFrame(
        np.repeat(spy_ret.to_numpy(dtype=np.float64)[:, None], n_s, axis=1), index=dates, columns=securities
    )

    # Market beta & 2-day abnormal return (for PEAD and Barra style exposures)
    mkt_var60 = mkt_ret.rolling(60, min_periods=30).var()
    beta60 = returns.rolling(60, min_periods=30).cov(mkt_ret, pairwise=False).div(mkt_var60.where(mkt_var60 > 1e-12))
    abn1 = returns - beta60 * mkt_ret
    abn2 = abn1.rolling(2, min_periods=1).sum()

    # 5. Load PIT fundamentals, PIT market cap, PIT filings, PIT macro
    fund_df = store.catalog.query_df(
        """
        SELECT security_id, concept, value, period_start, period_end, published_at, available_trade_date
        FROM fundamentals_pit
        WHERE CAST(available_trade_date AS DATE) <= CAST(? AS DATE)
        """,
        [end_date],
    )
    fund_fields = _build_bitemporal_fundamentals(fund_df, dates, securities, pit_mode=pit_mode)

    mcap_df = store.catalog.query_df(
        f"""
        SELECT security_id, CAST(trade_date AS DATE) AS trade_date, pit_market_cap_usd AS market_cap
        FROM {mcap_table}
        WHERE CAST(trade_date AS DATE) >= CAST(? AS DATE)
          AND CAST(trade_date AS DATE) <= CAST(? AS DATE)
        """,
        [start_date, end_date],
    )
    if market_cap is not None:
        mcap_df = market_cap.loc[pd.to_datetime(market_cap["trade_date"]).between(start_date, end_date), ["security_id", "trade_date", "pit_market_cap_usd"]].rename(columns={"pit_market_cap_usd": "market_cap"})
    if not mcap_df.empty:
        mcap_df["trade_date"] = pd.to_datetime(mcap_df["trade_date"]).dt.tz_localize(None).dt.normalize()
        mcap = mcap_df.pivot_table(index="trade_date", columns="security_id", values="market_cap", aggfunc="last").reindex(
            index=dates, columns=securities
        )
    else:
        mcap = fund_fields["shares"] * raw_close
    fund_fields["mcap"] = mcap.where(mcap > 0).astype(np.float32)

    filings_df = store.catalog.query_df(
        """
        SELECT security_id, form, is_amendment, available_trade_date
        FROM filings_pit
        WHERE CAST(available_trade_date AS DATE) <= CAST(? AS DATE)
        """,
        [end_date],
    )
    filing_event_fields = _build_filing_event_fields(filings_df, dates, securities, abn2)
    filing_text_fields = _load_core99_lm_fields(dates, securities, ticker_to_sec)

    # Macro PIT series (ALFRED vintages, strictly latest known as of each trade_date)
    macro_df = store.catalog.query_df(
        """
        SELECT series_id, CAST(available_from AS TIMESTAMPTZ) AS available_from, value
        FROM macro_pit
        WHERE series_id IN ('VIXCLS', 'T10Y2Y', 'BAMLH0A0HYM2')
        ORDER BY series_id, available_from
        """
    )
    macro_series: dict[str, pd.Series] = {}
    for sid_name, alias in (("VIXCLS", "vix"), ("T10Y2Y", "term_spread"), ("BAMLH0A0HYM2", "credit_spread")):
        sub = macro_df[macro_df["series_id"] == sid_name].copy()
        if sub.empty:
            s = pd.Series(np.nan, index=dates, dtype=np.float64)
        else:
            sub["avail_dt"] = pd.to_datetime(sub["available_from"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            sub = sub.sort_values(["avail_dt", "available_from"]).drop_duplicates("avail_dt", keep="last")
            raw_s = sub.set_index("avail_dt")["value"].astype(np.float64)
            s = raw_s.reindex(raw_s.index.union(dates).sort_values()).ffill().reindex(dates)
        macro_series[alias] = s

    macro_fields = {
        alias: pd.DataFrame(
            np.repeat(s.to_numpy(dtype=np.float32)[:, None], n_s, axis=1), index=dates, columns=securities
        )
        for alias, s in macro_series.items()
    }

    # Strictly causal expanding-window market regimes (zero lookahead!)
    vix_s = macro_series["vix"]
    vix_expanding_med = vix_s.expanding(min_periods=60).median().fillna(20.0)
    regime_high_vol = (vix_s > vix_expanding_med).fillna(False)
    spy_sma200 = spy_close.rolling(200, min_periods=60).mean()
    regime_bear = (spy_close < spy_sma200).fillna(False)

    # 6. Assemble all DSL fields (float32) & record exact coverage scope
    fields: dict[str, pd.DataFrame] = {
        "open": open_.astype(np.float32),
        "high": high.astype(np.float32),
        "low": low.astype(np.float32),
        "close": close.astype(np.float32),
        "volume": volume.astype(np.float32),
        "vwap": vwap.astype(np.float32),
        "returns": returns.astype(np.float32),
        "ret_overnight": ret_overnight.astype(np.float32),
        "ret_intraday": ret_intraday.astype(np.float32),
        "dollar_volume": dollar_volume.astype(np.float32),
        "mkt_ret": mkt_ret.astype(np.float32),
        **filing_event_fields,
        **fund_fields,
        **macro_fields,
        **filing_text_fields,
    }
    coverage_scope = {k: "core99_text_subset" if k in dsl.FILING_TEXT_FIELDS else "sp500_pit_full" for k in fields}

    # 7. Multi-horizon forward returns (STRICTLY causal execution + Alphalens close reference)
    # Signal computed at close of day t -> Executed at open of t+1 -> Held for h trading days -> Exited at open of t+1+h
    fwd_ret_exec: dict[int, pd.DataFrame] = {}
    fwd_ret_close: dict[int, pd.DataFrame] = {}
    open_t1 = open_.shift(-1)
    for h in C.EVAL_HORIZONS:
        r_exec = (open_.shift(-(1 + h)) / open_t1 - 1.0).replace([np.inf, -np.inf], np.nan)
        r_close = (close.shift(-h) / close - 1.0).replace([np.inf, -np.inf], np.nan)
        # Clip extreme bad ticks (e.g. > +300% or < -95% in single window) while preserving genuine delisting losses
        fwd_ret_exec[h] = r_exec.where(active_mask).clip(-0.99, 3.0).astype(np.float32)
        fwd_ret_close[h] = r_close.where(active_mask).clip(-0.99, 3.0).astype(np.float32)

    # 8. Standardized Barra-like risk style factors (strictly within active universe)
    log_mcap = np.log(fund_fields["mcap"].astype(np.float64)).fillna(np.log1p(dollar_volume.rolling(20, min_periods=10).mean()))
    vol60 = returns.rolling(60, min_periods=30).std()
    mom_12_1 = close.shift(21) / close.shift(252) - 1.0
    style_factors = {
        "beta": dsl.cs_standardize_active(beta60, active_mask),
        "size": dsl.cs_standardize_active(log_mcap, active_mask),
        "vol": dsl.cs_standardize_active(vol60, active_mask),
        "mom": dsl.cs_standardize_active(mom_12_1, active_mask),
    }

    panel = PITWidePanel(
        universe_id=universe_id,
        snapshot_id=snapshot_id,
        start_date=start_date,
        end_date=end_date,
        dates=dates,
        securities=securities,
        security_to_ticker={s: sec_to_ticker.get(s, s) for s in securities},
        core99_mask=np.array([s in core99_sids for s in securities], dtype=bool),
        active_mask=active_mask,
        sectors_2d=sectors_2d,
        sector_codes_2d=sector_codes_2d,
        sector_vocab=sector_vocab,
        fields=fields,
        raw_close=raw_close.astype(np.float32),
        split_factor=split_factor.astype(np.float32),
        fwd_ret_exec=fwd_ret_exec,
        fwd_ret_close=fwd_ret_close,
        regime_high_vol=regime_high_vol,
        regime_bear=regime_bear,
        style_factors=style_factors,
        field_coverage_scope=coverage_scope,
    )

    if use_cache:
        try:
            with open(cache_path, "wb") as fp:
                pickle.dump(panel, fp, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            log.warning("Failed to write panel cache: %s", exc)

    return panel
