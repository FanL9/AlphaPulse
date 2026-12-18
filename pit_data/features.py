"""Unified Point-in-Time Feature Engineering & Walk-Forward Model Training Engine.

Shared by `fixed_99`, `sector_top9_pit`, `sp500_pit`, and any `custom_*` universe so every
universe experiment:
1. Reads strictly from `PITDataStore` (zero lookahead, exact NYSE `available_trade_date`).
2. Truncates each security strictly to `[first_trade_date, last_trade_date]` (never forward-fills
   zombie prices after delisting).
3. Computes daily cross-sectional winsorization & z-scores STRICTLY across the active members of
   `universe_id` on day `t`.
4. Trains independent expanding-window walk-forward Ridge, LightGBM, and Ensemble models with a
   5-trading-day purge gap before every OOS test year (never reusing fixed_99 predictions!).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from pit_data.catalog import LakehouseCatalog, write_parquet_atomic
from pit_data.config import BENCHMARK_TICKER, PIT_START_DATE
from pit_data.store import PITDataStore

log = logging.getLogger("pit_data.features")

BENCHMARK_FACTOR_COLS: list[str] = [
    # 16 price/volume technical & risk factors
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "ret_120d",
    "mom_12_1",
    "vol_20d",
    "vol_60d",
    "vol_ratio",
    "beta_60d",
    "hl_range_20d",
    "rsi_14",
    "dist_52w_high",
    "volume_ratio",
    "log_dollar_vol",
    "resid_ret_20d",
    # 8 PIT SEC filing & fundamental factors (strictly available_trade_date <= trade_date)
    "days_since_filing",
    "n_8k_30d",
    "has_amendment_180d",
    "book_to_price_pit",
    "earnings_yield_pit",
    "roe_pit",
    "debt_to_assets_pit",
    "cash_to_assets_pit",
]

ENHANCED_EXTRA_COLS: list[str] = [
    # 8 additional PIT cross-sectional alpha & interaction factors (total 32 for Enhanced)
    "sharpe_60d",
    "idio_vol_20d",
    "rev_5d_vol_adj",
    "mom_60_5",
    "amihud_20d",
    "dollar_vol_trend",
    "gross_margin_pit",
    "asset_growth_pit",
]


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))


def _cross_sectional_z_active(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Winsorize 1%/99% and z-score STRICTLY within each trade_date's active universe members."""
    out = df.copy()
    z_cols = {}
    for c in cols:
        vals = pd.to_numeric(out[c], errors="coerce")
        grp = vals.groupby(out["trade_date"])
        lo = grp.transform(lambda s: s.quantile(0.01) if s.notna().sum() >= 5 else s.min())
        hi = grp.transform(lambda s: s.quantile(0.99) if s.notna().sum() >= 5 else s.max())
        clipped = vals.clip(lower=lo, upper=hi)
        mu = clipped.groupby(out["trade_date"]).transform("mean")
        sd = clipped.groupby(out["trade_date"]).transform("std").replace(0, np.nan)
        z_cols[f"z_{c}"] = ((clipped - mu) / sd).astype(np.float32)
    z_df = pd.DataFrame(z_cols, index=out.index)
    return pd.concat([out, z_df], axis=1)


def _prepare_pit_fundamentals_wide(
    fund_df: pd.DataFrame,
    trade_dates_by_sid: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Join latest-as-of PIT balance-sheet & flow values strictly by `available_trade_date <= trade_date`."""
    if fund_df.empty:
        return pd.DataFrame()

    f = fund_df.copy()
    f["avail_dt"] = pd.to_datetime(f["available_trade_date"]).dt.tz_localize(None).dt.normalize()
    f["period_end_dt"] = pd.to_datetime(f["period_end"]).dt.tz_localize(None).dt.normalize()

    # For each (security_id, concept, avail_dt), keep latest period_end & latest published_at
    f = f.sort_values(["security_id", "concept", "avail_dt", "period_end_dt", "published_at"])
    needed = {"assets", "equity", "cash", "long_term_debt", "net_income", "revenue", "gross_profit"}
    f = f[f["concept"].isin(needed)].copy()
    if f.empty:
        return pd.DataFrame()

    # Flow annualization approximation: keep annual (10-K/20-F) or 4*quarterly single-quarter if duration ~90d
    f["p_start_dt"] = pd.to_datetime(f["period_start"], errors="coerce")
    f["dur_days"] = (f["period_end_dt"] - f["p_start_dt"]).dt.days
    is_flow = f["concept"].isin({"net_income", "revenue", "gross_profit"})
    f["val_ann"] = f["value"]
    q_mask = is_flow & f["dur_days"].between(75, 105)
    f.loc[q_mask, "val_ann"] = f.loc[q_mask, "value"] * 4.0
    h_mask = is_flow & f["dur_days"].between(165, 195)
    f.loc[h_mask, "val_ann"] = f.loc[h_mask, "value"] * 2.0
    m9_mask = is_flow & f["dur_days"].between(255, 285)
    f.loc[m9_mask, "val_ann"] = f.loc[m9_mask, "value"] * (4.0 / 3.0)

    # Collapse per (security_id, avail_dt, concept)
    f = f.drop_duplicates(["security_id", "concept", "avail_dt"], keep="last")
    piv = f.pivot_table(index=["security_id", "avail_dt"], columns="concept", values="val_ann", aggfunc="last").reset_index()
    for c in needed:
        if c not in piv.columns:
            piv[c] = np.nan

    # Compute lagged assets (1 year prior filing) for asset growth strictly without lookahead
    piv = piv.sort_values(["security_id", "avail_dt"])
    piv["assets_ff"] = piv.groupby("security_id")["assets"].ffill()
    piv["assets_prev_4"] = piv.groupby("security_id")["assets_ff"].shift(4)
    piv["asset_growth_pit"] = (piv["assets_ff"] / piv["assets_prev_4"].replace(0, np.nan)) - 1.0
    for c in needed:
        piv[c] = piv.groupby("security_id")[c].ffill()

    piv = piv.sort_values("avail_dt")
    return piv


def build_universe_feature_dataset(
    universe_id: str,
    store: PITDataStore | None = None,
    snapshot_id: str | None = None,
    start_date: str = PIT_START_DATE,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Build complete PIT feature & target table strictly for `universe_id`."""
    store = store or PITDataStore()
    cat = store.catalog
    snap = cat.get_snapshot(snapshot_id)
    snap_id = snap["snapshot_id"] if snap else "unsnapshotted"

    spans = store.get_universe_spans(universe_id, start_date=start_date, end_date=end_date, require_price_coverage=True)
    if spans.empty:
        raise ValueError(f"Universe '{universe_id}' has no covered membership spans.")

    sids = sorted(spans["security_id"].astype(str).unique().tolist())
    sm = cat.read_table("security_master")
    spy_rows = sm[sm["current_ticker"] == BENCHMARK_TICKER]
    spy_sid = str(spy_rows["security_id"].iloc[0]) if not spy_rows.empty else None
    all_sids = sorted(set(sids) | ({spy_sid} if spy_sid else set()))

    log.info("Building PIT features for universe=%s (%d covered securities)...", universe_id, len(sids))
    prices = store.get_prices(security_ids=all_sids, start_date=start_date, end_date=end_date)
    if prices.empty:
        raise ValueError(f"No price data available for universe '{universe_id}'.")
    prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.tz_localize(None).dt.normalize()
    prices = prices.sort_values(["security_id", "trade_date"]).reset_index(drop=True)

    # Benchmark SPY returns for beta & residual return
    spy_df = prices[prices["security_id"] == spy_sid][["trade_date", "adj_close"]].rename(
        columns={"adj_close": "spy_close"}
    ) if spy_sid else pd.DataFrame(columns=["trade_date", "spy_close"])
    spy_df = spy_df.sort_values("trade_date").drop_duplicates("trade_date")
    spy_df["spy_ret_1d"] = spy_df["spy_close"].pct_change()
    spy_df["spy_ret_20d"] = spy_df["spy_close"].pct_change(20)
    spy_df["spy_var_60d"] = spy_df["spy_ret_1d"].rolling(60, min_periods=20).var()

    # Load PIT filings & fundamentals & pit_market_cap
    filings = cat.read_table("filings_pit")
    if not filings.empty:
        filings = filings[filings["security_id"].isin(sids)].copy()
        filings["avail_dt"] = pd.to_datetime(filings["available_trade_date"]).dt.tz_localize(None).dt.normalize()

    fundamentals = cat.read_table("fundamentals_pit")
    if not fundamentals.empty:
        fundamentals = fundamentals[fundamentals["security_id"].isin(sids)].copy()

    mcap_df = cat.read_table("pit_market_cap")
    if not mcap_df.empty:
        mcap_df = mcap_df[mcap_df["security_id"].isin(sids)][["security_id", "trade_date", "pit_market_cap_usd"]].copy()
        mcap_df["trade_date"] = pd.to_datetime(mcap_df["trade_date"]).dt.tz_localize(None).dt.normalize()

    fund_piv = _prepare_pit_fundamentals_wide(fundamentals, {})

    # Pre-index filings per security_id for fast O(N log M) searchsorted
    periodic_by_sid: dict[str, np.ndarray] = {}
    ek_by_sid: dict[str, np.ndarray] = {}
    amend_by_sid: dict[str, np.ndarray] = {}
    if not filings.empty:
        for sid, gf in filings.groupby("security_id"):
            per = gf[gf["form"].isin(["10-K", "10-Q", "10-K/A", "10-Q/A", "20-F"])]["avail_dt"].dropna().sort_values().values
            if len(per):
                periodic_by_sid[str(sid)] = per
            ek = gf[gf["form"].isin(["8-K", "8-K/A"])]["avail_dt"].dropna().sort_values().values
            if len(ek):
                ek_by_sid[str(sid)] = ek
            am = gf[gf["is_amendment"] == True]["avail_dt"].dropna().sort_values().values  # noqa: E712
            if len(am):
                amend_by_sid[str(sid)] = am

    fund_by_sid = {str(sid): g.sort_values("avail_dt") for sid, g in fund_piv.groupby("security_id")} if not fund_piv.empty else {}

    # Compute per-security features STRICTLY within each stock's real trading dates (no zombie ffill!)
    eq_prices = prices[prices["security_id"].isin(sids)].merge(spy_df, on="trade_date", how="left")
    if not mcap_df.empty:
        eq_prices = eq_prices.merge(mcap_df, on=["security_id", "trade_date"], how="left")
    else:
        eq_prices["pit_market_cap_usd"] = np.nan

    parts: list[pd.DataFrame] = []
    for sid, g in eq_prices.groupby("security_id", sort=False):
        g = g.sort_values("trade_date").reset_index(drop=True)
        if len(g) < 65:
            continue
        c = g["adj_close"].astype(float)
        h = g["adj_high"].astype(float)
        l = g["adj_low"].astype(float)
        v = g["volume"].astype(float)
        rc = g["close"].astype(float)

        ret_1d = c.pct_change(1)
        g["ret_1d"] = ret_1d
        g["ret_5d"] = c.pct_change(5)
        g["ret_20d"] = c.pct_change(20)
        g["ret_60d"] = c.pct_change(60)
        g["ret_120d"] = c.pct_change(120)
        g["mom_12_1"] = c.shift(21) / c.shift(252) - 1.0
        g["vol_20d"] = ret_1d.rolling(20, min_periods=10).std()
        g["vol_60d"] = ret_1d.rolling(60, min_periods=20).std()
        g["vol_ratio"] = g["vol_20d"] / g["vol_60d"].replace(0, np.nan)
        cov60 = ret_1d.rolling(60, min_periods=20).cov(g["spy_ret_1d"])
        g["beta_60d"] = cov60 / g["spy_var_60d"].replace(0, np.nan)
        g["hl_range_20d"] = ((h - l) / c.replace(0, np.nan)).rolling(20, min_periods=10).mean()
        g["rsi_14"] = _rsi(c, 14)
        g["dist_52w_high"] = c / c.rolling(252, min_periods=60).max() - 1.0
        v20 = v.rolling(20, min_periods=5).mean()
        v60 = v.rolling(60, min_periods=15).mean()
        g["volume_ratio"] = v20 / v60.replace(0, np.nan)
        dvol = (rc * v).clip(lower=0.0)
        g["log_dollar_vol"] = np.log1p(dvol.rolling(20, min_periods=5).mean())
        g["resid_ret_20d"] = g["ret_20d"] - g["beta_60d"] * g["spy_ret_20d"]

        # 8 Enhanced alpha factors
        g["sharpe_60d"] = (ret_1d.rolling(60, min_periods=20).mean() / g["vol_60d"].replace(0, np.nan)) * np.sqrt(252.0)
        idio_daily = ret_1d - g["beta_60d"].fillna(1.0) * g["spy_ret_1d"].fillna(0.0)
        g["idio_vol_20d"] = idio_daily.rolling(20, min_periods=10).std()
        g["rev_5d_vol_adj"] = -g["ret_5d"] / g["vol_20d"].replace(0, np.nan)
        g["mom_60_5"] = c.shift(5) / c.shift(60) - 1.0
        g["amihud_20d"] = (ret_1d.abs() / (dvol.replace(0, np.nan) / 1e6)).rolling(20, min_periods=10).mean()
        g["dollar_vol_trend"] = np.log1p(dvol.rolling(5, min_periods=3).mean()) - g["log_dollar_vol"]

        # Filing timing factors strictly by available_trade_date <= trade_date
        days_arr = g["trade_date"].values
        per_arr = periodic_by_sid.get(str(sid))
        if per_arr is not None and len(per_arr):
            idx = np.searchsorted(per_arr, days_arr, side="right") - 1
            valid = idx >= 0
            dsf = np.full(len(g), np.nan, dtype=np.float64)
            dsf[valid] = ((days_arr[valid] - per_arr[idx[valid]]) / np.timedelta64(1, "D")).astype(np.float64)
            g["days_since_filing"] = dsf
        else:
            g["days_since_filing"] = np.nan

        ek_arr = ek_by_sid.get(str(sid))
        if ek_arr is not None and len(ek_arr):
            g["n_8k_30d"] = (
                np.searchsorted(ek_arr, days_arr, side="right")
                - np.searchsorted(ek_arr, days_arr - np.timedelta64(30, "D"), side="right")
            ).astype(np.float64)
        else:
            g["n_8k_30d"] = 0.0

        am_arr = amend_by_sid.get(str(sid))
        if am_arr is not None and len(am_arr):
            cnt_am = (
                np.searchsorted(am_arr, days_arr, side="right")
                - np.searchsorted(am_arr, days_arr - np.timedelta64(180, "D"), side="right")
            )
            g["has_amendment_180d"] = (cnt_am > 0).astype(np.float64)
        else:
            g["has_amendment_180d"] = 0.0

        # Bi-temporal fundamental ratios via merge_asof on avail_dt <= trade_date
        gf = fund_by_sid.get(str(sid))
        if gf is not None and not gf.empty:
            m = pd.merge_asof(
                g[["trade_date"]],
                gf[["avail_dt", "assets", "equity", "cash", "long_term_debt", "net_income", "revenue", "gross_profit", "asset_growth_pit"]],
                left_on="trade_date",
                right_on="avail_dt",
                direction="backward",
            )
            mc = g["pit_market_cap_usd"].replace(0, np.nan)
            g["book_to_price_pit"] = m["equity"].values / mc.values
            g["earnings_yield_pit"] = m["net_income"].values / mc.values
            g["roe_pit"] = m["net_income"].values / m["equity"].replace(0, np.nan).values
            g["debt_to_assets_pit"] = m["long_term_debt"].values / m["assets"].replace(0, np.nan).values
            g["cash_to_assets_pit"] = m["cash"].values / m["assets"].replace(0, np.nan).values
            g["gross_margin_pit"] = m["gross_profit"].values / m["revenue"].replace(0, np.nan).values
            g["asset_growth_pit"] = m["asset_growth_pit"].values
        else:
            for col in (
                "book_to_price_pit",
                "earnings_yield_pit",
                "roe_pit",
                "debt_to_assets_pit",
                "cash_to_assets_pit",
                "gross_margin_pit",
                "asset_growth_pit",
            ):
                g[col] = np.nan

        # 5-trading-day forward return target (strictly within stock's actual trading bars; if stock
        # delists in <5 days, uses return to final bar so training never drops late-life crashes!)
        c_fwd5 = c.shift(-5)
        tail_fallback = c.iloc[-1]
        is_delist_tail = g["is_delist_day"].any()
        if is_delist_tail:
            # For the final 1-5 trading days before delisting, realized return is to the final observed price
            c_fwd5 = c_fwd5.fillna(tail_fallback)
        g["target_ret_5d"] = (c_fwd5 / c) - 1.0
        # Drop very last bar where 0-day return would be meaningless
        g.loc[g.index[-1], "target_ret_5d"] = np.nan

        parts.append(g)

    panel = pd.concat(parts, ignore_index=True)

    # STRICT Universe Membership Filter: keep ONLY (security_id, trade_date) inside active universe intervals!
    spans_c = spans[["security_id", "effective_from", "effective_to", "sector_pit", "ticker_at_date"]].copy()
    spans_c["eff_s"] = pd.to_datetime(spans_c["effective_from"])
    spans_c["eff_e"] = pd.to_datetime(spans_c["effective_to"]).fillna(pd.Timestamp("2099-12-31"))

    # Use DuckDB range join for instant exact interval filtering
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.register("panel_v", panel)
        con.register("spans_v", spans_c)
        filtered = con.execute(
            """
            SELECT p.*, s.sector_pit, s.ticker_at_date AS universe_ticker
            FROM panel_v p
            INNER JOIN spans_v s
              ON p.security_id = s.security_id
             AND p.trade_date >= s.eff_s
             AND p.trade_date <= s.eff_e
            """
        ).df()
    finally:
        con.close()

    filtered = filtered.drop_duplicates(["security_id", "trade_date"], keep="last").sort_values(
        ["trade_date", "security_id"]
    ).reset_index(drop=True)

    # Active-universe-only cross-sectional winsorization & z-scoring
    all_raw_factors = BENCHMARK_FACTOR_COLS + ENHANCED_EXTRA_COLS
    filtered = _cross_sectional_z_active(filtered, all_raw_factors)

    # Attach Qlib instrument code mapping (resolved cleanly in qlib_engine/data/pit_bridge.py)
    out_dir = cat.features_root / universe_id / snap_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "model_dataset.parquet"
    keep_cols = (
        ["security_id", "trade_date", "ticker_at_date", "universe_ticker", "sector_pit", "adj_close", "target_ret_5d"]
        + [f"z_{c}" for c in all_raw_factors]
    )
    dataset = filtered[keep_cols].copy()
    write_parquet_atomic(dataset, ds_path)
    log.info(
        "Saved PIT feature dataset for %s -> %s (%d rows, %d securities, %s..%s)",
        universe_id,
        ds_path,
        len(dataset),
        dataset["security_id"].nunique(),
        dataset["trade_date"].min().date(),
        dataset["trade_date"].max().date(),
    )
    return dataset, ds_path


def train_walk_forward_models(
    dataset: pd.DataFrame,
    universe_id: str,
    snapshot_id: str,
    sid_to_qlib_code: dict[str, str],
    oos_years: tuple[int, ...] = (2024, 2025, 2026),
    purge_days: int = 7,
    catalog: LakehouseCatalog | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Train expanding-window Ridge, LightGBM & Ensemble models strictly on `dataset` (zero leakage).

    For each OOS test year Y in (2024, 2025, 2026):
      - Training window: trade_date <= (Y-1)-12-31 minus `purge_days` calendar days (purges 5d target overlap)
      - Cross-sectional 1%/99% target clipping computed STRICTLY on training rows only
      - Generates out-of-sample predictions for both Benchmark (24 factors) and Enhanced (32 factors)
        for Ridge, LightGBM, and their cross-sectional z-score Ensemble.
    """
    cat = catalog or LakehouseCatalog()
    df = dataset.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.normalize()
    df["year"] = df["trade_date"].dt.year

    bench_z = [f"z_{c}" for c in BENCHMARK_FACTOR_COLS]
    enh_z = bench_z + [f"z_{c}" for c in ENHANCED_EXTRA_COLS]

    pred_rows: list[pd.DataFrame] = []

    for feat_set_name, feat_cols in [("benchmark", bench_z), ("enhanced", enh_z)]:
        X_all = df[feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
        y_all = df["target_ret_5d"].to_numpy(dtype=np.float64)

        oos_parts: list[pd.DataFrame] = []
        for yr in oos_years:
            test_mask = (df["year"] == yr).to_numpy(bool)
            if test_mask.sum() == 0:
                continue
            cutoff = pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=purge_days)
            train_mask = ((df["trade_date"] <= cutoff) & df["target_ret_5d"].notna()).to_numpy(bool)
            if train_mask.sum() < 500:
                continue

            # Winsorize training targets cross-sectionally ONLY on training rows
            tr_df = df.loc[train_mask, ["trade_date", "target_ret_5d"]].copy()
            q = tr_df.groupby("trade_date")["target_ret_5d"].quantile([0.01, 0.99]).unstack()
            lo = q[0.01].reindex(tr_df["trade_date"]).to_numpy()
            hi = q[0.99].reindex(tr_df["trade_date"]).to_numpy()
            y_tr = np.clip(y_all[train_mask], lo, hi)
            X_tr = X_all[train_mask]
            X_te = X_all[test_mask]

            # 1. Ridge (L2 regularized linear model)
            ridge = Ridge(alpha=1000.0)
            ridge.fit(X_tr, y_tr)
            p_ridge = ridge.predict(X_te)

            # 2. LightGBM (conservative regularized GBDT matching AlphaPulse specs)
            lgbm = lgb.LGBMRegressor(
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                min_child_samples=80,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=42 + yr,
                n_jobs=4,
                verbose=-1,
            )
            lgbm.fit(X_tr, y_tr)
            p_lgb = lgbm.predict(X_te)

            te_meta = df.loc[test_mask, ["trade_date", "security_id", "ticker_at_date", "target_ret_5d"]].copy()
            te_meta["p_ridge"] = p_ridge
            te_meta["p_lgb"] = p_lgb

            # 3. Cross-sectional rank-z Ensemble (50% Ridge + 50% LightGBM, rescaled to Ridge std)
            def _cs_z(s: pd.Series) -> pd.Series:
                sd = s.std()
                return (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 1e-12 else s * 0.0

            zr = te_meta.groupby("trade_date")["p_ridge"].transform(_cs_z)
            zl = te_meta.groupby("trade_date")["p_lgb"].transform(_cs_z)
            r_std = te_meta.groupby("trade_date")["p_ridge"].transform("std").fillna(0.01)
            te_meta["p_ens"] = 0.5 * (zr + zl) * r_std
            oos_parts.append(te_meta)

        if not oos_parts:
            continue
        cat_oos = pd.concat(oos_parts, ignore_index=True)
        for model_key, col_p in [("ridge", "p_ridge"), ("lgb", "p_lgb"), ("ensemble", "p_ens")]:
            cand = pd.DataFrame(
                {
                    "date": cat_oos["trade_date"],
                    "security_id": cat_oos["security_id"],
                    "ticker": cat_oos["security_id"].map(sid_to_qlib_code).fillna(cat_oos["ticker_at_date"]),
                    "candidate": f"{model_key}|{feat_set_name}",
                    "pred": cat_oos[col_p].astype(np.float64),
                    "actual": cat_oos["target_ret_5d"].astype(np.float64),
                }
            )
            pred_rows.append(cand)

    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()

    # Compute OOS predictive metrics (daily RankIC, ICIR, hit rate) per candidate
    metrics_by_model: dict[str, Any] = {}
    if not preds_df.empty:
        for cand_name, g in preds_df.groupby("candidate"):
            valid = g.dropna(subset=["pred", "actual"])
            daily_ic = []
            for _, gd in valid.groupby("date"):
                if len(gd) >= 10:
                    ic_val = spearmanr(gd["pred"], gd["actual"]).statistic
                    if np.isfinite(ic_val):
                        daily_ic.append(float(ic_val))
            arr = np.asarray(daily_ic, dtype=float)
            mean_ic = float(arr.mean()) if len(arr) else 0.0
            std_ic = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            hit = float((np.sign(valid["pred"]) == np.sign(valid["actual"])).mean()) if len(valid) else 0.0
            metrics_by_model[str(cand_name)] = {
                "n_rows": int(len(g)),
                "n_dates": int(g["date"].nunique()),
                "n_securities": int(g["security_id"].nunique()),
                "mean_rank_ic": round(mean_ic, 5),
                "icir": round(mean_ic / std_ic if std_ic > 1e-12 else 0.0, 4),
                "hit_rate": round(hit, 4),
            }

    out_dir = cat.features_root / universe_id / snapshot_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "oos_predictions.parquet"
    write_parquet_atomic(preds_df, pred_path)
    (out_dir / "training_metrics.json").write_text(
        json.dumps({"universe_id": universe_id, "snapshot_id": snapshot_id, "models": metrics_by_model}, indent=2),
        encoding="utf-8",
    )
    log.info("Trained walk-forward models for %s -> %s (%s)", universe_id, pred_path, metrics_by_model)
    return preds_df, metrics_by_model, pred_path
