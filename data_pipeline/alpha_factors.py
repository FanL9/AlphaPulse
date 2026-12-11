"""Institutional alpha factors and Barra-style cross-sectional risk neutralization.

Shared identically by:
  * offline research and model selection (research/model_selection/v3.py, Notebook Task 2a/2b),
  * live serving and forward-test logging (research/model_selection/serving.py, data_pipeline/live_update.py).

Every factor on trading day t uses strictly point-in-time information available at the close of day t:
  1. Event-driven PEAD: 2-day market-adjusted abnormal return around 8-K Item 2.02 earnings releases
     (usable from filingDate + 1 calendar day), exponentially decayed over 60 trading days.
  2. Fundamental surprises & quality (SEC XBRL point-in-time, usable from filed + 1 calendar day):
     standardized revenue surprise, earnings surprise, Sloan cash-flow quality, Novy-Marx gross profitability,
     and free-cash-flow yield.
  3. Microstructure & relative-value anomalies: 5-day industry-relative reversal, 20-day industry momentum,
     20-day overnight-minus-intraday return tug-of-war (Lou, Polk & Skouras 2019), and 20-day idiosyncratic volatility.
  4. Barra-style cross-sectional neutralization: each raw factor is winsorised (1%/99%), z-scored, and regressed
     each day on 11 GICS sector dummies + market beta (60d) + log market cap (fallback: log dollar volume) +
     realised volatility (60d), retaining standardized orthogonal residuals.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XBRL = ROOT / "data" / "raw" / "fundamentals_xbrl.parquet"
RAW_FILINGS = ROOT / "data" / "raw" / "filings_index.parquet"

INST_FACTOR_LABELS = {
    "inst_pead_car_bn": "Post-earnings announcement drift (8-K 2.02 CAR, Barra-neutral)",
    "inst_earn_surp_bn": "Quarterly earnings surprise YoY / market cap (XBRL, Barra-neutral)",
    "inst_rev_surp_bn": "Quarterly revenue surprise YoY / assets (XBRL, Barra-neutral)",
    "inst_cf_quality_bn": "Cash-flow minus accounting earnings / assets (Sloan quality, Barra-neutral)",
    "inst_gross_prof_bn": "Gross profitability / assets (Novy-Marx, Barra-neutral)",
    "inst_fcf_yield_bn": "Free cash flow yield (XBRL, Barra-neutral)",
    "inst_sec_rev_5d_bn": "5-day industry-relative short-term reversal (Barra-neutral)",
    "inst_ind_mom_20d_bn": "20-day industry momentum (Moskowitz-Grinblatt)",
    "inst_ov_minus_intra_bn": "Overnight minus intraday return spread (20d, Barra-neutral)",
    "inst_ivol_20d_bn": "20-day idiosyncratic volatility (Ang et al., Barra-neutral)",
}

INST_COLUMNS = list(INST_FACTOR_LABELS.keys())
# Industry momentum is constant within each GICS sector on day t, so sector dummies would annihilate it;
# it is neutralized only against market beta, size and volatility.
STYLE_ONLY_NEUTRAL = {"inst_ind_mom_20d_bn"}


@lru_cache(maxsize=1)
def load_snapshot_xbrl() -> pd.DataFrame:
    if not RAW_XBRL.exists():
        return pd.DataFrame()
    df = pd.read_parquet(RAW_XBRL)
    for c in ("start", "end", "filed"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    return df


@lru_cache(maxsize=1)
def load_snapshot_filings() -> pd.DataFrame:
    if not RAW_FILINGS.exists():
        return pd.DataFrame()
    df = pd.read_parquet(RAW_FILINGS)
    df["filingDate"] = pd.to_datetime(df.filingDate).astype("datetime64[ns]")
    return df


def merged_xbrl(live_xbrl: pd.DataFrame | None = None) -> pd.DataFrame:
    snap = load_snapshot_xbrl()
    if live_xbrl is None or live_xbrl.empty:
        return snap
    lx = live_xbrl.copy()
    for c in ("start", "end", "filed"):
        if c in lx.columns:
            lx[c] = pd.to_datetime(lx[c], errors="coerce").astype("datetime64[ns]")
    return pd.concat([snap, lx], ignore_index=True).drop_duplicates(
        ["ticker", "taxonomy", "tag", "unit", "start", "end", "filed", "accn"], keep="last"
    )


def merged_filings(live_filings: pd.DataFrame | None = None) -> pd.DataFrame:
    snap = load_snapshot_filings()
    if live_filings is None or live_filings.empty:
        return snap
    lf = live_filings.copy()
    lf["filingDate"] = pd.to_datetime(lf.filingDate).astype("datetime64[ns]")
    if snap.empty:
        return lf.drop_duplicates("accessionNumber", keep="last")
    return pd.concat([snap, lf], ignore_index=True).drop_duplicates("accessionNumber", keep="last")


def cs_winsor_z(w: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional 1%/99% winsorisation followed by daily z-score."""
    x = w.replace([np.inf, -np.inf], np.nan).astype(float)
    lo, hi = x.quantile(0.01, axis=1), x.quantile(0.99, axis=1)
    c = x.clip(lo, hi, axis=0)
    sd = c.std(axis=1).where(lambda s: s > 1e-12)
    return c.sub(c.mean(axis=1), axis=0).div(sd, axis=0)


def barra_neutralize(
    w: pd.DataFrame,
    sectors: pd.Series,
    z_beta: np.ndarray,
    z_size: np.ndarray,
    z_vol: np.ndarray,
    include_sectors: bool = True,
) -> pd.DataFrame:
    """Cross-sectionally orthogonalize a wide (date x ticker) factor against GICS sector + Beta + Size + Volatility."""
    z = cs_winsor_z(w)
    arr = z.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    sec_dum = pd.get_dummies(sectors.reindex(w.columns), dtype=np.float64).to_numpy()
    n_dates = arr.shape[0]
    for t in range(n_dates):
        y = arr[t]
        ok = np.isfinite(y)
        if ok.sum() < 20:
            continue
        styles = np.column_stack([z_beta[t, ok], z_size[t, ok], z_vol[t, ok]])
        X_r = np.column_stack([sec_dum[ok], styles]) if include_sectors else np.column_stack([np.ones(ok.sum()), styles])
        xtx = X_r.T @ X_r + 1e-3 * np.eye(X_r.shape[1])
        coef = np.linalg.solve(xtx, X_r.T @ y[ok])
        res = y[ok] - X_r @ coef
        sd = res.std()
        out[t, ok] = res / sd if sd > 1e-8 else 0.0
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def compute_institutional_wide(
    prices: pd.DataFrame,
    sectors: pd.Series,
    filings: pd.DataFrame | None = None,
    raw_xbrl: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute all 10 Barra-neutralized institutional alpha factors as wide (date x ticker) DataFrames."""
    from research.factor_library.fundamentals import daily_panel, split_adjusted_shares

    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).astype("datetime64[ns]")
    tickers = sorted(t for t in sectors.index if t != "SPY" and t in set(px.ticker))

    wide = lambda col: px.pivot(index="date", columns="ticker", values=col).reindex(columns=tickers)
    close = wide("adjClose")
    open_ = wide("adjOpen")
    dates = close.index

    ret1 = close.pct_change(fill_method=None)
    ret_ov = open_ / close.shift(1) - 1.0
    ret_in = close / open_ - 1.0

    spy_px = px[px.ticker == "SPY"].drop_duplicates("date", keep="last").set_index("date").adjClose.reindex(dates)
    spy_ret = spy_px.pct_change(fill_method=None)
    mkt = pd.DataFrame(np.repeat(spy_ret.to_numpy()[:, None], len(tickers), axis=1), index=dates, columns=tickers)

    mkt_var60 = mkt.rolling(60, min_periods=30).var()
    beta60 = ret1.rolling(60, min_periods=30).cov(mkt, pairwise=False).div(mkt_var60.where(mkt_var60 > 1e-12))
    vol60 = ret1.rolling(60, min_periods=30).std()
    abn1 = ret1 - beta60 * mkt
    abn2 = abn1.rolling(2, min_periods=1).sum()

    # 1. PEAD from 8-K Item 2.02 (earnings release)
    fl = merged_filings(filings)
    pead_w = pd.DataFrame(0.0, index=dates, columns=tickers)
    if not fl.empty and "items" in fl.columns:
        f202 = fl[fl.form.isin(["8-K", "8-K/A"]) & fl["items"].fillna("").astype(str).str.contains("2.02")].copy()
        f202["avail"] = pd.to_datetime(f202.filingDate).dt.normalize() + pd.Timedelta(days=1)
        for tk, g in f202.groupby("ticker"):
            if tk not in close.columns:
                continue
            ev_dates = np.sort(g.avail.to_numpy(dtype="datetime64[ns]"))
            idx = dates.searchsorted(ev_dates, side="left")
            idx = np.unique(idx[(idx >= 0) & (idx < len(dates))])
            if len(idx) == 0:
                continue
            last_idx = np.full(len(dates), -1, dtype=int)
            last_car = np.zeros(len(dates), dtype=float)
            car_vals = abn2[tk].to_numpy()
            for ei in idx:
                last_idx[ei:] = ei
                if np.isfinite(car_vals[ei]):
                    last_car[ei:] = car_vals[ei]
            age = np.arange(len(dates)) - last_idx
            valid = (last_idx >= 0) & (age >= 0) & (age <= 60)
            pead_w.loc[valid, tk] = last_car[valid] * np.exp(-age[valid] / 15.0)

    # 2. XBRL point-in-time surprises & quality
    xbrl = merged_xbrl(raw_xbrl)
    raw_close = wide("close") if "close" in px.columns else close
    split = wide("splitFactor") if "splitFactor" in px.columns else pd.DataFrame(1.0, index=dates, columns=tickers)
    dvol = np.log1p((raw_close * (wide("volume") if "volume" in px.columns else wide("adjVolume"))).rolling(20, min_periods=10).mean())

    if not xbrl.empty:
        # Include earlier snapshot split factors when `prices` is a rolling live window so shares split-adjust identically
        snap_px_path = ROOT / "data" / "raw" / "prices_tiingo.parquet"
        if snap_px_path.exists() and dates.min() > pd.Timestamp("2012-01-01"):
            old_sp = pd.read_parquet(snap_px_path, columns=["ticker", "date", "splitFactor"])
            old_sp["date"] = pd.to_datetime(old_sp.date).astype("datetime64[ns]")
            old_sp = old_sp[old_sp.date < dates.min()]
            if not old_sp.empty:
                old_w = old_sp.pivot(index="date", columns="ticker", values="splitFactor").reindex(columns=tickers)
                full_split = pd.concat([old_w, split]).sort_index()
                full_dates = full_split.index
                P_full = daily_panel(xbrl, full_dates, tickers)
                sh_full = split_adjusted_shares(P_full["shares"], P_full["shares_asof"], full_split)
                P = {k: v.reindex(dates) for k, v in P_full.items()}
                shares = sh_full.reindex(dates)
            else:
                P = daily_panel(xbrl, dates, tickers)
                shares = split_adjusted_shares(P["shares"], P["shares_asof"], split)
        else:
            P = daily_panel(xbrl, dates, tickers)
            shares = split_adjusted_shares(P["shares"], P["shares_asof"], split)
        mcap = (shares * raw_close).where(lambda d: d > 0)
        assets = P["assets"].where(P["assets"] > 0)
        earn_surp = (P["net_income_q"] - P["net_income_q_lag4"]) / mcap
        rev_surp = (P["revenue_q"] - P["revenue_q_lag4"]) / assets
        cf_quality = (P["cfo_ttm"] - P["net_income_ttm"]) / assets
        gross_prof = P["gross_profit_ttm"].fillna(P["revenue_ttm"] - P["cost_of_revenue_ttm"]) / assets
        fcf_yield = (P["cfo_ttm"] - P["capex_ttm"].fillna(0.0)) / mcap
        size_proxy = np.log(mcap).fillna(dvol)
    else:
        nan_df = pd.DataFrame(np.nan, index=dates, columns=tickers)
        earn_surp = rev_surp = cf_quality = gross_prof = fcf_yield = nan_df
        size_proxy = dvol

    # 3. Microstructure & sector-relative factors
    sec = sectors.reindex(tickers)
    sec_mean = lambda w: w.T.groupby(sec).transform("mean").T
    ret5 = close.pct_change(5, fill_method=None)
    ret20 = close.pct_change(20, fill_method=None)
    sec_rev_5d = -(ret5 - sec_mean(ret5))
    ind_mom_20d = sec_mean(ret20)
    ov_minus_intra = ret_ov.rolling(20, min_periods=10).mean() - ret_in.rolling(20, min_periods=10).mean()
    ivol_20d = abn1.rolling(20, min_periods=10).std()

    raw_map = {
        "inst_pead_car_bn": pead_w,
        "inst_earn_surp_bn": earn_surp,
        "inst_rev_surp_bn": rev_surp,
        "inst_cf_quality_bn": cf_quality,
        "inst_gross_prof_bn": gross_prof,
        "inst_fcf_yield_bn": fcf_yield,
        "inst_sec_rev_5d_bn": sec_rev_5d,
        "inst_ind_mom_20d_bn": ind_mom_20d,
        "inst_ov_minus_intra_bn": ov_minus_intra,
        "inst_ivol_20d_bn": ivol_20d,
    }

    z_beta_arr = cs_winsor_z(beta60).fillna(0.0).to_numpy()
    z_size_arr = cs_winsor_z(size_proxy).fillna(0.0).to_numpy()
    z_vol_arr = cs_winsor_z(vol60).fillna(0.0).to_numpy()

    out = {}
    for name, w in raw_map.items():
        out[name] = barra_neutralize(
            w, sec, z_beta_arr, z_size_arr, z_vol_arr, include_sectors=(name not in STYLE_ONLY_NEUTRAL)
        )
    return out


def institutional_columns(
    prices: pd.DataFrame,
    sectors: pd.Series,
    rows: pd.DataFrame,
    cols: list[str] | None = None,
    filings: pd.DataFrame | None = None,
    raw_xbrl: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align Barra-neutralized institutional factors to `(date, ticker)` rows."""
    wide_map = compute_institutional_wide(prices, sectors, filings=filings, raw_xbrl=raw_xbrl)
    wanted = [c for c in (cols or INST_COLUMNS) if c in wide_map]
    if not wanted:
        return pd.DataFrame(index=rows.index)
    sample = wide_map[wanted[0]]
    cal = sample.index
    tks = sample.columns
    ri = cal.get_indexer(pd.to_datetime(rows.date).astype("datetime64[ns]"))
    ci = tks.get_indexer(rows.ticker)
    ok = (ri >= 0) & (ci >= 0)
    res = {}
    for c in wanted:
        arr = wide_map[c].to_numpy(dtype=np.float32)
        col = np.full(len(rows), np.nan, dtype=np.float32)
        col[ok] = arr[ri[ok], ci[ok]]
        res[c] = col
    return pd.DataFrame(res, index=rows.index)
