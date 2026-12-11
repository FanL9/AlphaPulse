"""Factor definitions shared by the offline snapshot and the daily live update.

The functions reproduce Sections 3-4 of Notebook 2a (calendar alignment, price and
volume factors, SEC filing factors and the daily cross-sectional z-score), so the
web app computes exactly the same features that the models were trained on.
Every factor on day t uses only information available at the close of day t.

    compute_features(prices, tone, filings) -> one row per stock and trading day
"""
import numpy as np
import pandas as pd

BENCHMARK = "SPY"
PRICE_COLS = ["open", "high", "low", "close", "adjOpen", "adjHigh", "adjLow", "adjClose"]

BASE_FACTORS = ["ret_1d", "ret_5d", "ret_20d", "ret_60d", "ret_120d", "mom_12_1", "vol_20d", "vol_60d", "vol_ratio",
                "beta_60d", "hl_range_20d", "rsi_14", "dist_52w_high", "volume_ratio", "log_dollar_vol", "resid_ret_20d"]
TONE_FACTORS = ["lm_negative", "lm_positive", "lm_uncertainty", "lm_litigious", "lm_net_tone", "lm_neg_change"]
FILING_FACTORS = TONE_FACTORS + ["days_since_filing", "n_8k_30d"]
FEATURES = BASE_FACTORS + FILING_FACTORS
Z_FEATURES = ["z_" + f for f in FEATURES]

STALE_DAYS = 200        # no new periodic report for longer than this -> tone is treated as unknown
MIN_HISTORY = 253       # trading days needed for the longest window (52-week high, 12-1 momentum)


def to_ns(df: pd.DataFrame) -> pd.DataFrame:
    """Use one datetime resolution everywhere so that dates from different sources can be joined."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) and not isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].astype("datetime64[ns]")
    return df


def align_to_calendar(prices: pd.DataFrame) -> pd.DataFrame:
    """Re-index every ticker to the SPY trading calendar (Notebook 2a, Sections 3.1 and 3.3).

    Missing days get forward-filled prices and zero volume and are flagged in `was_missing`, so rolling windows
    always span the same number of trading days. High and low are widened to contain open and close.
    """
    prices = to_ns(prices.copy())
    calendar = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == BENCHMARK, "date"].unique()))
    frames = []
    for t, d in prices.groupby("ticker"):
        idx = calendar[calendar >= d.date.min()]
        d = d.drop_duplicates("date", keep="last").set_index("date").reindex(idx)
        d["ticker"] = t
        d["was_missing"] = d["close"].isna()
        d[PRICE_COLS] = d[PRICE_COLS].ffill()
        d[["volume", "adjVolume", "divCash"]] = d[["volume", "adjVolume", "divCash"]].fillna(0)
        d["splitFactor"] = d["splitFactor"].fillna(1)
        frames.append(d.rename_axis("date").reset_index())
    panel = pd.concat(frames, ignore_index=True)
    for o, h, l, c in [("open", "high", "low", "close"), ("adjOpen", "adjHigh", "adjLow", "adjClose")]:
        panel[h] = panel[[o, h, c]].max(axis=1)
        panel[l] = panel[[o, l, c]].min(axis=1)
    return panel


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def price_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Add the 16 price/volume factors (Notebook 2a, Section 4.2). Returns the stock rows only (SPY removed)."""
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["ret_1d"] = panel.groupby("ticker").adjClose.pct_change()
    spy = panel[panel.ticker == BENCHMARK].set_index("date")
    panel = panel[panel.ticker != BENCHMARK].merge(
        spy[["ret_1d", "adjClose"]].rename(columns={"ret_1d": "spy_ret_1d", "adjClose": "spy_close"}),
        left_on="date", right_index=True, how="left")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = panel.groupby("ticker")

    def roll(col, fn, n):
        return g[col].transform(lambda s: getattr(s.rolling(n, min_periods=n), fn)())

    for n in [5, 20, 60, 120]:
        panel[f"ret_{n}d"] = g.adjClose.pct_change(n)
    panel["mom_12_1"] = g.adjClose.shift(21) / g.adjClose.shift(252) - 1
    panel["vol_20d"] = roll("ret_1d", "std", 20)
    panel["vol_60d"] = roll("ret_1d", "std", 60)
    panel["vol_ratio"] = panel.vol_20d / panel.vol_60d
    panel["hl_range"] = (panel.adjHigh - panel.adjLow) / panel.adjClose
    panel["hl_range_20d"] = roll("hl_range", "mean", 20)
    panel["rsi_14"] = g.adjClose.transform(_rsi)
    panel["dist_52w_high"] = panel.adjClose / roll("adjClose", "max", 252) - 1
    panel["volume_ratio"] = roll("adjVolume", "mean", 5) / roll("adjVolume", "mean", 60)
    panel["dollar_vol"] = panel.close * panel.volume
    panel["log_dollar_vol"] = np.log1p(roll("dollar_vol", "mean", 20))
    cov = g[["ret_1d", "spy_ret_1d"]].apply(lambda d: d.ret_1d.rolling(60).cov(d.spy_ret_1d)).reset_index(level=0, drop=True)
    panel["beta_60d"] = cov / g.spy_ret_1d.transform(lambda s: s.rolling(60).var())
    panel["resid_ret_20d"] = panel.ret_20d - panel.beta_60d * g.spy_close.pct_change(20)
    panel.loc[panel.was_missing, "volume_ratio"] = np.nan
    return panel


def filing_factors(panel: pd.DataFrame, tone: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Add the 8 SEC filing factors (Notebook 2a, Section 4.3).

    `tone` holds the Loughran-McDonald word counts of each 10-K/10-Q (filing_text.py), `filings` the filing index
    (sec_index.py). A filing becomes usable on the day after its filing date (point-in-time rule).
    """
    tone = to_ns(tone[tone.status == "ok"].copy())
    filings = to_ns(filings.drop_duplicates("accessionNumber").copy())
    t = tone.sort_values(["ticker", "filingDate"]).copy()
    w = t.mdna_words.clip(lower=1)
    for c in ["negative", "positive", "uncertainty", "litigious"]:
        t[f"lm_{c}"] = t[f"mdna_{c}"] / w
    t["lm_net_tone"] = (t.mdna_positive - t.mdna_negative) / w
    prev = t.groupby(["ticker", "form"])[["lm_negative", "mdna_found"]].shift(1)
    t["lm_neg_change"] = np.where(prev.mdna_found == t.mdna_found, t.lm_negative - prev.lm_negative, np.nan)
    t["available_from"] = t.filingDate + pd.Timedelta(days=1)

    panel = panel.sort_values("date")
    panel = pd.merge_asof(panel, t[["ticker", "available_from", "filingDate", "form"] + TONE_FACTORS]
                          .rename(columns={"form": "last_form"}).sort_values("available_from"),
                          left_on="date", right_on="available_from", by="ticker", direction="backward")
    panel["days_since_filing"] = (panel.date - panel.filingDate).dt.days
    panel.loc[panel.days_since_filing > STALE_DAYS, TONE_FACTORS] = np.nan

    ek = filings[filings.form == "8-K"]
    panel["n_8k_30d"] = 0
    for tk, d in ek.groupby("ticker"):
        f = np.sort(d.filingDate.values)
        m = panel.ticker == tk
        days = panel.loc[m, "date"].values
        panel.loc[m, "n_8k_30d"] = (np.searchsorted(f, days, side="left")
                                    - np.searchsorted(f, days - np.timedelta64(30, "D"), side="left"))
    return panel.sort_values(["ticker", "date"]).reset_index(drop=True)


def cross_sectional_z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Winsorise each factor at the day's 1st/99th percentile across stocks, then z-score it (Section 4.5)."""
    q = df.groupby("date")[cols].quantile([0.01, 0.99]).unstack()
    lo = q.xs(0.01, axis=1, level=1).reindex(df.date).values
    hi = q.xs(0.99, axis=1, level=1).reindex(df.date).values
    x = pd.DataFrame(np.clip(df[cols].values, lo, hi), columns=cols, index=df.index)
    grp = x.groupby(df.date)
    return ((x - grp.transform("mean")) / grp.transform("std")).add_prefix("z_")


def compute_features(prices: pd.DataFrame, tone: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Raw and z-scored factors for every stock and trading day covered by `prices` (which must include SPY).

    Rows inside a stock's first year have missing long-window factors; the caller decides which days to keep.
    """
    panel = price_factors(align_to_calendar(prices))
    panel = filing_factors(panel, tone, filings)
    return pd.concat([panel, cross_sectional_z(panel, FEATURES)], axis=1)
