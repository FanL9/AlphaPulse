"""Input fields of the factor language and computation of formula factors on any period.

Shared by the factor evaluator (development period only), the model selection and final test
(all dates) and the live prediction pipeline (a recent price window), so that a frozen agent
factor is computed in exactly the same way everywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dsl


def cs_standardize(w: pd.DataFrame) -> pd.DataFrame:
    """Winsorise each day at the 1st/99th percentile, then z-score across stocks (as in notebook 4.5)."""
    lo, hi = w.quantile(0.01, axis=1), w.quantile(0.99, axis=1)
    c = w.clip(lo, hi, axis=0)
    return c.sub(c.mean(axis=1), axis=0).div(c.std(axis=1).where(lambda s: s > 0), axis=0)


def build_fields(px: pd.DataFrame, panel: pd.DataFrame, tickers: list[str],
                 end: pd.Timestamp | None = None, fundamentals: pd.DataFrame | None = None) -> dict:
    """Wide (date x ticker) fields of the factor language.

    px            long daily bars with ticker, date, adjOpen, adjHigh, adjLow, adjClose, adjVolume (SPY included);
                  close and splitFactor are also needed when fundamentals are given
    panel         long rows with ticker, date, sector and the point-in-time filing columns of dsl.FILING_FIELDS
    end           last date to use (the factor evaluator passes the end of the development period)
    fundamentals  raw SEC XBRL company facts (data/raw/fundamentals_xbrl.parquet); when given, the point-in-time
                  fields of dsl.FUNDAMENTAL_FIELDS are added
    """
    px = px.assign(date=px.date.astype("datetime64[ns]"))
    panel = panel.assign(date=panel.date.astype("datetime64[ns]"))
    if end is not None:
        px, panel = px[px.date <= end], panel[panel.date <= end]
    wide = lambda col: px.pivot(index="date", columns="ticker", values=col).reindex(columns=tickers)
    close, open_ = wide("adjClose"), wide("adjOpen")
    fields = {
        "open": open_, "high": wide("adjHigh"), "low": wide("adjLow"), "close": close,
        "volume": wide("adjVolume"),
        "vwap": (wide("adjHigh") + wide("adjLow") + close) / 3,
        "returns": close.pct_change(fill_method=None),
        "ret_overnight": open_ / close.shift(1) - 1,
        "ret_intraday": close / open_ - 1,
        "dollar_volume": close * wide("adjVolume"),
    }
    for f in dsl.FILING_FIELDS:            # point-in-time filing fields as built in notebook section 4
        fields[f] = panel.pivot(index="date", columns="ticker", values=f).reindex(
            index=close.index, columns=tickers).astype(float)
    fields[dsl.SECTORS] = panel.drop_duplicates("ticker").set_index("ticker").sector
    spy = px[px.ticker == "SPY"].set_index("date").adjClose.pct_change()
    fields["mkt_ret"] = pd.DataFrame(np.repeat(spy.reindex(close.index).to_numpy()[:, None], len(tickers), axis=1),
                                     index=close.index, columns=tickers)
    if fundamentals is not None:
        fields.update(fundamental_fields(fundamentals, close.index, tickers, wide("close"), wide("splitFactor")))
    return fields


def fundamental_fields(raw: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str], raw_close: pd.DataFrame,
                       split: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The point-in-time fundamental fields of the factor language (dsl.FUNDAMENTAL_FIELDS), built exactly as
    the fundamental factors of the factor library (research/factor_library)."""
    from research.factor_library.fundamentals import daily_panel, split_adjusted_shares
    P = daily_panel(raw, dates, tickers)
    shares = split_adjusted_shares(P["shares"], P["shares_asof"], split.reindex(index=dates, columns=tickers))
    has_cfo = P["cfo_ttm"].notna()
    zero_if_missing = lambda k: P[k].where(P[k].notna(), 0.0).where(has_cfo)
    out = {"mcap": shares * raw_close.reindex(index=dates, columns=tickers), "shares": shares,
           "assets": P["assets"].where(P["assets"] > 0), "equity": P["equity"], "cash": P["cash"],
           "revenue": P["revenue_ttm"], "net_income": P["net_income_ttm"], "cfo": P["cfo_ttm"],
           "capex": zero_if_missing("capex_ttm"), "dividends": zero_if_missing("dividends_ttm"),
           "buybacks": zero_if_missing("buybacks_ttm"), "rd": zero_if_missing("rd_ttm"),
           "net_income_q": P["net_income_q"], "net_income_q_lag4": P["net_income_q_lag4"]}
    assert set(out) == set(dsl.FUNDAMENTAL_FIELDS)
    return {k: v.astype(float) for k, v in out.items()}


def factor_columns(formulas: dict[str, str], fields: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Standardised formula factors for the (date, ticker) rows, one column per formula, NaN where undefined."""
    calendar = fields["close"].index
    tickers = fields["close"].columns
    i = calendar.get_indexer(rows.date.astype("datetime64[ns]"))
    j = tickers.get_indexer(rows.ticker)
    out = {}
    for name, formula in formulas.items():
        z = cs_standardize(dsl.evaluate(formula, fields)).to_numpy()
        col = np.full(len(rows), np.nan)
        ok = (i >= 0) & (j >= 0)
        col[ok] = z[i[ok], j[ok]]
        out[name] = col
    return pd.DataFrame(out, index=rows.index)
