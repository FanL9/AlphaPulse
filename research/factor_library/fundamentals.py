"""Point-in-time fundamentals from the SEC XBRL company facts (data/raw/fundamentals_xbrl.parquet).

Rules, so that a value is only used once it was public:
  * every reported number is taken from the filing that FIRST reported it (later restatements are ignored),
    and it becomes usable on the day after that filing's date (as the filing-tone factors);
  * flows (revenue, earnings, cash flow) are turned into fiscal quarters from the year-to-date values of
    10-Qs and 10-Ks (Q1 = YTD1, Q2 = YTD2 - YTD1, ..., Q4 = annual - YTD3) and summed over the last four
    quarters (trailing twelve months, TTM);
  * stocks (assets, equity, ...) are the balance-sheet values at each period end;
  * shares outstanding are split-adjusted to each day with Tiingo's split factors, so a stock split between
    two filings does not distort the market value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FLOWS = {   # concept -> XBRL tags in order of preference
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "rd": ["ResearchAndDevelopmentExpense"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "dividends": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
}
STOCKS = {
    "assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "liabilities": ["Liabilities"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
}
SHARES = ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"]


def _first_reported(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """For each reporting period keep the value of the filing that reported it first."""
    return df.sort_values("filed").drop_duplicates(keys, keep="first")


def _pick_tag(df: pd.DataFrame, tags: list[str]) -> pd.DataFrame:
    """Per ticker and period, the value of the most preferred tag that is available."""
    d = df[df.tag.isin(tags)].copy()
    d["pref"] = d.tag.map({t: i for i, t in enumerate(tags)})
    return d.sort_values(["pref", "filed"]).drop_duplicates(["ticker", "start", "end"], keep="first")


def quarterly_flows(raw: pd.DataFrame) -> pd.DataFrame:
    """Fiscal-quarter values of every flow concept: ticker, concept, end, value, available (filing date)."""
    d = raw[raw.start.notna() & raw.unit.eq("USD") & raw.form.isin(["10-K", "10-Q", "10-K/A", "10-Q/A"])].copy()
    d["days"] = (d.end - d.start).dt.days
    out = []
    for concept, tags in FLOWS.items():
        c = _first_reported(_pick_tag(d, tags), ["ticker", "start", "end"])
        c = c[c.days.between(80, 380)]
        for (tk, start), g in c.groupby(["ticker", "start"]):        # one fiscal year = one start date
            g = g.sort_values("end")
            g = g[g.days.between(80, 100) | g.days.between(170, 195) | g.days.between(260, 285) | g.days.between(350, 380)]
            if g.empty or not g.days.iloc[0] <= 100:
                continue
            prev_val, prev_avail = 0.0, None
            for _, r in g.iterrows():
                q = r.val - prev_val
                avail = r.filed if prev_avail is None else max(r.filed, prev_avail)
                out.append((tk, concept, r.end, q, avail))
                prev_val, prev_avail = r.val, r.filed
    q = pd.DataFrame(out, columns=["ticker", "concept", "end", "value", "available"])
    return q.drop_duplicates(["ticker", "concept", "end"], keep="first")


def balance_sheet(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw.start.isna() & raw.unit.eq("USD")].copy()
    out = []
    for concept, tags in STOCKS.items():
        c = _first_reported(_pick_tag(d.assign(start=pd.NaT), tags), ["ticker", "end"])
        out.append(c.assign(concept=concept)[["ticker", "concept", "end", "val", "filed"]])
    return pd.concat(out).rename(columns={"val": "value", "filed": "available"})


def shares_outstanding(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw.tag.isin(SHARES) & raw.unit.eq("shares")].copy()
    d["pref"] = d.tag.map({t: i for i, t in enumerate(SHARES)})
    d = d.sort_values(["pref", "filed"]).drop_duplicates(["ticker", "end"], keep="first")
    return d[["ticker", "end", "val", "filed"]].rename(columns={"val": "shares", "filed": "available"})


def point_in_time_table(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker and availability date with the latest TTM flows, balance-sheet values and history
    needed for growth factors (values one year earlier)."""
    q = quarterly_flows(raw)
    rows = []
    for (tk, concept), g in q.groupby(["ticker", "concept"]):
        g = g.sort_values("end").reset_index(drop=True)
        consecutive = g.end.diff().dt.days.between(80, 100)
        ttm = g.value.rolling(4).sum().where(consecutive.rolling(3).sum() == 3)
        avail = g.available.cummax()                      # usable once the latest quarter was reported
        rows.append(pd.DataFrame({"ticker": tk, "concept": concept + "_ttm", "end": g.end, "value": ttm,
                                  "available": avail}))
        # the latest quarter and the same quarter one year earlier (earnings surprise)
        rows.append(pd.DataFrame({"ticker": tk, "concept": concept + "_q", "end": g.end, "value": g.value,
                                  "available": avail}))
    bs = balance_sheet(raw)
    long = pd.concat(rows + [bs], ignore_index=True).dropna(subset=["value"])
    return long


def daily_panel(raw: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Wide (date x ticker) point-in-time values: the latest value usable on each day (filed + 1 day).

    For every concept also `<concept>_lag4`, the value of the period four quarters earlier, as known on that day."""
    long = point_in_time_table(raw)
    long["usable"] = long.available + pd.Timedelta(days=1)
    out = {}
    for concept, g in long.groupby("concept"):
        g = g.sort_values(["ticker", "end"])
        g["lag4"] = g.groupby("ticker").value.shift(4)
        for col, name in [("value", concept), ("lag4", concept + "_lag4")]:
            w = (g.dropna(subset=[col]).sort_values("usable")
                 .pivot_table(index="usable", columns="ticker", values=col, aggfunc="last"))
            out[name] = w.reindex(w.index.union(dates)).ffill().reindex(index=dates, columns=tickers)
    sh = shares_outstanding(raw).assign(usable=lambda d: d.available + pd.Timedelta(days=1))
    w = sh.sort_values("usable").pivot_table(index="usable", columns="ticker", values="shares", aggfunc="last")
    out["shares"] = w.reindex(w.index.union(dates)).ffill().reindex(index=dates, columns=tickers)
    a = (sh.assign(asof=sh.usable).sort_values("usable")
         .pivot_table(index="usable", columns="ticker", values="asof", aggfunc="last"))
    out["shares_asof"] = a.reindex(a.index.union(dates)).ffill().reindex(index=dates, columns=tickers)
    return out


def split_adjusted_shares(shares: pd.DataFrame, shares_asof: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Shares outstanding on each day: the last reported count times the splits since it was reported."""
    cum = split.fillna(1.0).cumprod()
    asof = shares_asof.apply(pd.to_datetime)
    at_report = pd.DataFrame(np.nan, index=cum.index, columns=cum.columns)
    for t in cum.columns:
        idx = cum.index.get_indexer(asof[t].values, method="pad")
        ok = idx >= 0
        at_report.loc[ok, t] = cum[t].values[idx[ok]]
    return shares * cum / at_report
