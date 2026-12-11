"""Step 1e: point-in-time company fundamentals from SEC XBRL "company facts".

Downloads https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json for every company (and its
predecessor filers) and keeps the reported values of a fixed list of financial-statement items. Every
value carries the date the filing that reported it was filed, so factors can use only what was public
at the time (point-in-time, like the filing-tone factors).

Output: data/raw/fundamentals_xbrl.parquet, one row per reported value:
    ticker, cik, taxonomy, tag, unit, start, end, val, fy, fp, form, filed, accn
"""
import time

import pandas as pd
import requests

from config import RAW, SEC_USER_AGENT, PREDECESSOR_CIKS

TAGS = {
    "us-gaap": [
        # income statement
        "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax", "CostOfRevenue", "CostOfGoodsAndServicesSold",
        "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "ResearchAndDevelopmentExpense",
        "EarningsPerShareBasic", "EarningsPerShareDiluted", "InterestExpense",
        # balance sheet
        "Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "CashAndCashEquivalentsAtCarryingValue", "LongTermDebt", "LongTermDebtNoncurrent",
        "CommonStockSharesOutstanding",
        # cash flow
        "NetCashProvidedByUsedInOperatingActivities", "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsOfDividends", "PaymentsOfDividendsCommonStock", "PaymentsForRepurchaseOfCommonStock",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],
    "dei": ["EntityCommonStockSharesOutstanding"],
}


def company_facts(session: requests.Session, cik: int) -> pd.DataFrame:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    for attempt in range(5):
        r = session.get(url, timeout=120)
        if r.status_code == 200:
            break
        if r.status_code == 404:
            return pd.DataFrame()
        time.sleep(2 ** attempt)
    r.raise_for_status()
    time.sleep(0.15)                                   # stay well under SEC's 10 requests/second
    facts, rows = r.json().get("facts", {}), []
    for tax, tags in TAGS.items():
        for tag in tags:
            for unit, values in facts.get(tax, {}).get(tag, {}).get("units", {}).items():
                for v in values:
                    rows.append({"taxonomy": tax, "tag": tag, "unit": unit, "start": v.get("start"), "end": v["end"],
                                 "val": v["val"], "fy": v.get("fy"), "fp": v.get("fp"), "form": v.get("form"),
                                 "filed": v["filed"], "accn": v["accn"]})
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(0, "cik", cik)
    return df


def main():
    universe = pd.read_csv(RAW / "universe.csv")
    universe = universe[~universe.is_benchmark]
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    frames = []
    for _, row in universe.iterrows():
        parts = [company_facts(s, int(row.cik))]
        for old in PREDECESSOR_CIKS.get(row.ticker, []):      # older periods reported by a predecessor filer
            parts.append(company_facts(s, old))
        df = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
        if len(df):
            df.insert(0, "ticker", row.ticker)
            frames.append(df)
        print(f"{row.ticker:6s} {len(df):7,d} values, {df.tag.nunique() if len(df) else 0} items", flush=True)
    out = pd.concat(frames, ignore_index=True)
    for c in ["start", "end", "filed"]:
        out[c] = pd.to_datetime(out[c], errors="coerce")
    out["val"] = out.val.astype(float)
    out.to_parquet(RAW / "fundamentals_xbrl.parquet", index=False)
    print(f"saved {len(out):,} values for {out.ticker.nunique()} companies -> {RAW / 'fundamentals_xbrl.parquet'}")


if __name__ == "__main__":
    main()
