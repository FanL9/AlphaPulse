"""Step 1c: build the SEC EDGAR filing index for every company in the universe.

Reads each company's submission history from data.sec.gov (recent filings plus
the older "files" pages) and keeps 10-K, 10-Q and 8-K filings (and their
amendments) filed on or after START_DATE. For companies that were reorganised
under a new filer, the predecessor's earlier filings are added as well.

Output: data/raw/filings_index.parquet
"""
import time

import pandas as pd
import requests

from config import RAW, START_DATE, SEC_USER_AGENT, PREDECESSOR_CIKS

FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A", "20-F", "40-F"}
COLS = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form",
        "primaryDocument", "primaryDocDescription", "items"]


def sec_get(session: requests.Session, url: str) -> dict:
    for attempt in range(5):
        r = session.get(url, timeout=60)
        if r.status_code == 200:
            time.sleep(0.15)  # stay well under SEC's 10 requests/second
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()


def company_filings(session: requests.Session, cik: int) -> pd.DataFrame:
    sub = sec_get(session, f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    pages = [pd.DataFrame(sub["filings"]["recent"])]
    for extra in sub["filings"].get("files", []):
        pages.append(pd.DataFrame(sec_get(session, f"https://data.sec.gov/submissions/{extra['name']}")))
    df = pd.concat(pages, ignore_index=True)
    df = df[[c for c in COLS if c in df.columns]]
    df = df[df.form.isin(FORMS) & (df.filingDate >= START_DATE)].copy()
    df.insert(0, "cik", cik)
    return df


def main():
    universe = pd.read_csv(RAW / "universe.csv")
    universe = universe[~universe.is_benchmark]
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    frames = []
    for _, row in universe.iterrows():
        df = company_filings(s, int(row.cik))
        # Add filings from predecessor filers, but only for periods before the
        # successor started filing periodic reports (avoids double counting).
        for old_cik in PREDECESSOR_CIKS.get(row.ticker, []):
            periodic = df[df.form.isin(["10-K", "10-Q"])]
            cutoff = periodic.filingDate.min() if len(periodic) else "9999-12-31"
            old = company_filings(s, old_cik)
            df = pd.concat([df, old[old.filingDate < cutoff]], ignore_index=True)
        df.insert(0, "ticker", row.ticker)
        frames.append(df)
        print(f"{row.ticker:6s} {len(df):5d} filings  " + ", ".join(f"{k}={v}" for k, v in df.form.value_counts().items()), flush=True)
    idx = pd.concat(frames, ignore_index=True)
    idx["filingDate"] = pd.to_datetime(idx.filingDate)
    idx["reportDate"] = pd.to_datetime(idx.reportDate, errors="coerce")
    idx["acceptanceDateTime"] = pd.to_datetime(idx.acceptanceDateTime, errors="coerce", utc=True)
    acc = idx.accessionNumber.str.replace("-", "", regex=False)
    idx["url"] = ("https://www.sec.gov/Archives/edgar/data/" + idx.cik.astype(str) + "/" + acc + "/" + idx.primaryDocument)
    idx.to_parquet(RAW / "filings_index.parquet", index=False)
    print(f"saved {len(idx):,} filings -> {RAW / 'filings_index.parquet'}")
    print(idx.form.value_counts().to_string())


if __name__ == "__main__":
    main()
