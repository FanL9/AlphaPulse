"""SPY's own quarterly holdings (SEC Form N-PORT-P): the point-in-time source for SPY sector weights.

The fund reports every position at quarter end and the filing becomes public about 60 days later. A filing is
used only from the first session after its SEC acceptance time. N-PORT lists names, CUSIPs and share counts but
no tickers, so each position is matched to the PIT S&P 500 members by its reported price per share.

  D:\\DataMining\\.venv\\Scripts\\python.exe -m pit_data.providers.spy_holdings     # fetch filings not stored yet
"""
from __future__ import annotations

import difflib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from pit_data.config import LAKE_RAW

SPY_CIK = 884394
NPORT_DIR = LAKE_RAW / "sec_nport_spy"
INDEX_NAME = "index.json"
SINCE_REPORT_DATE = "2025-09-30"
_NS = {"n": "http://www.sec.gov/edgar/nport"}


def filing_url(accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{SPY_CIK}/{accession.replace('-', '')}/primary_doc.xml"


def _get(url: str):
    """GET with the project's SEC client; retries only gateway errors."""
    from pit_data.providers.sec_edgar import _sec_session

    for wait in (1, 4, None):
        resp = _sec_session().get(url, timeout=60)
        if resp.status_code not in (502, 503, 504) or wait is None:
            resp.raise_for_status()
            return resp
        time.sleep(wait)


def fetch_filings(folder: Path = NPORT_DIR, since: str = SINCE_REPORT_DATE) -> list[dict]:
    """Download N-PORT-P filings that are not stored yet, with the project's SEC client."""
    from pit_data.providers.sec_edgar import SEC_SUBMISSIONS_URL

    folder.mkdir(parents=True, exist_ok=True)
    recent = _get(SEC_SUBMISSIONS_URL.format(cik=SPY_CIK)).json()["filings"]["recent"]
    index = []
    for form, acc, report, accepted in zip(recent["form"], recent["accessionNumber"], recent["reportDate"], recent["acceptanceDateTime"]):
        if form != "NPORT-P" or report < since:
            continue
        path = folder / f"{acc.replace('-', '')}.xml"
        if not path.exists():
            doc = _get(filing_url(acc))
            if b"<invstOrSec>" not in doc.content:
                raise RuntimeError(f"{acc}: not an N-PORT holdings document")
            path.write_bytes(doc.content)
        index.append({"accession": acc, "report_date": report, "accepted_utc": accepted, "file": path.name, "url": filing_url(acc)})
    if not index:
        raise RuntimeError("SEC returned no SPY N-PORT-P filing")
    (folder / INDEX_NAME).write_text(json.dumps(sorted(index, key=lambda x: x["report_date"]), indent=2), encoding="utf-8")
    return index


def load_index(folder: Path = NPORT_DIR) -> list[dict]:
    path = folder / INDEX_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def parse_holdings(path: Path) -> pd.DataFrame:
    """Common-stock positions of one filing: name, cusip, shares, value_usd, price."""
    rows = []
    for h in ET.parse(path).getroot().iterfind(".//n:invstOrSec", _NS):
        if h.findtext("n:assetCat", "", _NS) != "EC":
            continue
        shares, value = float(h.findtext("n:balance", "0", _NS)), float(h.findtext("n:valUSD", "0", _NS))
        if shares > 0 and value > 0:
            rows.append({"name": h.findtext("n:name", "", _NS), "cusip": h.findtext("n:cusip", "", _NS), "shares": shares, "value_usd": value, "price": value / shares})
    return pd.DataFrame(rows)


def _name_key(name: str) -> str:
    return re.sub(r"\b(the|inc|corp|co|plc|ltd|company|corporation|group|holdings|class [a-c])\b|[^a-z0-9 ]", "", str(name).lower()).strip()


def match_to_members(holdings: pd.DataFrame, members: pd.DataFrame, price_tol: float = 2e-5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match on reported price = lake close of the report date; names settle the rare equal prices.

    `members` has security_id, code, company_name, close (unadjusted, on the report date).
    Returns (matched with security_id/code, unmatched positions).
    """
    matched, unmatched, used = [], [], set()
    for h in holdings.sort_values("value_usd", ascending=False).to_dict("records"):
        near = members[((members["close"] / h["price"] - 1).abs() <= price_tol) & ~members["security_id"].isin(used)]
        if near.empty:
            unmatched.append(h)
            continue
        score = near["company_name"].map(lambda n: difflib.SequenceMatcher(None, _name_key(n), _name_key(h["name"])).ratio())
        best = near.loc[score.idxmax()]
        if len(near) > 1 and score.max() < 0.5:
            unmatched.append(h)
            continue
        used.add(best["security_id"])
        matched.append({**h, "security_id": best["security_id"], "code": best["code"], "name_score": float(score.max())})
    return pd.DataFrame(matched), pd.DataFrame(unmatched, columns=holdings.columns)


if __name__ == "__main__":
    for f in fetch_filings():
        print(f["report_date"], "accepted", f["accepted_utc"], f["accession"], len(parse_holdings(NPORT_DIR / f["file"])), "stocks")
