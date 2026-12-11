"""Filing corpus for RAG: which documents are used, downloading missing text, and section extraction.

10-K: Item 1A (Risk Factors) and Item 7 (MD&A). 10-Q: Part I Item 2 (MD&A). Filings since CORPUS_FROM.
The full text of 10-Ks was saved by data_pipeline/filing_text.py; 10-Q text is downloaded here (resumable).
When no section can be located (for example a bank that puts MD&A in an exhibit), the whole document is used and
flagged with section_found=False, the same rule as in the tone scores.

Usage:
    python -m rag.corpus [workers]       # download the missing 10-Q text
"""
import gzip
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from rag.config import CORPUS_FROM, PROCESSED, TEXT_DIRS
from filing_text import download_text, _WORD  # noqa: E402

FORMS = ["10-K", "10-Q"]
MIN_SECTION_WORDS = {"Item 1A Risk Factors": 500, "Item 7 MD&A": 1000, "Item 2 MD&A": 1000}


def _loose(phrase: str) -> str:
    """Regex for a heading phrase that tolerates words split by stray spaces in the HTML ("RIS K FACTORS")."""
    return r"\s+".join(r"\s?".join(re.escape(c) for c in w) for w in phrase.split())


_D = r"[\s\.\-–—:]*"
_H = r"(?:^|\n)\s*"
_MGMT = _loose("management") + r"\W{0,3}s?\s+" + _loose("discussion")
# section -> (start heading, end headings in order of preference). The headings are more tolerant than the ones
# used for the tone scores in data_pipeline/filing_text.py, which stay unchanged so the snapshot is reproducible.
SECTION_PATTERNS = {
    "Item 1A Risk Factors": (rf"item{_D}1a{_D}{_loose('risk factors')}",
                             [rf"{_H}item{_D}1b{_D}{_loose('unresolved')}",
                              rf"{_H}item{_D}1c{_D}{_loose('cybersecurity')}",
                              rf"{_H}item{_D}2{_D}{_loose('properties')}"]),
    "Item 7 MD&A": (rf"item{_D}7{_D}{_MGMT}",
                    [rf"{_H}item{_D}7a{_D}{_loose('quantitative')}",
                     rf"{_H}item{_D}8{_D}{_loose('financial statements')}"]),
    "Item 2 MD&A": (rf"item{_D}2{_D}{_MGMT}",
                    [rf"{_H}item{_D}3{_D}{_loose('quantitative')}",
                     rf"{_H}item{_D}4{_D}{_loose('controls')}"]),
}


_ITEM_HEADING = re.compile(rf"{_H}item{_D}(\d{{1,2}})([a-c]?)\b", re.I)


def _item_key(number: str, letter: str) -> tuple[int, str]:
    return int(number), letter.lower()


def extract_section(text: str, name: str) -> str | None:
    """Longest span from a section heading to the next end heading.

    Two passes are tried, headings at the start of a line and headings anywhere, and the longer valid span wins.
    A span may not contain the heading of an item that comes *before* the section (for Item 7: Items 1-6). This
    stops a table-of-contents entry or a cross-reference from being stretched over earlier items, while repeated
    page headers of the same item and headers of the next item just before the end are allowed.
    """
    m = re.match(r"Item (\d+)([A-C]?)", name)
    own = _item_key(m.group(1), m.group(2))
    start_pat, end_pats = SECTION_PATTERNS[name]
    ends = [[m.start() for m in re.finditer(p, text, re.I)] for p in end_pats]
    earlier = [m.start() for m in _ITEM_HEADING.finditer(text) if _item_key(*m.groups()) < own]
    best = None
    for head in (_H, ""):
        for sm in re.finditer(rf"{head}({start_pat})", text, re.I):
            s = sm.start(1)
            e = next((e for group in ends for e in group if e > s), None)
            if e is None or any(s < o < e for o in earlier):
                continue
            if best is None or e - s > best[1] - best[0]:
                best = (s, e)
    return text[best[0]:best[1]] if best else None


def filing_list() -> pd.DataFrame:
    """10-K and 10-Q filings since CORPUS_FROM from the filing tone table (one row per filing)."""
    s = pd.read_parquet(PROCESSED / "filing_sentiment.parquet",
                        columns=["ticker", "form", "filingDate", "accessionNumber", "url", "status"])
    s = s[(s.status == "ok") & s.form.isin(FORMS) & (s.filingDate >= CORPUS_FROM)].drop(columns="status")
    s = s.drop_duplicates("accessionNumber").sort_values(["ticker", "filingDate"]).reset_index(drop=True)
    s["path"] = [text_path(r.ticker, r.form, r.filingDate) for r in s.itertuples()]
    return s


def text_path(ticker: str, form: str, filing_date) -> Path:
    return TEXT_DIRS[form] / f"{ticker}_{form}_{pd.Timestamp(filing_date):%Y-%m-%d}.txt.gz"


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(text)
    tmp.replace(path)                     # never leave a half-written file behind


def read_text(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def download_missing(filings: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    """Download every filing whose text file is missing; returns the filings that still failed."""
    todo = filings[~filings.path.map(Path.exists)]
    print(f"{len(filings)} filings, {len(todo)} to download", flush=True)
    failed, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(download_text, r.url): r for r in todo.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            text, status = f.result()
            if text is None:
                failed.append({"accessionNumber": r.accessionNumber, "status": status})
            else:
                save_text(r.path, text)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(failed)


def sections(text: str, form: str) -> list[tuple[str, str, bool]]:
    """(section name, section text, section_found) for the parts of a filing used in the corpus."""
    names = ["Item 1A Risk Factors", "Item 7 MD&A"] if form == "10-K" else ["Item 2 MD&A"]
    parts = [(name, extract_section(text, name)) for name in names]
    found = [(name, s, True) for name, s in parts
             if s and len(_WORD.findall(s)) >= MIN_SECTION_WORDS[name]]
    return found or [("Full document", text, False)]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    filings = filing_list()
    failed = download_missing(filings, workers)
    print(f"failed: {len(failed)}" + (f"\n{failed.to_string()}" if len(failed) else ""))


if __name__ == "__main__":
    main()
