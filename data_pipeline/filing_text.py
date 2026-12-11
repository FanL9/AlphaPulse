"""Step 1d: download 10-K / 10-Q filings and score their tone.

For every 10-K and 10-Q in the filing index this script
  1. downloads the primary document from SEC EDGAR,
  2. converts the HTML to plain text (dropping the hidden inline-XBRL header),
  3. extracts the Management's Discussion and Analysis (MD&A) section
     (10-K Item 7, 10-Q Part I Item 2); if it cannot be found, for example when
     a bank incorporates MD&A from an exhibit, the whole document is used and
     the row is flagged,
  4. counts Loughran-McDonald dictionary words (negative, positive, uncertainty,
     litigious, constraining).

The full text of 10-Ks filed since 2023 is also kept (gzip) as the document
collection for the RAG pipeline.

Results are appended to a resumable cache, then written to
data/processed/filing_sentiment.parquet.
"""
import gzip
import html
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from config import RAW, PROCESSED, SEC_USER_AGENT

CACHE = RAW / "_cache_filing_scores.jsonl"
RAG_DIR = RAW / "sec_10k_text"
RAG_FROM = "2023-01-01"
LM_FILE = RAW / "LoughranMcDonald_MasterDictionary_1993-2025.csv"
CATEGORIES = ["Negative", "Positive", "Uncertainty", "Litigious", "Constraining"]

# ---------------------------------------------------------------- text cleaning
_DROP = re.compile(r"<(script|style|ix:header|head)\b.*?</\1>", re.I | re.S)
_HIDDEN = re.compile(r"<div[^>]*display:\s*none[^>]*>.*?</div>", re.I | re.S)
_BLOCK = re.compile(r"<(br|p|div|tr|li|h[1-6]|table|/td|/th)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"[ \t\r\f\v    ​]+")


def html_to_text(raw: str) -> str:
    if "<" not in raw[:5000]:
        return raw
    t = _DROP.sub(" ", raw)
    t = _HIDDEN.sub(" ", t)
    t = _BLOCK.sub("\n", t)
    t = _TAG.sub(" ", t)
    t = html.unescape(t)
    t = _SPACE.sub(" ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t


# ------------------------------------------------------------- MD&A extraction
_DASH = r"[\s\.\-–—:]*"
_APOS = r"\W{0,3}s?"            # Management's / Management’s / mis-decoded quotes
_HEAD = r"(?:^|\n)\s*"          # section headings start a line
MDNA = {  # start heading, preferred end heading, fallback end heading
    "10-K": (rf"item{_DASH}7{_DASH}management{_APOS}\s+discussion",
             rf"{_HEAD}item{_DASH}7a{_DASH}quantitative",
             rf"{_HEAD}item{_DASH}8{_DASH}financial\s+statements"),
    "10-Q": (rf"item{_DASH}2{_DASH}management{_APOS}\s+discussion",
             rf"{_HEAD}item{_DASH}3{_DASH}quantitative",
             rf"{_HEAD}item{_DASH}4{_DASH}controls"),
}


def extract_mdna(text: str, form: str) -> str | None:
    start_pat, end_pat, fallback_pat = MDNA[form]
    starts = [m.start() for m in re.finditer(start_pat, text, re.I)]
    ends = [m.start() for m in re.finditer(end_pat, text, re.I)]
    fallback = [m.start() for m in re.finditer(fallback_pat, text, re.I)]
    best = None
    for s in starts:  # the table of contents also matches; keep the longest span
        e = next((e for e in ends if e > s), None) or next((e for e in fallback if e > s), None)
        if e is not None and (best is None or e - s > best[1] - best[0]):
            best = (s, e)
    return text[best[0]:best[1]] if best else None


# ---------------------------------------------------------------- word counting
_WORD = re.compile(r"[A-Za-z]{2,}")
_LM = None


def lm_sets():
    global _LM
    if _LM is None:
        d = pd.read_csv(LM_FILE, usecols=["Word"] + CATEGORIES, keep_default_na=False)
        _LM = {c: set(d.loc[d[c] > 0, "Word"].str.upper()) for c in CATEGORIES}
    return _LM


def lm_counts(text: str, prefix: str) -> dict:
    words = [w.upper() for w in _WORD.findall(text)]
    out = {f"{prefix}_words": len(words)}
    for c, vocab in lm_sets().items():
        out[f"{prefix}_{c.lower()}"] = sum(w in vocab for w in words)
    return out


# --------------------------------------------------------------------- per filing
def download_text(url: str) -> tuple[str | None, str]:
    """Download one filing and return (plain text, status)."""
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    r = None
    for attempt in range(5):
        try:
            r = s.get(url, timeout=120)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt + 1)
    else:
        return None, f"http_{r.status_code if r is not None else 'error'}"
    time.sleep(0.5)  # each worker stays around 1-2 requests/second
    return html_to_text(r.content.decode(r.encoding or "utf-8", errors="ignore")), "ok"


def score_text(text: str, form: str) -> dict:
    """Locate the MD&A section and count Loughran-McDonald words in it and in the whole document."""
    mdna = extract_mdna(text, form)
    mdna_words = len(_WORD.findall(mdna)) if mdna else 0
    out = {"mdna_found": mdna_words >= 1000}
    out.update(lm_counts(text, "doc"))
    out.update(lm_counts(mdna if out["mdna_found"] else text, "mdna"))
    return out


def process(row: dict) -> dict:
    text, status = download_text(row["url"])
    if text is None:
        return {**row, "status": status}
    out = {**row, "status": "ok", **score_text(text, row["form"])}
    if row["form"] == "10-K" and row["filingDate"] >= RAG_FROM:
        RAG_DIR.mkdir(exist_ok=True)
        name = f"{row['ticker']}_10-K_{row['filingDate']}.txt.gz"
        with gzip.open(RAG_DIR / name, "wt", encoding="utf-8") as f:
            f.write(text)
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    idx = pd.read_parquet(RAW / "filings_index.parquet")
    todo = idx[idx.form.isin(["10-K", "10-Q"])].copy()
    todo["filingDate"] = todo.filingDate.dt.strftime("%Y-%m-%d")
    todo["reportDate"] = todo.reportDate.dt.strftime("%Y-%m-%d")
    todo["acceptanceDateTime"] = todo.acceptanceDateTime.astype(str)
    done = set()
    if CACHE.exists():
        done = {r["accessionNumber"] for r in map(json.loads, CACHE.open(encoding="utf-8")) if r["status"] == "ok"}
    rows = [r for r in todo[["ticker", "cik", "form", "filingDate", "reportDate", "acceptanceDateTime",
                             "accessionNumber", "url"]].to_dict("records") if r["accessionNumber"] not in done]
    print(f"{len(todo)} filings, {len(done)} cached, {len(rows)} to download", flush=True)
    lm_sets()
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, CACHE.open("a", encoding="utf-8") as cache:
        futs = [ex.submit(process, r) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            cache.write(json.dumps(res) + "\n")
            if i % 100 == 0:
                cache.flush()
                print(f"  {i}/{len(rows)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    scores = pd.DataFrame([json.loads(l) for l in CACHE.open(encoding="utf-8")])
    scores = scores.drop_duplicates("accessionNumber", keep="last")
    for c in ["filingDate", "reportDate"]:
        scores[c] = pd.to_datetime(scores[c])
    scores["acceptanceDateTime"] = pd.to_datetime(scores.acceptanceDateTime, utc=True, errors="coerce")
    scores.to_parquet(PROCESSED / "filing_sentiment.parquet", index=False)
    print(scores.status.value_counts().to_string())
    print(f"MD&A found: {scores.mdna_found.mean():.1%}")


if __name__ == "__main__":
    main()
