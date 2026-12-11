"""Split filing sections into retrieval chunks.

Each section is cleaned (page numbers, "Table of Contents", running headers and table residue are removed), its
sub-headings are detected (short line, at most 12 words, no final full stop, starting with a capital letter) and
its paragraphs are packed into chunks of 300-450 tokens. Paragraphs longer than the limit are split by sentence,
and each chunk repeats the last sentence of the previous one (one-sentence overlap).

Token counts use the embedding model's own tokenizer. The hard limit for the body is 460 tokens rather than 600
because bge-small reads at most 512 tokens and every chunk starts with a one-line context prefix (25-50 tokens):

    [AAPL | 10-K | filed 2025-10-31 | Item 1A Risk Factors | Macroeconomic and Industry Risks]

The prefix is part of the text that is embedded and indexed for BM25, so a chunk can be found by company, form
and section name even when its body never mentions them.

Usage:
    python -m rag.chunking [workers]     # writes data/processed/rag/chunks.parquet
"""
import hashlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from rag.config import CHUNK_MAX, CHUNK_TARGET, CHUNKS_FILE, EMBED_MODEL

HARD_MAX = min(CHUNK_MAX, 460)       # body tokens; body + prefix stays within 512
TAIL_MERGE = 80          # a final piece shorter than this is merged into the previous chunk

_CHARS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        " ": " ", "•": " ", "▪": " ", "◦": " ", "☐": " ", "☒": " ",
                        "☑": " ", "​": ""})
_PAGE = re.compile(r"^(page\s*)?[-\s]*[a-z]?-?\s*\d{1,3}(\s*-\s*\d{1,3})?[-\s]*$", re.I)
_RUNNING = re.compile(r"^(part\s+[iv]+\b.{0,30}|item\s+\d{1,2}[a-c]?\b.{0,8}|table of contents|index)$", re.I)
_FORM_HEADER = re.compile(r"form\s+10-[kq]", re.I)
_SENT = re.compile(r"(?<!\bU\.S)(?<!\bInc)(?<!\bCo)(?<!\bNo)(?<!\bvs)(?<!\bMr)(?<!\bSt)(?<=[.!?])\s+(?=[A-Z(\"'])")
_TOKENIZER = None


def tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(EMBED_MODEL)
        _TOKENIZER.model_max_length = 10 ** 6           # only used for counting; silences the length warning
    return _TOKENIZER


def n_tokens(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False)["input_ids"])


def clean_lines(text: str) -> list[str]:
    """Normalised, non-boilerplate lines of a section."""
    out = []
    for line in text.translate(_CHARS).split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 2 or _PAGE.match(line) or _RUNNING.match(line):
            continue
        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)
        if letters < 3 or digits / max(1, len(line.replace(" ", ""))) > 0.4:
            continue                                          # table residue
        if _FORM_HEADER.search(line) and len(line.split()) <= 12:
            continue                                          # page header such as "Apple Inc. | 2025 Form 10-K | 4"
        out.append(line)
    return out


_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_NOT_HEADING = re.compile(
    rf"^(total\b|(three|six|nine|twelve) months|(fiscal )?years? ended|quarters? ended|({_MONTHS})\b|"
    r"\(?(in|dollars in|amounts in) (millions|billions|thousands)|change\b|increase|decrease|index to|"
    r"[(%$]|.*\(\d+\)$|.*\d{4}$)", re.I)
_SECTION_TITLE = re.compile(r"(management'?s?( financial)? discussion|^(item \d+[a-c]?\.? )?risk factors$)", re.I)


def is_heading(line: str) -> bool:
    """Short title-like line. Table column headers ("Three Months Ended", "Total", "2024") and the running
    section title are not treated as sub-headings."""
    words = line.split()
    return (len(words) <= 12 and line[0].isupper() and not line.endswith((".", ",", ";", ":"))
            and sum(c.isalpha() for c in line) >= 4 and not _NOT_HEADING.match(line)
            and not _SECTION_TITLE.search(line))


def split_long(text: str) -> list[str]:
    """Split a paragraph that exceeds the hard limit into sentences (and over-long sentences by tokens)."""
    pieces = []
    for s in _SENT.split(text):
        if n_tokens(s) <= HARD_MAX:
            pieces.append(s)
            continue
        ids = tokenizer()(s, add_special_tokens=False)["input_ids"]
        for i in range(0, len(ids), CHUNK_TARGET[1]):
            pieces.append(tokenizer().decode(ids[i:i + CHUNK_TARGET[1]]))
    return pieces


def last_sentence(text: str) -> str:
    s = _SENT.split(text)[-1]
    return s if n_tokens(s) <= 80 else ""


def chunk_section(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs for one section."""
    units = []
    for line in clean_lines(text):
        if is_heading(line):
            units.append(("h", line, 0))
        elif n_tokens(line) > HARD_MAX:
            units.extend(("p", s, n_tokens(s)) for s in split_long(line))
        else:
            units.append(("p", line, n_tokens(line)))

    chunks = []                     # [heading, lines, tokens]
    cur, cur_tok, has_body, n_overlap = [], 0, False, 0
    heading = chunk_heading = ""

    def flush():
        nonlocal cur, cur_tok, has_body, n_overlap
        chunks.append([chunk_heading, cur, cur_tok])
        overlap = last_sentence(cur[-1])
        cur, cur_tok, has_body, n_overlap = ([overlap], n_tokens(overlap), False, 1) if overlap else ([], 0, False, 0)

    for kind, line, t in units:
        if kind == "h":
            if has_body and cur_tok >= CHUNK_TARGET[0]:
                flush()
            heading = line
            if not has_body:
                chunk_heading = heading
            continue
        if has_body and (cur_tok + t > HARD_MAX or (cur_tok >= CHUNK_TARGET[0] and cur_tok + t > CHUNK_TARGET[1])):
            flush()
        if not has_body:
            chunk_heading = heading
        cur.append(line)
        cur_tok += t
        has_body = True
    if has_body:
        body = cur[n_overlap:]
        if chunks and cur_tok < TAIL_MERGE and chunks[-1][2] + cur_tok <= HARD_MAX:
            chunks[-1][1] = chunks[-1][1] + body           # short tail: append to the previous chunk
        else:
            chunks.append([chunk_heading, cur, cur_tok])
    return [(h, "\n".join(lines)) for h, lines, _ in chunks]


def prefix(ticker: str, form: str, published: pd.Timestamp, section: str, heading: str) -> str:
    parts = [ticker, form, f"filed {published:%Y-%m-%d}", section] + ([heading] if heading else [])
    return "[" + " | ".join(parts) + "]"


def chunk_filing(row: dict, text: str | None = None) -> list[dict]:
    """Chunks of one filing; `row` needs ticker, form, filingDate, accessionNumber, url (and path if no text)."""
    from rag.corpus import read_text, sections
    text = read_text(row["path"]) if text is None else text
    published = pd.Timestamp(row["filingDate"])
    out = []
    for section, sec_text, found in sections(text, row["form"]):
        for i, (heading, body) in enumerate(chunk_section(sec_text)):
            out.append({
                "chunk_id": hashlib.sha1(f"{row['accessionNumber']}|{section}|{i}".encode()).hexdigest(),
                "ticker": row["ticker"], "doc_type": "filing", "form": row["form"], "section": section,
                "heading": heading, "published": published, "available_from": published + pd.Timedelta(days=1),
                "source": "EDGAR", "url": row["url"], "section_found": found,
                "accessionNumber": row["accessionNumber"], "chunk_index": i,
                "content": prefix(row["ticker"], row["form"], published, section, heading) + "\n" + body,
            })
    return out


def chunk_filings(filings: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    rows = filings.to_dict("records")
    t0, out = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(chunk_filing, rows, chunksize=8), 1):
            out.extend(res)
            if i % 200 == 0:
                print(f"  {i}/{len(rows)} filings, {len(out):,} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(out)


def main():
    from rag.corpus import filing_list
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    chunks = chunk_filings(filing_list(), workers)
    chunks["n_tokens"] = [n_tokens(c) for c in chunks.content]
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(CHUNKS_FILE, index=False, compression="zstd")
    print(f"saved {len(chunks):,} chunks from {chunks.accessionNumber.nunique()} filings -> {CHUNKS_FILE}")
    print(chunks.groupby(["form", "section"]).n_tokens.describe().round(0).to_string())


if __name__ == "__main__":
    main()
