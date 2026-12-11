# RAG over SEC filings and company news (Task 2c)

Retrieval-augmented question answering with citations over SEC EDGAR filings, point-in-time SEC XBRL financial
facts (`rag/xbrl_facts.py`), and 15-minute on-demand live company news (`rag/live_news.py`). The online
`Filings & News` agent invokes these as tools, and FastAPI exposes `POST /api/ask`, `GET /api/xbrl/{ticker}`, and
`GET /api/catalysts/{ticker}` directly.

```
filings (EDGAR) ──► sections ──► chunks ──► bge-small embeddings ──► MongoDB Atlas (vector + full-text index)
news (Finnhub / yfinance) ─────────────┘                                     │
                         question + ticker + as_of ──► hybrid retrieval (time-filtered) ──► LLM answer [1][2]
```

## Corpus

| Source | Coverage | Part used |
|---|---|---|
| 10-K | 392 filings since 2023 | Item 1A Risk Factors, Item 7 MD&A |
| 10-Q | 1,177 filings since 2023 | Part I Item 2 MD&A |
| News | 49,711 items, 2026-08-08 to 2026-11-20 (Finnhub back-fill + yfinance) | headline + summary + link, one chunk per item |

When no section heading can be found (some banks, energy and conglomerate filers place MD&A in an exhibit or use
a cross-reference index), the whole document is used and the chunks carry `section_found=False`. Sections are
found for 372/392 10-K risk-factor sections, 332/392 10-K MD&A sections and 1,069/1,177 10-Q MD&A sections.

## Modules

| File | Purpose |
|---|---|
| `config.py` | paths, chunk sizes, model names, MongoDB names; secrets only from `.env` |
| `corpus.py` | filing list, resumable 10-Q download (SEC user agent, < 10 requests/s), section extraction |
| `chunking.py` | cleaning, sub-heading detection, 300-450 token chunks with one-sentence overlap, context prefix |
| `store.py` | embeddings (cached in `data/processed/rag/embeddings.parquet`), Atlas indexes, in-memory fallback |
| `retrieve.py` | `retrieve(query, ticker, as_of, k_filing, k_news, mode)`: point-in-time hybrid search |
| `answer.py` | `answer(question, ticker, as_of)`: cited answer, citation check, one correction round |
| `news.py` | Finnhub (with key) or yfinance news, relevance filter, frozen snapshot for evaluation |
| `ingest.py` | daily incremental ingestion, called from `data_pipeline/live_update.py` |
| `evaluate.py` | retrieval and generation evaluation on `eval_questions.json` |

## Point-in-time rule

A filing is available from the day after its filing date, the same rule as the model factors; news from its
publication time. `retrieve()` searches only documents with `available_from <= as_of` (the filter is applied
inside the vector and full-text searches) and checks every returned passage again before using it. A plain
date such as `as_of="2025-06-30"` means that day's US market close.

## Evaluation

`eval_questions.json` has 19 questions: 15 on filings, 2 on news, one control question whose answer is not in
the documents, and one that can only be answered in part (the model must not infer a closing date). The
questions and reference answers were checked against the SEC filings by a second reviewer and revised. Every
question lists its gold documents, verbatim evidence phrases and the key points of a complete answer;
`python -m rag.evaluate check` confirms that every evidence phrase occurs in a gold document.

* Retrieval is scored at two levels: a passage from a gold document (document level) and passages that actually
  contain the evidence (evidence level; a multi-fact question needs all of its evidence phrases).
* Answers are scored for faithfulness and citation precision (every sentence supported by the cited passage),
  completeness (share of key points covered), point-in-time correctness and refusals (control questions must be
  refused, answerable ones must not).
* Questions about the same fact at different dates (Boeing's 737 rate, Xcel's payout ratio) form a group, and
  scores are also reported with each group weighted once.

Results (`data/processed/rag/eval/summary.md`, 18 answerable questions, in-memory store):

| Retrieval mode | doc hit@5 | doc MRR@5 | evidence hit@5 | evidence MRR@5 | leaks |
|---|---|---|---|---|---|
| vector | 0.944 | 0.815 | 0.944 | 0.657 | 0 |
| BM25 | 0.944 | 0.917 | 0.944 | 0.828 | 0 |
| hybrid | 1.000 | 1.000 | 1.000 | 0.875 | 0 |
| hybrid + re-ranker | 1.000 | 0.972 | 1.000 | 0.849 | 0 |

Vector search alone misses one news question (an exact figure) and BM25 alone misses the newest Boeing 737
passage; fusion finds both. The cross-encoder re-ranker does not improve on plain fusion here, so `answer()` uses
hybrid retrieval without it. Answers (hybrid, 4 filing + 2 news passages): faithfulness 1.00, citation precision
1.00, completeness 0.94 (0.93 per group), no answerable question refused, the control question refused, and no
passage published after `as_of` cited.

## Running

Settings in `.env` (never in code):

```
LLM_PROVIDER=deepseek            # already used by the factor agent
LLM_MODEL_FAST=deepseek-chat
LLM_API_KEY=...
MONGO_URI=mongodb://localhost:27017/?directConnection=true   # optional: without it an in-memory store is used
FINNHUB_API_KEY=...              # optional: without it news comes from yfinance (latest items only)
```

Commands, run from the project folder (each step skips work that is already done):

```
python -m rag.corpus          # download missing 10-Q text
python -m rag.chunking        # build data/processed/rag/chunks.parquet
python -m rag.news snapshot   # freeze the news used by the evaluation
python -m rag.store embed     # embed new chunks (about 20 chunks/s on CPU)
python -m rag.evaluate        # retrieval + generation evaluation -> data/processed/rag/eval/
```

With MongoDB Atlas Local (plain `mongo` images do not support `$vectorSearch` / `$search`):

```
docker run -d --name swe402-atlas -p 27017:27017 mongodb/mongodb-atlas-local:8.0
python -m rag.store load      # create the indexes and write all documents
```

After that, `python data_pipeline/live_update.py --schedule` also adds new filings and news every weekday.

## Design choices

* **Embedding model** `BAAI/bge-small-en-v1.5` (384 dimensions): DeepSeek has no embedding API, and a small
  local model runs on CPU inside the Docker image. Queries get the bge retrieval instruction prefix.
* **Chunk size**: 300-450 tokens with a hard limit of 460 body tokens, so that body plus the context prefix stays
  within the model's 512-token input. The prefix (`[AAPL | 10-K | filed 2025-10-31 | Item 1A Risk Factors |
  heading]`) is embedded and indexed too.
* **Hybrid retrieval**: dense vectors find paraphrases, BM25 finds exact terms (product names, figures), and
  reciprocal rank fusion combines them without tuning weights. All candidates of both lists (up to 40) are kept
  for the version and duplicate rules and the re-ranker; cutting the fused list to 20 first dropped the newest
  version of a passage that only one retriever had found. Filings and news have separate quotas, and news
  is down-weighted by age (`exp(-age_days/10)`, only the last 30 days).
* **Latest version only**: quarterly reports rewrite the same sub-sections ("737 Program", "Liquidity") with new
  figures. When several filings' versions of one sub-section are retrieved, only the newest available filing's
  passages are kept, at the rank of the best version. Without this rule, older versions outranked the current one
  (Boeing's 737 rate question was missed by every mode). Risk-factor paragraphs repeated word for word are also
  kept only once (word-set Jaccard >= 0.8).

## Limitations

* yfinance only returns the latest news items, so the 90-day back-fill needs a Finnhub key.
* Filers without standard item headings fall back to whole-document chunks, which include financial tables.
* Table rows (lines that are mostly numbers) are removed during cleaning, so figures that appear only in tables
  cannot be retrieved; figures stated in the narrative text (as most MD&A figures are) are kept.
* The evaluation questions were also used to find the retrieval problems fixed during development (older
  versions outranking the newest one; the fused candidate list being cut before the newest version was chosen),
  so the scores are optimistic; a held-out question set would be needed for an unbiased estimate.
* Exact financial figures come from the narrative text; an XBRL facts tool (SEC companyfacts API) is planned as an
  optional agent tool.
