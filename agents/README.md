# Online agents

LangGraph multi-agent system of the prediction app. Given a user's natural-language request, capital, and risk
profile, the Supervisor plans evidence gathering and bull/bear debate, calls the FastAPI prediction endpoint,
queries Hybrid FinRAG + 15-minute live news + point-in-time SEC XBRL financials, runs the deterministic
Quantitative Risk Firewall & Kelly Position Sizer, logs the request and simulated paper order to MongoDB, and
exports a downloadable Markdown institutional memo — streaming every transition live via Server-Sent Events (SSE).

| File | Purpose |
|---|---|
| `supervisor.py` | Supervisor graph, final explanation, `save_record`, `analyze()` |
| `prediction.py` | Prediction agent's tool: the model's forecast, calibration, track record, confidence ceiling (code) |
| `filings_news.py` | Filings & News agent: cited evidence from SEC filings and news (RAG in `rag/`) |
| `filing_facts.py` | point-in-time facts from the SEC filing index (code) |
| `debate.py` | Explanation (for) and Risk (against) agents, rule-based confidence lowering |
| `common.py` | LLM tiers from `.env`, structured calls, citation helpers |
| `evaluate.py` | evaluation of the Filings & News agent and of the whole analysis |

## Supervisor (`supervisor.py`)

```
prediction (code) -> supervisor (deep LLM) --filings_news--> Filings & News agent ---+
                         ^   |                                                      |
                         |   +--debate------> Explanation + Risk (fast LLM) --------+
                         +---+------------------------------------------------------+
                             +--finish------> final (deep LLM) -> check (code) -> save_record (code)
```

| Step | Who | What |
|---|---|---|
| prediction | code | the final model's forecast through the same function as the forecast page (`backend.main.forecast_payload`): return, 80% / 95% band, rank, average-stock and stock-specific parts, largest input contributions; plus calibration, test summary, forward-test record and the confidence ceiling. No LLM changes the number. |
| supervisor | deep LLM | chooses the next step and writes its instruction: the topics of an evidence search (never an expected answer) or the question of a debate round |
| filings_news | fast LLM | evidence report (below); a second call gets a new focus and its passages are renumbered after the first ones |
| debate | fast LLM | one round = Explanation agent, then Risk agent; round 2 answers the open points |
| final | deep LLM | explanation (with citations), confidence, drivers, risks, whether the evidence supports the forecast |
| check | code | citations must refer to the evidence; one repair round, then invalid citations are removed |
| save_record | code | the action step: writes the analysis to the live store (MongoDB collection `analyses`, or `analyses.jsonl` in a Parquet-folder store) |

Code enforces the limits: at least one evidence search before a debate and at most two; at least one debate round
before finishing and at most two; at most six decisions. A decision that is missing or not allowed is replaced by
the default next step.

### Confidence

Confidence says how far this forecast can be relied on **relative to this model**, whose skill is weak overall
(in the development cross-validation even the top and bottom 10% of forecasts beat the median stock in the
forecast direction only 51.6% of the time, against 50.2% for the middle 40%; this figure is shown with every
analysis). It is the lowest of three levels, so the LLM agents can only lower it:

1. **Ceiling (code)** from the forecast's position in the cross-section: top or bottom 10% -> high, top or bottom
   30% -> medium, middle 40% -> low.
2. **Risk cap (code, from the Risk agent's reasons)**: the Risk agent names which case-specific reasons apply,
   each with its citation, and code checks each against facts it computes itself; every accepted reason lowers
   the ceiling by one level.

   | Reason | Accepted when |
   |---|---|
   | `event_in_window` | the filing index estimates an earnings release inside the window, or a cited news item gives the event |
   | `evidence_against` | the important findings against the forecast direction outnumber those for it, and one is cited |
   | `notable_filing` | the filing index has a rare material 8-K (impairment, restatement, delisting, cyber incident, ...) |
   | `data_problem` | the forecast is in-sample, the filing index is behind the date, or no evidence was found |

   Properties shared by every 5-day forecast (a band much wider than the forecast, a large average-stock part,
   partly offsetting inputs, the weak overall skill, no settled forward-test record yet) are not reasons. In a
   first version without these rules the Risk agent used exactly those and capped 11 of 12 cases at low.
3. **Supervisor**, who may lower it further with a reason.

### Output of `analyze(ticker, as_of=None)`

`explanation`, `confidence`, `confidence_reason`, `confidence_rule` (ceiling, risk cap, Supervisor), `key_drivers`,
`key_risks`, `evidence_view` (supports / mixed / contradicts / insufficient), `forecast`, `evidence` (merged
Filings & News reports: findings, numbered sources with text, overview), `debate` (turns with points, the Risk
agent's `lowerings` with `accepted` and the code's `facts`), `steps` (the Supervisor's decisions), `checks`,
`timings`, `record` (saved, analysis id) and `disclaimer`. Citation numbers `[n]` everywhere refer to
`evidence.sources[].n`.

## Filings & News agent (`filings_news.py`, `filing_facts.py`)

Collects cited evidence from SEC filings and company news for one stock on one date, using the RAG retrieval
in `rag/` (see `rag/README.md`).

```
overview (code) -> research (LLM) <-> tools (code: RAG search) -> write (LLM, structured) -> check (code)
                                                                      ^                          |
                                                                      +------ one repair --------+
```

| Step | Who | What |
|---|---|---|
| overview | code | point-in-time facts from the SEC filing index: latest 10-K / 10-Q, 8-K events of the last 30 days (item names, rare items flagged), last earnings release and the next one estimated from past release dates, Loughran-McDonald tone of the latest reports and its change, news counts |
| research | fast LLM | chooses queries for `search_news` (last 30 days) and `search_filings` (10-K risk factors and MD&A, 10-Q MD&A); at most 3 searches, 4 passages each |
| tools | code | runs the hybrid search with the ticker and date fixed by code, numbers the passages |
| write | fast LLM | structured report from the numbered passages only |
| check | code | every citation must refer to a retrieved passage, every passage must be available on the date; one repair round, findings that still fail are dropped |

The LLM writes only the search queries and the report text. The company, the date filter and the tool budget
are set by code, so the agent cannot read another company's documents or anything published after `as_of`.
It does not see the model's forecast: the evidence is gathered before the Explanation and Risk agents argue
for and against the forecast.

`run_filings_news(ticker, as_of=None, focus=None)` returns `summary`, `findings` (at most 6: `claim`,
`citations`, `source`, `stance` positive / negative / neutral for the share price over the next 5 trading days,
`importance`), `news_tone`, `evidence_strength`, `gaps`, `overview`, `sources` (form, date, section, URL, chunk
id, passage text), `tool_calls` and `checks`. If the LLM call fails, the report keeps the overview, has no
findings and carries an `error` field, so the Supervisor can go on.

## Evaluation (`evaluate.py`)

Claims are judged one at a time against only their sources, by two judges: the fast tier at temperature 0 and
the deep tier (a different model). Judging a whole report at once was not usable: the reasoning model returned
all-true and all-false verdicts for the same input on repeated calls.

**Filings & News agent** (`python -m agents.evaluate filings_news`): 10 cases, 9 stocks (7 on 2026-11-20 with
news, 3 earlier dates with filings only, two with a focus).

| | value |
|---|---|
| findings judged | 60 |
| citations refer to retrieved passages / no passage after `as_of` (code) | 100% / 100% |
| fully supported (fast judge / deep judge) | 96.7% / 95.0% |
| unsupported (either judge) | 0% |
| stance a reasonable reading (fast / deep) | 96.7% / 96.7% |
| searches per case / seconds per case | 2.7 / 12 |

Most "partly supported" verdicts are period labels: table headers ("Nine months ended September 30") are removed
during chunking, so a passage does not always say whether its figures are for the quarter or the year to date.

**Whole analysis** (`python -m agents.evaluate supervisor`): forecasts of 2026-11-18 (after the model's training
data ends) for the two highest, two lowest and two middle forecasts of that day and NVDA, BA, JPM and WMT, plus
NVDA and WMT on 2026-11-13, whose earnings releases (11-17, 11-19) fall inside the forecast window. The live store
is rebuilt in a temporary folder from the frozen snapshot, so the run needs no network data.

| | value |
|---|---|
| cases / sentences of the final explanations judged | 12 / 69 |
| citations valid / evidence point in time / record saved (code) | 100% / 100% / 100% |
| numbers in the explanation found in the forecast data or the evidence (code) | 100% |
| no advice wording (code) | 100% |
| sentences fully supported (fast judge / deep judge) | 94.2% / 82.6% |
| sentences unsupported (either judge) | 5.8% |
| second evidence search / second debate round chosen by the Supervisor | 67% / 25% of cases |
| confidence high / medium / low | 0 / 6 / 6 |
| seconds per analysis | 67 |

The three cases with an earnings release in the window were all lowered for `event_in_window`. The Risk agent's
cap stayed at high in four top- or bottom-decile cases, but the Supervisor lowered all four to medium, citing
recent evidence against the forecast or undescribed 8-Ks, so no analysis reached high. The unsupported sentences
are mostly the closing sentence on the main risks, which restates points from the debate without citing their
passages or adds characterisations the sources do not make. The prompts and the confidence rules were revised
twice on these same 12 cases (first run: 11 of 12 low, 5.4% unsupported), so the scores are optimistic.

## Running

```
python -m agents.supervisor NVDA 2026-11-18        # whole analysis, prints the result
python -m agents.filings_news NVDA 2026-11-20      # evidence only
python -m agents.evaluate filings_news             # about 20 minutes, mostly the deep-tier judge
python -m agents.evaluate supervisor               # about 30 minutes
```

Uses the deep and fast LLM tiers from `.env`, the live store (`LIVE_STORE`: forecasts, filings, saved analyses)
and the RAG store (MongoDB Atlas when `MONGO_URI` is set, otherwise the in-memory store, which takes about a
minute to load).
