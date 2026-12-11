# AlphaPulse AI — Quantitative Stock Forecaster, FinRAG/XBRL & Multi-Agent Risk/Portfolio System (SWE402)

A full-stack quantitative AI application that forecasts the 5-trading-day return and cross-sectional alpha of **99 S&P 500 sector leaders** (the 9 largest companies across all 11 GICS sectors), quantifies prediction uncertainty, optimizes risk-budgeted portfolios, answers questions from SEC filings, XBRL financial statements and live news with verifiable citations, and runs an autonomous **LangGraph multi-agent research & risk committee** streamed live over Server-Sent Events (SSE).

> For educational and academic research purposes only (SWE402 Data Mining). Not investment advice.

---

## Project Layout

| Folder | Content |
|---|---|
| `notebooks/` | `SWE402_Assignment_Task2.ipynb`: Data preparation, quality checks, EDA, K-Means & Ward clustering (Task 2a), benchmark ML/DL models, Factor Research Agent, Model Selection v1–v3, Barra neutralization, net-of-cost portfolio backtest, and live FastAPI `/api/predict` verification (Task 2b) |
| `data_pipeline/` | Point-in-time snapshot & live pipeline: Tiingo / yfinance prices, SEC EDGAR 10-K/10-Q/8-K index, Loughran–McDonald sentiment, shared baseline factors (`factors.py`), Barra-neutralized PEAD / surprise / microstructure factors (`alpha_factors.py`), dual MongoDB/Parquet `live_store.py`, and scheduled `live_update.py` |
| `research/factor_agent/` | Offline Factor Research Agent: LLM proposes formulas in a look-ahead-free AST DSL (`dsl.py`), evaluated across 6 statistical gates against random-formula null distributions |
| `research/factor_library/` | Point-in-time SEC XBRL financial panel (`fundamentals.py`), academic asset-pricing anomalies, and Qlib Alpha158 library |
| `research/model_selection/` | Purged 5-fold expanding-window CV, Model Selection Agents (`v1`–`v3`), `ExcessReturnModel` wrapper, walk-forward out-of-sample evaluation, and live serving (`serving.py`) |
| `portfolio/` | Deterministic quantitative decision layer: market-regime gate & single-stock Fractional Kelly / volatility-targeted position sizer with VaR/CVaR & circuit breakers (`risk.py`), Hierarchical Risk Parity (HRP) & Ledoit-Wolf Mean-Variance portfolio optimizer (`optimizer.py`), and net-of-cost walk-forward simulator (`backtest.py`) |
| `rag/` | Point-in-time Hybrid FinRAG (BM25 + `BAAI/bge-small-en-v1.5` + RRF + latest-version deduplication), 15-minute on-demand live news refresh & catalyst pulse (`live_news.py`), SEC XBRL deterministic fact-checker (`xbrl_facts.py`), cited answerer (`answer.py`), and 19-question evaluation suite (`evaluate.py`) |
| `agents/` | Online LangGraph multi-agent workflow (`supervisor.py`, `prediction.py`, `filings_news.py`, `debate.py`, `memo.py`, `evaluate.py`) with HTTP prediction API tool, FinRAG/XBRL/live-news tools, Bull vs. Bear debate, code-verified confidence caps, database/paper-order logging, and Markdown memo generation |
| `backend/` | FastAPI application (`main.py`), SSE streaming endpoint, live forward-test tracker (`forward_test.py`), NYSE trading calendar (`market_calendar.py`), and `Dockerfile` |
| `frontend/` | Responsive web dashboard (`index.html`, `style.css`, `app.js` with Apache ECharts) served via Nginx (`Dockerfile`, `nginx.conf`) |
| `docs/figures/` | Framework diagrams: Figure 1 (offline pipeline) and Figure 2 (system architecture), shown under System Architecture |
| `models/` | Served production model (`final_model.joblib`, `final_model.json`): version 1, `ridge\|enhanced`, a Ridge regression on 32 point-in-time inputs (24 benchmark + 8 agent factors). Version 3 (`ensemble\|barra_event_core`, 36 inputs) scored higher in cross-validation but lower on the 2024–2026 test period (Rank IC 0.0214 vs 0.0278), so it is archived in `data/processed/model_selection/final_model_v3.*` |

---

## System Architecture

**Figure 1. Offline pipeline: data mining, predictive modelling and RAG build (Tasks 2a, 2b, 2c)**

![Figure 1. Offline pipeline: data mining, predictive modelling and RAG build](docs/figures/figure1_data_mining_and_rag.png)

**Figure 2. System architecture: online multi-agent app (Docker Compose, 5 services; Tasks 2d, 2e)**

![Figure 2. System architecture: online multi-agent app](docs/figures/figure2_system_architecture.png)

Text overview of the online services:

```
            daily: weekdays 18:30 ET                    hourly: weekdays 07:05-22:05 ET + 15m on-demand news
 updater  ────────────────────────────────────────────────────────────────► Tiingo / yfinance, SEC EDGAR, Finnhub / RSS
    │  1 prices  2 filings + LM tone  3 32 factors (24 base + 8 DSL)  4 forecasts + settle  5 RAG chunks
    ▼
 MongoDB Atlas Local 8.0: prices, filings, filing_scores, features, predictions, quotes,
                          rag_chunks (vector + BM25), user_requests, analyses, paper_orders
    ▲
    │
 api (FastAPI) ◄── frontend (Nginx :8000, /api proxy + SSE) ◄── Browser (http://localhost:8000)
    ├── /api/forecast, /api/predict     (served model v1: Ridge on 32 factors, 80%/95% bands)
    ├── /api/risk, /api/portfolio/*     (VaR95/CVaR95 firewall, Kelly sizer, HRP/MVO optimizer, 10bps backtest)
    ├── /api/ask, /api/xbrl, /api/catalysts (Hybrid FinRAG + SEC XBRL CompanyFacts + 15-min live news pulse)
    └── /api/analyze + /stream          (LangGraph Supervisor -> Prediction API + FinRAG/XBRL + Debate + Actions)
```

---

## Running with Docker Compose (Recommended)

1. Create a `.env` file in the project root (never committed to Git or baked into images):

```env
TIINGO_API_KEY=...
LLM_PROVIDER=deepseek          # deepseek | openai | ...
LLM_MODEL_DEEP=deepseek-reasoner
LLM_MODEL_FAST=deepseek-chat
LLM_STRUCTURED_DEEP=json_mode
LLM_API_KEY=...
FINNHUB_API_KEY=...            # optional: company news (falls back to yfinance & Google News RSS)
SEC_USER_AGENT="Your Name your.email@xmu.edu.my"
# Optional: Docker Hub username when pulling/pushing published images
DOCKERHUB_USER=yourdockerhubuser
# Optional: hosted MongoDB Atlas URI (replaces the local mongo container store)
# LIVE_STORE=mongodb+srv://...
```

2. **Start the entire stack with a single command**:

```bash
# Pull published images from Docker Hub and start frontend, backend, MongoDB, updater & rag-init:
docker compose up -d

# Or build locally from the Dockerfiles and start:
docker compose up -d --build
```

3. Open **http://localhost:8000** (OpenAPI documentation: **http://localhost:8000/docs**).

### Publishing Public Images to Docker Hub

```bash
export DOCKERHUB_USER=<your-dockerhub-username>
docker compose build
docker push $DOCKERHUB_USER/swe402-backend:latest
docker push $DOCKERHUB_USER/swe402-frontend:latest
```

Both `models/` and the compact core snapshot (`~44 MB`) are included inside `swe402-backend`, so `docker compose up -d` runs out of the box on any clean machine with only `docker-compose.yml` and `.env`.

---

## Running Locally Without Docker

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:LIVE_STORE="D:\swe402_live_store"
.venv\Scripts\uvicorn backend.main:app --port 8000
```

Without `MONGO_URI`, RAG uses Haystack's `InMemoryDocumentStore` (loaded automatically from `data/processed/rag/`) and live data is stored in Parquet/JSONL files under `LIVE_STORE`.

---

## FastAPI Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness probe |
| GET | `/api/status` | Data freshness, schedule, served model metadata, walk-forward summary & live market regime |
| GET | `/api/regime` | Point-in-time SPY volatility regime, market breadth, dispersion & signal-health exposure multiplier |
| GET | `/api/quotes` | Intraday delayed quotes across all 99 stocks |
| GET | `/api/universe` | 99 S&P 500 sector leaders with GICS sector & latest 5-day forecast |
| GET | `/api/prices/{ticker}` | Split- and dividend-adjusted daily OHLCV bars since 2010 |
| GET | `/api/forecasts` | Ranked 5-day forecasts & pure cross-sectional stock alpha for all 99 stocks |
| GET | `/api/forecast/{ticker}` | Forecast, 80%/95% calibrated bands, fan path & marginal factor contributions (`?as_of=`) |
| POST | `/api/predict` | Direct model prediction & calibrated bands for arbitrary input dictionaries (the served model's 32 features) |
| GET | `/api/filings/{ticker}` | Recent SEC 10-K/10-Q/8-K filings with Loughran–McDonald sentiment |
| GET | `/api/xbrl/{ticker}` | Point-in-time SEC XBRL TTM/quarterly financials, margins, FCF & valuation ratios |
| GET | `/api/catalysts/{ticker}` | 15-minute on-demand live news refresh, event catalyst tags & 7d sentiment impulse |
| GET | `/api/risk/{ticker}` | Quantitative risk firewall (5d VaR95/99, CVaR95, ATR stop-loss, circuit breakers) & Kelly sizing |
| GET | `/api/portfolio/optimize` | Cross-sectional HRP, Ledoit-Wolf Mean-Variance, or Inverse-Vol portfolio optimizer |
| GET | `/api/portfolio/backtest` | Walk-forward (2024–2026) net-of-cost portfolio simulation (`Long-Only`, `Long-Short`, `EW`, `SPY`) |
| GET | `/api/orders` | Simulated paper orders logged by the multi-agent workflow |
| POST | `/api/ask` | Cited FinRAG + XBRL + live-news question answering (logs request & response to DB) |
| POST | `/api/analyze/{ticker}` | Launches autonomous LangGraph analysis for a `user_request`, `capital`, and `risk_profile` |
| GET | `/api/analyze/jobs/{job_id}` | Polling endpoint for background agent job status, step events & final result |
| GET | `/api/analyze/jobs/{job_id}/stream` | Server-Sent Events (SSE) real-time stream of agent planning, tool calls & debate |
| GET | `/api/analyses/{ticker}` | Stored historical agent analyses for `ticker` |
| GET | `/api/memos/{analysis_id}` | Download generated institutional research & risk memo (`.md`) |
| GET | `/api/forward-test` | Settled out-of-sample performance of daily logged forecasts |
| GET | `/api/forward-test/progress` | Interim day-`k`-of-5 tracking of open forecast cohorts |
| GET | `/api/forward-test/accuracy.csv` | Accuracy of every settled forecast day: MAE, RMSE, skill against naive forecasts, accuracy of the stock-specific part, rank IC, band coverage; the updater also rewrites it daily at `FORWARD_TEST_REPORT` (or next to a folder store) |
