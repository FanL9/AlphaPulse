# AlphaPulse AI — Quantitative Research Terminal × PIT Financial Data Lakehouse × AI Factor Platform & Microsoft Qlib

A full-stack quantitative research and AI investment terminal combining a **Point-in-Time (PIT) Financial Data Lakehouse** (**DuckDB + 3-Layer Parquet**, OpenBB-style Providers, EdgarTools bi-temporal SEC XBRL, ALFRED macro vintages, LEAN-style `symbol_map`, `exchange_calendars` XNYS, 10-category DQ Monitor), a **Phase 3 AI Factor Research Platform** (**Unified 589+ Factor Library** with precomputed Qlib `Alpha158` & on-demand `Alpha360`, **Alphalens+ Evaluator** with Newey-West HAC / Block Bootstrap / BH-FDR / Barra neutralization / Core99 coverage-parity auditing, **Pareto 4D Multi-Objective Factor Miner** with RD-Agent temporally isolated memory & UCB1 scheduling, **6-state Lifecycle Monitor**, and **Factor Lab** UI), **Microsoft Qlib (`REG_US`)** isolated backtest & MLflow experiment engine, dynamic historical US equity universes (**`sp500_pit`**, **`sector_top9_pit`**, **`fixed_99`** control, **`custom_*`**), Hybrid **FinRAG + SEC XBRL**, and an autonomous **LangGraph multi-agent research & risk committee**.

> For educational and quantitative research purposes only. Does not execute live brokerage orders and is not investment advice.

---

## Architecture Diagrams & Data Dictionary

- **Research Pipeline, Phases 2–10 (current)**: [docs/figure1_research_pipeline_v4.png](docs/figure1_research_pipeline_v4.png) ([Vector PDF](docs/figure1_research_pipeline_v4.pdf))
- **System Architecture, Phases 1–10 (current)**: [docs/figure2_system_architecture_v4.png](docs/figure2_system_architecture_v4.png) ([Vector PDF](docs/figure2_system_architecture_v4.pdf))
- **Phase 3 Factor Platform Detail**: [docs/figure1_factor_platform_pipeline.png](docs/figure1_factor_platform_pipeline.png) ([Vector PDF](docs/figure1_factor_platform_pipeline.pdf))
- **Earlier System Architecture (v3, up to Phase 3)**: [docs/figure2_system_architecture_v3.png](docs/figure2_system_architecture_v3.png) ([Vector PDF](docs/figure2_system_architecture_v3.pdf))
- **Phase 2 PIT Data Lakehouse → Microsoft Qlib Pipeline**: [docs/figure1_pit_lakehouse_qlib_pipeline.png](docs/figure1_pit_lakehouse_qlib_pipeline.png) ([Vector PDF](docs/figure1_pit_lakehouse_qlib_pipeline.pdf))
- **Full Technical Specification & Phase 1–10 Validation Report**: [docs/architecture.md](docs/architecture.md)
- **PIT & Factor Lakehouse Data Dictionary (14 PIT Tables + 8 Factor Platform Tables)**: [docs/data_dictionary.md](docs/data_dictionary.md)

---

## Project Layout

| Folder | Content |
|---|---|
| `factor_platform/` | **Phase 3 AI Factor Research Platform**: PIT wide panel with active masking & 2D PIT sectors (`pit_panel.py`), upgraded safe AST DSL with Core-Gene dedup (`dsl.py`), Unified Factor Library & Parquet cache (`registry.py`, `builtin_factors.py` — 9 categories + precomputed Qlib `Alpha158` + on-demand `Alpha360`), Alphalens+ deterministic evaluation engine (`evaluator.py` — 1/5/10/20/60d IC decay, deciles, Top-12/15/20, Barra neutralization, Newey-West HAC, Block Bootstrap, BH-FDR, Core99 bias audit), Pareto multi-objective NSGA-II optimizer (`multi_objective.py`), RD-Agent temporally isolated memory & UCB1 scheduler + pause/resume runner (`agent/{memory,runner}.py`), 6-state lifecycle monitor & forward shadow ledger (`lifecycle.py`), Qlib signal/backtest bridge (`qlib_bridge.py`), and A–G / 5-way ablation suite (`experiments.py`) |
| `pit_data/` | **Phase 2 Point-in-Time Financial Data Lakehouse**: OpenBB-style TET providers (`providers/{base,sp500_constituents,security_master,prices,sec_edgar,macro,news,paid_stubs}.py`), `exchange_calendars` XNYS calendar (`calendar.py`), 2016/2018/2023 GICS structural + SIC crosswalk (`sector_map.py`), DuckDB + Parquet zero-copy Catalog & SHA-256 snapshots (`catalog.py`), unified `PITDataStore.as_of()` query layer (`store.py`), dynamic universes & year-by-year survivorship audit (`universe.py`), 10-category DQ Monitor (`quality.py`), the S&P 500 stocks outside the served model (`current_members.py`), active-universe PIT feature & walk-forward retraining engine (`features.py`), and CLI orchestrator (`pipeline.py`) |
| `qlib_engine/` | **Isolated Microsoft Qlib (`pyqlib 0.9.7`) Research Engine** (independent Python 3.11 Docker service `:8001` or local `.venv-qlib`): PIT Lakehouse → Qlib `REG_US` binary bridge (`data/pit_bridge.py`), legacy Tiingo adapter (`data/adapter.py`), signal alignment & CAPM auditor (`signals/`), hard-constrained `WeightStrategyBase` portfolio strategies (`strategies/`), native Qlib backtest runner & legacy cross-validator (`backtest/`), YAML + MLflow Recorder logging `snapshot_id`/`universe_version`/`dq_status` (`workflow/`), 3-universe comparison runner (`benchmarks/run_universe_comparison.py`), and internal FastAPI microservice (`server.py`) |
| `data_pipeline/` | Point-in-time Tiingo/yfinance prices, SEC EDGAR 10-K/10-Q/8-K index, Loughran–McDonald sentiment, baseline & Barra-neutralized alpha factors, dual MongoDB/Parquet `live_store.py`, and scheduled `live_update.py` (quotes of the 99 model stocks every 80 s, of the other S&P 500 stocks every 5 minutes; triggers Qlib incremental sync after daily close) |
| `portfolio/` | Deterministic risk firewall (`risk.py`), HRP/MVO/InvVol optimizer (`optimizer.py`), `$1M` AI Paper Fund ledger (`paper_fund.py`), and the preserved legacy walk-forward backtester (`backtest.py`, retained for matched cross-validation) |
| `research/` | Offline Factor Research Agent (`factor_agent/`), SEC XBRL financial library (`factor_library/`), and purged expanding-window Model Selection v1–v3 + live serving (`model_selection/`) |
| `rag/` | Point-in-time Hybrid FinRAG (BM25 + `BAAI/bge-small-en-v1.5` + RRF), 15-minute live news pulse, deterministic SEC XBRL fact-checker, and 19-question evaluation suite |
| `agents/` | Online LangGraph multi-agent workflow (Supervisor, Prediction API tool, FinRAG/XBRL/Live News, Bull vs Bear debate, code-verified confidence caps, paper-order & `.md` memo actions) |
| `backend/` | Main FastAPI gateway (`main.py`, Python 3.12), `exchange_calendars` XNYS wrapper (`market_calendar.py`), SSE streaming, forward-test tracker, `/api/factors/*` **Factor Lab** API (`factor_routes.py`), `/api/data/*` **Data Center** API (`data_routes.py`), and `/api/research/*` Research BFF (`research_routes.py`) |
| `frontend/` | Zero-build dark and light web app (Apache ECharts 5.5) with an **Overview** of strategies, alerts and tasks (`ops.js`), checked backtests (`backtest_report.js`), **Robust Settings** (`robust.js`), **Factor Lab** (`factor_lab.js`), **Research Lab** (`research_lab.js`), and **Data Center** (`data_center.js`) served via Nginx or FastAPI |
| `ops/` | Task registry, memory admission and alerts shared by all processes (SQLite in `data/ops/`), and protection of the local services against other web pages, see section 6.15 of `docs/architecture.md` |
| `tests/` | Automated `pytest` suites (**209 tests total**): `tests/factor_platform/` (49 tests, including 21 for Phase 5 and 7 for Phase 6; Phase 3 covers AST security, Core-Gene dedup, 2D PIT sectors, future perturbation invariance, memory temporal isolation, Core99 coverage bias, NW-HAC/BH-FDR/Barra, Pareto NSGA-II/HV, pause/resume checkpointing, lifecycle state machine, `/api/factors/*` + paid-LLM guard), `tests/pit_data/` (43 tests, including 9 for safe rebuilds, 8 for real splits and dividends, 11 for market cap and 2 for the job lock), `tests/agents/` (5), `tests/ops/` (35: tasks, memory, alerts, hidden start, protection against other web pages), `tests/backend/` (14: research trail, Qlib engine start, S&P 500 stocks outside the model), and `tests/qlib_engine/` (63 tests, including 12 for Phase 7 attribution, 3 for the forward control group and 17 for checked backtests and robust settings, run with `.venv-qlib`) |
| `docs/` | Upgraded system architecture specification (`architecture.md`), diagram generators (`draw_architecture_v4.py` draws the current figures; earlier versions are kept), and publication-quality PNG/PDF figures |

---

## System Architecture (6 Isolated Docker Services)

```text
Browser (:8000)
   │
   ▼
frontend (Nginx :8000 · Overview | Workspace | Market Map | Backtest | Robust Settings | Run History | Studies | Factor Lab | Data Center | Forward | AI Fund | Portfolio)
   │  /api/* + SSE
   ▼
api (Python 3.12 · pandas 3.1 · torch 2.15 · FastAPI :8000)
   ├── Existing routes: /api/forecast*, /api/predict, /api/risk, /api/portfolio/*, /api/ask, /api/analyze*, /api/fund/*
   ├── Operations:      /api/ops/*      ──► ops/ (tasks, memory admission, alerts)
   ├── Factor Lab:      /api/factors/*  ──► factor_platform/ (Phase 3 library, evaluation, mining)
   ├── Data Center:     /api/data/*     ──► pit_data/ (Phase 2 PIT lakehouse in data/lake)
   ├── Earnings compare: /api/research/earnings-compare ──► factor_platform/earnings_compare.py (SEC facts in data/lake)
   ├── Phase 4–5 reports: /api/research/{low-turnover,model-comparison,forward-shadow,event-study} ◄── data/qlib/ (JSON)
   └── Research BFF:    /api/research/* ──HTTP :8001──► qlib-engine (Python 3.11 · pyqlib 0.9.7 · pandas 2.3 · mlflow 3.12)
                                                           ├── US Data Adapter (Tiingo/LiveStore → REG_US .bin + manifest)
                                                           ├── Signal Alignment (pure_alpha | raw_pred | dynamic_capm audit)
                                                           ├── Native Qlib Backtest (T-1 close → T open, 10bp fee + 5bp slip)
                                                           ├── Strategies (TopK EW/InvVol/HRP/MVO/Dropout/RankBuffer, 10%/30% hard caps)
                                                           └── Qlib Workflow R + MLflow SQLite Recorder (qlib-data volume)
mongo + rag-init (MongoDB Atlas Local 8.0)  ◄── writes ── updater (daily 18:30 ET + hourly; triggers POST /internal/data/sync)
Windows task AlphaPulse_ForwardShadow_Daily (host, Tue–Sat 06:15 Beijing time) ── 3 frozen strategies, no retraining ──► data/qlib/forward_shadow
```

> **Survivorship Bias & Point-in-Time Disclosure**: Prices, corporate actions, rolling volatilities/covariances, signals, and rebalancing strictly enforce Point-in-Time availability (`T-1` close signal → `T` open execution, true listing start dates per stock). However, the 99-stock universe (`sp500_leaders99`) is a static snapshot of current S&P 500 GICS sector leaders listed before 2016 and therefore carries **material survivorship bias**, explicitly tagged in `dataset_manifest.json`, MLflow Recorder metadata, and the Research Lab UI.

---

## Quick Start — Docker Compose (Recommended)

1. Create a `.env` file in the project root (never committed to Git):

```env
TIINGO_API_KEY=...
LLM_PROVIDER=deepseek
LLM_MODEL_DEEP=deepseek-reasoner
LLM_MODEL_FAST=deepseek-chat
LLM_STRUCTURED_DEEP=json_mode
LLM_API_KEY=...
FINNHUB_API_KEY=...            # optional
SEC_USER_AGENT="Your Name your.email@example.com"
```

2. Build and start all 6 services (including the isolated `qlib-engine` container):

```bash
docker compose up -d --build
```

3. Open **http://localhost:8000** or inspect OpenAPI docs at **http://localhost:8000/docs**.

---

## Quick Start — Local Isolated Environments (Without Docker)

Because `backend` runs on `pandas 3.1 + numpy 2.5 + torch 2.15` while `pyqlib` requires `pandas 2.x + numpy < 2.2 + mlflow < 3.13`, keep the two virtual environments strictly isolated:

### 1. Build / Incrementally Sync the Phase 2 PIT Data Lakehouse (`.venv`)

```powershell
# Full free-first PIT historical ingestion (2010-present S&P 500, SEC EDGAR/EdgarTools, ALFRED, DQ, Snapshot)
.venv\Scripts\python -m pit_data.pipeline --mode full --tiingo-max-calls 44

# Resume rate-limited Tiingo delisted batch & refresh DQ/Snapshot cleanly (safe & idempotent)
.venv\Scripts\python -m pit_data.pipeline --mode incremental --tiingo-max-calls 44

# Independently rebuild 32 PIT features & retrain Ridge/LightGBM/Ensemble across fixed_99, sector_top9_pit, sp500_pit
.venv\Scripts\python -m qlib_engine.benchmarks.run_universe_comparison --phase train

# Run Phase 2 PIT & Data Center API automated tests
.venv\Scripts\pytest tests\pit_data -v
```

### 2. Setup & Sync Isolated Qlib Engine (`.venv-qlib`)

```powershell
python -m venv .venv-qlib
.venv-qlib\Scripts\pip install -r qlib_engine\requirements.qlib.txt

# Sync PIT Lakehouse (694 securities + 4 dynamic instruments/*.txt) -> Qlib REG_US & run 3-universe backtest comparison
.venv-qlib\Scripts\python -m qlib_engine.benchmarks.run_universe_comparison --phase backtest

# Run Phase 1 Qlib 14-test verification suite
.venv-qlib\Scripts\pytest tests\qlib_engine -v
```

### 2. Run Full Real Out-of-Sample Benchmarks & Validation Suites

```powershell
# Runs all 6 validation suites (8-group benchmarks, cost sensitivity 0-50bps, 5 start-date offsets,
# strategy matrix, dynamic CAPM audit, and legacy portfolio/backtest.py cross-validation)
.venv-qlib\Scripts\python -m qlib_engine.workflow.batch_benchmark --suite all

# Or run individual suites: --suite 8groups | cost | offsets | strategies | capm | crossval
```

### 3. Run Automated Verification Tests (`pytest`)

```powershell
.venv-qlib\Scripts\pytest tests\qlib_engine -v
```

### 4. Start Locally

```powershell
# AlphaPulse FastAPI Gateway + Web UI (:8000).
# It starts the Qlib engine on :8002 when the Research Lab is first opened (log: data/qlib/logs/engine.log).
# Set QLIB_ENGINE_URL to use an engine you run yourself; Docker keeps :8001 inside its own network.
$env:LIVE_STORE="D:\DataMining\data\live_store_local"
.venv\Scripts\uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

---

## Check, Update and Rerun

Run these in the project folder. None of them trains a model or calls an LLM.

| Purpose | Command |
|---|---|
| Is everything healthy? | `.venv\Scripts\python.exe -m data_pipeline.health_check` |
| Open alerts and the order status of the session | `.venv\Scripts\python.exe -m data_pipeline.monitor` |
| Daily forward update (also the Windows task; safe to repeat) | `.venv\Scripts\python.exe -m data_pipeline.run_daily_forward_shadow` |
| Compare lake, Qlib and forward ledgers | `.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.reconcile_forward_prices` |
| All tests, main environment | `.venv\Scripts\python.exe -m pytest tests/ops tests/pit_data tests/factor_platform tests/agents tests/backend` |
| All tests, Qlib environment | `.venv-qlib\Scripts\python.exe -m pytest tests/qlib_engine` |

### Rerun the research

| Result | Command |
|---|---|
| Forward attribution (P7) | `.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.return_attribution` |
| Replay attribution (P7) | `.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.return_attribution --replay --end 2026-12-14 --days 60` |
| Forward control group | `.venv\Scripts\python.exe -m factor_platform.control_inference`, then `.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.forward_control` |
| Agent evaluation (P8) | `.venv\Scripts\python.exe -m agents.stage_eval` |
| Market cap audit | `.venv\Scripts\python.exe -m pit_data.market_cap_audit` |
| Market cap effect on factors and signals | `.venv\Scripts\python.exe -m factor_platform.market_cap_impact` |
| Diagrams | `.venv\Scripts\python.exe docs\draw_architecture_v4.py` |

Versions: `requirements.txt` (main) and `qlib_engine/requirements.qlib.txt` (Qlib). Data versions are the snapshot ids in the Data Center; every saved result names the snapshot it used. The SEC asks automated clients for a real contact: set `SEC_USER_AGENT` in `.env`.

---

## Real Out-of-Sample Benchmarks (2024-01-03 → 2026-11-17)

Executed natively inside Microsoft Qlib (`T-1 close signal → T open fill`, `Top-K=12`, `5d rebalance`, `10% single / 30% sector hard caps` with cash retention, `10 bps/side commission + 5 bps/side independent slippage`, `$1,000,000` initial capital):

| Group | Model / Benchmark | Factors | Total Return | CAGR | Sharpe | MaxDD | vs SPY | Reb TO | Fee + Slip (`$`) | Rank IC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | Ridge Benchmark | 24 | +107.92% | +29.11% | 1.17 | -24.52% | +47.89% | 37.1% | 243,615 | +0.0230 |
| 02 | **Ridge Enhanced (Served v1)** | 32 | **+107.96%** | **+29.12%** | **1.17** | -25.93% | **+47.93%** | 40.0% | 262,623 | **+0.0280** |
| 03 | LightGBM Benchmark | 24 | +84.27% | +23.78% | 1.00 | -20.94% | +24.24% | 38.0% | 227,772 | +0.0161 |
| 04 | LightGBM Enhanced | 32 | +83.71% | +23.65% | 0.99 | -22.27% | +23.68% | 37.3% | 226,181 | +0.0164 |
| 05 | Ensemble Benchmark | 24 | +106.52% | +28.80% | 1.13 | -26.97% | +46.49% | 34.4% | 224,999 | +0.0198 |
| 06 | Ensemble Enhanced | 32 | +91.66% | +25.49% | 1.02 | -24.18% | +31.63% | 37.6% | 237,356 | +0.0266 |
| 07 | Equal Weight (99 Leaders) | 0 | +75.48% | +21.69% | **1.69** | **-14.37%** | +15.45% | 1.5% | 8,475 | — |
| 08 | SPY Benchmark | 0 | +60.07% | +17.85% | 1.13 | -18.64% | +0.04% | — | 1,486 | — |

- **5 Start-Date Offset Robustness (`Ridge Enhanced`)**: Mean Return `+94.00% ± 12.25%`, Mean CAGR `+25.98% ± 2.79%`, Mean Sharpe `1.07 ± 0.09` (all 5 phases beat SPY and Equal Weight).
- **Dynamic CAPM Audit**: Injecting `beta_60d * spy_drift_5d` directly into cross-sectional ranking collapses Rank IC (`0.0280 → 0.0062`) and cuts net return (`+107.96% → +63.18%`), confirming that cross-sectional selection must strictly use `pure_alpha`.
- **Legacy Cross-Validation**: Matched Close-to-Close 5d return correlation between Qlib and legacy `portfolio/backtest.py` is **`0.99947`**. Full tables & root-cause explanations live in [docs/architecture.md](docs/architecture.md).

### Phase 5: SEC Earnings & News Events (retrospective, ¥0 LLM)

Paired native-Qlib test of Base32 vs Base32 + 4 point-in-time SEC earnings event features (SUE, revenue acceleration, CFO YoY, fresh SUE) with the same Ridge model, samples, low-turnover rule and costs across 5 start-date offsets: 5-offset median ΔNet CAGR **−2.07pp** (Dev 2022–2023) and **−1.72pp** (Retro 2024–2026), 2/5 offsets improved in each, so the earnings arm is not promoted. The news snapshot covers only 2026-08..2026-12 for 99 stocks, so news is reported as coverage plus an SEC-verified earnings-news event study instead of a backtest arm. Details, tables and timing/revision audits: [docs/architecture.md §6.6](docs/architecture.md).

```powershell
.venv\Scripts\python -m factor_platform.phase5_event_study
.venv-qlib\Scripts\python -m qlib_engine.benchmarks.run_phase5_event_comparison
.venv\Scripts\pytest tests\factor_platform\test_phase5_events.py -v
```

---

## FastAPI Research Lab Endpoints (`/api/research/*`)

| Method | Path | Description |
|---|---|---|
| GET | `/api/research/status` | Qlib `REG_US` engine health, SHA-256 dataset manifest, survivorship disclosure, models & strategies |
| POST | `/api/research/data/sync` | Run historical build or corporate-action-aware incremental sync to Qlib `.bin` store |
| POST | `/api/research/experiments/run` | Submit form parameters or raw YAML to launch an async Qlib Workflow + MLflow Recorder backtest |
| GET | `/api/research/jobs/{job_id}` | Poll job progress, logs, and resulting `run_id` |
| GET | `/api/research/experiments` | Query persistent MLflow Recorder history (filterable by experiment, model, strategy) |
| GET | `/api/research/experiments/{run_id}` | Full experiment artifacts: daily NAV, drawdown, holdings by date, trade blotter, costs & resolved YAML |
| POST | `/api/research/experiments/compare` | Align and compare multiple experiments side-by-side (curves, metrics, return correlation matrix) |
| POST | `/api/research/experiments/{run_id}/reproduce` | Reproduce any recorded experiment verbatim from its stored resolved YAML |
| POST, GET | `/api/research/robust/run`, `/api/research/robust`, `/api/research/robust/{id}` | Choose settings over several separate periods with a final holdout run |
| GET | `/api/research/event-study` | Phase 5 earnings/news event study: timing & revision audits, signal IC, paired 5-offset Qlib backtests, news coverage |
| GET | `/api/research/earnings-compare?ticker=&as_of=&compare=qoq` | Phase 6 quarter comparison as known on `as_of`: first and latest values, revisions, SEC filing links |
| GET | `/api/research/trail` | Phase 10 research trail: snapshot, factors, experiments, forward simulation and conclusion, with links |
| GET | `/api/research/agent-evaluation` | Phase 8 stage-by-stage evaluation of the research agents on stored cases |
| GET | `/api/research/return-attribution?mode=live\|replay` | Phase 7 excess return over SPY of the three frozen strategies: cash, sector, selection, cost, reconciliation and basic risk |
| GET | `/api/research/benchmarks` | Fetch persisted 8-group acceptance benchmarks, cost sensitivity, 5-offset, strategy & CAPM audit reports |
| GET | `/api/research/cross-validate` | Run live matched-assumption comparison between native Qlib and legacy `portfolio/backtest.py` |

*(All existing AlphaPulse endpoints — `/api/forecast*`, `/api/predict`, `/api/risk`, `/api/portfolio/*`, `/api/ask`, `/api/xbrl`, `/api/catalysts`, `/api/analyze*`, `/api/fund/*`, `/api/forward-test*` — remain fully intact.)*
