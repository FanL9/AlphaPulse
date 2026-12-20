# AlphaPulse AI × Microsoft Qlib — Architecture & Quantitative Research Specification

## 1. Executive Summary

AlphaPulse AI integrates **Microsoft Qlib (`pyqlib 0.9.7`)** as its institutional-grade underlying quantitative research engine while preserving all existing production capabilities (live multi-factor forecaster, FinRAG/XBRL, LangGraph multi-agent committee, `$1M` AI Paper Fund, and the legacy `portfolio/backtest.py` engine for cross-validation).

To prevent dependency conflicts between AlphaPulse's existing ML/LLM runtime (`Python 3.12`, `pandas 3.1.1`, `numpy 2.5.5`, `torch 2.15.0`, `haystack-ai 3.5.0`) and Qlib's ecosystem (`pyqlib 0.9.7`, `pandas 2.3`, `numpy 2.1`, `mlflow 3.12`, `cvxpy`), Qlib runs as an **isolated Docker microservice (`qlib-engine`, Python 3.11, port `:8001`)** with an optional local `.venv-qlib` mirror for direct research and testing.

- **Research Pipeline, Phases 2–10 (current)**: [figure1_research_pipeline_v4.png](figure1_research_pipeline_v4.png) ([PDF](figure1_research_pipeline_v4.pdf))
- **System Architecture, Phases 1–10 (current)**: [figure2_system_architecture_v4.png](figure2_system_architecture_v4.png) ([PDF](figure2_system_architecture_v4.pdf))
- **Regenerate**: `D:\DataMining\.venv\Scripts\python.exe docs\draw_architecture_v4.py`
- **Phase 1 Research Pipeline (earlier version)**: [figure1_qlib_research_pipeline.png](figure1_qlib_research_pipeline.png) ([PDF](figure1_qlib_research_pipeline.pdf))
- **Phase 1 System Architecture (earlier version)**: [figure2_system_architecture_qlib.png](figure2_system_architecture_qlib.png) ([PDF](figure2_system_architecture_qlib.pdf))

---

## 2. US Market Data Adaptation (`qlib_engine/data/`)

### 2.1 Tiingo → Qlib `REG_US` Mapping
- **Source Snapshot**: `data/raw/prices_tiingo.parquet` (`419,980` bars, `2010-01-04` → `2026-11-18`, `4,246` NYSE trading days, `99` GICS sector leaders + `SPY`, `0` missing values, `44` split events, `5,902` dividend events).
- **Adjustment & Dollar-Volume Conservation**:
  - `$open`, `$high`, `$low`, `$close` store Tiingo split- and dividend-adjusted prices (`adjOpen..adjClose`).
  - `$factor = adjClose / close` satisfies `adj_price = raw_price * factor` (`max |adjOpen - open * factor| = 1.01e-10`), aligning directly with Qlib `Exchange.round_amount_by_trade_unit(amount, factor)` for `trade_unit = 1` (US single-share lots).
  - `$volume = raw_volume / factor` guarantees **exact dollar-volume conservation** (`$close * $volume == raw_close * raw_volume`, max relative error `3.63e-16`), correcting the fact that Tiingo's `adjVolume` adjusts for splits only and understates historical dollar volume for dividend payers.
  - Additional audit fields persisted in Qlib binary format: `$vwap`, `$change`, `$raw_close`, `$adj_volume`, `$div_cash`, `$split_factor`.
- **True Listing Intervals (No Back-Filling)**:
  - Each ticker's active interval in `instruments/sp500_leaders99.txt` starts on its true first trading date: `TSLA` (`2010-06-29`), `MPC` (`2011-06-23`), `PSX` (`2012-04-12`), `META` (`2012-05-18`), `ABBV` (`2013-01-02`), `LIN` (`2018-10-01`).
- **Corporate-Action-Aware Incremental Sync**:
  - `QlibUSDataAdapter.incremental_update()` compares incoming daily bars (from Tiingo / `live_store`) against existing `.day.bin` tails. Tickers with new dividends (`divCash > 0`), splits (`splitFactor != 1.0`), or historical factor drift (`> 1e-5`) automatically trigger a full single-ticker rewrite; unaffected tickers receive O(1) tail appends.
  - Triggered automatically after daily close updates by `data_pipeline/live_update.py` via `POST http://qlib-engine:8001/internal/data/sync` (only when `QLIB_ENGINE_URL` is set, as in Docker).
- **Local engine**: without Docker, the web app starts the engine on `127.0.0.1:8002` when the Research Lab first needs it (`backend/research_client.py`). The engine stops after the web app is gone and its running experiments have finished.
- **Point-in-Time & Survivorship Bias Disclosure**:
  - `data/qlib/us_data/meta/dataset_manifest.json` records the SHA-256 `data_version` and explicitly discloses that while prices, signals, and rebalancing are strictly Point-in-Time, the static 99-stock universe (`sp500_leaders99`) carries **material survivorship and look-ahead selection bias**.
  - `qlib_engine/data/feature_bridge.py` defines `PointInTimeUniverseProvider` and `PointInTimeFeatureSource` interfaces for future migration to historical S&P 500 membership, SEC XBRL panels, FinRAG/news catalysts, and Factor Agent DSL factors.

---

## 3. Unified Backtest System & Portfolio Strategies

### 3.1 Strict Temporal Lineage (Zero Look-Ahead)
Every executed order explicitly logs three distinct timestamps:
1. **`signal_date` (`T - 1` close)**: Market close when features and model scores are finalized (`signal_shift_days = 1`). All rolling volatilities (`60d`) and covariance matrices (`120d`) use returns `<= signal_date` only.
2. **`trade_date` (`T` open)**: Next NYSE trading day open execution via Qlib's native `Exchange` (`region=REG_US`, `trade_unit=1`, `limit_threshold=None`, `deal_price="open"`). Order sizing (`AlphaPulseOrderGenerator`) uses strictly `T - 1` closing prices and factors.
3. **`settlement_date` (`T` close)**: End-of-day mark-to-market valuation using `$close`.

### 3.2 Independent Fee & Slippage Control
Qlib's built-in `impact_cost` applies a quadratic volume-participation penalty (`impact_cost * (trade_val / total_trade_val)^2`), which becomes near-zero for `$1M` orders in mega-cap S&P 500 leaders. To guarantee transparent, independently controllable per-side slippage alongside commission inside Qlib's native `Exchange`:
- **Commission**: Configured via Qlib `open_cost = open_cost_bps * 1e-4` and `close_cost = close_cost_bps * 1e-4` (default `10 bps` buy, `10 bps` sell).
- **Slippage**: Configured via Qlib's native tuple `deal_price = ("$open * (1 + slip)", "$open * (1 - slip)")` (default `5 bps` buy, `5 bps` sell), tracked separately from commission in every trade record (`commission_usd` vs `slippage_usd`).

### 3.3 Hard Weight Constraints & Cash Retention
`qlib_engine/strategies/constraints.py` implements water-filling projection enforcing:
- Long-only (`w_i >= 0`), single-stock cap (`w_i <= max_single_weight`, default `10%`), GICS sector cap (`sum_{i in s} w_i <= max_sector_weight`, default `30%`), and total exposure (`sum w_i <= target_exposure`, default `100%`).
- **No Re-Normalization Over Caps**: Whenever single-stock and sector caps prevent reaching `100%` invested across selected candidates, the unallocated remainder **remains strictly in cash**.

### 3.4 Supported Qlib Strategies
All strategies inherit directly from Qlib's `WeightStrategyBase` or `TopkDropoutStrategy`:
- `topk_equal`, `topk_inv_vol`, `topk_hrp` (Ward-linkage HRP + alpha tilt), `topk_mvo` (Ledoit-Wolf SLSQP Mean-Variance), `topk_dropout` (native Qlib `TopkDropoutStrategy`), `equal_weight_universe`, `spy_buy_hold`, and `custom` (YAML-specified class path).

---

## 4. Real Out-of-Sample Validation Results (2024-01-03 → 2026-11-17)

All results below are genuine outputs from `qlib_engine/workflow/batch_benchmark.py` persisted in Qlib's MLflow Recorder (`data/qlib/benchmarks/validation_report.json`).

### 4.1 8-Group Acceptance Benchmarks
Default settings: `T-1 close → T open`, `Top-K = 12`, `5d rebalance (offset 0)`, `10% single / 30% sector hard caps`, `10 bps/side commission + 5 bps/side slippage`, `$1,000,000` initial capital.

| Group | Model / Benchmark | Factors | Total Return | CAGR | Sharpe | MaxDD | vs SPY | Reb TO | Fee (`$`) | Slip (`$`) | Avg Cash | Rank IC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | **Ridge Benchmark** | 24 | +107.92% | +29.11% | 1.17 | -24.52% | +47.89% | 37.1% | 162,411 | 81,204 | 2.20% | +0.0230 |
| 02 | **Ridge Enhanced (Served v1)** | 32 | **+107.96%** | **+29.12%** | **1.17** | -25.93% | **+47.93%** | 40.0% | 175,083 | 87,540 | 0.78% | **+0.0280** |
| 03 | **LightGBM Benchmark** | 24 | +84.27% | +23.78% | 1.00 | -20.94% | +24.24% | 38.0% | 151,849 | 75,923 | 2.70% | +0.0161 |
| 04 | **LightGBM Enhanced** | 32 | +83.71% | +23.65% | 0.99 | -22.27% | +23.68% | 37.3% | 150,788 | 75,393 | 2.91% | +0.0164 |
| 05 | **Ensemble Benchmark** | 24 | +106.52% | +28.80% | 1.13 | -26.97% | +46.49% | 34.4% | 150,000 | 74,999 | 2.33% | +0.0198 |
| 06 | **Ensemble Enhanced** | 32 | +91.66% | +25.49% | 1.02 | -24.18% | +31.63% | 37.6% | 158,238 | 79,118 | 1.42% | +0.0266 |
| 07 | **Equal Weight (99 Leaders)** | 0 | +75.48% | +21.69% | **1.69** | **-14.37%** | +15.45% | 1.5% | 5,650 | 2,825 | 1.34% | — |
| 08 | **SPY Benchmark** | 0 | +60.07% | +17.85% | 1.13 | -18.64% | +0.04% | — | 991 | 495 | 0.59% | — |

### 4.2 Transaction Cost Sensitivity (Ridge Enhanced · Independent Fee & Slippage)

| Fee / Side | Slippage / Side | Total Return | CAGR | Sharpe | MaxDD | Total Fee (`$`) | Total Slip (`$`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 bps | 0 bps | +147.30% | +37.17% | 1.42 | -25.58% | 0 | 0 |
| 5 bps | 0 bps | +133.35% | +34.42% | 1.34 | -25.69% | 93,704 | 0 |
| 10 bps | 0 bps | +120.25% | +31.73% | 1.26 | -25.81% | 181,068 | 0 |
| 25 bps | 0 bps | +85.13% | +23.98% | 1.01 | -26.15% | 408,787 | 0 |
| 50 bps | 0 bps | +38.94% | +12.16% | 0.59 | -27.25% | 694,537 | 0 |
| 0 bps | 5 bps | +133.52% | +34.45% | 1.34 | -25.70% | 0 | 93,789 |
| 5 bps | 5 bps | +120.35% | +31.75% | 1.26 | -25.82% | 90,602 | 90,600 |
| **10 bps** | **5 bps** | **+107.96%** | **+29.12%** | **1.17** | **-25.93%** | **175,083** | **87,540** |
| 25 bps | 5 bps | +74.95% | +21.56% | 0.93 | -26.29% | 395,881 | 79,175 |
| 50 bps | 5 bps | +31.15% | +9.93% | 0.51 | -28.17% | 673,024 | 67,302 |

### 4.3 5 Start-Date Offset Robustness (Ridge Enhanced · 5-Day Rebalance)

| Offset | First Trade Date | Total Return | CAGR | Sharpe | MaxDD | Reb TO |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2024-01-03 | +107.96% | +29.12% | 1.17 | -25.93% | 40.0% |
| 1 | 2024-01-04 | +102.60% | +27.95% | 1.14 | -26.21% | 40.8% |
| 2 | 2024-01-05 | +80.64% | +22.92% | 0.97 | -25.43% | 39.3% |
| 3 | 2024-01-08 | +81.97% | +23.24% | 0.99 | -27.13% | 40.3% |
| 4 | 2024-01-09 | +96.83% | +26.66% | 1.10 | -26.80% | 39.5% |
| **Mean ± Std** | — | **+94.00% ± 12.25%** | **+25.98% ± 2.79%** | **1.07 ± 0.09** | — | — |

All 5 start-date phases outperform both SPY (`+60.07%`) and Equal Weight (`+75.48%`) net of 10 bps fee + 5 bps slippage, while revealing that Offset 0 sits at the upper end of phase dispersion.

### 4.4 Portfolio Construction Strategy Comparison (Ridge Enhanced)

| Strategy | Total Return | CAGR | Sharpe | MaxDD | Reb TO | Avg Cash | Target Max Single / Sector |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `topk_equal` | +107.39% | +28.99% | 1.13 | -26.49% | 38.8% | 0.77% | 0.10 / 0.30 |
| `topk_inv_vol` | +107.96% | +29.12% | **1.17** | -25.93% | 40.0% | 0.78% | 0.10 / 0.30 |
| `topk_hrp` | +105.52% | +28.59% | 1.14 | **-25.72%** | 40.9% | 0.77% | 0.10 / 0.30 |
| `topk_mvo` | +96.87% | +26.67% | 1.13 | -25.90% | 42.8% | 0.77% | 0.10 / 0.30 |
| `topk_dropout` (Qlib Native) | **+115.07%** | **+30.64%** | 1.11 | -27.64% | **28.8%** | 0.59% | native un-capped |

### 4.5 Dynamic CAPM Impact Audit (Offline vs Online Prediction Alignment)

| Strategy | Signal Mode | Total Return | CAGR | Sharpe | Rank IC | ICIR | 5d RMSE | Top-K Overlap vs Alpha |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `topk_inv_vol` | `raw_pred` | +107.96% | +29.12% | 1.17 | +0.0280 | 0.9829 | 0.04220 | 100.0% |
| `topk_inv_vol` | `pure_alpha` | +107.96% | +29.12% | 1.17 | +0.0280 | 0.9829 | 0.04240 | 100.0% |
| `topk_inv_vol` | `dynamic_capm` | **+63.18%** | **+18.64%** | **0.83** | **+0.0062** | **0.1592** | 0.04247 | **52.65%** |
| `topk_mvo` | `pure_alpha` | +96.87% | +26.67% | 1.13 | +0.0280 | 0.9829 | 0.04240 | 100.0% |
| `topk_mvo` | `dynamic_capm` | **+49.00%** | **+14.93%** | **0.71** | **+0.0062** | **0.1592** | 0.04247 | **52.65%** |

**Key Conclusion**: Injecting dynamic CAPM (`beta_60d * spy_drift_5d`) directly into cross-sectional ranking shifts average selected portfolio beta by **`+0.363`**, drops Top-K membership overlap to **`52.65%`**, and collapses Rank IC from **`+0.0280`** to **`+0.0062`** (degrading net returns by ~45–48 percentage points). AlphaPulse therefore enforces a strict **Unified Signal Contract**: cross-sectional ranking and portfolio optimization always consume **`pure_alpha`**, while `dynamic_capm` remains isolated as a toggleable experiment variable and UI total-return band display layer.

### 4.6 Cross-Validation vs Legacy `portfolio/backtest.py`

- **5-day Matched Return Correlation**: **`0.99947`**
- **Legacy (`portfolio/backtest.py`, Close-to-Close 5d, 10 bps fee, 0 slip)**: Total Return `+109.48%`, CAGR `+29.54%`, Sharpe `1.20`, MaxDD `-24.77%`, Reb TO `40.1%`, Cash `0.00%`.
- **Qlib Native (Matched Close-to-Close, 10 bps fee, 0 slip, `trade_unit=1`)**: Total Return `+101.18%`, CAGR `+27.59%`, Sharpe `1.12`, MaxDD `-25.71%`, Reb TO `39.3%`, Cash `0.77%`.
- **Qlib Native (Institutional T+1 Open, 10 bps fee + 5 bps slip, 10%/30% hard caps)**: Total Return `+107.96%`, CAGR `+29.12%`, Sharpe `1.17`, MaxDD `-25.93%`, Reb TO `40.0%`, Cash `0.78%`.
- **Root-Cause Decomposition of Differences**:
  1. **5d Point-to-Point vs Daily MTM**: Legacy ignores intra-week troughs (`MaxDD -24.77%` vs Qlib daily `-25.71%`).
  2. **Integer Share Rounding & Cash Buffer**: Qlib enforces US whole shares (`trade_unit=1`) and holds `~0.77%` cash vs legacy fractional shares (`0.00%` cash).
  3. **Hard Single-Stock Cap Enforcement**: Legacy (`portfolio/backtest.py:56-57`) clips weights to `10%` then re-normalizes (`w /= w.sum()`), silently allowing weights `> 10%`; Qlib strictly enforces hard caps without re-normalization.
  4. **Overnight Execution Gap + Independent Slippage**: Institutional Qlib trades on `T+1 open` with `5 bps/side` slippage and a hard `30%` GICS sector cap.

---

## 5. Phase 2: Point-in-Time (PIT) Financial Data Infrastructure (`pit_data/`)

- **Pipeline Diagram**: [figure1_pit_lakehouse_qlib_pipeline.png](figure1_pit_lakehouse_qlib_pipeline.png) ([PDF](figure1_pit_lakehouse_qlib_pipeline.pdf))
- **System Architecture v2 (earlier version)**: [figure2_system_architecture_v2.png](figure2_system_architecture_v2.png) ([PDF](figure2_system_architecture_v2.pdf))
- **Complete Schema Dictionary**: [data_dictionary.md](data_dictionary.md)

### 5.1 Three-Layer Lakehouse + DuckDB + MongoDB Architecture
- **Parquet Three-Layer Lakehouse (`data/lake/`)**: Single source of truth (`raw/` immutable vendor payloads, `cleaned/` 14 standardized PIT tables with 7 temporal audit columns, `features/<universe_id>/<snapshot_id>/` universe-isolated factor panels & predictions).
- **DuckDB 2.0 Embedded Analytical Catalog (`data/lake/catalog.duckdb`)**: Zero-copy SQL views directly over Parquet (`read_parquet(..., hive_partitioning=true)`), lock-free concurrent reads across containers, native `ASOF`/bi-temporal filtering, SHA-256 content-hashed snapshots, and automatic cache invalidation.
- **MongoDB Atlas Local (`mongo:27017`)**: Retained cleanly for online low-latency state (live quotes/forecasts, FinRAG hybrid vector+BM25 index with DST-accurate `exchange_calendars` XNYS close cutoffs, `$1M` AI Paper Fund ledger).

### 5.2 Free-First Data Coverage & Honest Survivorship Bias Audit (`snap_20261215_dc9c4987d5`)
- **Permanent Security Master**: `822` permanent entities (`821` historical S&P 500 constituents since 2010 + `SPY`), `881` LEAN-style `symbol_map` intervals separating renames (`FB→META`, `ANTM→ELV`, `CBS→VIAC→PARA`), index removals, cash/stock mergers, and bankruptcies (`SIVB→SIVBQ`, `FRC→FRCB`, `BBBY→BBBYQ`, `SHLD→SHLDQ`, `ENDP→ENDPQ`).
- **Real Ingested Scale**: `3,077,755` daily bars across `694` unique securities (`72` delisted/bankrupt/M&A via Tiingo `permaTicker`/OTC + `100` legacy Tiingo + `522` active/demoted/renamed via `yfinance` with exact split-unadjustment restoring `99.984%` raw-close parity against Tiingo), `31,018` corporate actions, `124,648` SEC filings with exact UTC `acceptanceDateTime`, `883,451` bi-temporal SEC XBRL facts (`93,967` tracked restatements), `2,377,161` daily PIT market cap rows, `22,646` true ALFRED macro vintage rows, and `53,049` cross-wire deduplicated news items.
- **Year-by-Year S&P 500 Price Coverage**: `80.58%` avg (2010–2015), `95.50%` avg (2016–2026), **`97.48%` avg during OOS 2020–2026**. Remaining `150` missing historical tickers (`9` bankruptcies, `97` M&A buyouts, `13` index removals, `23` unknown delists, `8` recent/special; `78` resumable as Tiingo free quota resets) are explicitly disclosed with severe stress overstatement bounded at `~17.65 bps/yr` (mixed M&A+bankruptcy net `~0.06 bps/yr`).
- **Data Quality Monitor (10 Categories)**: `0` CRITICAL violations (`0` missing required values, `0` duplicate PKs, `0` missing SPY NYSE sessions, `0` future-leakage sentinel violations, `0.016%` multi-source discrepancy).

### 5.3 Genuine 3-Universe Comparative Experiment (Independently Retrained, 2024-01-03 → 2026-11-18)
Identical institutional execution (`T-1 close → T open`, `10 bps` fee/side + `5 bps` slippage/side, `Top-K = 12`, `5d` rebalance, `10%` single / `30%` sector hard caps). Every universe independently rebuilt 32 PIT factors (cross-sectionally z-scored strictly on active universe members) and retrained expanding-window models with 7-day purge gaps:

| Universe | Model / Baseline | OOS Rank IC | ICIR | Net Total Ret | Net CAGR | Sharpe | MaxDD | Reb TO | Friction (`$`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_99` *(Biased Control)* | Equal Weight | — | — | +74.57% | +21.43% | 1.67 | -14.37% | 1.5% | 8,475 |
| `fixed_99` *(Biased Control)* | Ridge Enhanced | +0.0286 | 0.1362 | +87.94% | +24.60% | 1.02 | -25.83% | 36.7% | 233,381 |
| `fixed_99` *(Biased Control)* | LightGBM Enhanced | +0.0008 | 0.0044 | +50.59% | +15.34% | 0.78 | -21.98% | 48.4% | 269,393 |
| `fixed_99` *(Biased Control)* | Ensemble Enhanced | +0.0173 | 0.0849 | +69.18% | +20.11% | 0.91 | -22.03% | 38.6% | 240,063 |
| `sector_top9_pit` *(Dynamic Top-9)* | Equal Weight | — | — | **+38.05%** | **+11.90%** | **0.98** | -15.54% | 2.0% | 10,001 |
| `sector_top9_pit` *(Dynamic Top-9)* | Ridge Enhanced | +0.0234 | 0.1155 | +17.48% | +5.77% | 0.36 | -26.49% | 62.7% | 310,000 |
| `sector_top9_pit` *(Dynamic Top-9)* | LightGBM Enhanced | -0.0141 | -0.0996 | -15.15% | -5.57% | -0.21 | -24.36% | 58.4% | 251,490 |
| `sector_top9_pit` *(Dynamic Top-9)* | Ensemble Enhanced | +0.0048 | 0.0268 | -10.38% | -3.75% | -0.06 | -26.15% | 60.3% | 263,777 |
| `sp500_pit` *(Dynamic S&P 500)* | Equal Weight | — | — | **+41.77%** | **+12.94%** | **0.97** | -16.80% | 1.5% | 7,741 |
| `sp500_pit` *(Dynamic S&P 500)* | Ridge Enhanced | +0.0214 | 0.1181 | +45.15% | +13.87% | 0.61 | -31.04% | 72.9% | 374,757 |
| `sp500_pit` *(Dynamic S&P 500)* | LightGBM Enhanced | **+0.0115** | **+0.0992** | +15.80% | +5.25% | 0.33 | -24.49% | 73.6% | 349,996 |
| `sp500_pit` *(Dynamic S&P 500)* | **Ensemble Enhanced** | **+0.0209** | **+0.1343** | **+86.04%** | **+24.16%** | **0.94** | **-21.89%** | 73.2% | 435,436 |

**Key Empirical Insights**:
1. **Quantified Survivorship Bias**: Comparing passive Equal Weight on `fixed_99` (`+21.43%` CAGR, Sharpe `1.67`) against strictly PIT `sector_top9_pit` (`+11.90%` CAGR, Sharpe `0.98`) and `sp500_pit` (`+12.94%` CAGR, Sharpe `0.97`) reveals **`+8.5%` to `+9.5%/yr` of pure survivorship/hindsight inflation** embedded in static current-leader universes.
2. **Cross-Sectional Breadth Effect**: Expanding training breadth 5× to `sp500_pit` (`1.94M` rows, `679` historical constituents) turned LightGBM from overfit/negative on narrow 99-stock universes to genuine positive OOS IC (`+0.0115`, ICIR `+0.0992`) and lifted `Ensemble Enhanced` to **`+86.04%` net return (`+24.16%` CAGR, Sharpe `0.94`)**, outperforming `sp500_pit` Equal Weight (`+41.77%`) by **`+44.27%`** net of friction.
3. **Turnover Opportunity**: Weekly Top-12 selection across ~500 stocks raises 5-day turnover to `~73%` (`$435k` friction), highlighting turnover-penalized optimization / wider `TopkDropout` buffers as the highest-ROI improvement for Phase 3.

---

## 6. Phase 3: AI Factor Research Platform & Pareto Multi-Objective Mining (`factor_platform/`)

Phase 3 upgrades AlphaPulse AI from a fixed-feature forecasting system into a professional, reproducible **AI Factor Research Platform** built natively atop Phase 2's PIT Data Lakehouse (`sp500_pit` / `sector_top9_pit`) and Phase 1's Microsoft Qlib Engine (`:8001`).

### 6.1 Core Architectural Modules

1. **PIT Wide Panel & Upgraded Safe AST DSL (`factor_platform/{pit_panel,dsl}.py`)**
   - Strictly masks every cross-sectional operator (`rank`, `cs_zscore`, `cs_demean`, `sector_neutral`) to active PIT universe members (`active_mask`, zero zombie delisted fill).
   - Upgrades `sector_neutral(x)` to a **2D PIT GICS sector matrix** (`trade_date × security_id`) honoring historical 2016/2018/2023 GICS changes.
   - Reconstructs **true bi-temporal TTM & single-quarter fundamentals** across all 18 concepts in `fundamentals_pit`.
   - Extracts **Core-Gene fingerprints** (`core_genes`) stripping cosmetic wrappers (`rank`/`sector_neutral`) to stop structural clustering (fixing v5's `cfo/assets` loophole).
2. **Unified Factor Library (`factor_platform/{registry,builtin_factors}.py`)**
   - Unifies **611+ factors** across 9 categories, including **158 precomputed official Qlib `Alpha158`** factors cached in Parquet and **360 lazy on-demand `Alpha360`** specs, linked to PIT `snapshot_id` for automatic cache invalidation.
3. **Alphalens+ Deterministic Evaluation Engine (`factor_platform/evaluator.py`)**
   - Evaluates 1/5/10/20/60d IC decay (T+1 open execution returns), 10-decile monotonicity, Top-12 (control) & Top-15/20 (expansion) excess/hit rate/net Sharpe across 5 start-date offsets, left-tail crash AUC, Barra neutralization (pre vs post), Newey-West HAC, Block Bootstrap CI, Benjamini-Hochberg FDR, conditional pool synergy, and **Core99 vs Non-Core99 coverage-parity bias auditing** (automatically flagging `lm_*` `98.8%` gap and `days_since_filing` `55.2%` gap).
4. **Pareto Multi-Objective Mining & Isolated Memory (`factor_platform/{multi_objective,agent/}`)**
   - Optimizes 4D Pareto non-dominated frontier (`J2` Top-K Long Alpha, `J3` Tail Avoidance, `J4` Low-Turnover Net Sharpe, `J5` Marginal Pool Synergy) with NSGA-II crowding distance + hypervolume reward while computing all 6 objectives (`J1`–`J6`).
   - Enforces strict temporal isolation (`research_memory.max_data_date <= 2021-12-31`), checkpoint pause/resume, deterministic zero-LLM mode by default (¥0), and a hard 403 guard on paid LLM calls until explicitly authorized.
5. **Lifecycle Monitor, Qlib Bridge & Factor Lab UI (`lifecycle.py`, `qlib_bridge.py`, `backend/factor_routes.py`, `frontend/factor_lab.js`)**
   - 6-state lifecycle (`Candidate → Evaluating → Validated → Monitoring → Degraded → Retired`), continuous decay/turnover/correlation health monitoring, post-`2026-12-14` forward shadow ledger (**never auto-replacing the live served model**), one-click Factor Lab → Qlib backtest handoff, and the 9th terminal tab (**Factor Lab**).

### 6.2 Strict Nested Temporal Protocol (Zero Lookahead)

- **Warm-up (`2010-01-04` – `2010-12-31`)**: 252d rolling warm-up only.
- **Inner Factor Mining (`2011-01-03` – `2021-12-31`)**: ONLY data visible to factor mining, ablations, and BH-FDR screening (5 purged expanding CV folds `2017–2021`).
- **Outer Selection (`2022-01-03` – `2023-12-29`)**: Untouched during mining; used once to verify bear-market / rate-hike resilience.
- **Retrospective Validation (`2024-01-02` – `2026-12-14`)**: Explicitly tagged **`retrospective_validation_2024_2026`** (NOT a virgin holdout because 2024–2026 H2 was observed in Phases 1–2).
- **Independent Forward Validation (`> 2026-12-14`)**: Post-freeze shadow ledger only; live production serving bundle remains isolated.

### 6.3 Phase 3 Real Zero-LLM Experiment Summary (`sp500_pit`, 60-Candidate Fair Budget)

- **Pareto Multi-Objective (`D2_pareto_full`) vs Single-IC (`D1_single_ic`) vs Random (`E_random`) vs `Alpha158`**:
  - **Outer Selection (2022–2023 Ensemble, Top-12)**: `D2_pareto_full` (`-0.03` Sh, `+0.05` at Top-15, `-29.3%` MaxDD) beat `D1_single_ic` (`-0.07`), `C_qlib_alpha158` (`-0.17`), `E_random` (`-0.24`), and `B_enhanced_32` (`-0.29`); adding Pareto factors to Base 32 (`F2`) improved Outer Top-12 Sharpe by **`+0.12`** (`-0.29 → -0.17`) and reduced MaxDD by `4.3%`, whereas Single-IC (`F1`) degraded slightly (`-0.31`).
  - **Retrospective Validation (2024–2026 Ensemble, 5-offset net)**: `D2_pareto_full` achieved **`0.96` Top-12 Sharpe (`+10.1%/yr` excess)**, **`1.15` Top-15 Sharpe**, and **`1.27` Top-20 Sharpe** (turnover `35.1%`), strongly outperforming `D1_single_ic` (`0.72` / `-0.4%`), `B_enhanced_32` (`0.62` / `+3.0%`), `C_qlib_alpha158` (`0.33` / `-5.5%`, TO `84.7%`), and `E_random` (`0.29` / `-8.6%`, despite identical IC `+0.0181`!).
  - **Cross-Universe Replication (`sector_top9_pit`, Retro 2024–2026)**: `D2_pareto_full` again ranked #1 (`0.95` Top-12 Sh / `+5.3%/yr` ex / `-16.6%` MaxDD; `1.02` Top-20 Sh) vs `D1_single_ic` (`0.39`), `B_enhanced_32` (`0.36`), and `C_qlib_alpha158` (`0.27`).
  - **Controlled Ablations**: Research Memory (`G2_pareto_mem` vs `G1_pareto_bare`) contributed **`+0.07` Outer Sharpe** and **`+0.15`–`+0.20` Retro Sharpe**; UCB1 scheduling (`F2` vs `G2`) showed neutral (`0.00`) delta in the initial run due to 4D zero-origin hypervolume saturation.

### 6.4 Phase 3B: Dimensional Compiler, Fixed UCB1 & DeepSeek LLM 6-Way Controlled Study

Following explicit user authorization (hard budget cap `¥15.00 CNY`), we upgraded the platform with three engineering enhancements before running a strictly controlled 6-way benchmark (`sp500_pit`, `60`-candidate equal budget, `inner_mining_cv 2011–2021` isolation, `10+10 bps` fee + `5+5 bps` slippage, zero tuning on `2022–2026`):

1. **Deterministic Dimensional & Scale-Invariance Compiler (`factor_platform/dsl.py`)**: Enforces physical unit algebra (`PRICE`, `USD_FLOW`, `USD_STOCK`, `SHARES`, `VOLUME`, `RETURN`, `VOL_POINTS`, `DAYS`, `RATIO`, `DIMENSIONLESS`) at AST parse time, deterministically rejecting mixed-unit additions/subtractions (e.g., `high + vix`, `close - assets`) and raw unscaled dollar/price outputs.
2. **Fixed-Bounds Monotonic 4D Hypervolume (`factor_platform/agent/runner.py`)**: Replaces zero-origin hypervolume with fixed economic nadir/utopia bounds (`HV_OBJECTIVE_BOUNDS`), producing strictly positive, monotonic 4D HV (`0.0989`–`0.1189`) and restoring UCB1's family differentiation (`10/10/9/8` vs `4/4/5/5` pulls in `LLM_pareto`; `15` vs `5` in `Det_pareto_ucb`).
3. **DeepSeek Reasoner + Chat 1-Step Repair (`LLMProposerAdapter`)**: Total actual spend across the entire study was **`¥2.2712` CNY** (`237,876` tokens: `LLM_single_ic` `¥1.1482`, `LLM_pareto` `¥1.1230`), plus `¥0.1263` pre-run connectivity/calibration probe = **`¥2.3975` CNY grand total** (`16.0%` of the `¥15.00` ceiling).

| Arm / Factor Set | Eval / Acc (Yield) | Dup Rate | Outer 2022–23 WF Net12 (SR12) | Retro 2024–26 WF Net12 (SR12 / Turn) | Native Qlib Top-12 TotRet (SR / MDD / RebTurn) |
|---|---:|---:|---:|---:|---:|
| `B_enhanced_32` (32f baseline) | — | — | `-8.45%` (`-0.29`) | `+16.62%` (`+0.62` / `69.5%`) | `+60.65%` (`0.72` / `-26.65%` / `66.5%`) |
| `E_random_dim` (random, 8f) | `60 / 31` (`51.7%`*) | `0.0%` | `-6.28%` (`-0.31`) | `+9.41%` (`+0.55` / `57.9%`) | `+69.61%` (`1.16` / `-16.56%` / `56.5%`)† |
| `Det_single_ic` (3f) | `60 / 3` (`5.0%`) | `0.0%` | `+7.70%` (`+0.39`) | `+19.18%` (`+1.08` / `29.2%`) | `+80.14%` (`1.05` / `-18.27%` / `30.0%`)† |
| `Det_pareto_no_ucb` (8f) | `60 / 10` (`16.7%`) | `1.7%` | `-3.70%` (`-0.13`) | `+16.20%` (`+0.67` / `35.1%`) | `+69.04%` (`0.88` / `-25.46%` / `35.4%`) |
| `Det_pareto_ucb` (8f) | `60 / 8` (`13.3%`) | `3.3%` | `-2.86%` (`-0.10`) | `+10.79%` (`+0.47` / `63.5%`) | `+40.66%` (`0.65` / `-29.82%` / `61.4%`) |
| `LLM_single_ic` (DeepSeek, 8f) | `58 / 8` (`13.8%`) | `5.2%` | `-11.37%` (`-0.50`) | `+8.23%` (`+0.45` / `64.6%`) | `+14.55%` (`0.35` / `-19.96%` / `65.8%`) |
| **`LLM_pareto` (DeepSeek, 8f)** | **`55 / 25` (`45.5%`)** | `10.9%` | **`+9.04%` (`+0.30`)** | **`+15.73%` (`+0.71` / `34.7%`)** | **`+38.75%` (`0.58` / `-17.50%` / `37.3%`)** |
| `Base32 + Det_pareto_ucb` (40f) | — | — | `-7.61%` (`-0.24`) | `+18.18%` (`+0.67` / `68.3%`) | `+49.92%` (`0.64` / `-25.02%` / `65.0%`) |
| `Base32 + LLM_single_ic` (40f) | — | — | `-10.00%` (`-0.34`) | `+17.25%` (`+0.64` / `72.2%`) | `+64.26%` (`0.74` / `-24.92%` / `69.7%`) |
| **`Base32 + LLM_pareto` (40f)** | — | — | **`-3.08%` (`-0.11`)** | `+13.27%` (`+0.50` / `67.6%`) | **`+71.45%` (`0.79` / `-25.26%` / `68.3%`)** |

*Notes*: `*` Random baseline intentionally skips statistical significance gates. `†` Forensic audit revealed that `E_random_dim` (`rank(sector_neutral(equity))`, `rank(cs_demean(debt))`) and `Det_single_ic` (`rank(decay_linear(rd, 252))`) exploited a scale-invariance loophole by passing raw dollar totals directly into `rank()`, unintentionally creating Mega-Cap / Big-Tech size proxies that rode the 2024–2026 rally. In contrast, 100% of DeepSeek's 16 selected factors were genuine scale-normalized ratios/microstructure signals, where **`LLM_pareto` decisively beat `LLM_single_ic`** (`3.3×` yield, `43%` lower turnover, `+20.41%` higher 2022–23 Outer Net12, `+24.20%` higher Qlib 2024–26 Net12) and was the strongest additive boost on top of `Base 32` in Native Qlib (`+60.65% → +71.45%`, Sharpe `0.72 → 0.79`).

### 6.5 Phase 3C: 30-Seed Robustness Verification & DeepSeek V4.1 Flash 1214 Configuration

- **Part 1 (Zero-LLM, ¥0.00, 30 Independent Seeds + Type-B/C + 16-Factor LOO + 31 Native Qlib Spotchecks)**:
  - **Random-Search Forensic Verdict**: Phase 3B's `Det_single_ic_L (seed=42)` was at **P100.0** across 30 independent seeds (30-seed median Sharpe `+0.215`), and `Random_Filtered_IC_L` leaked raw dollar extensive fields in **93.3%** of seeds (`2.63/8` factors, doubling Mag-7 weight to `8.0%`). Under hardened **Track-H** (`forbid_raw_extensive_cs=True`), `Random_Filtered_IC_H` median Sharpe is `+0.456` (Native Qlib median `+9.56%` / Sharpe `0.26`).
  - **Pareto Advantage Confirmed Across 30 Seeds**: `Det_pareto_no_ucb_H` beat `Det_single_ic_K8_H` in **80%** of 30 seeds (`Wilc p=0.0002`, Market Block-Bootstrap `p=0.009`, `+8.73%/yr`); `Random_Filtered_Pareto_H` was the only selector beating `Random_Unfiltered_H` significantly in both regimes (`2022–23 Mkt p=0.025`, `2024–26 Mkt p=0.001`).
  - **DeepSeek Incremental Stability (Type-B Pool Resampling & Type-C 30 Model Seeds)**: Highly stable in the `2022–2023` bear/rate-hike outer set (`Base32 + LLM_pareto`: `+4.84% ± 3.40%/yr`, `ΔSh=+0.155`, **93%–97% win rate**, `Mkt Block-Boot p=0.001`, Barra residual `α=+12.34%`), while statistically neutral in the `2024–2026` mega-cap bull market (`ΔSh=+0.010`, `50%` win rate, `Mkt p=0.769`). LOO identified 3 all-weather positive DeepSeek factors.
- **Part 2 Paid Independent LLM Generation (COMPLETED — `deepseek-flash` / `DeepSeek-V4.1-Flash-1214`, 5 Truly Independent Track-H Seeds `3001..3005` + 25 Native Qlib Runs)**:
  - **Actual Spend**: `1,209,065` tokens (incl. probe), conservative peak-rate equivalent `¥6.6622`, **actual off-peak (50% off) estimated billing `¥3.3311`** (`¥0.0197` per accepted Pareto factor!).
  - **Standalone `LLM_pareto_Part2` (8f, Track-H, 0 dimensional leaks)**: `30.3%` yield (4.0× higher than `LLM_single_ic_Part2`'s `7.5%`), **39/40 unique formulas across 5 seeds**; `2024–2026` 5-offset Walk-Forward Median **`+20.73%/yr` / Sharpe `+1.006`** (Top-20 `+0.96`, #1 of all 33 arms!) vs `LLM_single_ic_Part2` `+0.507` (`Market Block-Boot p=0.029`); Native Qlib 5-seed Median **`+65.81%` / Sharpe `+0.84`** (MDD `-19.43%`) vs `LLM_single_ic_Part2` `+18.59% / 0.47`.
  - **Paired Incremental `Base32 + LLM_pareto_Part2` vs Paired `Base32`**: **5/5 (`100%`) win rate in BOTH `2022–2023` (`ΔAnn=+3.52%±1.60%`, `ΔSh=+0.104±0.053`, `Market p=0.015`, Barra `α=+8.28% t=+3.42`) AND `2024–2026` 5-offset Walk-Forward (`ΔAnn=+2.00%±1.48%`, `ΔSh=+0.077±0.052`, `Market p=0.247` — positive but not yet 5% market-significant)**; single-offset Native Qlib showed higher variance (`Median +62.36%` vs `Base32 +66.65%`, 2/5 seeds winning), highlighting offset sensitivity in Top-12 portfolios.
- **Phase 4 Step 1 — Low-Turnover Rank-Buffer Portfolio Verification (`qlib_engine/`, ¥0.00 LLM Spend, 19/19 Qlib Tests Passing)**:
  - Implemented native Qlib `AlphaPulseRankBufferStrategy` (`topk_rank_buffer`) inheriting `AlphaPulseWeightStrategy` with hold-rank buffer, stricter buy-rank entry threshold, max voluntary drop cap, immediate PIT forced-exit clearing, hard `10%/30%` caps with cash retention, and a no-trade weight drift band (`AlphaPulseOrderGenerator` sticky holdings).
  - **Strict Zero-Lookahead Dev Selection (`2022-01-04..2023-12-29`, Base32 only)**: Froze `buf_h30_b10_d2_w025` (`hold_rank_buffer=30, buy_rank_threshold=10, max_drop_per_rebalance=2, weight_drift_band=0.025`) -> `qlib_engine/configs/phase4_low_turnover_frozen.yaml`.
  - **Paired Retrospective Validation (`2024-01-03..2026-12-14`, 5 seeds × 5 start-date offsets = 100 native Qlib backtests, 10+10 bps fee + 5+5 bps slippage, T-1 close → T open)**:
    - **Base32 (Low-Turnover vs Baseline)**: 5-offset median Net CAGR `+6.23% → +14.81%` (paired `ΔNet=+8.78pp = ΔGross +1.10pp + Cost Savings +7.96pp`), Net Sharpe `0.355 → 0.642` (`ΔSharpe=+0.300`, `24/25` pairs & `5/5` offsets/seeds improved, Wilcoxon `p<0.0001`), annualized turnover `3428% → 978%` (`-71.6%`), MaxDD `-28.48% → -22.19%`.
    - **Base32 + DeepSeek Pareto (Low-Turnover vs Baseline)**: 5-offset median Net CAGR `+6.58% → +19.75%` (paired `ΔNet=+10.86pp = ΔGross +1.65pp + Cost Savings +8.10pp`), Net Sharpe `0.369 → 0.781` (`ΔSharpe=+0.336`, `25/25` pairs & `5/5` offsets/seeds improved, Wilcoxon `p<0.0001`), annualized turnover `3429% → 987%` (`-71.2%`), MaxDD `-26.45% → -22.09%`.
    - **DeepSeek Pareto Increment under Low-Turnover (`DeepSeek − Base32`)**: 5-offset median `ΔNet=+4.14pp [-1.71, +9.10]` (`ΔGross=+4.28pp`, `CostSave=-0.14pp`), `ΔSharpe=+0.131 [-0.065, +0.301]`, winning `16/25` pairs (`4/5` offsets, `4/5` seeds; Seed `3002` negative `-4.84pp`, Offset `1` negative `-1.71pp`, Wilcoxon `p=0.0105`).
  - Integrated into Research Lab (`GET /api/research/low-turnover`, `Low-Turnover Buffer (P4.1)` tab) with forward shadow ledger (`data/qlib/benchmarks/phase4_forward_shadow.json`, ready for `> 2026-12-14`, live `models/final_model.joblib` untouched).
- **Phase 4 Step 2 — New Model Comparison & Frozen Forward Shadow Simulation (`factor_platform/phase4_models.py`, `qlib_engine/benchmarks/run_phase4_model_and_forward.py`, ¥0.00 LLM Spend)**:
  - **Append-Only Forward Bar Sync**: `pit_data/sync_forward_bars.py` appended `1,008` strictly closed NYSE bars (`2026-12-15`, `2026-12-16`) for `504` active `sp500_pit` + `SPY` securities (`snap_20261217_145db0ddfa`, Qlib `us-tiingo-20261216-77afc11ca6aa`) without altering any `<= 2026-12-14` historical data.
  - **Zero-Cherry-Picking Model Comparison under Frozen `buf_h30_b10_d2_w025` (`2024-01-03..2026-12-14`, 8 arms × 5 offsets = 40 native Qlib backtests; hyperparameters tuned strictly on `2022–2023` Dev)**:
    - **Best overall arm**: `Ensemble (Ridge + LGBM Reg) · Base32 + DeepSeek Pareto`: 5-offset median Net CAGR **`+24.50%`** (`[6.13, 28.05]`), Net Sharpe **`0.909`** (`[0.354, 1.068]`), MaxDD `-22.26%`, Ann TO `1000.2%`, Cost Drag `3.82%/yr`.
    - **Fixed Factor Set, Change Model**: Switching from linear `Ridge` to `Ensemble` or `LGBM_Reg` improves Net CAGR/Sharpe on `3–4/5` offsets (e.g., `Ensemble − Ridge`: `+6.39pp` / `+0.195` Sharpe on `Base32`, `+4.02pp` / `+0.076` Sharpe on `DeepSeek Pareto`). By contrast, `LGBM_Ranker` (LambdaRank 10-decile) underperforms `Ensemble` (`-3.18pp` on `Base32`, `-10.49pp` on `DeepSeek Pareto`) with deeper drawdowns (`-29.5% .. -30.4%`) and higher cash drag (`16–19%`) despite winning Dev 2022–2023 tuning.
    - **Fixed Model, Add DeepSeek Pareto Factors (5-group zero-cherry-picking consensus)**: Positive on `Ridge` (`+1.95pp`, `5/5` offsets), `Ensemble` (`+2.23pp`, `4/5` offsets), and `LGBM_Reg` (`+2.18pp`, `3/5` offsets), negative on `LGBM_Ranker` (`-1.05pp`, `2/5` offsets).
  - **Audited Frozen Forward Shadow Ledger (`qlib_engine/benchmarks/forward_shadow_engine.py`, `data/qlib/benchmarks/phase4_forward_shadow.json`, 24/24 Qlib Tests Passing)**:
    - Enforces strict US Eastern Time (`America/New_York`) pre-open provenance (`max(freeze_et, signal_et, disk_mtime_et) < exec_open_et`). Reclassified `2026-12-15..2026-12-16` strictly as `REPLAY_NO_PRETRADE_PROOF` with explicit `60.0%` cash allocation (`+0.52%`) vs `40.0%` equity sleeve stock-selection (`+0.94%..+0.99%`) decomposition.
    - Tracks 3 parallel frozen strategies (`orig_base32`, `orig_deepseek_pareto`, `challenger_ensemble_deepseek`) with verified immutable pre-open snapshots locked `>22h` before their earliest eligible open **`2026-12-18 09:30:00 EST`**, append-only daily JSONL ledgers, and common-window alignment.
  - Exposed in Research Lab via `GET /api/research/model-comparison`, `GET /api/research/forward-shadow`, and the `Model Compare & Forward (P4.2)` tab.

### 6.6 Phase 5: SEC Earnings & News Events (`factor_platform/event_features.py`, `pit_data/news_events.py`, ¥0.00 LLM Spend)

**Question.** Do earnings and news events add stock-selection value on top of Base32? Every 2022–2026 number below is a **retrospective validation** (those years were already seen in Phases 1–4); none is a forward test.

**Earnings event data (SEC XBRL, no new downloads).**
- Four pre-registered features, frozen before any backtest (`EARNINGS_FEATURE_SPEC`, SHA-256 in the manifest): `ev_earn_sue` (seasonal-random-walk SUE: `(NI_q − NI_q−4) / std` of the previous 4–8 YoY differences), `ev_rev_accel` (revenue YoY growth this quarter minus last quarter), `ev_cfo_yoy` (operating cash-flow YoY change / total assets), `ev_earn_sue_fresh` (`ev_earn_sue · exp(−age/21)`, age in NYSE sessions since the quarter's first disclosure). Quarterly flows come from direct ~90-day facts or fiscal-YTD differencing (Q4 = FY − 9M). Features expire 126 sessions after the event.
- **Timing**: each fact is usable from `max(stored available_trade_date, NYSE session re-derived from the SEC acceptance timestamp)` (`pit_data.calendar.classify_disclosure`: after-hours, weekends, holidays and early closes roll to the next session). Audit: 26,235 / 28,047 filings match the re-derived session exactly; the rest were stored *later* (conservative after-close fallback), except 2 stored earlier, which the max rule now delays (18 fact rows). 12,074 older filings have no acceptance timestamp and use the after-close fallback.
- **Revisions are kept, never back-filled**: features are recomputed on every knowledge date from the latest fact versions available on that date. 30,920 restated facts are retained; most arrive inside the next periodic filing and enter the new quarter's event from that session, and 87 stand-alone amendments create extra versions of an already-disclosed quarter. Output: `data/lake/features/earnings_events/<snapshot>/earnings_feature_versions.parquet` (38,122 versions, 647 securities, first accession and source accessions per version).
- **Earnings surprise vs consensus is not computed**: the Lakehouse has no point-in-time consensus estimates. `consensus_surprise()` exists and refuses any estimate published at or after the announcement, ready for a future consensus source.
- Coverage of active `sp500_pit` members: 84% (2012) → 95% (2022) → 98% (2026) for `ev_earn_sue`.
- Standalone 5-day Rank IC 2012–2021: `ev_earn_sue` 0.0093 (NW t 2.76), `ev_rev_accel` 0.0073 (2.41), `ev_cfo_yoy` 0.0086 (2.55), `ev_earn_sue_fresh` 0.0094 (3.01).

**Paired native-Qlib comparison** (`sp500_pit`, Ridge with the Phase 4 Dev-selected alpha, identical 610,940 prediction cells, purged expanding annual refits, frozen Phase 4 rank buffer `buf_h30_b10_d2_w025`, Top-12 InvVol, 10 bp + 5 bp per side, T close → T+1 open, 5 start-date offsets):

| Window | Arm | Net CAGR median [min, max] | Net Sharpe median [min, max] | MaxDD | Ann. TO | Cost drag |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Dev 2022–2023 | Ridge · Base32 | −2.92% [−14.14, 6.16] | 0.043 [−0.367, 0.350] | −39.2% | 1041% | 3.08% |
| Dev 2022–2023 | Ridge · Base32 + Earnings | −8.87% [−16.21, 8.04] | −0.170 [−0.451, 0.410] | −38.8% | 1032% | 2.84% |
| Retro 2024–2026 | Ridge · Base32 | +10.05% [4.00, 17.66] | 0.526 [0.281, 0.779] | −22.7% | 987% | 3.37% |
| Retro 2024–2026 | Ridge · Base32 + Earnings | +8.33% [4.84, 25.27] | 0.462 [0.312, 1.017] | −25.0% | 993% | 3.27% |

| Paired Δ (Earnings − Base32) | ΔNet CAGR median [min, max] | ΔGross | Cost saving | ΔSharpe | Offsets improved |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Dev 2022–2023 | −2.07pp [−9.88, +6.63] | −2.02pp | −0.05pp | −0.084 | 2/5 |
| Retro 2024–2026 | −1.72pp [−3.58, +10.58] | −1.83pp | −0.02pp | −0.064 | 2/5 |

- Signal level: paired daily Rank IC difference +0.0026 in Dev (NW t 1.86) and −0.0004 in Retro (t −0.34). The small cross-sectional IC gain does not survive Top-12 selection with the rank buffer.
- Offset 0 alone would show +10.6pp for the earnings arm; the 5-offset median is negative. Single-offset results are not evidence.
- **Verdict**: no reliable incremental value from SEC-only earnings events in this setup. Keep Base32; do not promote the earnings arm. A real consensus-based surprise is the most promising next input.

**News snapshot (`news_pit`, existing data only).** 54,565 raw rows → 53,704 clean company items after story-cluster, URL and same-day headline dedup, PIT ticker mapping (69 unknown securities dropped) and availability checks (0 timestamp inconsistencies; 49,087 rows are vendor backfills, labelled retrospective). Coverage is **2026-08-08 → 2026-12-17, 99 securities (19.7% of active S&P 500)**: no overlap with Dev and only ~4 months of Retro, so no news arm was trained or backtested. Verifiable event class: earnings-results headlines (previews excluded) confirmed by an SEC 8-K/10-Q/10-K within [−3, +1] sessions (76% of 2,487 candidate headlines verified; 132 distinct events, 98 securities). Post-event abnormal return, entry at open T+1: 5d vs SPY +162 bp (date-clustered t 2.55) but only +58 bp vs equal-weight covered peers (clustered t 1.39), placebo on random sessions −26 bp. The SPY-relative drift is mostly a peer-group effect; no reliable news-event edge yet.

**Reproduce.**

```powershell
D:\DataMining\.venv\Scripts\python.exe -m factor_platform.phase5_event_study
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.run_phase5_event_comparison
D:\DataMining\.venv\Scripts\python.exe -m pytest tests\factor_platform\test_phase5_events.py -v
```

Outputs: `data/qlib/benchmarks/phase5_event_training_manifest.json`, `phase5_event_comparison_report.json`, signals `signals_sp500_pit_p5_ridge_{base32,base32_earnings}.parquet`, single-run YAMLs `qlib_engine/configs/experiments/phase5_*_retro_o0.yaml`, MLflow experiment `alphapulse_phase5_events`. Research Lab: `GET /api/research/event-study` and the `Earnings & News Events (P5)` tab. The frozen forward strategies, their YAML and the live model were not modified (SHA-256 checked before and after).

---

### 6.7 Phase 6: Quarterly Earnings Comparison, Revision Tracking & Safe Lake Rebuilds (¥0.00 LLM Spend)

**Earnings comparison** (`factor_platform/earnings_compare.py`, `GET /api/research/earnings-compare?ticker=&as_of=&compare=qoq|yoy`, Research Lab tab `Earnings Compare (P6)`)
- Covers revenue, net income and operating cash flow. The default compares the two newest quarters disclosed by `as_of`; `yoy` compares with the same quarter last year.
- Reuses the Phase 5 fact rules: a fact or revision counts from the later of its stored date and the session derived from SEC acceptance. Nothing after `as_of` is returned, not even a hint that a revision exists.
- Single-quarter and year-to-date figures are separate rows. Year-to-date periods of different lengths are not compared.
- Every figure lists its first disclosure, each revision and each unchanged re-filing, with accession number and SEC link. A derived quarter (for example Q4 = full year − nine months) links both filings.
- Missing values carry a reason. If two year-to-date figures imply negative revenue, the value is withheld as a probable XBRL tagging error and both sources are shown.
- Limits: USD facts from 10-K, 10-Q and 20-F XBRL only. 8-K press releases are not parsed, so a figure can have been public earlier than shown. When a filing is absent from `filings_pit`, only its filing date is known and the page says so.

Verified cases: Apple FY2026 Q4 vs Q3 (full page) and Axon Q2 2024 (restatement).

| Axon Q2 2024 | `as_of=2024-11-07` | `as_of=2024-11-08` |
|---|---:|---:|
| Revenue | 504,099,000 | 503,236,000 |
| Net income | 40,797,000 | 41,473,000 |
| Source | [10-Q 0001069183-24-000049](https://www.sec.gov/Archives/edgar/data/1069183/000106918324000049/0001069183-24-000049-index.htm) | [10-Q 0001069183-24-000061](https://www.sec.gov/Archives/edgar/data/1069183/000106918324000061/0001069183-24-000061-index.htm), accepted 2024-11-07 20:45 ET |

**Safe rebuilds** (`pit_data/price_store.py`)
- Incident: the web server's updater (`live_update.py`, weekdays 18:30 ET) runs an incremental rebuild after the 17:15 ET forward task. From a cache ending 2026-12-14 it deleted every price partition and rewrote only the cached bars, losing the bars the daily job had appended for 2026-12-15..17.
- `carry_over_newer_bars` now keeps verified bars the rebuild does not cover. The cutoff is per security, duplicates are removed on `(security_id, trade_date, source)`, and adjusted prices are re-anchored if the rebuild changed the adjustment basis.
- `price_write_lock` (`data/lake/.prices_write.lock`) is held by the rebuild while it publishes and by the daily job for its whole cycle. The rebuild merges again under the lock, so bars appended while it was fetching also survive.
- `write_cleaned_table` stages new partitions, reads them back, validates them, then swaps them in. A failed swap restores the old files.
- The daily sync also refills a day that has SPY or fewer than 95% of active members missing, without touching existing bars.
- Refilled bars only value trades that already have a pre-open snapshot. The forward engine still refuses to create orders after the open.

```powershell
D:\DataMining\.venv\Scripts\python.exe -m pytest tests\pit_data\test_rebuild_preserves_forward_bars.py tests\factor_platform\test_phase6_earnings_compare.py -v
```

### 6.8 Splits and Dividends in the Daily Sync and Forward Ledgers

**Return convention (unchanged).** Lake, Qlib and the forward ledgers all use total-return prices: `adj_* = traded price * adj_factor`. A split multiplies the factor by its ratio; a dividend multiplies it by `1 / (1 - dividend / previous close)`. Each dividend therefore counts once, through the factor, and is never also booked as cash.

**What was wrong.** (1) The sync ignored `split_factor`, so a split day would have shown a false crash (about -88% for an 8:1 split). (2) The job runs 75 minutes after the close, before Yahoo lists that day's dividends. The next sync used the stored bar as its anchor, so the dividend was lost for good. On 2026-12-17 all four dividends of the day were missed.

**Fix** (`pit_data/adjustments.py`, `pit_data/sync_forward_bars.py`)
- Factors are chained from the last official bar. Splits that happen after a bar are undone, so every bar is stored as traded.
- Each run checks the forward bars of the last 21 days again. A late split or dividend corrects the affected bars; the original and corrected bar are appended to `data/lake/revisions/prices_daily_revisions.jsonl`. Official history is never changed, and a recorded event is never removed.
- If the dividend is listed but `Adj Close` has not caught up, the dividend itself is used instead of the ratio, never both.
- An adjusted move of 30% or more on the newest session is held back until the next session confirms it, because it is usually a split the vendor has not listed yet. `held_back` and `revised_bars` appear in `scheduler_runs.jsonl`.
- `daily_ledger_*.jsonl` stays append-only. If a correction changes a recorded day, `daily_ledger_corrections_*.jsonl` receives the original row, the corrected row and the price revisions behind it. Reports use the latest correction. Orders, fills and pre-open snapshots are not touched.

**Verified with real events** (`tests/fixtures/yahoo_corporate_actions_2026.csv`): SNDK 8:1, CTVA 6.665:1 and DD 1:3 splits, plus DD, CTVA, ARES and CRM dividends.

| Split day | Traded price | Total return shown |
|---|---:|---:|
| SNDK 2026-11-20 (8:1) | -89.5% | -16.1% |
| CTVA 2026-10-01 (6.665:1) | -83.8% | +7.9% |
| DD 2026-06-24 (1:3 reverse) | +195.3% | -1.6% |

**Corrected on 2026-12-17** (no live ledger day existed yet; none of the four names was held or in a pre-open snapshot):

| Ticker | Dividend | Factor first stored | Corrected |
|---|---:|---:|---:|
| ARES | 1.35 | 1.000000 | 1.011152 |
| CRM | 0.44 | 1.000000 | 1.002815 |
| LUV | 0.18 | 1.000000 | 1.004385 |
| NDSN | 0.94 | 1.000000 | 1.002895 |

**Not corrected by design.** Yahoo also settles some opens and volumes after the first fetch (72 opens on 2026-12-17, up to 1.5%). The sync keeps the first stored prices and volumes; only splits and dividends are corrected. The full comparison for that day is in `data/lake/revisions/first_fetch_vs_settled_2026-12-15_17.csv`.

```powershell
# Check stored bars against the vendor again
D:\DataMining\.venv\Scripts\python.exe -m pit_data.sync_forward_bars --recheck
# Compare lake, Qlib and forward ledgers (exit code 1 on any mismatch)
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.reconcile_forward_prices
```

### 6.9 Phase 7: Return Attribution of the Three Frozen Forward Strategies (¥0.00 LLM Spend)

Splits each strategy's return over SPY into cash, sector allocation, stock selection and trading cost. Read-only for the lake, Qlib, pre-open orders, ledgers and models.

**Common days.** Only days with a pre-open snapshot, a ledger row in all three strategies and a settled price for every holding, as one unbroken run. A day is `PRICE_PENDING` when a held name has no bar yet and no later one; results stop before it and resume when the price arrives. `CARRIED_CLOSE` marks a known one-day hole valued at the last close, as the ledger does.

**Each day is three steps** (`qlib_engine/benchmarks/attribution_core.py`): previous close to open on the old holdings, the fills at the open, then open to close on the new holdings. Holdings and fills come from the same simulator that writes the ledger, through an optional recorder that does not change its result. The entry day has no overnight step.

| Line | Formula within a step |
|---|---|
| Cash position | cash weight x (0 - proxy return) |
| Sector allocation | (portfolio - proxy sector weight) x (proxy sector return - proxy return) |
| Stock selection | portfolio sector weight x (portfolio - proxy sector return); **includes the interaction term**, which is also stored separately as a memo |
| Commission, slippage | dollars at the open / net value at the open; each counted once |
| Proxy minus SPY | proxy return - SPY return; a benchmark difference, not a strategy result |
| SPY entry cost | the ledger charges SPY 15 bps to buy in on day one; shown so the total matches the ledger |

Steps, days and the whole period are compounded with Carino logarithmic linking. It leaves no residual, and linking step by step or day by day gives the same totals. The sum is compared with the ledger's own net value; the limit is 0.05 bps because ledger values are stored to 1e-6.

**Benchmark source.** State Street publishes only current SPY sector weights, so the proxy uses SPY's own share counts from its quarterly SEC N-PORT filings (`pit_data/providers/spy_holdings.py`). A filing counts only from the session after its SEC acceptance. Weights then move with prices and S&P 500 membership, and sector returns come from the same constituents.

**Historical replay** (2026-09-21 to 2026-12-14, 60 sessions, 12 holding periods). Frozen signals and rules, label `REPLAY_NO_PRETRADE_PROOF`: no order was saved before those opens, and it is kept apart from forward results.

| | Original Base32 | Original DeepSeek-enhanced | Ensemble + DeepSeek |
|---|---:|---:|---:|
| Net return | -13.18% | -17.95% | -18.04% |
| SPY | -9.12% | -9.12% | -9.12% |
| **Excess** | **-4.06%** | **-8.84%** | **-8.93%** |
| Cash position | +3.47% | +3.15% | +2.24% |
| Sector allocation | -3.61% | -3.02% | -3.34% |
| Stock selection | -3.31% | -8.33% | -7.16% |
| Trading cost | -0.63% | -0.65% | -0.68% |
| Proxy minus SPY | -0.12% | -0.11% | -0.11% |
| SPY entry cost | +0.13% | +0.13% | +0.13% |

Largest unexplained difference on any day or in total: 0.012 bps.

**Known gaps**
- N-PORT is quarterly and about 60 days late. Members added since are weighted by PIT market cap, at most 0.47% of weight on any replay day. 4 to 6 of 503 positions (0.2% to 0.3% of weight) have no matching price in the lake on the report date.
- The wrong share counts in `pit_market_cap` that Phase 7 found (WAT, BRK-B and others) are fixed; see section 6.10. With the corrected table the replay attribution changes by less than 0.001 percentage points per line.
- Sector labels are the lake's PIT map (SIC codes plus documented GICS changes), not licensed GICS.
- A held name that is delisted never gets another bar, so results would stop there until the case is handled.
- Sharpe ratio and tracking error need 60 days; the minimum is `MIN_RISK_DAYS`.

The daily forward task refreshes the forward report after the ledger and logs `attribution` in `scheduler_runs.jsonl`; a failure there does not fail the forward run. Results: `data/qlib/benchmarks/phase7_attribution_{live,replay}.json` and CSV tables in `data/qlib/benchmarks/attribution/`.

```powershell
# Forward ledger
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.return_attribution
# Historical replay
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.return_attribution --replay --end 2026-12-14 --days 60
# New SPY holdings filing (the next one is due around the end of February 2027)
D:\DataMining\.venv\Scripts\python.exe -m pit_data.providers.spy_holdings
```

### 6.10 Corrected PIT Market Cap (Version 2)

**Root cause.** Waters' 10-Q of 2026-08-11 shows 98,204 in a table in thousands, but its XBRL tag says millions, so the weighted-average count became 98.2 billion shares. The cover page and balance sheet were right. The old builder kept the weighted average because it sorted the sources in the wrong order. Four general faults:

| Fault in version 1 | Example | Version 2 (`pit_data/market_cap.py`) |
|---|---|---|
| Kept the least reliable source of a filing, sometimes a prior period | WAT, MCD | Cover page, then balance sheet, then weighted average; latest period, shortest span |
| Trusted the filer's scale | WAT $39T, MCD $0.2M | A count must fit the last accepted one, or be confirmed by a second source or the next filing, and fit the trading volume |
| Treated spin-offs as splits (Yahoo lists GE 2023 as 1.281) and split restated counts twice | GE, BKNG | Only whole-number and simple ratios change the count. Of 55 odd factors, 43 left the reported count unchanged and 2 acted as splits |
| Carried a count forever | Visa's last one is from 2010 | Flagged after 200 days, missing after 400 |

Every row has `quality_flag` and `shares_basis`. A count that is off by exactly 1,000 or 1,000,000 against the last accepted one is rescaled (`UNIT_CORRECTED`, 1,087 rows). Anything that cannot be verified is null with its reason.

| | Version 1 | Version 2 |
|---|---:|---:|
| Rows with a value | 2,388,215 | 2,366,540 |
| More than 100 times too small / too large | 18,881 / 1,576 rows, 111 securities | 0 known |
| Withdrawn as unverifiable | | 23,166 rows, 64 securities |
| Out of line with SPY's own holdings (5 quarter ends) | 3 to 5 stocks each | 0 |

The last line is an independent check: SPY holds companies in proportion to their float, so SPY's shares divided by our shares must be similar for every company.

**Effect on factors and frozen signals** (`factor_platform/market_cap_impact.py`). 14 of the 72 frozen factors read market cap: `fv_book_to_market`, `fv_earnings_yield` and 12 DeepSeek factors. Median daily rank correlation between the versions is 0.985 to 0.999, and no Rank IC moves by more than 0.0006. For the frozen models on 2026 sessions:

| | Original Base32 | Original DeepSeek-enhanced | Ensemble + DeepSeek |
|---|---:|---:|---:|
| Correction: median rank correlation / names kept in the top 10 | 0.998 / 9.8 | 0.997 / 9.7 | 0.997 / 9.7 |
| No market cap on the signal day: same measures | 0.89 / 7.7 | 0.92 / 7.0 | 0.91 / 7.7 |
| Replay excess over SPY, stored signals | -4.06% | -8.84% | -8.93% |
| Replay excess over SPY, version 2 signals | -4.16% | -7.85% | -10.08% |

**A larger problem than the wrong counts.** The daily task computes signals at 17:15 ET, but the market cap table is rebuilt at 18:30 ET. So in forward operation these factors are always neutral on the signal day, while the backtests had them. This is a difference between training and serving; the frozen strategies keep it, and it is recorded as a note.

**Frozen strategies.** They keep reading version 1, stored separately as `pit_market_cap_v1` and rebuilt by the unchanged old code. All other research reads version 2. Factor caches of the two versions have different names. Affected records are described in the append-only `data/qlib/forward_shadow/data_quality_notes.jsonl`, which the web app shows.

**Limits.** BRK-B, V and ARES have no usable count now: their filings list shares only per class. GOOG and GOOGL (also FOX/FOXA, NWS/NWSA) each carry the whole company at their own price (`cap_scope = entity_total_at_class_price`), which is right for ratios such as earnings yield but must not be added up. Stored 2026 signals and a rerun of the frozen bundles differ slightly (rank correlation 0.996); on 2026-12-17 the difference comes from the dividends corrected later, for earlier dates the cause was not isolated. Both comparisons above use reruns on the same data, so this does not affect them.

```powershell
D:\DataMining\.venv\Scripts\python.exe -m pit_data.market_cap_audit              # compare only; --publish writes the table and both snapshots
D:\DataMining\.venv\Scripts\python.exe -m factor_platform.market_cap_impact      # factors and frozen signals, no retraining
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.return_attribution --replay --signals data/qlib/benchmarks/market_cap_v2_signals --tag replay_mcap_v2
```

Snapshots before and after: `data/lake/snapshots/pit_market_cap/`. Changes by security and date: `data/lake/reports/market_cap_v2_changes.csv`.

### 6.11 Phase 8: What Each Agent Stage Adds (¥0.00 LLM Spend)

`agents/stage_eval.py` checks the 12 stored Supervisor runs by code. The stages are cut out of the same runs; separate runs without a stage would need paid calls and were not made.

| Stage | Statements | Figures found in the cited passages or model data | With a citation | Seconds |
|---|---:|---:|---:|---:|
| Quant forecast | – | parts add up to the forecast | | 2.1 |
| + filings | 29 | 43 of 43 | 100% | 18.9 with news |
| + news | 91 | 140 of 140 | 100% | |
| + debate | 150 | 616 of 620 | 47% | 11.6 |
| + supervisor | 69 | 174 of 174 | 49% | 33.9 |

- The four figures not found are counts the agents made themselves ("4 negative findings", "9 days before").
- **Leakage:** 0 of 151 sources were published after the forecast time; 41 filings were also checked against the SEC acceptance time.
- **Citation support:** both stored LLM judges fully supported 79.7% of 69 final sentences; at least one rejected 4. One of the partly supported sentences was cut at "U.S." by the sentence splitter, which is now fixed. Word overlap does not separate good from bad sentences, so it cannot replace the judges.
- **Negative results:** the forecast was on the right side of the median in 3 of 12 cases. Final confidence did not help: medium 0 of 6, low 3 of 6. The debate lowered the confidence cap in 3 cases. Findings from filings and news pointed the right way in 6 of the 7 cases where they took a side. Twelve cases on two dates are far too few to judge skill.
- **Not measured:** token cost of the stored runs (new runs save `usage`), separate runs without a stage, and LLM-judged support for findings and debate points of these cases.

### 6.12 Phase 9: Operations

One command checks the deployment and exits with 1 when something is wrong:

```powershell
D:\DataMining\.venv\Scripts\python.exe -m data_pipeline.health_check
```

It covers the web app, the optional Qlib engine, updater heartbeat and last update, forward task, lake freshness and duplicates, market cap coverage, SHA-256 of 21 frozen files (`data/qlib/forward_shadow/frozen_manifest.json`) and the lake/Qlib/ledger reconciliation.

Fixed in this phase:
- A forward run that was killed left `daily_job.lock` behind, and every later run would have been skipped. The lock is now held by the operating system and ends with the process.
- Failures of the lake rebuild and the forward hook were logged as warnings without a traceback. They are now errors with one.

Checked with real runs:

| Check | Result |
|---|---|
| Lake rebuild, twice, on a copy of the lake with the updater's own settings (about 7 minutes each) | All price bars and version 2 market caps identical to the live lake, 1,512 forward bars kept, 0 duplicates. Version 1 gained the 1,500 rows of 2026-12-15 to 12-17. The second run changed nothing |
| Frozen inference on copies of the signal files with the last session removed | The day is added once for all 503 stocks; a second run leaves the files unchanged |
| Daily forward run repeated | `OK_DEDUP_NOOP`, no duplicate rows, no retraining, no LLM call |
| Killed run | The next run gets the lock (`tests/pit_data/test_daily_job_lock.py`) |

The next automatic rebuild will also change `sector_top9_pit`: 249 of 6,891 entries differ, because it ranks by market cap. McDonald's enters and Waters leaves, for example. Visa leaves too, because its share count cannot be verified. `sp500_pit`, which the frozen strategies use, does not change.

### 6.13 Phase 10: Research Workbench

- **Research Trail** on the Overview page: data snapshot → factors → experiments → forward simulation → attribution and conclusion, each with its status and links (`GET /api/research/trail`). A missing report marks only its own step.
- **Cross-links:** the Data Center lists which saved results were computed on each snapshot; the Factor Lab shows which frozen strategies use a factor, its evaluation snapshot and the market cap effect.
- **Deep links:** `#/research/attribution/replay`, `#/factors/fv_book_to_market`, `#/datacenter/<snapshot>`, `#AAPL`. Back and forward work.
- **Engine off:** actions that need the Qlib engine are disabled with the start command and a retry button. Saved results keep working.

### 6.14 Forward Control Group (since the 2026-12-18 open)

**Question.** The frozen strategies have no market cap for the signal day (section 6.10). What does that cost them in forward trading?

**Design.** Three controls, each paired with one frozen strategy: `ctl_orig_base32`, `ctl_orig_deepseek_pareto`, `ctl_challenger_ensemble_deepseek`. Same model files (SHA-256 checked), factors, trading rule, costs and SPY line. Only market cap differs: version 2 share counts, computed for the signal day from the bar just stored. Two things change together, corrected counts and same-day availability; section 6.10 shows that the second is much larger.

**Separation.** Signals, orders and ledgers are in `data/qlib/forward_control/`. The ledger code is the frozen engine itself, pointed at that folder. The configuration hash includes the data difference. The daily task runs the group last; a failure is logged as `control` in `scheduler_runs.jsonl` and does not affect the frozen strategies.

**First orders.** Saved on 2026-12-18 at 06:43 ET, before the 09:30 open, so all six strategies start on the same day.

| Pair | Only in the frozen portfolio | Only in the control | Weight moved |
|---|---|---|---:|
| Original Base32 | AAPL, FICO, FIX, PLTR | LEN, MOS, RDDT, SMCI | 32.6% |
| Original DeepSeek-enhanced | FDS, NEM, RDDT, WSM | ARE, GPN, IVZ, LEN | 41.0% |
| Ensemble + DeepSeek | CRWD, PTC, RDDT | ARE, GPN, IVZ | 28.1% |

On this first day the controls also use the four dividends that were still missing when the frozen signals of 2026-12-17 were computed. None of those four names is in any portfolio.

**Reading the result.** Forward Strategies → Attribution and control group, or `#/research/attribution/control`. The difference of each pair is split into cash, sector, selection and cost. One five-day window will not settle the question.

```powershell
D:\DataMining\.venv\Scripts\python.exe -m factor_platform.control_inference              # signals; does nothing when up to date
D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.forward_control     # orders, ledger, paired attribution
```

**Model files.** The two language models of the RAG module are now in `data/hf_cache` (`HF_HOME` in `rag/config.py`), not in the user profile on drive C.

### 6.15 Operations Layer, Checked Backtests and Robust Settings

The ideas of this section come from a review of [tick-stock-panel](https://github.com/shy3130/tick-stock-panel) (MIT). The code was written for this project; none was copied.

**Task registry and memory admission (`ops/`).** Every long job registers in `data/ops/ops.db` (SQLite, shared by the web app, the updater, the Qlib engine and the Windows task): backtests, robust selection, factor mining, lake rebuilds, the daily update, the daily forward run and agent analyses. A job with a memory estimate starts only when that much is free on top of a 1 GB reserve. Memory promised to jobs that have started but not used it yet is counted, so two jobs cannot both take the last free memory. The estimate rises when recent runs of that kind used more.

| Job | Estimate | When memory stays short |
|---|---:|---|
| Lake rebuild | 5.5 GB | waits up to 30 minutes, then runs anyway |
| Daily forward run | 2.0 GB | waits up to 10 minutes, then runs anyway: orders must be on disk before the open |
| Factor mining | 3.0 GB | waits up to 30 minutes, then stops with a message |
| Backtest | 0.5 GB, S&P 500 1.5 GB | waits up to 30 minutes, then stops with a message |

A job whose process dies is shown as interrupted. If the registry cannot be opened, jobs run untracked. `ALPHAPULSE_KEEP_FREE_GB` changes the reserve. In Docker the three containers share the registry through the volume `ops-data`. They cannot see each other's processes, so a job of another container counts as alive while it writes its heartbeat. This setup passes `docker compose config` but has not been built and run.

**Alerts (`data_pipeline/monitor.py`).** The web app runs the health check every five minutes. A problem becomes an alert when two rounds in a row see it, so a restart raises none; "Check now" runs both rounds at once. Data that is only old gets its own wording ("1 trading day behind"), and no alert while the daily jobs run or during the first five hours after a close. Two kinds of quality notes raise none unless they are from the last 30 days and about an index member of that day: single price bars, and zero assets or share counts in SEC filings (the market cap skips those). Every other quality warning raises one. The quality run lists the largest price jumps of all years and all of the last 35 days. Two more sources: a rebalance without orders on disk before the open (the file time decides), and the latest failed job of each kind. A missed rebalance stays open until the next rebalance session. Other alerts close when the cause is gone. By hand: `python -m data_pipeline.monitor`.

**The Windows task runs without a window.** `run_forward_shadow_task.cmd` used to keep a console window open for the whole run; on 2026-12-19 three test runs ended with code 0xC000013A when that window was closed. It now starts `data_pipeline/run_hidden.py`, which runs the job on a hidden console and writes its output to `data/qlib/logs/run_daily_forward_shadow.out.log`. Started through the `.cmd` file, the task reports success at once; the result of the run is in the task list, `scheduler_runs.jsonl` and the alerts. Since 2026-12-20 the task calls `pythonw.exe run_hidden.py` directly, so Windows sees the real duration and exit code too. It also starts on battery and catches up after a missed start; it does not wake the computer.

**Price check every day.** The daily forward run ends with `reconcile_forward_prices` and records the result as `reconciliation`. A mismatch marks the run as failed in the task list.

**Checked backtests (`qlib_engine/backtest/evidence.py`).** Every backtest started from the web app saves `evidence.json`:
- *Future data:* the run is repeated up to three rebalance days, the last one included, with every price and signal that was not known yet replaced by noise. Targets and orders up to that day must stay the same. What the strategy asks `D.features` for at any time of the run, its constructor included, is replaced as well, and so are the exchange's quotes inside its methods; only the simulator reads true prices. If something differs, an exact repeat of the whole run tells future data from a result that is not repeatable. Tests cover eight ways of looking ahead: later volatility, later signals, later prices from Qlib while deciding, in the constructor and in `reset`, the close of the trading day, a same-day signal filled at the open, and a leak only in the last weeks.
- *Trades:* the signal was known when the order was filled (a fill at the open needs a signal of an earlier day), a bought stock was in the universe on the signal day, the fill equals the open plus or minus slippage.
- *From signal to position:* scored stocks, portfolio slots, targets and positions held, with the reason for each gap.
- *Fingerprints:* SHA-256 of prices, signals, universe, settings and code. A repeated run says which of them changed.

Not covered: how the predictions were trained, data a strategy loaded before the run started (a table read on import, for example) or reads from files by itself, vendor errors, and days that were not sampled. The check adds about two to three times the backtest's own time.

**Robust settings (`qlib_engine/workflow/robust.py`).** A grid of at most 60 settings is run in 3 to 8 periods that do not overlap. Score = 0.6 × median + 0.4 × worst period. The last 20% of the range is kept for one final run of the winner and the starting settings. A change is suggested only when the winner has the better score, is no worse in its worst period, its neighbours on the grid also beat the start, and it wins the final run. Results are saved in `data/qlib/robust/`. Nothing is written to a configuration, and the frozen strategies are not touched. The range was used in earlier research, so the final run is not a fully unseen test.

**Protection of the local services (`ops/http_guard.py`).** The web app and the Qlib engine refuse every request that changes something when it comes from another web page, judged by `Sec-Fetch-Site` and by whether `Origin` has the same host and port. Programs that send no such headers pass. A custom domain has to be listed in `ALPHAPULSE_ALLOWED_HOSTS`. Ids from requests may only contain letters, digits, `_` and `-`; signal files must lie inside `data/`; custom strategy classes must come from `qlib_engine.strategies` or `qlib.contrib.strategy`.

**Forward ledger after a rebalance.** From the first rebalance on, the ledger's return of the stocks alone is computed from the holdings before and after the open (`sleeve_return`), and its short cash/stock split uses the average weight held. Net value, returns, orders and every recorded day stay as they were. The exact split is in the attribution report.

**All S&P 500 stocks on the page (`pit_data/current_members.py`).** The workspace lists the 503 stocks of the index. The served 5-day model, the paper fund and the agents keep their 99; the other 404 have prices, filings, financials, news and their rank in the three S&P 500 models of the control group, but no return forecast.

| Data of the 404 | Source | When |
|---|---|---|
| Daily bars, market cap, financials | Point-in-time lake | Daily update |
| Model ranks | Signals of the control group | Daily forward run |
| Quotes | yfinance 5-minute bars, about 15 minutes delayed | Every 5 minutes in the session and 20 minutes after it |
| Filings | SEC EDGAR, the last lake update if it does not answer | When a stock is opened, at most once an hour |
| News | As for the 99 | When a stock is opened, at most every 15 minutes |

Measured on 2026-12-21: Tiingo's free plan answers for 500 different symbols a month, so it cannot serve the whole index; one request took 252 symbols and failed with 300. yfinance returned all 404 in 7 to 9 seconds. The quotes are kept in `quotes_sp500`, which the paper fund never reads.

**Web app.** A grouped side menu replaces the tabs. The start page is the Overview: forward strategies and control group, orders of the session, alerts, tasks, system checks and the research trail. The Research Lab is split into Backtest, Robust Settings, Run History, Studies and Forward Strategies. Earlier links such as `#/research/attribution/control` still work.

| Method | Path | Description |
|---|---|---|
| GET | `/api/universe?scope=sp500`, `/api/sp500/{ticker}` | Every S&P 500 stock; ranks of one stock in the S&P 500 models |
| GET | `/api/ops/overview` | Forward strategies, orders of the session, health checks |
| GET | `/api/ops/summary` | Alerts, tasks and memory |
| POST | `/api/ops/check`, `/api/ops/alerts/{id}/ack`, `/api/ops/jobs/{id}/cancel` | Check now, mark an alert read, stop a task |
| POST, GET | `/api/research/robust/run`, `/api/research/robust`, `/api/research/robust/{id}` | Start, list and read robust selections |

## 7. Next-Stage Optional Extensions

1. **Tighten Extensive-Field Normalization Guard**: Forbid applying `rank`/`cs_zscore`/`sector_neutral` directly to raw extensive dollar fields (`equity`, `debt`, `rd`, `dividends`, `buybacks`, `revenue`, `assets`, `mcap`) without first dividing by a scale denominator.
2. **Phase 4 Step 2 — ML Architecture & Cross-Sectional Signal Upgrade**: Build on the validated low-turnover `topk_rank_buffer` execution layer with dynamic feature weighting, rank-loss / tree-neural cross-sectional models, and forward paper-trading verification on post-`2026-12-14` data.
3. **LangGraph Multi-Agent Committee (`agents/`)**: Query `/api/factors/leaderboard` and `/api/factors/{factor_id}/report` as deterministic quantitative evidence tools.
