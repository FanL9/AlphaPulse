# AlphaPulse AI — Point-in-Time (PIT) Financial Data Dictionary

This document specifies the canonical schema, temporal semantics, lifecycle enumerations, and storage layout of the AlphaPulse AI **Point-in-Time Financial Data Lakehouse** (`D:/DataMining/data/lake/`).

---

## 1. Storage Architecture & Layering

| Layer | Path | Format | Role |
|---|---|---|---|
| **Layer 1: Raw Immutable** | `data/lake/raw/<provider>/` | JSON / CSV / Parquet | Unmodified upstream vendor payloads (SEC submissions/companyfacts, `fja05680` CSV, Tiingo catalog/delisted caches, yfinance caches, ALFRED vintage CSVs, OpenFIGI cache). Enables lossless reprocessing and checkpoint/resume. |
| **Layer 2: Cleaned PIT** | `data/lake/cleaned/<table>/` | Snappy Parquet (flat or year-partitioned) | Standardized relational tables keyed by permanent `security_id` with unified 7 PIT temporal audit columns and bi-temporal revision chains. Single source of truth for analytical queries. |
| **Layer 3: Research Features** | `data/lake/features/<universe_id>/<snapshot_id>/` | Snappy Parquet + JSON | Active-universe-only PIT factor panels (`model_dataset.parquet`), walk-forward OOS predictions (`oos_predictions.parquet`), and training IC metrics. |
| **Analytical Catalog** | `data/lake/catalog.duckdb` | DuckDB 2.x | Zero-copy SQL views over Layer 2 Parquet (`read_parquet(..., hive_partitioning=true)`), snapshot hashes, and metadata. Readers open lock-free in-memory connections over Parquet for multi-container safety. |
| **Reports & Audits** | `data/lake/reports/` | JSON | Persisted `dq_latest.json`, `coverage_audit.json`, `universe_training_summary.json`, and `universe_comparison_report.json`. |
| **Online Business Store** | MongoDB Atlas Local (`mongo:27017`) | BSON / Vector & BM25 Indexes | Live daily forecasts, intraday quotes, FinRAG vector/BM25 corpus, AI Paper Fund state, and forward-test logs. |
| **Qlib Materialized View** | `data/qlib/us_data/` | Qlib REG_US `.day.bin` + `instruments/*.txt` | Downstream materialized binary store synced from Layer 2 with automatic SHA-256 cache invalidation. |

---

## 2. Canonical 7 Point-in-Time Temporal & Provenance Columns

Every domain table in `data/lake/cleaned/` standardizes temporal semantics in UTC (`TIMESTAMPTZ`) alongside NYSE trading dates (`DATE`):

| Column | Type | Semantics & Invariant |
|---|---|---|
| `event_time` | `TIMESTAMPTZ (UTC)` | When the economic event occurred (NYSE session close UTC for bars; fiscal `period_end` for financials; `observation_date` for macro; headline event time for news). |
| `published_at` | `TIMESTAMPTZ (UTC)` | Authoritative external disclosure time (bar finalization `close + 20m`; SEC EDGAR exact UTC `acceptanceDateTime`; ALFRED `realtime_start` 08:30 ET; news source publish time). |
| `ingested_at` | `TIMESTAMPTZ (UTC)` | Wall-clock UTC timestamp when AlphaPulse ingested the record. Paired with `is_backfill: BOOLEAN` to separate historical backfills from real-time capture. |
| `available_from` | `TIMESTAMPTZ (UTC)` | Earliest legal UTC timestamp a quantitative signal may consume this record. **Strict Invariant:** `available_from >= published_at`. |
| `revised_at` | `TIMESTAMPTZ (UTC)` | Nullable timestamp when a superseding revision/restatement (`10-K/A`, `10-Q/A`, ALFRED vintage revision, news update) became public. |
| `source` | `VARCHAR` | Provider identifier (e.g., `tiingo_eod`, `yfinance_eod`, `sec_edgar_xbrl`, `alfred_fred_macro`, `fja05680_wikipedia_sp500`, `finnhub_rss_news_pit`). |
| `data_version` | `VARCHAR` | Ingestion batch version stamp linked to `data_snapshots`. |

### NYSE Disclosure Session Rules (`pit_data/calendar.py`, backed by `exchange_calendars XNYS`)

- `pre_market`: `published_at < session_open_utc(T)` (09:30 ET) → `available_trade_date = T`.
- `intraday`: `session_open_utc(T) <= published_at < session_close_utc(T)` → usable at `T` close (optional strict premarket mode defers to `T+1`).
- `after_hours`: `published_at >= session_close_utc(T)` (16:00 ET regular / 13:00 ET early close) → **strictly deferred to next NYSE session `T_next`**.
- `non_trading_day`: weekends, regular holidays, and special closures (e.g. Hurricane Sandy 2012-10-29/30, George H.W. Bush 2018-12-05, Jimmy Carter 2025-01-09) → **strictly deferred to next NYSE session**.

---

## 3. Cleaned Table Schemas (14 Tables)

### 3.1 `security_master` (PK: `security_id`)
Permanent economic entity registry decoupling all downstream tables from mutable/recycled ticker strings.
- Key columns: `security_id` (`SEC_US_<10-digit CIK>`, `FIGI_<compositeFIGI>`, or deterministic `SID_US_<TK>_<YR>_<HASH>`), `cik`, `predecessor_ciks_json`, `composite_figi`, `share_class_figi`, `tiingo_perma_ticker`, `vendor_symbol_tiingo`, `needs_perma_ticker`, `tiingo_catalog_overlap`, `company_name`, `exchange`, `asset_type` (`Stock | ETF`), `ipo_date`, `delist_date`, `delist_reason`, `primary_sic`, `wiki_sector`, `current_ticker`, `is_active`, plus 7 PIT audit columns.
- **`delist_reason` enum**: `active`, `index_removal` (demoted from S&P 500, still publicly traded), `ticker_rename`, `merger_cash`, `merger_stock`, `bankruptcy` (Chapter 11 / FDIC seizure / OTC `Q` or `B`), `spinoff_reorg`, `unknown_delist`.

### 3.2 `symbol_map` (PK: `security_id, valid_from, ticker`)
QuantConnect LEAN-style non-overlapping ticker history table resolving renames (`FB → META`, `ANTM → ELV`, `CBS → VIAC → PARA`), OTC transitions (`SIVB → SIVBQ`, `FRC → FRCB`), and recycled symbols (`MON` Monsanto 2000–2018 vs Monument Circle 2021–2022).
- Columns: `security_id`, `ticker`, `valid_from`, `valid_to`, `change_reason` (`initial | rename | reentry | otc_transition`), `vendor_symbol_tiingo`, plus 7 PIT audit columns.

### 3.3 `universe_membership` (PK: `universe_id, security_id, effective_from`)
Historical dynamic membership spans across `fixed_99`, `sp500_pit`, `sector_top9_pit`, and `custom_*`.
- Columns: `universe_id`, `security_id`, `ticker_at_date`, `effective_from`, `effective_to`, `inclusion_reason`, `removal_reason`, `sector_pit`, `sector_source` (`gics_structural_rule | sic_gics_pit_rule | wikipedia_proxy | legacy_universe_csv_2026_static`), `sector_confidence` (`high | medium | proxy`), `sector_is_approx` (always `TRUE` since commercial licensed MSCI PIT GICS is not used), `pit_market_cap_usd`, `rank_metric`, `price_coverage_status` (`full | partial | missing_delisted | rate_limited`), `price_coverage_ratio`, plus 7 PIT audit columns.
- Encodes official GICS structural shift dates: **2016-09-19** (Real Estate carved out from Financials), **2018-09-24** (Communication Services overhaul), **2023-03-17** (FinTech/Payment & Retail reclassifications).

### 3.4 `prices_daily` (PK: `security_id, trade_date, source`; Partitioned by `year`)
Daily US equity & benchmark OHLCV bars strictly truncated at `[first_trade_date, last_trade_date]` (zero post-delisting zombie forward-filling).
- Columns: `security_id`, `trade_date`, `ticker_at_date`, `open`, `high`, `low`, `close`, `volume`, `adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_volume`, `div_cash`, `split_factor`, `adj_factor` (`adj_close / close`), `is_trading_halt`, `is_delist_day`, `delisting_return` (`DOUBLE`, nullable), `delisting_return_status` (`not_applicable | merger_last_bar_proxy | unverified_free_source`), `year`, plus 7 PIT audit columns & `is_backfill`.

### 3.5 `corporate_actions` (PK: `security_id, ex_date, action_type`)
Normalized ledger of `dividend`, `split`, `cash_merger`, and `bankruptcy_delist` events.
- Columns: `security_id`, `ex_date`, `action_type`, `ratio_or_cash`, `acquirer_security_id`, `delist_payout_usd`, `verified_status`, plus 7 PIT audit columns.

### 3.6 `filings_pit` (PK: `accession_number`)
SEC EDGAR filing index (`10-K`, `10-Q`, `10-K/A`, `10-Q/A`, `8-K`, `8-K/A`, `20-F`, `20-F/A`) with exact UTC `acceptanceDateTime` and NYSE session disclosure classification.
- Columns: `accession_number`, `security_id`, `cik`, `form`, `is_amendment`, `filing_date`, `report_date`, `acceptance_datetime_utc`, `disclosure_session`, `available_trade_date`, plus 7 PIT audit columns.

### 3.7 `fundamentals_pit` (PK: `security_id, concept, period_start, period_end, accession_number`)
Bi-temporal SEC XBRL financial facts preserving BOTH initial filings and all subsequent restatements (`10-K/A`, `10-Q/A`, comparative revisions).
- Tracked 18 standardized concepts: `revenue`, `cost_of_revenue`, `gross_profit`, `operating_income`, `net_income`, `rd`, `cfo`, `capex`, `dividends`, `buybacks`, `assets`, `current_assets`, `liabilities`, `current_liabilities`, `equity`, `cash`, `long_term_debt`, `shares_outstanding`.
- Columns: `security_id`, `cik`, `concept`, `xbrl_tag`, `tag_priority`, `fiscal_year`, `fiscal_period`, `period_start`, `period_end`, `value`, `unit`, `form`, `accession_number`, `revision_seq` (`1, 2, ...`), `is_restatement`, `prior_value`, `revision_delta_pct`, `superseded_at` (`TIMESTAMPTZ`, `NULL` for latest), `available_trade_date`, plus 7 PIT audit columns.
- Query modes in `PITDataStore.get_fundamentals_as_of(as_of, mode=...)`:
  - `latest_as_of`: latest revision with `available_from <= as_of`.
  - `first_reported`: original first-filed value (`revision_seq = 1`) with `available_from <= as_of`.

### 3.8 `pit_market_cap` (PK: `security_id, trade_date`)
Daily Point-in-Time market capitalization (`raw_close * pit_shares_split_adj`) computed strictly from shares filings already public on `trade_date`, adjusted forward for intervening stock splits.
- Columns: `security_id`, `trade_date`, `raw_close`, `pit_shares_raw`, `pit_shares_split_adj`, `shares_filing_accession`, `shares_available_from`, `pit_market_cap_usd`, `cap_scope` (`entity_total | entity_total_at_class_price`), `is_stale_shares` (`> 200d`), `shares_basis` (`cover_page | balance_sheet | weighted_average`), `quality_flag` (`OK | CHANGE_CONFIRMED | UNIT_CORRECTED` have a value; `EXPIRED_COUNT | UNVERIFIED_COUNT | UNVERIFIED_SPLIT | IMPLAUSIBLE_COUNT` are null), `reported_shares`, plus 7 PIT audit columns.
- `entity_total_at_class_price` is the whole company at one class's price: do not add classes of one company together.
- `pit_market_cap_v1` is the table before the 2026-12-18 correction, kept only for the frozen forward strategies. Details: architecture.md section 6.10.

### 3.9 `macro_pit` (PK: `series_id, observation_date, vintage_date`)
True Point-in-Time macroeconomic series from FRED/ALFRED (11 indicators: `DGS10`, `DGS2`, `T10Y2Y`, `FEDFUNDS`, `VIXCLS`, `BAMLH0A0HYM2`, `CPIAUCSL`, `PCEPI`, `UNRATE`, `PAYEMS`, `GDP`) preserving vintage revision history.
- Columns: `series_id`, `observation_date`, `vintage_date`, `value`, `is_revised`, plus 7 PIT audit columns.

### 3.10 `news_pit` (PK: `news_id`)
Normalized company/macro/sector news with cross-wire syndicate reprint clustering (48-hour Jaccard `>= 0.72` after wire prefix stripping) and explicit `is_backfill` vs live capture tagging.
- Columns: `news_id`, `story_cluster_id`, `is_canonical`, `security_id`, `ticker_raw`, `headline`, `summary`, `url`, `publisher`, plus 7 PIT audit columns & `is_backfill`.

### 3.11 Metadata, Snapshot & Quality Tables
- **`data_snapshots`** (PK: `snapshot_id`): `created_at`, `as_of_cutoff`, `content_digest` (10-char SHA-256 over all data table hashes), `universe_versions_json`, `table_hashes_json`, `qlib_data_version`, `dq_run_id`, `dq_status`, `coverage_summary_json`, `notes`.
- **`data_quality_runs`** (PK: `run_id`): `run_at`, `overall_status` (`PASS | WARN | FAIL`), `critical_count`, `warning_count`, `info_count`, `checks_passed`, `checks_total`, `checks_summary_json`.
- **`data_quality_issues`** (PK: `issue_id`): `run_id`, `detected_at`, `category` (10 categories), `severity` (`CRITICAL | WARNING | INFO`), `table_name`, `entity`, `sample_date`, `metric_value`, `message`.
- **`ingestion_checkpoints`** (PK: `checkpoint_id`): `job_name`, `item_key`, `status` (`ok | not_found | error`), `detail`, `extra_json`, `updated_at`.

---

## 6. Phase 3 Factor Platform Lakehouse Tables (`data/lake/features/factor_platform/`)

All Phase 3 metadata tables are stored atomically as Zstd-compressed Parquet under `factor_meta/` (queried via lock-free ephemeral DuckDB views), while wide daily factor values `(trade_date × security_id, float32)` live under `factor_values/{universe_id}/{snapshot_id}/{factor_id}__v{version}.parquet` for automatic snapshot-linked cache invalidation.

| Table | Primary Key | Key Columns & Semantics |
| :--- | :--- | :--- |
| **`factor_registry`** | `(factor_id, version)` | `name`, `category` (9 categories + `qlib_alpha158` / `qlib_alpha360` / `ai_mined` / `custom`), `formula`, `canonical_ast`, `core_gene_hash`, `core_genes_json`, `economic_logic`, `data_sources_json`, `coverage_scope` (`sp500_pit_full` \| `core99_text_subset`), `generation_mode`, `horizon_days`, `direction`, `lifecycle_state` (`Candidate`..`Retired`), `is_lazy`, `mining_run_id`, `created_at`, `updated_at` |
| **`factor_evaluations`** | `(factor_id, version, universe_id, snapshot_id, split_tag)` | `eval_id`, `primary_horizon`, `effective_direction`, `ic_mean`, `rank_ic_mean`, `rank_icir`, `nw_tstat`, `nw_pvalue`, `fdr_qvalue`, `topk_excess_ann`, `topk_net_excess_ann`, `topk_hit_rate`, `bottomk_excess_ann`, `ls_spread_ann`, `decile_monotonicity`, `turnover_mean`, `net_sharpe`, `net_maxdd`, `downside_auc`, `coverage_all`, `coverage_core99`, `coverage_non99`, `coverage_gap`, `coverage_bias_flag`, `max_corr_library`, `marginal_ic_gain`, `marginal_topk_gain`, `j1_cross_ic`..`j6_regime_complement`, `leakage_passed`, `details_json` |
| **`factor_correlations`** | `(universe_id, snapshot_id, split_tag, factor_a, factor_b)` | `rank_corr`, `ast_similarity`, `core_gene_overlap`, `computed_at` |
| **`factor_lifecycle_events`** | `event_id` | `factor_id`, `version`, `from_state`, `to_state`, `trigger_type`, `reason`, `health_metrics_json`, `created_at` (permanent archive including all failed/retired factors) |
| **`mining_runs`** | `run_id` | `status`, `universe_id`, `snapshot_id`, `mode` (`pareto` \| `single_ic` \| `random`), `proposer_mode` (`deterministic` \| `llm`), `objectives_json`, `budget_json`, `progress_json`, `pareto_front_json`, `ablation_tag`, `max_data_date` (`<= 2021-12-31`), `started_at`, `updated_at` |
| **`mining_candidates`** | `candidate_id` | `run_id`, `round_idx`, `family`, `hypothesis`, `formula`, `canonical_ast`, `core_gene_hash`, `stage_reached`, `status`, `failure_taxonomy`, `reason`, `objective_vector_json`, `pareto_rank`, `crowding_distance`, `metrics_json` |
| **`research_memory`** | `memory_id` | `universe_id`, `split_tag`, `max_data_date` (**enforced `<= cutoff_date` on query for strict temporal isolation**), `family`, `pattern_type`, `core_genes_json`, `summary`, `evidence_ids_json`, `ucb_trials`, `ucb_reward_sum` |
| **`forward_shadow_log`** | `(log_date, universe_id, factor_id, version)` | `split_tag` (`independent_forward_validation` for dates `> 2026-12-14`), `signal_checksum`, `n_active`, `topk_tickers_json`, `realized_5d_ic`, `realized_5d_topk_excess`, `logged_at` |

