"""Canonical schemas, PIT temporal column standards, and corporate lifecycle enums."""
from __future__ import annotations

from enum import Enum

# Mandatory 7 Point-in-Time audit columns across domain tables
PIT_AUDIT_COLUMNS: tuple[str, ...] = (
    "event_time",
    "published_at",
    "ingested_at",
    "available_from",
    "revised_at",
    "source",
    "data_version",
)


class LifecycleStatus(str, Enum):
    ACTIVE = "active"
    INDEX_REMOVAL = "index_removal"        # Removed from S&P 500, still publicly traded
    MERGER_CASH = "merger_cash"            # Acquired for cash / taken private
    MERGER_STOCK = "merger_stock"          # Acquired in stock or cash+stock merger
    BANKRUPTCY = "bankruptcy"              # Chapter 11 / FDIC seizure / OTC Q or B delist
    TICKER_RENAME = "ticker_rename"        # Same economic entity, changed ticker symbol
    SPINOFF_REORG = "spinoff_reorg"        # Corporate reorganization / spin-off split
    UNKNOWN_DELIST = "unknown_delist"      # Delisted with unverified exact disposition


class CoverageStatus(str, Enum):
    FULL = "full"                          # >= 90% of expected trading days in membership span
    PARTIAL = "partial"                    # 20% - 90% covered
    MISSING_DELISTED = "missing_delisted"  # Delisted stock unavailable in free sources
    RATE_LIMITED = "rate_limited"          # Deferred due to free API quota; resumable


# Canonical 12 Lakehouse tables and their primary keys
TABLE_PRIMARY_KEYS: dict[str, list[str]] = {
    "security_master": ["security_id"],
    "symbol_map": ["security_id", "valid_from"],
    "universe_membership": ["universe_id", "security_id", "effective_from"],
    "prices_daily": ["security_id", "trade_date", "source"],
    "corporate_actions": ["security_id", "ex_date", "action_type"],
    "filings_pit": ["accession_number"],
    "fundamentals_pit": ["security_id", "concept", "period_start", "period_end", "accession_number"],
    "pit_market_cap": ["security_id", "trade_date"],
    "pit_market_cap_v1": ["security_id", "trade_date"],
    "news_pit": ["news_id"],
    "macro_pit": ["series_id", "observation_date", "vintage_date"],
    "data_snapshots": ["snapshot_id"],
    "data_quality_runs": ["run_id"],
    "data_quality_issues": ["issue_id"],
}

# Standard 11 GICS sector names
GICS_SECTORS: tuple[str, ...] = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
)

# Standardized fundamental concepts (matches & extends research/factor_library/fundamentals.py)
FUNDAMENTAL_FLOW_TAGS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
        "InterestAndDividendIncomeOperating",
    ],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "rd": ["ResearchAndDevelopmentExpense"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "dividends": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
}

FUNDAMENTAL_STOCK_TAGS: dict[str, list[str]] = {
    "assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "liabilities": ["Liabilities"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
}

FUNDAMENTAL_SHARES_TAGS: list[str] = [
    "EntityCommonStockSharesOutstanding",
    "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
]
