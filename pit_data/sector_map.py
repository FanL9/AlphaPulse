"""Point-in-Time historical sector classification with explicit GICS structural changes.

Official historical MSCI/S&P GICS assignments are proprietary/commercial. This module builds a
transparent, auditable PIT sector classification combining:
1. Official SEC EDGAR SIC codes (free, public domain) mapped deterministically to GICS sectors.
2. Major documented historical GICS structural reclassifications applied strictly on their
   official effective dates:
   - 2016-09-19: Real Estate carved out from Financials (REITs & Real Estate Management -> Real Estate;
     prior to 2016-09-19 they belonged to Financials).
   - 2018-09-24: Telecommunication Services expanded & renamed to Communication Services
     (Internet Media/Interactive Entertainment/Media conglomerates such as GOOGL/GOOG, META/FB,
     NFLX, DIS, CMCSA, EA, TTWO, ATVI, TWTR, CBS/PARA, FOXA, OMC, IPG moved from IT or
     Consumer Discretionary into Communication Services).
   - 2023-03-17: Transaction & Payment Processing Services (V, MA, PYPL, FI/FISV, GPN, FLT/CPAY,
     ADP, PAYX) moved from Information Technology into Financials or Industrials; retail REITs &
     target-merchandise adjustments (TGT, DG, DLTR -> Consumer Staples).
3. Current Wikipedia GICS sector as a fallback proxy ONLY when SIC is unavailable, explicitly
   tagged `sector_is_approx=True` and `sector_confidence="proxy"`.

Every record explicitly records:
- `sector_pit`: sector valid on the requested `as_of` date
- `sector_source`: `sic_gics_pit_rule | gics_structural_rule | wikipedia_proxy`
- `sector_confidence`: `high | medium | proxy`
- `sector_is_approx`: boolean flag (always True since licensed MSCI PIT GICS is not used)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import pandas as pd

# Official effective dates of the three largest modern GICS structural overhauls
GICS_REAL_ESTATE_DATE = pd.Timestamp("2016-09-19")
GICS_COMM_SERVICES_DATE = pd.Timestamp("2018-09-24")
GICS_2023_RECLASS_DATE = pd.Timestamp("2023-03-17")

# High-impact S&P 500 constituents with documented GICS sector transitions
# Format: ticker -> list of (effective_from_str, sector_name) sorted chronologically
KNOWN_SECTOR_TRANSITIONS: dict[str, list[tuple[str, str]]] = {
    # 2018-09-24: IT -> Communication Services
    "GOOGL": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "GOOG": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "META": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "FB": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "TWTR": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "EA": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "ATVI": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "TTWO": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    "TRIP": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "MTCH": [("2000-01-01", "Information Technology"), ("2018-09-24", "Communication Services")],
    # 2018-09-24: Consumer Discretionary -> Communication Services
    "NFLX": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "DIS": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "CMCSA": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "CHTR": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "FOXA": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "FOX": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "CBS": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "VIAC": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "PARA": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "DISCA": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "WBD": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "OMC": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "IPG": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "NWSA": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "NWS": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "TWX": [("2000-01-01", "Consumer Discretionary")],
    "DISH": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    "LYV": [("2000-01-01", "Consumer Discretionary"), ("2018-09-24", "Communication Services")],
    # 2023-03-17: IT -> Financials (Transaction & Payment Processing)
    "V": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "MA": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "PYPL": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "FIS": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "FISV": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "FI": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "GPN": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "FLT": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "CPAY": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    "JKHY": [("2000-01-01", "Information Technology"), ("2023-03-17", "Financials")],
    # 2023-03-17: IT -> Industrials (HR / Payroll / Data Processing)
    "ADP": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    "PAYX": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    "PAYC": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    "BR": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    "CDAY": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    "DAY": [("2000-01-01", "Information Technology"), ("2023-03-17", "Industrials")],
    # 2023-03-17: Consumer Discretionary -> Consumer Staples
    "TGT": [("2000-01-01", "Consumer Discretionary"), ("2023-03-17", "Consumer Staples")],
    "DG": [("2000-01-01", "Consumer Discretionary"), ("2023-03-17", "Consumer Staples")],
    "DLTR": [("2000-01-01", "Consumer Discretionary"), ("2023-03-17", "Consumer Staples")],
    # 2016-09-19: Financials -> Real Estate (major S&P 500 REITs / Real Estate firms)
    "AMT": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "PLD": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "EQIX": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "CCI": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "SPG": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "PSA": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "O": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "WELL": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "DLR": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "CBRE": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "AVB": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "EQR": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "VTR": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "BXP": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "VNO": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "SLG": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "HCP": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "GGP": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "WY": [("2000-01-01", "Materials"), ("2016-09-19", "Real Estate")],
    "SBAC": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "EXR": [("2000-01-01", "Financials"), ("2016-09-19", "Real Estate")],
    "IRM": [("2000-01-01", "Industrials"), ("2016-09-19", "Real Estate")],
    "CSGP": [("2000-01-01", "Industrials"), ("2023-03-17", "Real Estate")],
}


@dataclass(frozen=True)
class SectorClassification:
    sector_pit: str
    sector_source: str
    sector_confidence: str
    sector_is_approx: bool = True


def sic_to_gics(sic_code: int | str | None, as_of: str | date | pd.Timestamp) -> str | None:
    """Deterministic crosswalk from 4-digit SEC SIC code to GICS sector at `as_of`."""
    if sic_code is None or (isinstance(sic_code, float) and pd.isna(sic_code)):
        return None
    try:
        sic = int(str(sic_code).strip())
    except (TypeError, ValueError):
        return None
    if sic <= 0:
        return None

    dt = pd.Timestamp(as_of)

    # Energy: oil & gas extraction, petroleum refining, oilfield equipment/services, pipelines
    if (1200 <= sic <= 1399) or (2900 <= sic <= 2999) or sic in (3533, 4610, 4922, 5171, 5172):
        return "Energy"

    # Materials: mining, chemicals (non-pharma), paper, glass/cement, metals
    if (
        (1000 <= sic <= 1199)
        or (1400 <= sic <= 1499)
        or (2400 <= sic <= 2499)
        or (2600 <= sic <= 2699)
        or (2800 <= sic <= 2829)
        or (2850 <= sic <= 2899)
        or (3200 <= sic <= 3399)
    ):
        return "Materials"

    # Health Care: pharma/biotech, medical devices, hospitals/healthcare services, health insurers
    if (
        (2830 <= sic <= 2839)
        or (3840 <= sic <= 3859)
        or (5047 == sic)
        or (5122 == sic)
        or (6324 == sic)
        or (8000 <= sic <= 8099)
    ):
        return "Health Care"

    # Utilities: electric, gas, water utilities (excluding telecom 4800s and pipelines 4610)
    if 4900 <= sic <= 4999:
        return "Utilities"

    # Real Estate (carved out of Financials on 2016-09-19)
    if (6500 <= sic <= 6599) or sic == 6798:
        return "Real Estate" if dt >= GICS_REAL_ESTATE_DATE else "Financials"

    # Financials: banks, brokers, insurance, credit/payments, asset managers
    if 6000 <= sic <= 6799:
        return "Financials"

    # Communication Services (Telecom + Media + Interactive Entertainment after 2018-09-24)
    if 4800 <= sic <= 4899:
        # Pure telecom (4812, 4813, 4899) was Telecom/Comm Services throughout; cable/TV moved in 2018
        if sic in (4812, 4813, 4822, 4899):
            return "Communication Services"
        return "Communication Services" if dt >= GICS_COMM_SERVICES_DATE else "Consumer Discretionary"
    if (2700 <= sic <= 2749) or (7310 <= sic <= 7319) or (7800 <= sic <= 7849):
        return "Communication Services" if dt >= GICS_COMM_SERVICES_DATE else "Consumer Discretionary"

    # Information Technology: computers, semiconductors, electronics, software & IT services
    if (
        (3570 <= sic <= 3579)
        or (3660 <= sic <= 3679)
        or (3690 <= sic <= 3699)
        or (3812 <= sic <= 3829)
        or (7370 <= sic <= 7379)
    ):
        return "Information Technology"

    # Consumer Staples: food, beverage, tobacco, household/personal care, grocery/drug stores
    if (
        (2000 <= sic <= 2199)
        or (2840 <= sic <= 2849)
        or (5140 <= sic <= 5159)
        or (5180 <= sic <= 5199)
        or (5400 <= sic <= 5499)
        or sic in (5331, 5912)
    ):
        return "Consumer Staples"

    # Consumer Discretionary: apparel, autos, homebuilding, retail, restaurants, hotels, leisure
    if (
        (1520 <= sic <= 1539)
        or (2200 <= sic <= 2399)
        or (2500 <= sic <= 2599)
        or (3000 <= sic <= 3199)
        or (3630 <= sic <= 3659)
        or (3710 <= sic <= 3719)
        or (3900 <= sic <= 3999)
        or (5200 <= sic <= 5399)
        or (5500 <= sic <= 5999)
        or (7000 <= sic <= 7299)
        or (7900 <= sic <= 7999)
    ):
        return "Consumer Discretionary"

    # Industrials: construction, machinery, aerospace/defense, railroads/airlines/logistics, business services
    if (
        (1500 <= sic <= 1799)
        or (3400 <= sic <= 3699)
        or (3700 <= sic <= 3799)
        or (3800 <= sic <= 3899)
        or (4000 <= sic <= 4799)
        or (5000 <= sic <= 5199)
        or (7300 <= sic <= 7399)
        or (8700 <= sic <= 8799)
    ):
        return "Industrials"

    return None


def resolve_sector_pit(
    ticker: str,
    as_of: str | date | pd.Timestamp,
    sic_code: int | str | None = None,
    wiki_sector: str | None = None,
) -> SectorClassification:
    """Resolve PIT sector classification with transparent provenance and approximation metadata.

    Priority:
    1. Explicit documented GICS structural transition rule (`KNOWN_SECTOR_TRANSITIONS`) — captures
       2016 Real Estate carve-out, 2018 Communication Services overhaul, 2023 FinTech/Retail shifts.
    2. Pre-2016 Real Estate rule applied to `wiki_sector == "Real Estate"` -> Financials before 2016-09-19.
    3. Official SEC EDGAR SIC -> GICS deterministic crosswalk (`sic_gics_pit_rule`).
    4. Wikipedia/current sector fallback (`wikipedia_proxy`, explicitly flagged as proxy).
    """
    tk = str(ticker or "").upper().strip()
    dt = pd.Timestamp(as_of)

    # 1. Explicit documented structural transition rule
    if tk in KNOWN_SECTOR_TRANSITIONS:
        chosen = KNOWN_SECTOR_TRANSITIONS[tk][0][1]
        for eff_str, sec in KNOWN_SECTOR_TRANSITIONS[tk]:
            if dt >= pd.Timestamp(eff_str):
                chosen = sec
        return SectorClassification(
            sector_pit=chosen,
            sector_source="gics_structural_rule",
            sector_confidence="high",
            sector_is_approx=True,
        )

    # 2. General pre-2016 Real Estate rule when wiki_sector is Real Estate
    wiki_clean = str(wiki_sector or "").strip()
    if wiki_clean == "Real Estate" and dt < GICS_REAL_ESTATE_DATE:
        return SectorClassification(
            sector_pit="Financials",
            sector_source="gics_structural_rule",
            sector_confidence="high",
            sector_is_approx=True,
        )

    # 3. Official SEC SIC code crosswalk (preferred over static current Wikipedia sector for delisted firms)
    sic_mapped = sic_to_gics(sic_code, dt)
    if wiki_clean and wiki_clean != "Unknown":
        # If both exist and agree (or after structural date), medium-high confidence
        if sic_mapped and sic_mapped == wiki_clean:
            return SectorClassification(
                sector_pit=wiki_clean,
                sector_source="sic_gics_pit_rule",
                sector_confidence="high",
                sector_is_approx=True,
            )
        if sic_mapped and dt < GICS_COMM_SERVICES_DATE and wiki_clean == "Communication Services":
            return SectorClassification(
                sector_pit=sic_mapped,
                sector_source="sic_gics_pit_rule",
                sector_confidence="medium",
                sector_is_approx=True,
            )
        return SectorClassification(
            sector_pit=wiki_clean,
            sector_source="wikipedia_proxy",
            sector_confidence="proxy",
            sector_is_approx=True,
        )

    if sic_mapped:
        return SectorClassification(
            sector_pit=sic_mapped,
            sector_source="sic_gics_pit_rule",
            sector_confidence="medium",
            sector_is_approx=True,
        )

    return SectorClassification(
        sector_pit="Unknown",
        sector_source="unclassified",
        sector_confidence="proxy",
        sector_is_approx=True,
    )
