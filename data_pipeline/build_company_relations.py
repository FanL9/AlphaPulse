"""Build `data/processed/company_relations.json`: a lightweight supply-chain, partner, customer & competitor graph
for all 99 S&P 500 leaders in `data/raw/universe.csv`.

Combines:
  1. Curated domain value-chain & rivalry edges (with symmetric supplier<->customer, partner<->partner,
     competitor<->competitor closure) covering semiconductor supply chains, cloud/AI hyperscalers,
     refining/energy value chains, pharma/managed-care, banks/payments, aerospace/defense, retail, REITs & utilities;
  2. SEC 10-K co-mention mining over `data/processed/rag/chunks.parquet` (if present) to verify and discover
     supplier/customer/partner/competitor mentions directly from company filings;
  3. GICS sub-industry peer fallback so every one of the 99 stocks has up to 5 high-signal relations.

Usage:
    python data_pipeline/build_company_relations.py
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_CSV = ROOT / "data" / "raw" / "universe.csv"
CHUNKS_PARQUET = ROOT / "data" / "processed" / "rag" / "chunks.parquet"
OUT_JSON = ROOT / "data" / "processed" / "company_relations.json"

MAX_RELATIONS = 5

# Key off-universe global choke-point suppliers/partners occasionally referenced in US 10-Ks
EXTERNAL_NAMES = {
    "TSM": "TSMC",
    "ASML": "ASML Holding",
}

# Directed curated edges: ticker -> list of (related_ticker, relation, note)
# relation in {"supplier", "customer", "partner", "competitor"}
CURATED_EDGES: dict[str, list[tuple[str, str, str]]] = {
    # Information Technology
    "NVDA": [
        ("TSM", "supplier", "Primary leading-edge foundry for GPU and AI accelerator wafers"),
        ("MU", "supplier", "High-bandwidth memory (HBM3E) supplier for AI GPUs"),
        ("MSFT", "customer", "Major hyperscale Azure AI cluster customer"),
        ("META", "customer", "Major hyperscale AI training/inference GPU customer"),
        ("AMD", "competitor", "Primary merchant rival in data center AI GPUs"),
    ],
    "AAPL": [
        ("TSM", "supplier", "Sole leading-edge foundry for Apple Silicon SoCs"),
        ("AVGO", "supplier", "Key RF, Wi-Fi/Bluetooth and wireless silicon supplier"),
        ("MU", "supplier", "Mobile DRAM and NAND flash memory supplier"),
        ("GOOGL", "partner", "Default search licensing and ecosystem revenue partner"),
        ("MSFT", "competitor", "Rival in consumer/enterprise OS, devices and AI assistants"),
    ],
    "MSFT": [
        ("NVDA", "supplier", "Primary AI GPU infrastructure supplier for Azure"),
        ("AMD", "supplier", "EPYC server CPU and Instinct accelerator supplier"),
        ("AMZN", "competitor", "Primary hyperscale cloud rival (Azure vs. AWS)"),
        ("GOOGL", "competitor", "Cloud, productivity and generative AI competitor"),
        ("ORCL", "partner", "Multi-cloud database partnership (Oracle Database@Azure)"),
    ],
    "AVGO": [
        ("AAPL", "customer", "Largest wireless silicon and RF component customer"),
        ("GOOGL", "customer", "Custom AI ASIC (TPU) co-design and networking customer"),
        ("META", "customer", "Custom AI silicon and Ethernet switching customer"),
        ("NVDA", "competitor", "Competes in AI data-center networking and custom silicon vs. GPUs"),
        ("CSCO", "competitor", "Enterprise and hyperscale switching/routing rival"),
    ],
    "AMD": [
        ("TSM", "supplier", "Leading-edge wafer foundry for EPYC CPUs and MI accelerators"),
        ("MU", "supplier", "HBM memory supplier for Instinct AI accelerators"),
        ("MSFT", "customer", "Azure server CPU and AI accelerator cloud customer"),
        ("NVDA", "competitor", "Dominant competitor in data-center GPUs"),
        ("INTC", "competitor", "Direct x86 data-center and PC CPU competitor"),
    ],
    "MU": [
        ("NVDA", "customer", "Key HBM3E customer for AI accelerator stacks"),
        ("AAPL", "customer", "Mobile DRAM and NAND storage customer"),
        ("AMD", "customer", "HBM and server DRAM customer"),
        ("INTC", "partner", "Server platform memory validation partner"),
        ("AVGO", "partner", "Data-center memory and interconnect ecosystem partner"),
    ],
    "CSCO": [
        ("AVGO", "supplier", "Merchant switching ASIC supplier"),
        ("NVDA", "partner", "AI data-center Ethernet and enterprise infrastructure partner"),
        ("MSFT", "partner", "Enterprise networking and cloud security integration partner"),
        ("VZ", "customer", "Telecom carrier core networking equipment customer"),
        ("T", "customer", "Telecom backbone and 5G network equipment customer"),
    ],
    "ORCL": [
        ("NVDA", "supplier", "GPU cluster supplier for Oracle Cloud Infrastructure (OCI)"),
        ("MSFT", "partner", "Multi-cloud database partnership across Azure regions"),
        ("AMZN", "partner", "Oracle Database@AWS multi-cloud partnership"),
        ("GOOGL", "partner", "Oracle Database@Google Cloud partnership"),
        ("AMD", "supplier", "Cloud compute CPU/GPU supplier for OCI"),
    ],
    "INTC": [
        ("ASML", "supplier", "Critical EUV lithography equipment supplier for foundry"),
        ("MSFT", "partner", "PC and enterprise x86 Windows ecosystem partner"),
        ("AMD", "competitor", "Primary x86 PC and server CPU competitor"),
        ("NVDA", "competitor", "Data-center AI accelerator rival"),
        ("MU", "partner", "Platform DRAM ecosystem partner"),
    ],

    # Communication Services
    "GOOGL": [
        ("AVGO", "supplier", "Custom TPU silicon design partner and supplier"),
        ("NVDA", "supplier", "GPU supplier for Google Cloud AI workloads"),
        ("AAPL", "partner", "Mobile search distribution and licensing partner"),
        ("META", "competitor", "Primary global digital advertising competitor"),
        ("MSFT", "competitor", "Search, cloud (GCP vs. Azure) and AI rival"),
    ],
    "META": [
        ("NVDA", "supplier", "Primary AI training and inference GPU supplier"),
        ("AVGO", "supplier", "Custom AI silicon and networking chip supplier"),
        ("GOOGL", "competitor", "Primary digital advertising competitor"),
        ("AMZN", "competitor", "Growing digital ad and e-commerce advertising rival"),
        ("NFLX", "competitor", "Competes for global consumer screen time"),
    ],
    "NFLX": [
        ("AMZN", "supplier", "AWS primary cloud infrastructure provider and Prime Video rival"),
        ("DIS", "competitor", "Direct streaming competitor (Netflix vs. Disney+/Hulu)"),
        ("CMCSA", "competitor", "Streaming and media content competitor (Peacock)"),
        ("TMUS", "partner", "Wireless bundle distribution partner (Netflix on Us)"),
        ("GOOGL", "competitor", "YouTube video engagement and CTV ad rival"),
    ],
    "DIS": [
        ("NFLX", "competitor", "Primary global streaming subscription competitor"),
        ("CMCSA", "competitor", "Theme parks, film studios and streaming rival"),
        ("AMZN", "competitor", "Streaming and live sports rights rival"),
        ("VZ", "partner", "Wireless streaming bundle distribution partner"),
        ("LYV", "competitor", "Competes for live entertainment consumer spending"),
    ],
    "VZ": [
        ("AMT", "supplier", "Macro cell-tower infrastructure landlord"),
        ("CSCO", "supplier", "Core telecom routing and network equipment supplier"),
        ("TMUS", "competitor", "Primary US wireless subscriber competitor"),
        ("T", "competitor", "Direct US wireless and fiber broadband rival"),
        ("CMCSA", "competitor", "Broadband and converged mobile competitor"),
    ],
    "TMUS": [
        ("AMT", "supplier", "Cell tower infrastructure landlord"),
        ("VZ", "competitor", "Primary US wireless carrier competitor"),
        ("T", "competitor", "Direct US 5G wireless rival"),
        ("CMCSA", "competitor", "Fixed-wireless vs. cable broadband rival"),
        ("NFLX", "partner", "Bundled streaming subscriber perk partner"),
    ],
    "T": [
        ("AMT", "supplier", "Wireless tower infrastructure landlord"),
        ("CSCO", "supplier", "Core network hardware supplier"),
        ("VZ", "competitor", "Direct wireless and fiber telecom rival"),
        ("TMUS", "competitor", "US wireless subscriber competitor"),
        ("CMCSA", "competitor", "Broadband and media connectivity rival"),
    ],
    "CMCSA": [
        ("VZ", "competitor", "Fiber and fixed-wireless broadband competitor"),
        ("T", "competitor", "Fiber broadband competitor"),
        ("TMUS", "competitor", "Fixed-wireless home internet competitor"),
        ("DIS", "competitor", "Theme parks and media studio competitor"),
        ("NFLX", "competitor", "Streaming video competitor"),
    ],
    "LYV": [
        ("DIS", "competitor", "Competes for consumer live/experiential spend"),
        ("BKNG", "partner", "Event travel and hospitality demand ecosystem"),
        ("MAR", "partner", "Concert tourism drives hotel occupancy"),
        ("V", "partner", "Ticketmaster payment processing network"),
        ("AXP", "partner", "Cardholder presale and sponsorship partner"),
    ],

    # Consumer Discretionary
    "AMZN": [
        ("NVDA", "supplier", "AI GPU supplier for AWS cloud instances"),
        ("MSFT", "competitor", "Primary hyperscale cloud competitor (AWS vs. Azure)"),
        ("WMT", "competitor", "Primary US retail and e-commerce competitor"),
        ("COST", "competitor", "Membership retail and grocery competitor"),
        ("PLD", "supplier", "Industrial logistics warehouse landlord"),
    ],
    "TSLA": [
        ("NVDA", "supplier", "AI training GPU supplier for FSD/Dojo clusters"),
        ("AMZN", "competitor", "Competes in autonomous robotics and logistics tech"),
        ("GOOGL", "competitor", "Autonomous driving rival (FSD vs. Waymo)"),
        ("NEE", "customer", "Utility-scale Megapack battery storage ecosystem"),
        ("FCX", "supplier", "Copper supply chain exposure for EVs and grid storage"),
    ],
    "HD": [
        ("LOW", "competitor", "Direct #1 vs. #2 home-improvement retail rival"),
        ("SHW", "supplier", "Architectural paint and coatings supplier"),
        ("WMT", "competitor", "General merchandise and seasonal retail competitor"),
        ("AMZN", "competitor", "Online home-goods and tools competitor"),
        ("PLD", "supplier", "Distribution warehouse logistics partner"),
    ],
    "LOW": [
        ("HD", "competitor", "Primary home-improvement retail competitor"),
        ("SHW", "supplier", "Exclusive retail paint partner (Valspar/HGTV Home)"),
        ("WMT", "competitor", "General home & garden retail competitor"),
        ("AMZN", "competitor", "E-commerce tools and home goods rival"),
        ("CAT", "partner", "Pro contractor construction cycle bellwether"),
    ],
    "MCD": [
        ("KO", "supplier", "Long-standing global beverage fountain supplier"),
        ("SBUX", "competitor", "Breakfast and quick-service coffee competitor"),
        ("WMT", "competitor", "Competes for value-conscious food spend"),
        ("V", "partner", "Global card payment processing network"),
        ("O", "supplier", "Triple-net retail real estate landlord"),
    ],
    "SBUX": [
        ("PEP", "partner", "North American Ready-to-Drink coffee distribution partnership"),
        ("MCD", "competitor", "Quick-service coffee and breakfast rival"),
        ("KO", "competitor", "Global beverage occasion competitor"),
        ("V", "partner", "Mobile app reload and card payment network"),
        ("SPG", "supplier", "High-traffic retail mall real estate landlord"),
    ],
    "TJX": [
        ("WMT", "competitor", "Value-oriented apparel and home goods competitor"),
        ("AMZN", "competitor", "E-commerce apparel competitor"),
        ("COST", "competitor", "Treasure-hunt off-price retail rival"),
        ("SPG", "supplier", "Retail center and outlet landlord"),
        ("O", "supplier", "Freestanding retail property landlord"),
    ],
    "BKNG": [
        ("MAR", "partner", "Major hotel inventory supply partner (and direct-booking rival)"),
        ("GOOGL", "supplier", "Primary search travel traffic acquisition channel"),
        ("V", "partner", "Cross-border travel payments network"),
        ("MA", "partner", "Cross-border travel payments network"),
        ("AXP", "competitor", "Premium travel booking and loyalty ecosystem"),
    ],
    "MAR": [
        ("BKNG", "partner", "Online travel agency booking channel partner"),
        ("AXP", "partner", "Co-branded Marriott Bonvoy credit card partner"),
        ("JPM", "partner", "Co-branded Chase Marriott credit card issuer"),
        ("ECL", "supplier", "Commercial hospitality cleaning and hygiene supplier"),
        ("SPG", "partner", "Mixed-use hospitality and luxury retail ecosystem"),
    ],

    # Consumer Staples
    "WMT": [
        ("PG", "supplier", "Major household and personal care CPG supplier"),
        ("PEP", "supplier", "Major snacks and beverage supplier"),
        ("KO", "supplier", "Major beverage supplier"),
        ("AMZN", "competitor", "Primary e-commerce and omnichannel retail rival"),
        ("COST", "competitor", "Direct warehouse club competitor (Sam's Club vs. Costco)"),
    ],
    "COST": [
        ("PG", "supplier", "Major household goods vendor"),
        ("PEP", "supplier", "Major food and beverage vendor"),
        ("V", "partner", "Exclusive US Costco co-branded credit card network"),
        ("WMT", "competitor", "Direct club and grocery competitor"),
        ("AMZN", "competitor", "Prime membership retail competitor"),
    ],
    "KO": [
        ("PEP", "competitor", "Primary global soft-drink rival"),
        ("MNST", "partner", "Strategic equity partner and global bottling distributor"),
        ("MCD", "customer", "Flagship global foodservice fountain customer"),
        ("WMT", "customer", "Largest US grocery retail channel customer"),
        ("MDLZ", "competitor", "Competes for global snack/beverage shelf space"),
    ],
    "PEP": [
        ("KO", "competitor", "Primary global soft-drink competitor"),
        ("WMT", "customer", "Largest single retail customer (~14% of net revenue)"),
        ("MDLZ", "competitor", "Global packaged snacks competitor (Frito-Lay vs. Mondelez)"),
        ("MNST", "competitor", "Energy drink rival (Rockstar/Celsius distribution)"),
        ("SBUX", "partner", "Ready-to-drink coffee joint venture partner"),
    ],
    "PG": [
        ("WMT", "customer", "Largest retail customer (~16% of global sales)"),
        ("COST", "customer", "Major warehouse club retail customer"),
        ("AMZN", "customer", "Major e-commerce retail distribution channel"),
        ("JNJ", "competitor", "Consumer health and personal care rival"),
        ("MDLZ", "competitor", "Competes for CPG retail shelf and consumer wallet"),
    ],
    "PM": [
        ("MO", "competitor", "US tobacco peer and former parent (IQOS/ZYN rivalry)"),
        ("WMT", "customer", "Major retail distribution channel"),
        ("COST", "customer", "Wholesale club distribution channel"),
        ("KO", "competitor", "Consumer staples defensive income peer"),
        ("PEP", "competitor", "Consumer staples peer"),
    ],
    "MO": [
        ("PM", "competitor", "Global reduced-risk nicotine competitor (ZYN vs. on!)"),
        ("WMT", "customer", "Major US retail distribution channel"),
        ("COST", "customer", "Wholesale distribution channel"),
        ("KO", "competitor", "Consumer staples dividend peer"),
        ("PG", "competitor", "Consumer staples defensive peer"),
    ],
    "MNST": [
        ("KO", "partner", "Strategic shareholder (~19%) and global distribution partner"),
        ("PEP", "competitor", "Energy drink distribution competitor"),
        ("WMT", "customer", "Major US grocery/mass retail customer"),
        ("COST", "customer", "Club channel retail customer"),
        ("MDLZ", "competitor", "Impulse convenience-store snack/drink peer"),
    ],
    "MDLZ": [
        ("PEP", "competitor", "Primary global salty/sweet snacking competitor"),
        ("WMT", "customer", "Major global retail channel customer"),
        ("COST", "customer", "Major club channel customer"),
        ("KO", "competitor", "Global CPG distribution peer"),
        ("PG", "competitor", "Consumer staples shelf-space peer"),
    ],

    # Energy
    "XOM": [
        ("CVX", "competitor", "Primary US integrated oil & gas supermajor rival"),
        ("SLB", "supplier", "Major oilfield services and deepwater drilling supplier"),
        ("COP", "competitor", "Upstream Permian and LNG exploration rival"),
        ("MPC", "competitor", "US downstream refining margin competitor"),
        ("VLO", "competitor", "Gulf Coast refining and fuels competitor"),
    ],
    "CVX": [
        ("XOM", "competitor", "Primary US integrated oil & gas supermajor rival"),
        ("SLB", "supplier", "Key oilfield equipment and offshore services vendor"),
        ("COP", "competitor", "Upstream E&P and Permian basin rival"),
        ("PSX", "partner", "CPChem 50/50 petrochemicals joint venture partner"),
        ("VLO", "competitor", "US West Coast and Gulf Coast refining rival"),
    ],
    "COP": [
        ("EOG", "competitor", "Direct US shale E&P peer in Permian/Eagle Ford"),
        ("XOM", "competitor", "Permian and global LNG upstream rival"),
        ("CVX", "competitor", "Global upstream E&P competitor"),
        ("SLB", "supplier", "Oilfield drilling and completion services supplier"),
        ("WMB", "supplier", "Natural gas midstream gathering and pipeline partner"),
    ],
    "EOG": [
        ("COP", "competitor", "Direct US onshore shale oil & gas peer"),
        ("SLB", "supplier", "Oilfield completion services supplier"),
        ("XOM", "competitor", "Permian shale production rival"),
        ("CVX", "competitor", "US upstream shale peer"),
        ("WMB", "supplier", "Natural gas transport and midstream partner"),
    ],
    "MPC": [
        ("VLO", "competitor", "Direct US independent refining margin peer"),
        ("PSX", "competitor", "Direct US independent refining and midstream peer"),
        ("XOM", "competitor", "Downstream US fuels refining competitor"),
        ("CVX", "competitor", "Downstream refining competitor"),
        ("COP", "supplier", "Domestic crude feedstock supply ecosystem"),
    ],
    "VLO": [
        ("MPC", "competitor", "Direct US independent refiner peer (crack spread correlation)"),
        ("PSX", "competitor", "Direct US independent refiner peer"),
        ("XOM", "competitor", "Gulf Coast refining competitor"),
        ("CVX", "competitor", "Refining and renewable diesel competitor"),
        ("COP", "supplier", "Crude feedstock producer ecosystem"),
    ],
    "PSX": [
        ("MPC", "competitor", "Direct US refining and midstream competitor"),
        ("VLO", "competitor", "Direct US refining margin peer"),
        ("CVX", "partner", "50/50 Chevron Phillips Chemical (CPChem) joint venture"),
        ("WMB", "competitor", "NGL and midstream pipeline transport peer"),
        ("XOM", "competitor", "Integrated refining and chemicals competitor"),
    ],
    "WMB": [
        ("DUK", "customer", "Transco pipeline natural gas utility customer"),
        ("SO", "customer", "Southeast natural gas power-generation utility customer"),
        ("COP", "customer", "Upstream natural gas producer shipper"),
        ("EOG", "customer", "Natural gas gathering and transport customer"),
        ("PSX", "competitor", "US midstream pipeline infrastructure peer"),
    ],
    "SLB": [
        ("XOM", "customer", "Major global offshore and deepwater E&P customer"),
        ("CVX", "customer", "Major upstream oilfield services customer"),
        ("COP", "customer", "Upstream drilling and reservoir technology customer"),
        ("EOG", "customer", "North American shale services customer"),
        ("CAT", "partner", "Heavy energy industrial equipment ecosystem"),
    ],

    # Financials
    "JPM": [
        ("BAC", "competitor", "Primary US money-center banking competitor"),
        ("WFC", "competitor", "US consumer & commercial banking rival"),
        ("GS", "competitor", "Investment banking and global markets rival"),
        ("MS", "competitor", "Investment banking and wealth management rival"),
        ("V", "partner", "Major Chase credit/debit card payment network partner"),
    ],
    "BAC": [
        ("JPM", "competitor", "Primary US diversified banking competitor"),
        ("WFC", "competitor", "US retail deposit and lending rival"),
        ("GS", "competitor", "Investment banking and trading competitor"),
        ("MS", "competitor", "Wealth management rival (Merrill vs. Morgan Stanley)"),
        ("BRK-B", "partner", "Major institutional shareholder (Berkshire Hathaway)"),
    ],
    "WFC": [
        ("JPM", "competitor", "US commercial and retail banking competitor"),
        ("BAC", "competitor", "US deposit and mortgage banking rival"),
        ("GS", "competitor", "Corporate and investment banking rival"),
        ("MS", "competitor", "US wealth advisory competitor"),
        ("V", "partner", "Card issuance payment network partner"),
    ],
    "GS": [
        ("MS", "competitor", "Primary Wall Street investment banking & trading peer"),
        ("JPM", "competitor", "Global M&A advisory and FICC/equities trading rival"),
        ("BAC", "competitor", "Capital markets underwriting rival"),
        ("AAPL", "partner", "Apple Card / Apple Savings consumer partnership"),
        ("BRK-B", "competitor", "Large-scale private/public capital allocator"),
    ],
    "MS": [
        ("GS", "competitor", "Primary institutional securities & M&A rival"),
        ("JPM", "competitor", "Global investment banking & asset management rival"),
        ("BAC", "competitor", "US wealth management rival (Merrill Lynch)"),
        ("WFC", "competitor", "US brokerage and wealth advisory rival"),
        ("BRK-B", "competitor", "Financial sector capital bellwether"),
    ],
    "V": [
        ("MA", "competitor", "Primary global card payment rail duopoly peer"),
        ("AXP", "competitor", "Closed-loop credit card network competitor"),
        ("JPM", "partner", "Largest US Visa credit/debit issuing bank partner"),
        ("COST", "partner", "Exclusive US Costco credit card network"),
        ("BAC", "partner", "Major US card issuing bank partner"),
    ],
    "MA": [
        ("V", "competitor", "Primary global payment network duopoly peer"),
        ("AXP", "competitor", "Commercial and travel card network competitor"),
        ("JPM", "partner", "Major card issuing bank partner"),
        ("BAC", "partner", "Major card issuing bank partner"),
        ("BKNG", "partner", "Cross-border travel volume beneficiary"),
    ],
    "AXP": [
        ("V", "competitor", "Global payment network competitor"),
        ("MA", "competitor", "Global payment network competitor"),
        ("JPM", "competitor", "Premium travel credit card rival (Sapphire vs. Platinum)"),
        ("MAR", "partner", "Marriott Bonvoy co-branded card partner"),
        ("LYV", "partner", "Live entertainment presale sponsorship partner"),
    ],
    "BRK-B": [
        ("AAPL", "partner", "Flagship public equity portfolio holding"),
        ("AXP", "partner", "Core long-term equity holding (~21% stake)"),
        ("KO", "partner", "Core long-term equity holding (~9% stake)"),
        ("BAC", "partner", "Major bank equity holding"),
        ("UNP", "competitor", "Class I US freight railroad rival (BNSF vs. Union Pacific)"),
    ],

    # Health Care
    "LLY": [
        ("JNJ", "competitor", "Large-cap US pharmaceutical peer"),
        ("ABBV", "competitor", "Immunology and biopharma competitor"),
        ("MRK", "competitor", "Oncology and cardiometabolic pharma rival"),
        ("AMGN", "competitor", "Emerging GLP-1/obesity pipeline competitor"),
        ("UNH", "customer", "Major PBM (OptumRx) formulary and reimbursement payer"),
    ],
    "JNJ": [
        ("ABBV", "competitor", "Immunology biologic rival (Stelara vs. Skyrizi)"),
        ("MRK", "competitor", "Global pharmaceutical peer"),
        ("LLY", "competitor", "Large-cap US biopharma peer"),
        ("ABT", "competitor", "Direct medical devices (MedTech) competitor"),
        ("UNH", "customer", "Major US health insurer and PBM payer"),
    ],
    "ABBV": [
        ("JNJ", "competitor", "Direct immunology rival (Skyrizi/Rinvoq vs. Stelara/Tremfya)"),
        ("AMGN", "competitor", "Biosimilar and immunology competitor"),
        ("MRK", "competitor", "Oncology and biopharma competitor"),
        ("LLY", "competitor", "Large-cap US biopharma peer"),
        ("UNH", "customer", "Major PBM formulary reimbursement customer"),
    ],
    "MRK": [
        ("LLY", "competitor", "Large-cap pharma rival"),
        ("JNJ", "competitor", "Oncology and pharmaceutical peer"),
        ("ABBV", "competitor", "Oncology and immunology peer"),
        ("GILD", "competitor", "Oncology and antiviral pharma rival"),
        ("TMO", "supplier", "Biopharma R&D instruments and CDMO supplier"),
    ],
    "UNH": [
        ("LLY", "supplier", "High-cost GLP-1 drug supplier impacting medical loss ratio"),
        ("JNJ", "supplier", "Pharmaceutical and medtech reimbursement supplier"),
        ("ABBV", "supplier", "Specialty immunology drug supplier to OptumRx"),
        ("ABT", "supplier", "Diagnostics and medical device supplier"),
        ("WELL", "partner", "Senior care and healthcare delivery ecosystem"),
    ],
    "TMO": [
        ("LLY", "customer", "Major biopharma manufacturing & analytical tools customer"),
        ("MRK", "customer", "Biopharma R&D and clinical trial services customer"),
        ("JNJ", "customer", "Life sciences lab and diagnostics customer"),
        ("AMGN", "customer", "Bioprocessing consumables customer"),
        ("ABT", "competitor", "Clinical diagnostics and lab instrumentation competitor"),
    ],
    "AMGN": [
        ("ABBV", "competitor", "Immunology and biosimilar competitor"),
        ("LLY", "competitor", "Obesity/metabolic pipeline competitor (MariTide vs. Zepbound)"),
        ("GILD", "competitor", "Large-cap biotechnology peer"),
        ("TMO", "supplier", "Bioprocessing and R&D equipment supplier"),
        ("UNH", "customer", "Major US PBM payer"),
    ],
    "GILD": [
        ("MRK", "competitor", "HIV and oncology therapeutic competitor"),
        ("AMGN", "competitor", "Large-cap biotech peer"),
        ("ABBV", "competitor", "Oncology and biopharma peer"),
        ("TMO", "supplier", "Biotech lab tools and services supplier"),
        ("UNH", "customer", "US payer and specialty pharmacy channel"),
    ],
    "ABT": [
        ("JNJ", "competitor", "Primary MedTech and cardiovascular device competitor"),
        ("TMO", "competitor", "Diagnostics instrumentation competitor"),
        ("UNH", "customer", "Major health plan coverage payer for CGM/devices"),
        ("LLY", "partner", "Diabetes care ecosystem (FreeStyle Libre alongside GLP-1s)"),
        ("WMT", "customer", "Retail distribution for nutrition and consumer diagnostics"),
    ],

    # Industrials
    "GE": [
        ("BA", "customer", "Flagship commercial jet engine customer (LEAP/GE9X)"),
        ("RTX", "competitor", "Direct jet engine competitor (CFM/GE vs. Pratt & Whitney)"),
        ("LMT", "customer", "Defense aircraft propulsion customer"),
        ("ETN", "supplier", "Aerospace hydraulic and electrical components supplier"),
        ("HON", "competitor", "Avionics and aerospace systems peer"),
    ],
    "RTX": [
        ("BA", "customer", "Major commercial airframe and defense customer"),
        ("GE", "competitor", "Primary jet engine rival (Pratt & Whitney vs. GE Aerospace)"),
        ("LMT", "competitor", "Major US defense prime and missile-defense peer"),
        ("ETN", "supplier", "Aerospace electrical/hydraulic subsystem supplier"),
        ("CAT", "competitor", "Industrial aerospace/defense cycle peer"),
    ],
    "LMT": [
        ("RTX", "competitor", "Primary US defense prime contractor peer"),
        ("BA", "competitor", "Defense aircraft and space systems competitor"),
        ("GE", "supplier", "Defense jet propulsion supplier"),
        ("ETN", "supplier", "Defense aerospace electrical components supplier"),
        ("NVDA", "partner", "AI-enabled defense simulation and digital twin partner"),
    ],
    "BA": [
        ("GE", "supplier", "Primary commercial jet engine supplier (737 MAX, 777X, 787)"),
        ("RTX", "supplier", "Collins Aerospace avionics and structural supplier"),
        ("ETN", "supplier", "Aerospace fuel and hydraulic systems supplier"),
        ("LMT", "competitor", "Defense, space and military aircraft rival"),
        ("UNP", "partner", "US heavy industrial manufacturing & freight bellwether"),
    ],
    "CAT": [
        ("DE", "competitor", "Direct heavy machinery and construction equipment rival"),
        ("FCX", "customer", "Global copper mining haul-truck and machinery customer"),
        ("NEM", "customer", "Gold mining heavy equipment customer"),
        ("NUE", "supplier", "Domestic steel plate and structural metal supplier"),
        ("MLM", "customer", "Aggregates and heavy construction quarry customer"),
    ],
    "DE": [
        ("CAT", "competitor", "Construction and earthmoving equipment competitor"),
        ("NUE", "supplier", "US steel input supplier"),
        ("UNP", "partner", "US agricultural grain freight demand bellwether"),
        ("ETN", "supplier", "Hydraulic and electrical powertrain components supplier"),
        ("CRH", "customer", "Infrastructure construction demand bellwether"),
    ],
    "ETN": [
        ("NVDA", "partner", "AI data-center power management and grid hardware partner"),
        ("EQIX", "customer", "Data center electrical switchgear and UPS customer"),
        ("DLR", "customer", "Hyperscale data center power equipment customer"),
        ("NEE", "customer", "Electric utility grid modernization customer"),
        ("BA", "customer", "Aerospace electrical and hydraulic systems customer"),
    ],
    "UNP": [
        ("BRK-B", "competitor", "Direct Western US Class I railroad rival (BNSF)"),
        ("CAT", "partner", "Locomotive/industrial freight volume indicator"),
        ("DE", "partner", "Agricultural machinery and grain carload ecosystem"),
        ("NUE", "customer", "Steel and metals rail freight shipper"),
        ("WMT", "customer", "Intermodal retail freight shipper"),
    ],
    "ADP": [
        ("MSFT", "partner", "Enterprise HR/payroll cloud integration partner"),
        ("ORCL", "competitor", "Enterprise HCM and payroll software competitor"),
        ("JPM", "partner", "Payroll float and treasury banking ecosystem"),
        ("V", "partner", "Payroll wage-card payment network partner"),
        ("AMZN", "partner", "AWS cloud hosting and enterprise client base"),
    ],

    # Materials
    "LIN": [
        ("APD", "competitor", "Direct global industrial gases oligopoly rival"),
        ("XOM", "customer", "Refining/petrochemical hydrogen & industrial gas customer"),
        ("NUE", "customer", "Steelmaking oxygen and industrial gas customer"),
        ("INTC", "customer", "Semiconductor fab ultra-high-purity electronic gas customer"),
        ("ECL", "competitor", "Specialty industrial chemicals margin peer"),
    ],
    "APD": [
        ("LIN", "competitor", "Primary global industrial gases competitor"),
        ("XOM", "customer", "Refining hydrogen and clean energy gas customer"),
        ("MPC", "customer", "US refinery hydrogen supply customer"),
        ("VLO", "customer", "Refinery industrial gas customer"),
        ("ECL", "competitor", "Industrial chemicals peer"),
    ],
    "FCX": [
        ("NEM", "competitor", "Large-cap US mining peer (copper/gold)"),
        ("CAT", "supplier", "Mining haul-truck and heavy machinery supplier"),
        ("ETN", "customer", "Electrification & grid copper demand beneficiary"),
        ("TSLA", "customer", "EV copper intensity demand driver"),
        ("NEE", "customer", "Renewable grid copper demand driver"),
    ],
    "NEM": [
        ("FCX", "competitor", "Major US metals & mining peer"),
        ("CAT", "supplier", "Heavy mining equipment supplier"),
        ("LIN", "supplier", "Industrial oxygen for gold ore processing"),
        ("SHW", "competitor", "Materials sector peer"),
        ("NUE", "competitor", "Metals sector peer"),
    ],
    "NUE": [
        ("CAT", "customer", "Heavy machinery steel customer"),
        ("DE", "customer", "Agricultural/construction machinery steel customer"),
        ("CRH", "partner", "US non-residential & infrastructure construction demand"),
        ("MLM", "partner", "US infrastructure construction cycle peer"),
        ("LIN", "supplier", "Electric-arc-furnace industrial gases supplier"),
    ],
    "ECL": [
        ("MAR", "customer", "Global hospitality hygiene and water-treatment customer"),
        ("MCD", "customer", "Global foodservice sanitation customer"),
        ("XOM", "customer", "Refining/energy water treatment chemicals customer"),
        ("LIN", "competitor", "Specialty industrial chemicals peer"),
        ("SHW", "competitor", "Specialty chemicals peer"),
    ],
    "SHW": [
        ("HD", "customer", "Major retail paint channel partner"),
        ("LOW", "customer", "Exclusive national home-center partner (Valspar/HGTV)"),
        ("ECL", "competitor", "Specialty chemicals sector peer"),
        ("CRH", "partner", "US residential & commercial construction demand"),
        ("MLM", "partner", "US building materials demand peer"),
    ],
    "CRH": [
        ("MLM", "competitor", "Direct US aggregates and construction materials rival"),
        ("CAT", "supplier", "Quarry and road-building heavy machinery supplier"),
        ("NUE", "partner", "US infrastructure spending cycle peer"),
        ("SHW", "partner", "US construction activity peer"),
        ("UNP", "supplier", "Rail freight transport for heavy aggregates"),
    ],
    "MLM": [
        ("CRH", "competitor", "Direct US aggregates and cement competitor"),
        ("CAT", "supplier", "Heavy quarry equipment supplier"),
        ("UNP", "supplier", "Rail freight carrier for stone and aggregates"),
        ("NUE", "partner", "US infrastructure construction bellwether"),
        ("SHW", "partner", "US building activity peer"),
    ],

    # Real Estate
    "EQIX": [
        ("DLR", "competitor", "Direct global data-center REIT rival"),
        ("MSFT", "customer", "Major Azure cloud interconnection tenant"),
        ("AMZN", "customer", "Major AWS Direct Connect cloud tenant"),
        ("GOOGL", "customer", "Google Cloud interconnection tenant"),
        ("ETN", "supplier", "Data center power distribution & UPS supplier"),
    ],
    "DLR": [
        ("EQIX", "competitor", "Primary data-center REIT competitor"),
        ("MSFT", "customer", "Top hyperscale cloud data-center tenant"),
        ("ORCL", "customer", "OCI cloud data-center tenant"),
        ("META", "customer", "AI/social hyperscale data-center tenant"),
        ("ETN", "supplier", "Data center electrical infrastructure supplier"),
    ],
    "PLD": [
        ("AMZN", "customer", "Largest logistics warehouse tenant globally"),
        ("HD", "customer", "Major distribution center warehouse tenant"),
        ("WMT", "customer", "E-commerce & retail supply-chain tenant"),
        ("SPG", "competitor", "Large-cap commercial REIT capital peer"),
        ("DLR", "competitor", "Industrial-to-data-center conversion REIT peer"),
    ],
    "AMT": [
        ("VZ", "customer", "Major US wireless macro-tower tenant"),
        ("TMUS", "customer", "Major US 5G tower tenant"),
        ("T", "customer", "Major US wireless carrier tenant"),
        ("EQIX", "competitor", "Digital infrastructure REIT peer (CoreSite)"),
        ("DLR", "competitor", "Digital infrastructure REIT peer"),
    ],
    "SPG": [
        ("O", "competitor", "Large-cap retail REIT peer"),
        ("TJX", "customer", "Major off-price mall/outlet retail tenant"),
        ("SBUX", "customer", "High-traffic retail mall tenant"),
        ("AAPL", "customer", "Anchor flagship Apple Store mall tenant"),
        ("PLD", "competitor", "Commercial REIT rate-sensitivity peer"),
    ],
    "O": [
        ("SPG", "competitor", "US retail REIT peer"),
        ("WMT", "customer", "Investment-grade grocery/retail tenant"),
        ("MCD", "customer", "Quick-service restaurant triple-net tenant"),
        ("TJX", "customer", "Retail net-lease tenant"),
        ("PSA", "competitor", "Defensive income REIT peer"),
    ],
    "WELL": [
        ("UNH", "partner", "Senior healthcare & Medicare Advantage ecosystem"),
        ("JNJ", "partner", "Healthcare delivery demographic demand driver"),
        ("PSA", "competitor", "Defensive residential/healthcare REIT peer"),
        ("VMRK", "competitor", "Residential/living REIT rate-sensitivity peer"),
        ("O", "competitor", "Income REIT peer"),
    ],
    "PSA": [
        ("O", "competitor", "Defensive REIT peer"),
        ("PLD", "competitor", "Storage & logistics real estate peer"),
        ("VMRK", "competitor", "Residential/consumer storage demand peer"),
        ("WELL", "competitor", "Defensive REIT capital peer"),
        ("SPG", "competitor", "Commercial REIT peer"),
    ],
    "VMRK": [
        ("WELL", "competitor", "Residential/senior housing REIT peer"),
        ("PSA", "competitor", "Consumer housing mobility REIT peer"),
        ("O", "competitor", "Rate-sensitive REIT peer"),
        ("PLD", "competitor", "Real estate sector peer"),
        ("SPG", "competitor", "Real estate sector peer"),
    ],

    # Utilities
    "NEE": [
        ("DUK", "competitor", "Major US regulated electric utility peer"),
        ("SO", "competitor", "Southeast regulated utility peer"),
        ("TSLA", "supplier", "Utility-scale battery storage ecosystem"),
        ("ETN", "supplier", "Grid electrical switchgear and transformer supplier"),
        ("MSFT", "customer", "Hyperscale renewable PPA data-center customer"),
    ],
    "SO": [
        ("DUK", "competitor", "Direct Southeast US regulated electric utility peer"),
        ("NEE", "competitor", "US electric utility & nuclear/clean power peer"),
        ("WMB", "supplier", "Natural gas pipeline supplier for power generation"),
        ("EQIX", "customer", "Atlanta/Southeast data-center power load driver"),
        ("ETN", "supplier", "Grid transmission equipment supplier"),
    ],
    "DUK": [
        ("SO", "competitor", "Direct Southeast regulated electric utility peer"),
        ("NEE", "competitor", "Large-cap US electric utility peer"),
        ("WMB", "supplier", "Natural gas pipeline fuel supplier"),
        ("AEP", "competitor", "Regulated Midwest/Southeast electric utility peer"),
        ("ETN", "supplier", "Grid modernization equipment supplier"),
    ],
    "AEP": [
        ("DUK", "competitor", "Large regulated US electric transmission utility peer"),
        ("SO", "competitor", "Regulated electric utility peer"),
        ("D", "competitor", "Data-center load-growth utility peer"),
        ("AMZN", "customer", "Ohio/Midwest AWS data-center power load driver"),
        ("GOOGL", "customer", "Midwest cloud data-center electricity demand"),
    ],
    "D": [
        ("AEP", "competitor", "Data-center corridor electric utility peer"),
        ("DUK", "competitor", "Mid-Atlantic/Southeast utility peer"),
        ("AMZN", "customer", "Northern Virginia AWS data-center power load driver"),
        ("EQIX", "customer", "Ashburn/Northern Virginia data-center power customer"),
        ("DLR", "customer", "Northern Virginia hyperscale data-center customer"),
    ],
    "XEL": [
        ("NEE", "competitor", "Renewable wind/solar transition utility peer"),
        ("AEP", "competitor", "Midwest regulated electric utility peer"),
        ("DUK", "competitor", "US regulated utility peer"),
        ("ETR", "competitor", "US electric utility peer"),
        ("EXC", "competitor", "Midwest electric utility peer"),
    ],
    "ETR": [
        ("SO", "competitor", "Gulf South regulated electric utility peer"),
        ("DUK", "competitor", "Southeast electric utility peer"),
        ("XOM", "customer", "Gulf Coast industrial & refining power load customer"),
        ("META", "customer", "Louisiana hyperscale AI data-center power customer"),
        ("AEP", "competitor", "Regulated utility peer"),
    ],
    "SRE": [
        ("WMB", "competitor", "US natural gas & LNG infrastructure peer"),
        ("NEE", "competitor", "US multi-utility infrastructure peer"),
        ("DUK", "competitor", "Regulated utility peer"),
        ("XOM", "partner", "Gulf Coast LNG export ecosystem"),
        ("CVX", "partner", "LNG supply and energy infrastructure ecosystem"),
    ],
    "EXC": [
        ("AEP", "competitor", "Midwest/Mid-Atlantic transmission & distribution utility peer"),
        ("D", "competitor", "Mid-Atlantic data-center corridor utility peer"),
        ("DUK", "competitor", "Large regulated US utility peer"),
        ("XEL", "competitor", "Midwest regulated utility peer"),
        ("EQIX", "customer", "Chicago/Mid-Atlantic data-center power load driver"),
    ],
}

_REL_CUES = [
    ("supplier", re.compile(r"\b(supplier|suppliers|foundry|vendor|vendors|component|sourced from|manufactures for us)\b", re.I)),
    ("customer", re.compile(r"\b(customer|customers|client|clients|accounted for \d+%|largest buyer)\b", re.I)),
    ("partner", re.compile(r"\b(partner|partnership|collaboration|joint venture|alliance|agreement with)\b", re.I)),
    ("competitor", re.compile(r"\b(competitor|competitors|compete with|competes with|competition from|rival)\b", re.I)),
]


def _mine_10k_comentions(universe_df: pd.DataFrame) -> dict[tuple[str, str], tuple[str, int]]:
    """Scan 10-K chunks for explicit co-mentions of other universe companies in relationship sentences."""
    if not CHUNKS_PARQUET.exists():
        return {}
    df = pd.read_parquet(CHUNKS_PARQUET, columns=["ticker", "form", "content"])
    df = df[df["form"] == "10-K"]
    if df.empty:
        return {}

    # Build clean company-name matchers (skip overly short/generic names)
    patterns: dict[str, re.Pattern] = {}
    for r in universe_df.itertuples():
        clean_name = re.sub(r"\b(inc|corp|corporation|company|co|plc|ltd|holdings|group|class [a-c]|the)\b\.?|[(),.]", " ", r.name, flags=re.I)
        key = " ".join(clean_name.split()[:2]).strip()
        if len(key) >= 5:
            patterns[r.ticker] = re.compile(rf"\b{re.escape(key)}\b", re.I)

    counts: dict[tuple[str, str], dict[str, int]] = {}
    for src_tk, grp in df.groupby("ticker", sort=False):
        text = " ".join(grp["content"].astype(str).tolist()[:40])
        for sent in re.split(r"(?<=[.!?])\s+", text):
            rel_hit = next((rel for rel, rx in _REL_CUES if rx.search(sent)), None)
            if not rel_hit:
                continue
            for dst_tk, rx in patterns.items():
                if dst_tk == src_tk:
                    continue
                if rx.search(sent):
                    bucket = counts.setdefault((src_tk, dst_tk), {})
                    bucket[rel_hit] = bucket.get(rel_hit, 0) + 1

    out: dict[tuple[str, str], tuple[str, int]] = {}
    for pair, rel_map in counts.items():
        best_rel, n = max(rel_map.items(), key=lambda kv: kv[1])
        out[pair] = (best_rel, n)
    return out


def build_relations() -> dict:
    u = pd.read_csv(UNIVERSE_CSV)
    u = u[~u.is_benchmark].reset_index(drop=True)
    in_uni = set(u.ticker)
    name_map = {**EXTERNAL_NAMES, **dict(zip(u.ticker, u.name))}
    sec_map = dict(zip(u.ticker, u.sector))
    sub_map = dict(zip(u.ticker, u.sub_industry))

    mined = _mine_10k_comentions(u)
    reverse_rel = {"supplier": "customer", "customer": "supplier", "partner": "partner", "competitor": "competitor"}

    # Start from curated edges and add reverse edges when missing
    adj: dict[str, list[dict]] = {tk: [] for tk in u.ticker}
    seen_pairs: dict[str, set[str]] = {tk: set() for tk in u.ticker}

    def add_edge(src: str, dst: str, rel: str, note: str, source_tag: str) -> None:
        if src not in adj or dst == src or dst in seen_pairs[src]:
            return
        if len(adj[src]) >= MAX_RELATIONS:
            return
        seen_pairs[src].add(dst)
        m_hit = mined.get((src, dst))
        adj[src].append({
            "ticker": dst,
            "name": name_map.get(dst, dst),
            "relation": rel,
            "in_universe": dst in in_uni,
            "sector": sec_map.get(dst),
            "note": note,
            "source": "curated+10k" if (source_tag == "curated" and m_hit) else source_tag,
            "sec_10k_mentions": int(m_hit[1]) if m_hit else 0,
        })

    for src, edges in CURATED_EDGES.items():
        for dst, rel, note in edges:
            add_edge(src, dst, rel, note, "curated")

    # Add symmetric reverse edges for completeness
    for src, edges in CURATED_EDGES.items():
        for dst, rel, note in edges:
            if dst in adj:
                add_edge(dst, src, reverse_rel[rel], f"Reverse link from {src}: {note}", "curated_reverse")

    # Enrich any ticker under MAX_RELATIONS with 10-K co-mentions
    for (src, dst), (rel, n) in sorted(mined.items(), key=lambda kv: kv[1][1], reverse=True):
        if src in adj and len(adj[src]) < MAX_RELATIONS:
            add_edge(src, dst, rel, f"Co-mentioned {n}x in {src} 10-K filing", "sec_10k")

    # Final GICS sub-industry / sector peer fallback so every ticker has rich coverage
    for r in u.itertuples():
        tk = r.ticker
        if len(adj[tk]) >= MAX_RELATIONS:
            continue
        peers = u[(u.ticker != tk) & (u.sub_industry == r.sub_industry)].sort_values("market_cap", ascending=False)
        for p in peers.itertuples():
            add_edge(tk, p.ticker, "competitor", f"GICS sub-industry peer ({r.sub_industry})", "gics_peer")
            if len(adj[tk]) >= MAX_RELATIONS:
                break
        if len(adj[tk]) < MAX_RELATIONS:
            sec_peers = u[(u.ticker != tk) & (u.sector == r.sector)].sort_values("market_cap", ascending=False)
            for p in sec_peers.itertuples():
                add_edge(tk, p.ticker, "competitor", f"GICS sector peer ({r.sector})", "gics_peer")
                if len(adj[tk]) >= MAX_RELATIONS:
                    break

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "universe_count": len(u),
        "max_relations_per_ticker": MAX_RELATIONS,
        "relations": {tk: adj[tk][:MAX_RELATIONS] for tk in sorted(adj)},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    n_edges = sum(len(v) for v in payload["relations"].values())
    print(f"Saved {n_edges} company relations across {len(payload['relations'])} tickers -> {OUT_JSON}")
    return payload


if __name__ == "__main__":
    build_relations()
