"""Phase 2 Automated Tests: FastAPI `/api/data/*` Data Center & PIT Query Endpoints."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.data_routes import router as data_router
from pit_data.catalog import LakehouseCatalog


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(data_router)
    return TestClient(app)


def test_data_sources_and_paid_extension_registry():
    c = _client()
    r = c.get("/api/data/sources")
    assert r.status_code == 200
    body = r.json()
    names = {p["name"] for p in body["providers"]}
    # Free active providers
    assert "fja05680_wikipedia_sp500" in names
    assert "sec_edgar_xbrl" in names
    assert "alfred_fred_macro" in names
    assert "tiingo_eod" in names
    assert "yfinance_eod" in names
    # Reserved paid extension providers
    assert "tiingo_power_eod" in names
    assert "eodhd_delisted_eod" in names
    assert "norgate_platinum" in names
    assert "polygon_massive_eod" in names


def test_data_overview_universes_quality_and_security_timeline_when_ready():
    cat = LakehouseCatalog()
    if not cat.table_exists("security_master"):
        return

    c = _client()

    r_ov = c.get("/api/data/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["lakehouse_ready"] is True
    assert ov["table_row_counts"]["security_master"] >= 500
    assert ov["table_row_counts"]["prices_daily"] >= 500_000

    r_u = c.get("/api/data/universes")
    assert r_u.status_code == 200
    uids = {u["universe_id"] for u in r_u.json()["universes"]}
    assert {"fixed_99", "sp500_pit", "sector_top9_pit"}.issubset(uids)

    r_h = c.get("/api/data/universes/sp500_pit/history")
    assert r_h.status_code == 200
    hist = r_h.json()
    assert len(hist["coverage_by_year"]) >= 15
    assert "honest_conclusion" in hist["survivorship_bias_analysis"]

    r_dq = c.get("/api/data/quality/latest")
    assert r_dq.status_code == 200
    dq = r_dq.json()
    assert dq["checks"]["future_leakage_sentinels"]["critical_violations"] == 0

    r_sec = c.get("/api/data/security/FB/timeline?as_of=2020-06-01")
    assert r_sec.status_code == 200
    sec = r_sec.json()
    assert sec["found"] is True
    assert sec["security"]["current_ticker"] == "META"

    r_sn = c.get("/api/data/snapshots")
    assert r_sn.status_code == 200
    assert len(r_sn.json()["snapshots"]) >= 1
