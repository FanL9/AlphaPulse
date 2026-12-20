"""The S&P 500 stocks outside the model's 99: shown on the page, kept away from the model and the paper fund."""
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from backend import main
from pit_data import current_members as M

import live_update as L                               # backend.config puts data_pipeline on sys.path
from live_store import open_store

MEMBERS = pd.DataFrame({"ticker": ["ABNB", "BF-B"], "name": ["Airbnb", "Brown-Forman"], "sector": ["Consumer Discretionary", "Consumer Staples"], "cik": [1559720, 14693], "security_id": ["S1", "S2"]})
DAYS = pd.bdate_range("2026-12-14", "2026-12-18")


@pytest.fixture
def members(monkeypatch, tmp_path):
    M.clear()
    main._CACHE.clear()
    monkeypatch.setattr(M, "members", lambda: MEMBERS.copy())
    ranks = pd.DataFrame([{"ticker": t, "model": m, "rank": r, "n": 503, "date": DAYS[-1]} for m in M.MODELS for t, r in (("ABNB", 200), ("AAPL", 7))])
    monkeypatch.setattr(M, "ranks", lambda: ranks)
    bars = pd.DataFrame({"date": DAYS, "close": 100.0, "split_factor": 1.0, "source": "yfinance_eod", **{f"adj_{c}": 100.0 for c in ("open", "high", "low", "close", "volume")}})
    monkeypatch.setattr(M, "daily_bars", lambda t: bars)
    store = open_store(str(tmp_path / "store"))
    monkeypatch.setattr(main, "store", lambda: store)
    monkeypatch.setattr(main, "latest_forecasts", lambda: pd.DataFrame({"ticker": ["AAPL"], "pred_ret_5d": [0.01], "rank": [1]}))
    yield store
    M.clear()
    main._CACHE.clear()


@pytest.fixture
def client(members):
    return TestClient(main.app, base_url="http://localhost:8000")


def test_default_universe_stays_the_model_list(client):
    core = client.get("/api/universe").json()
    wide = client.get("/api/universe?scope=sp500").json()
    assert len(core) == 99 and len(wide) == 101 and not {"ABNB", "BF-B"} & {r["ticker"] for r in core}
    row = {r["ticker"]: r for r in wide}
    assert row["ABNB"]["has_forecast"] is False and row["ABNB"]["pred_ret_5d"] is None and row["ABNB"]["sp500_rank"] == 200
    assert row["AAPL"]["has_forecast"] is True and row["AAPL"]["pred_ret_5d"] == 0.01 and row["AAPL"]["sp500_rank"] == 7
    assert row["BF-B"]["sp500_rank"] is None


def test_member_pages_have_prices_and_ranks_but_no_forecast(client):
    assert len(client.get("/api/prices/abnb").json()["bars"]) == len(DAYS)
    assert [m["rank"] for m in client.get("/api/sp500/ABNB").json()["models"]] == [200] * 3
    for path in ("/api/forecast/ABNB", "/api/risk/ABNB", "/api/analyses/ABNB"):
        r = client.get(path)
        assert r.status_code == 404 and "no 5-day forecast" in r.json()["detail"], path
    for path in ("/api/prices/ZZZZ", "/api/sp500/ZZZZ", "/api/filings/ZZZZ", "/api/xbrl/ZZZZ", "/api/catalysts/ZZZZ"):
        assert client.get(path).status_code == 404, path


def test_filings_come_from_the_lake_when_sec_does_not_answer(client, monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(main.requests, "get", down)
    monkeypatch.setattr(M, "filings", lambda t: pd.DataFrame({"form": ["10-Q", "8-K"], "filingDate": ["2026-11-05", "2026-12-01"], "url": ["u1", "u2"]}))
    r = client.get("/api/filings/ABNB").json()
    assert r["source"] == "last lake update" and [f["form"] for f in r["filings"]] == ["8-K", "10-Q"]


def test_quotes_of_members_never_reach_the_paper_fund(client, members, monkeypatch):
    at = pd.Timestamp("2026-12-21 10:00", tz="America/New_York")
    monkeypatch.setattr(L.yf, "download", lambda tickers, **k: pd.concat({t: pd.DataFrame({"Close": [110.0]}, index=[at]) for t in tickers}, axis=1))
    monkeypatch.setattr(M, "last_closes", lambda: pd.DataFrame({"ticker": "ABNB", "date": DAYS, "close": 100.0}))
    L.YF_LAST["at"] = 0.0
    assert L.update_sp500_quotes(members) == {"quotes_sp500": 2, "asked": 2}
    assert members.read("quotes").empty and L.YF_LAST["at"] == 0.0           # the 99 keep their own table and their own pause
    assert main._live_quotes_map() == {}
    q = {r["ticker"]: r for r in client.get("/api/quotes").json()["quotes"]}
    assert round(q["ABNB"]["change"], 6) == 0.1 and q["BF-B"]["change"] is None and "delayed" in q["ABNB"]["source"]


def test_member_quotes_run_until_the_delayed_bars_have_arrived():
    ny = lambda t: pd.Timestamp(f"2026-12-21 {t}", tz="America/New_York")
    assert not L.market_open(ny("16:10")) and L.market_open(ny("16:10"), L.SP500_AFTER_CLOSE) and not L.market_open(ny("16:30"), L.SP500_AFTER_CLOSE)


def test_page_still_works_without_a_lake(monkeypatch, tmp_path):
    M.clear()
    monkeypatch.setattr(M, "LakehouseCatalog", lambda: (_ for _ in ()).throw(OSError("no lake")))
    assert M.members().empty and M.member("ABNB") is None and M.daily_bars("ABNB").empty and M.last_closes().empty
    assert L.update_sp500_quotes(open_store(str(tmp_path))) == {"quotes_sp500": 0, "asked": 0}
    M.clear()
