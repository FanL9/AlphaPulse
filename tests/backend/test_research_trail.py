"""Research trail: links point to real places, and one missing report does not hide the other steps."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import research_trail as rt

INDEX = (Path(rt.ROOT) / "frontend" / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client():
    from backend.main import app
    return TestClient(app)                      # no context manager: the updater must not start


def test_every_link_opens_an_existing_view_and_tab(client):
    t = client.get("/api/research/trail").json()
    assert [s["id"] for s in t["steps"]] == ["data", "factors", "experiments", "forward", "conclusion"]
    assert all(s["status"] != "missing" for s in t["steps"])
    links = [x["href"] for s in t["steps"] for x in s["links"]] + [x["href"] for v in t["snapshot_use"].values() for x in v]
    for href in links:
        _, view, *rest = href.split("/")
        assert f'id="view-{view}"' in INDEX
        if view == "research" and rest:
            assert f'data-atab="{rest[0]}"' in INDEX
        if view == "factors" and rest:
            assert client.get(f"/api/factors/library?search={rest[0]}").json()["total"] >= 1


def test_missing_report_is_reported_not_hidden(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "BENCH", tmp_path)
    steps = {s["id"]: s for s in rt.build_trail()["steps"]}
    assert steps["data"]["status"] != "missing"
    assert all(steps[k]["status"] == "missing" and "Missing" in steps[k]["lines"][0] for k in ("factors", "experiments", "forward", "conclusion"))


def test_factor_use_names_strategies_and_market_cap_effect():
    use = rt.factor_use()
    assert len(use["fv_book_to_market"]["strategies"]) == 3 and 0.9 < use["fv_book_to_market"]["market_cap"]["median_daily_rank_corr"] <= 1
    assert all(re.fullmatch(r"[\w|]+", f) for f in use)


def test_agent_evaluation_route(client):
    r = client.get("/api/research/agent-evaluation").json()
    assert r["available"] and r["llm_calls"] == 0 and r["not_measured"]
