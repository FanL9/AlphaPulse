"""Other web pages cannot change anything here, and ids cannot leave their folder."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.research_client import call_qlib
from ops import store
from ops.http_guard import refusal, safe_id


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAPULSE_OPS_DB", str(tmp_path / "ops.db"))
    return TestClient(app, base_url="http://localhost:8000")


@pytest.mark.parametrize("headers,allowed", [
    ({}, True),                                                                        # a program, not a browser
    ({"origin": "http://localhost:8000", "sec-fetch-site": "same-origin"}, True),
    ({"origin": "http://evil.example"}, False),
    ({"sec-fetch-site": "cross-site"}, False),
    ({"origin": "http://localhost:3000", "sec-fetch-site": "same-site"}, False),        # another program's page on this computer
    ({"origin": "http://localhost:3000"}, False),                                       # the same from a browser without Sec-Fetch-Site
    ({"origin": "http://localhost"}, False),
    ({"origin": "http://localhost:x"}, False),
    ({"origin": "http://[bad"}, False),
    ({"origin": "null"}, False),
])
def test_writes_only_from_our_own_page(client, headers, allowed):
    jid = store.create_job("backtest", "x")
    r = client.post(f"/api/ops/jobs/{jid}/cancel", headers=headers)
    assert (r.status_code == 200) is allowed and store.get_job(jid)["cancel_requested"] is allowed
    assert client.get("/api/ops/summary", headers=headers).status_code == 200            # reading is left to the browser's own rules


def test_paid_and_heavy_routes_are_behind_the_same_guard(client):
    for path in ("/api/analyze/AAPL", "/api/ask", "/api/research/data/sync", "/api/factors/mining/start", "/api/data/sync"):
        assert client.post(path, headers={"origin": "http://evil.example"}).status_code == 403, path


def test_page_that_points_its_own_name_here_is_refused(monkeypatch):
    h = {"host": "evil.example:8000", "origin": "http://evil.example:8000", "sec-fetch-site": "same-origin"}
    assert refusal("POST", h)
    monkeypatch.setenv("ALPHAPULSE_ALLOWED_HOSTS", "evil.example")
    assert refusal("POST", h) is None
    for host in ("localhost", "[::1]:8000", "192.168.1.5:8000"):                                  # a standard port is left out in both
        assert refusal("POST", {"host": host, "origin": f"http://{host}"}) is None, host


def test_nginx_passes_the_port_on():
    assert "proxy_set_header Host $http_host;" in (Path(__file__).parents[2] / "frontend" / "nginx.conf").read_text(encoding="utf-8")


def test_ids_cannot_leave_their_folder(client):
    for bad in ("..\\benchmarks\\validation_report", "../x", "a/b", "..", "", "x.json", "a b"):
        assert not safe_id(bad)
    for path in ("/api/research/jobs/..%5Cbenchmarks%5Cvalidation_report", "/api/research/experiments/..%5C..%5Cx", "/api/research/robust/..%5Cx", "/api/memos/..%5C..%5Csecret"):
        assert client.get(path).status_code == 404, path
    with pytest.raises(Exception) as e:
        call_qlib("GET", "/internal/jobs/..\\x")
    assert e.value.status_code == 404
