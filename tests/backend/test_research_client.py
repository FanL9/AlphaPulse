"""The gateway starts the local Qlib engine only when it is allowed to, and never repeats a delivered request."""
import pytest
import requests
from fastapi import HTTPException

from backend import research_client as RC


@pytest.fixture
def starts(monkeypatch):
    calls = []
    monkeypatch.delenv("QLIB_ENGINE_URL", raising=False)
    monkeypatch.setattr(RC, "start_local_engine", lambda: calls.append(1) or True)
    return calls


class _Ok:
    status_code = 200

    def json(self):
        return {"ok": True}


def test_refused_connection_starts_engine_and_retries(monkeypatch, starts):
    answers = [requests.ConnectionError("NewConnectionError: refused"), _Ok()]

    def request(**_):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(RC.requests, "request", request)
    assert RC.call_qlib("GET", "/internal/status") == {"ok": True} and starts == [1]


def test_dropped_connection_is_not_sent_again(monkeypatch, starts):
    sent = []

    def request(**_):
        sent.append(1)
        raise requests.ConnectionError("Connection aborted")

    monkeypatch.setattr(RC.requests, "request", request)
    with pytest.raises(HTTPException) as e:
        RC.call_qlib("POST", "/internal/experiments/run", payload={})
    assert e.value.status_code == 503 and sent == [1] and starts == []


@pytest.mark.parametrize("on,url", [(False, None), (True, "http://qlib-engine:8001")])
def test_no_start_when_off_or_remote(monkeypatch, on, url):
    monkeypatch.setattr(RC, "autostart", on)
    monkeypatch.setenv("QLIB_ENGINE_URL", url) if url else monkeypatch.delenv("QLIB_ENGINE_URL", raising=False)
    monkeypatch.setattr(RC.subprocess, "Popen", lambda *a, **k: pytest.fail("started an engine"))
    assert RC.start_local_engine() is False
