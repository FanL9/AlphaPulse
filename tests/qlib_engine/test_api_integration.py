"""Integration tests for the isolated Qlib Research Engine FastAPI service (:8001)."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from qlib_engine.server import app


def test_qlib_engine_fastapi_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["ok"] is True

        r_status = client.get("/internal/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert st["qlib_region"] == "us"
        assert st["survivorship_bias"]["has_survivorship_bias"] is True
        assert len(st["models"]) >= 8
        assert len(st["strategies"]) >= 7

        # Submit an async short backtest experiment & poll to completion
        r_run = client.post(
            "/internal/experiments/run",
            json={
                "experiment_name": "alphapulse_test_api",
                "run_name": "api_smoke_ridge",
                "model_id": "ridge|enhanced",
                "signal_mode": "pure_alpha",
                "strategy": "topk_equal",
                "top_k": 12,
                "rebalance_period": 5,
                "open_cost_bps": 10.0,
                "close_cost_bps": 10.0,
                "slippage_bps": 5.0,
                "start_time": "2024-01-03",
                "end_time": "2024-04-30",
            },
        )
        assert r_run.status_code == 200
        job_id = r_run.json()["job_id"]

        job = None
        for _ in range(90):
            job = client.get(f"/internal/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)

        assert job is not None and job["status"] == "completed", f"Job failed: {job}"
        run_id = job["run_id"]

        # List & fetch detail
        r_list = client.get("/internal/experiments", params={"experiment_name": "alphapulse_test_api"})
        assert r_list.status_code == 200
        assert any(e["run_id"] == run_id for e in r_list.json()["experiments"])

        r_det = client.get(f"/internal/experiments/{run_id}")
        assert r_det.status_code == 200
        det = r_det.json()
        assert det["run_id"] == run_id
        assert len(det["nav"]) > 50
        assert len(det["trades"]) > 0
        assert det["trades"][0]["signal_date"] < det["trades"][0]["trade_date"]

        # Compare endpoint
        r_cmp = client.post("/internal/experiments/compare", json={"run_ids": [run_id]})
        assert r_cmp.status_code == 200
        assert run_id in r_cmp.json()["series"]
