"""Phase 4 Step 2 automated tests: LightGBM Ranker daily grouping, zero lookahead & Research Lab routes."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.research_routes import router as research_router
from factor_platform.phase4_models import (
    LGBM_RANKER_GRID,
    _fit_and_predict_single_model,
    extract_ranker_panel_rows,
)


def _make_synthetic_panel(n_days: int = 1600, n_sec: int = 35, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    secs = [f"SEC_{i:02d}" for i in range(n_sec)]
    am = pd.DataFrame(True, index=dates, columns=secs)
    # Mark last 3 stocks inactive on half of days to verify active_mask filtering
    am.iloc[::2, -3:] = False
    f1 = rng.normal(0.0, 1.0, size=(n_days, n_sec)).astype(np.float32)
    f2 = rng.normal(0.0, 1.0, size=(n_days, n_sec)).astype(np.float32)
    ret = (0.01 * f1 - 0.005 * f2 + rng.normal(0.0, 0.03, size=(n_days, n_sec))).astype(np.float64)
    panel = SimpleNamespace(
        dates=dates,
        securities=secs,
        active_mask=am,
        fwd_ret_exec={5: pd.DataFrame(ret, index=dates, columns=secs)},
    )
    z_mats = {"f1": f1, "f2": f2}
    return panel, z_mats, ret


def test_ranker_panel_extraction_daily_groups_and_relevance_bins():
    """Verify LGBMRanker extraction builds valid daily groups, 0..9 integer relevance bins, and honors active_mask."""
    panel, z_mats, ret = _make_synthetic_panel(n_days=200, n_sec=30)
    day_idx = np.arange(0, 100)
    X, y_rel, groups = extract_ranker_panel_rows(
        panel, z_mats, ["f1", "f2"], day_idx, ret, subsample_step=5, n_bins=10
    )
    assert len(groups) == 20  # 100 / 5
    assert int(groups.sum()) == len(y_rel) == X.shape[0]
    assert X.shape[1] == 2
    assert y_rel.dtype == np.int32
    assert int(y_rel.min()) == 0
    assert int(y_rel.max()) == 9
    # Verify alternating active counts (27 vs 30) are faithfully preserved
    assert set(groups.tolist()) == {27, 30}


def test_ranker_purged_walkforward_zero_lookahead():
    """Perturbing future labels in 2023+ MUST NOT alter 2022 LGBMRanker predictions by even 1e-12."""
    panel, z_mats, ret = _make_synthetic_panel(n_days=1600, n_sec=35, seed=7)
    params = LGBM_RANKER_GRID[0]
    p_orig = _fit_and_predict_single_model(
        model_family="lgbm_ranker",
        params=params,
        panel=panel,
        z_mats=z_mats,
        fids=["f1", "f2"],
        eval_years=(2022, 2023),
        seed=3001,
    )

    # Perturb ALL forward returns from 2022-01-01 onward wildly -> 2022 model trained on <= 2021-12-23 must be identical!
    ret_pert = ret.copy()
    mask_2022_plus = panel.dates >= pd.Timestamp("2022-01-01")
    ret_pert[mask_2022_plus] = -ret_pert[mask_2022_plus] * 50.0
    panel_pert = SimpleNamespace(
        dates=panel.dates,
        securities=panel.securities,
        active_mask=panel.active_mask,
        fwd_ret_exec={5: pd.DataFrame(ret_pert, index=panel.dates, columns=panel.securities)},
    )
    p_pert = _fit_and_predict_single_model(
        model_family="lgbm_ranker",
        params=params,
        panel=panel_pert,
        z_mats=z_mats,
        fids=["f1", "f2"],
        eval_years=(2022, 2023),
        seed=3001,
    )

    m2022 = (panel.dates >= pd.Timestamp("2022-01-01")) & (panel.dates <= pd.Timestamp("2022-12-31"))
    a = p_orig[m2022]
    b = p_pert[m2022]
    ok = np.isfinite(a) & np.isfinite(b)
    assert ok.sum() > 500
    assert np.allclose(a[ok], b[ok], atol=1e-12, rtol=0.0)


def test_research_routes_phase4_endpoints():
    """Verify FastAPI /api/research/low-turnover, /model-comparison and /forward-shadow return HTTP 200."""
    app = FastAPI()
    app.include_router(research_router)
    client = TestClient(app)
    for ep in ("/api/research/low-turnover", "/api/research/model-comparison", "/api/research/forward-shadow"):
        r = client.get(ep)
        assert r.status_code == 200
        body = r.json()
        assert "available" in body


def test_frozen_inference_dedup_zero_retrain_and_completeness_gate():
    """Verify frozen joblib inference never retrains, deduplicates cleanly, and completeness gate rejects missing dates."""
    from data_pipeline.run_daily_forward_shadow import check_daily_bar_completeness
    from factor_platform.phase4_frozen_inference import infer_latest_closed_days

    cov_ok = check_daily_bar_completeness(pd.Timestamp("2026-12-16"))
    assert cov_ok["complete"] is True
    assert cov_ok["spy_present"] is True
    assert cov_ok["coverage_ratio"] >= 0.95

    cov_bad = check_daily_bar_completeness(pd.Timestamp("2099-01-01"))
    assert cov_bad["complete"] is False
    assert cov_bad["coverage_ratio"] == 0.0

    inf = infer_latest_closed_days()
    assert inf["retrained"] is False
    assert inf["llm_calls"] == 0
    assert inf["status"] in ("DEDUP_UP_TO_DATE", "INFERRED_OK")

