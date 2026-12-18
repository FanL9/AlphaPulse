"""Automated tests for hard portfolio weight constraints & cash retention (no re-normalization over caps)."""
from __future__ import annotations

import pytest

from qlib_engine.strategies.constraints import assert_weight_constraints, project_long_only_weights


def test_single_and_sector_caps_retain_cash_never_renormalize():
    """When only 4 tech stocks are selected with 10% single cap and 30% sector cap, max invested MUST be 30% (70% cash)."""
    raw = {"AAPL": 0.4, "MSFT": 0.3, "NVDA": 0.2, "AVGO": 0.1}
    sectors = {k: "Information Technology" for k in raw}

    res = project_long_only_weights(
        raw_weights=raw,
        sector_map=sectors,
        max_single_weight=0.10,
        max_sector_weight=0.30,
        target_exposure=1.0,
    )
    assert res.invested_weight == pytest.approx(0.30, abs=1e-6)
    assert res.cash_weight == pytest.approx(0.70, abs=1e-6)
    assert res.binding_sector_cap is True
    assert max(res.weights.values()) <= 0.10 + 1e-6
    assert res.sector_weights["Information Technology"] <= 0.30 + 1e-6
    assert_weight_constraints(res.weights, sectors, max_single_weight=0.10, max_sector_weight=0.30)


def test_single_cap_only_retains_cash_when_few_names():
    """With 5 stocks in distinct sectors and 10% single-stock cap, max invested MUST be 50% (50% cash)."""
    raw = {"AAPL": 10.0, "JPM": 5.0, "XOM": 3.0, "JNJ": 2.0, "PG": 1.0}
    sectors = {"AAPL": "Tech", "JPM": "Fin", "XOM": "Energy", "JNJ": "Health", "PG": "Staples"}

    res = project_long_only_weights(
        raw_weights=raw,
        sector_map=sectors,
        max_single_weight=0.10,
        max_sector_weight=0.30,
        target_exposure=1.0,
    )
    assert res.invested_weight == pytest.approx(0.50, abs=1e-6)
    assert res.cash_weight == pytest.approx(0.50, abs=1e-6)
    assert all(abs(v - 0.10) < 1e-6 for v in res.weights.values())


def test_feasible_diversified_book_deploys_full_budget_within_caps():
    """With 12 diversified stocks across 4 sectors (3 each), 10% single cap & 30% sector cap reaches 100% cleanly."""
    raw = {}
    sectors = {}
    for s_idx in range(4):
        for k in range(3):
            tk = f"S{s_idx}_{k}"
            raw[tk] = float(12 - (s_idx * 3 + k))
            sectors[tk] = f"Sector_{s_idx}"

    res = project_long_only_weights(
        raw_weights=raw,
        sector_map=sectors,
        max_single_weight=0.10,
        max_sector_weight=0.30,
        target_exposure=1.0,
    )
    assert res.invested_weight == pytest.approx(1.0, abs=1e-6)
    assert res.cash_weight == pytest.approx(0.0, abs=1e-6)
    assert_weight_constraints(res.weights, sectors, max_single_weight=0.10, max_sector_weight=0.30)


def test_assert_weight_constraints_detects_violations():
    sectors = {"A": "Tech", "B": "Tech"}
    with pytest.raises(AssertionError, match="Single-stock cap"):
        assert_weight_constraints({"A": 0.15, "B": 0.05}, sectors, max_single_weight=0.10, max_sector_weight=0.30)
    with pytest.raises(AssertionError, match="Sector cap"):
        assert_weight_constraints({"A": 0.10, "B": 0.10}, sectors, max_single_weight=0.10, max_sector_weight=0.15)
    with pytest.raises(AssertionError, match="Negative weight"):
        assert_weight_constraints({"A": -0.05}, sectors, max_single_weight=0.10, max_sector_weight=0.30)
