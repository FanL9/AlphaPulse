"""Backtest evidence: a clean strategy passes, one that looks ahead is caught. Robust selection: the rules."""
import numpy as np
import pandas as pd
import pytest

from qlib_engine.backtest import evidence as E
from qlib_engine.backtest.runner import ensure_qlib_initialized, run_qlib_backtest
from qlib_engine.strategies.portfolio_strategies import AlphaPulseWeightStrategy
from qlib_engine.workflow import robust as RB
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, StrategyConfig


@pytest.fixture(scope="module", autouse=True)
def _qlib():
    ensure_qlib_initialized()


def _cfg(**strategy) -> ExperimentConfig:
    return ExperimentConfig(strategy=StrategyConfig(**strategy), backtest=BacktestConfig(start_time="2024-01-03", end_time="2024-06-28"))


def test_clean_backtest_passes_and_fingerprints_repeat():
    a = run_qlib_backtest(_cfg(name="topk_inv_vol"))
    ev = E.build_evidence(a, samples=2)
    assert ev["status"] == "passed", ev["causality"]
    assert all(c["compared_values"] > 0 for c in ev["causality"]["checks"]) and ev["trades"]["ok"]
    f = ev["funnel"]
    assert f["scored"] >= f["slots"] >= f["targets"] >= f["held"] > 0
    assert f["slots"] - f["targets"] + f["targets"] - f["held"] == sum(r["count"] for r in f["reasons"])
    same = E.fingerprints(run_qlib_backtest(_cfg(name="topk_inv_vol")), E._resolve_universe_provider(a.config, str(E.C.QLIB_PROVIDER_URI)))
    assert E.compare_fingerprints(same, ev["fingerprints"])["same"]
    other = E.fingerprints(run_qlib_backtest(_cfg(name="topk_inv_vol", top_k=15)), E._resolve_universe_provider(a.config, str(E.C.QLIB_PROVIDER_URI)))
    assert E.compare_fingerprints(other, ev["fingerprints"])["changed"] == ["settings"]


def test_strategy_that_reads_future_prices_is_caught(monkeypatch):
    honest = AlphaPulseWeightStrategy._pit_vol_map
    monkeypatch.setattr(AlphaPulseWeightStrategy, "_pit_vol_map", lambda self, day, tickers: honest(self, day + pd.Timedelta(days=10), tickers))
    ev = E.build_evidence(run_qlib_backtest(_cfg(name="topk_inv_vol")), samples=2)
    assert ev["status"] == "failed" and ev["causality"]["checks"][0]["examples"]
    assert ev["causality"]["checks"][0]["differences_with_unchanged_input"] == 0        # caused by the future data, not by chance


def test_trade_checks_find_bad_trades():
    out = run_qlib_backtest(_cfg(name="topk_equal"))
    provider = E._resolve_universe_provider(out.config, str(E.C.QLIB_PROVIDER_URI))
    out.executed_orders[0]["signal_date"] = out.executed_orders[0]["trade_date"]
    out.executed_orders[1]["deal_price"] *= 1.01
    got = E.trade_checks(out, provider)
    assert not got["ok"] and [r["violations"] for r in got["rows"]] == [1, 0, 1]


def test_periods_do_not_overlap_and_holdout_is_last():
    days = pd.bdate_range("2024-01-01", periods=700)
    periods, hold = RB.split_periods(days, 4, 0.2)
    edges = [d for p in (*periods, hold) for d in p]
    assert edges == sorted(edges) and len(set(edges)) == len(edges) and hold[1] == days[-1]
    with pytest.raises(ValueError, match="too short"):
        RB.split_periods(days[:200], 4, 0.2)


def test_steady_setting_beats_a_lucky_one():
    s = [{"top_k": 10}, {"top_k": 12}, {"top_k": 15}]
    rows = RB.rank_settings(s, [[1.0, 1.1, 0.9, 1.0], [5.0, 0.1, -1.0, 0.2], [9.0, 9.0, 9.0, 9.0]], [[50] * 4, [50] * 4, [50, 50, 50, 3]], 20)
    assert [r["settings"]["top_k"] for r in rows] == [10, 12, 15]
    assert rows[0]["robust"] == pytest.approx(0.6 * 1.0 + 0.4 * 0.9) and not rows[2]["eligible"]


def test_grid_rules():
    base = StrategyConfig(name="topk_rank_buffer").model_dump()
    got = RB.expand_grid({"hold_rank_buffer": [10, 30], "buy_rank_threshold": [10, 20]}, base)
    assert {"hold_rank_buffer": 10, "buy_rank_threshold": 20} not in got                 # would buy and drop the same stock
    assert got[0] == {"hold_rank_buffer": 24, "buy_rank_threshold": 12}                  # the starting settings are always tried
    assert RB.neighbours({"top_k": 10}, [{"top_k": 12}, {"top_k": 15}, {"top_k": 20}], {"top_k": [10, 15, 20]}) == [0, 1]
    cfg = {"strategy": {"name": "topk_equal"}}
    with pytest.raises(ValueError, match="rank buffer"):
        RB.plan(RB.RobustRequest(config=cfg, grid={"hold_rank_buffer": [10, 20]}))
    with pytest.raises(ValueError, match="at most"):
        RB.plan(RB.RobustRequest(config=cfg, grid={"top_k": list(range(5, 45)), "rebalance_period": [5, 10]}))
    with pytest.raises(ValueError, match="cannot be tuned"):
        RB.RobustRequest(config=cfg, grid={"slippage_bps": [0]})


def test_verdict_keeps_the_start_unless_everything_agrees():
    start, win = {"index": 0, "worst": 0.5}, {"index": 1, "worst": 0.6}
    good = RB.verdict(win, start, {"status": "plateau"}, {"sharpe": 1.2}, {"sharpe": 1.0}, "sharpe")
    bad = RB.verdict(win, start, {"status": "spike"}, {"sharpe": 0.8}, {"sharpe": 1.0}, "sharpe")
    unknown = RB.verdict(win, start, {"status": "unknown"}, {"sharpe": 1.2}, {"sharpe": 1.0}, "sharpe")
    assert not unknown["change"] and "cannot be ruled out" in unknown["reasons"][0]
    assert good["change"] and not bad["change"] and len(bad["reasons"]) == 2


def test_robust_run_uses_only_its_periods(tmp_path, monkeypatch):
    monkeypatch.setattr(RB, "ROBUST_DIR", tmp_path)
    seen = []

    def fake(cfg, **kw):
        seen.append((cfg.strategy.top_k, cfg.backtest.start_time, cfg.backtest.end_time))
        assert all(m.index.max() <= pd.Timestamp(cfg.backtest.end_time) for m in kw["preloaded_matrices"])
        assert kw["signal_panel_override"]["date"].max() <= pd.Timestamp(cfg.backtest.end_time)
        return cfg

    monkeypatch.setattr(RB, "run_qlib_backtest", fake)
    monkeypatch.setattr(RB, "_metrics", lambda cfg: {"sharpe": -abs(cfg.strategy.top_k - 20) / 10, "trade_count": 99.0, **{k: 0.0 for k in ("sortino", "ir_vs_spy", "cagr")}})
    r = RB.run_robust(RB.RobustRequest(config={"strategy": {"name": "topk_equal"}}, grid={"top_k": [15, 20, 25]}))
    by_index = {x["index"]: x for x in r["rows"]}
    assert by_index[r["winner"]]["settings"] == {"top_k": 20} and r["verdict"]["change"]
    holdout_runs = [k for k, a, b in seen if a >= r["holdout"][0]]
    assert sorted(holdout_runs) == [12, 20]                                              # only the winner and the start
    assert RB.get_robust(r["id"])["tried"] == 4 and RB.list_robust()[0]["change"] is True
    with pytest.raises(FileNotFoundError):
        RB.get_robust("../../secrets")
    assert np.isfinite(r["rows"][0]["robust"])
