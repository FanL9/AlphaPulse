"""What went into a backtest, whether its past decisions react to future data, and what became of its signals.

    fingerprints      SHA-256 of prices, signals, membership, settings and code, so a later run can be compared
    causality         the backtest is run again up to a few rebalance days, the last one included, with every price
                      and signal that was not known yet replaced by noise; earlier decisions must stay the same.
                      What a strategy asks Qlib for during the run, its constructor included, is covered as well,
                      and so are the exchange's quotes
    trade checks      signal before trade, index membership on the signal day, fill price
    funnel            scored stock-days -> portfolio slots -> target positions -> positions held

Not covered: how the predictions file was trained, data a strategy loaded before the run (for example when its
module was imported) or reads from files by itself, errors in the vendor's prices, and days that were not sampled.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from qlib_engine import config as C
from qlib_engine.backtest.runner import QlibBacktestOutput, _resolve_predictions_file, _resolve_universe_provider, run_qlib_backtest
from qlib_engine.workflow.schema import ExperimentConfig

SAMPLES = 3
EXAMPLES = 5
RTOL, ATOL = 1e-6, 1e-7
TARGET_ATOL = 1.5e-6          # target weights are recorded with six decimals, so the last digit can flip
CODE_DIRS = ("backtest", "data", "signals", "strategies", "workflow")
PACKAGES = ("pyqlib", "pandas", "numpy", "scipy")
AUDIT_FIELDS = ("holdings_count", "target_invested_weight", "target_cash_weight", "max_single_actual", "max_sector_actual")


# ---------------------------------------------------------------- fingerprints
def _digest(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def json_digest(value: Any) -> str:
    return _digest(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode())


def frame_digest(df: pd.DataFrame) -> str:
    """Content of a wide date x ticker table; the order of rows and columns does not matter."""
    df = df.sort_index().sort_index(axis=1)
    return _digest(df.index.astype("int64").to_numpy().tobytes() if isinstance(df.index, pd.DatetimeIndex) else repr(list(df.index)).encode(),
                   "|".join(map(str, df.columns)).encode(), df.to_numpy(dtype=np.float64).tobytes())


def _file_digest(path: Path) -> str | None:
    return _digest(path.read_bytes()) if path.exists() else None


def code_digest() -> dict[str, str]:
    root = Path(C.__file__).resolve().parent
    files = [root / "config.py", *(p for d in CODE_DIRS for p in sorted((root / d).glob("*.py")))]
    return {p.relative_to(root.parent).as_posix(): _digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files}


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def fingerprints(out: QlibBacktestOutput, provider: Any) -> dict[str, Any]:
    cfg, sig = out.config, out.aligned_signal_df
    settings = cfg.model_dump(mode="json")
    for k in ("run_name", "experiment_name", "description", "tags"):           # labels do not change a result
        settings.pop(k, None)
    for k in ("data_snapshot_id", "universe_version", "dq_status"):            # covered by the content hashes
        settings.pop(k, None)
    days = sorted({r["signal_date"] for r in out.rebalance_audit})
    members = {d: sorted(provider.members_on(d)) for d in days} if hasattr(provider, "members_on") else {}
    code = code_digest()
    parts: dict[str, Any] = {
        "prices": _digest(frame_digest(out.close_matrix).encode(), frame_digest(out.open_matrix).encode()),
        "signals": None if sig is None else frame_digest(sig.pivot_table(index="date", columns="ticker", values="score", aggfunc="last")),
        "universe": json_digest([out.sector_map, members]),
        "settings": json_digest(settings),
        "code": json_digest(code),
    }
    parts["all"] = json_digest(parts)
    detail: dict[str, Any] = {
        "prices": {"rows": int(out.close_matrix.notna().sum().sum()), "tickers": int(out.close_matrix.shape[1]), "start": f"{out.close_matrix.index[0]:%Y-%m-%d}", "end": f"{out.close_matrix.index[-1]:%Y-%m-%d}", "data_version": out.manifest.get("data_version")},
        "versions": _versions(), "code_files": code}
    if sig is not None:
        pred = _resolve_predictions_file(cfg)
        detail["signals"] = {"rows": int(len(sig)), "start": f"{sig['date'].min():%Y-%m-%d}", "end": f"{sig['date'].max():%Y-%m-%d}", "file": pred.name, "file_sha256": _file_digest(pred)}
    return {"sha256": parts, "detail": detail}


def compare_fingerprints(now: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    changed = [k for k, v in now["sha256"].items() if k != "all" and before["sha256"].get(k) != v]
    files = sorted(k for k in set(now["detail"]["code_files"]) | set(before["detail"]["code_files"]) if now["detail"]["code_files"].get(k) != before["detail"]["code_files"].get(k))
    return {"same": not changed, "changed": changed, "changed_code_files": files}


# ---------------------------------------------------------------- causality
def _decisions(out: QlibBacktestOutput, until: str) -> dict[str, dict[str, float]]:
    """Every target and order up to a day, as numbers that can be compared."""
    d: dict[str, dict[str, float]] = {}
    for r in out.rebalance_audit:
        if r["trade_date"] <= until:
            d[f"{r['trade_date']} targets"] = {**{k: float(r[k]) for k in AUDIT_FIELDS if r.get(k) is not None}, **{f"sector {k}": v for k, v in (r.get("sector_weights") or {}).items()}}
    for o in out.executed_orders:
        if o["trade_date"] <= until:
            d[f"{o['trade_date']} {o['side']} {o['ticker']}"] = {"shares": o["adj_shares"], "price": o["deal_price"]}
    return d


def _differences(base: dict[str, dict[str, float]], other: dict[str, dict[str, float]]) -> tuple[int, int, list[dict[str, Any]]]:
    compared, n, examples = 0, 0, []
    for key in sorted(set(base) | set(other)):
        a, b = base.get(key, {}), other.get(key, {})
        for f in sorted(set(a) | set(b)):
            compared += 1
            x, y = a.get(f), b.get(f)
            atol = TARGET_ATOL if key.endswith(" targets") else ATOL
            if x is None or y is None or not np.isclose(x, y, rtol=RTOL, atol=atol, equal_nan=True):
                n += 1
                if len(examples) < EXAMPLES:
                    examples.append({"where": key, "field": f, "before": x, "after": y})
    return compared, n, examples


def _noise(df: pd.DataFrame, first: pd.Timestamp, seed: int) -> pd.DataFrame:
    """Every value from `first` on is replaced by an unrelated positive number; gaps stay gaps."""
    out = df.copy()
    late = out.index >= first
    noise = np.random.default_rng(seed).uniform(0.3, 3.0, size=(int(late.sum()), out.shape[1]))
    out.loc[late] = (out.loc[late] * noise).astype(out.dtypes)
    return out


def _name_noise(name: str, seed: int) -> float:
    return 0.3 + 2.7 * (int(_digest(f"{seed}|{name}".encode())[:8], 16) / 0xFFFFFFFF)


class _GuardedQuote:
    """The exchange's quotes as a strategy may see them while it decides: no close, high, low or volume of a day that is not over."""

    HIDDEN = ("$close", "$high", "$low", "$volume", "$vwap", "$change")

    def __init__(self, quote: Any, first_unknown: pd.Timestamp, seed: int):
        self._quote, self._first, self._seed = quote, first_unknown, seed

    def __getattr__(self, name: str) -> Any:
        return getattr(self._quote, name)

    def get_data(self, stock_id: str, start_time: Any, end_time: Any, field: str, method: str | None = None) -> Any:
        got = self._quote.get_data(stock_id, start_time, end_time, field, method)
        if got is None or field not in self.HIDDEN or pd.Timestamp(end_time).normalize() < self._first:
            return got
        return got * _name_noise(stock_id, self._seed)


@contextmanager
def _hidden_future(first_unknown: pd.Timestamp, hide_trading_day: bool, seed: int) -> Iterator[Callable[[Any], None]]:
    """Yields a hook for run_qlib_backtest, which calls it when the strategy has been built. D.features returns noise for
    every day from `first_unknown` on, and so do the exchange's quotes inside the strategy's methods. Only the simulator,
    outside the strategy, reads true prices, so fills are not touched. The exchange only holds data up to the cutoff, so
    its quotes need hiding only when the trading day itself is not known yet."""
    from qlib.data import D

    qlib_data, in_strategy, thread = D._provider, [True], threading.get_ident()        # until the hook runs, the strategy is being built
    true_features = qlib_data.features

    def features(*args: Any, **kwargs: Any) -> pd.DataFrame:
        df = true_features(*args, **kwargs)
        simulator = not in_strategy[0] and sys._getframe(1).f_globals.get("__name__", "").startswith("qlib.backtest.")
        if simulator or threading.get_ident() != thread or df.empty:
            return df
        days = pd.DatetimeIndex(df.index.get_level_values("datetime")).normalize()
        late = days >= first_unknown
        if late.any():
            df = df.copy()
            noise = np.random.default_rng(seed).uniform(0.3, 3.0, size=(int(late.sum()), df.shape[1]))
            df.loc[late] = (df.loc[late] * noise).astype(df.dtypes)
        return df

    def guard(strategy: Any, method: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(*args: Any, **kwargs: Any) -> Any:
            exchange = strategy.trade_exchange if getattr(strategy, "common_infra", None) is not None else None
            quote, before = getattr(exchange, "quote", None), in_strategy[0]
            in_strategy[0] = True
            if quote is not None and hide_trading_day and not isinstance(quote, _GuardedQuote):
                exchange.quote = _GuardedQuote(quote, first_unknown, seed)
            try:
                return method(*args, **kwargs)
            finally:
                in_strategy[0] = before
                if quote is not None:
                    exchange.quote = quote
        return guarded

    def hook(strategy: Any) -> None:
        for name in ("reset", "generate_trade_decision", "post_exe_step"):
            setattr(strategy, name, guard(strategy, getattr(strategy, name)))
        in_strategy[0] = False

    qlib_data.features = features
    try:
        yield hook
    finally:
        del qlib_data.features


def _rerun(out: QlibBacktestOutput, provider: Any, cutoff: pd.Timestamp | None, factor: pd.DataFrame, seed: int) -> QlibBacktestOutput:
    """The same backtest up to `cutoff` with noise in place of what was not known yet; without a cutoff, an exact repeat."""
    cfg: ExperimentConfig = out.config.model_copy(deep=True)
    bc, noise = cfg.backtest, cutoff is not None
    first_unknown = cutoff
    if noise:
        bc.end_time = f"{cutoff:%Y-%m-%d}"
        # Nothing of the trading day is known at its open. Only a run that trades at the close on the same day's signal may use that close.
        if bc.deal_price == "close" and bc.signal_shift_days == 0:
            first_unknown = cutoff + pd.Timedelta(days=1)
    matrices, panel, prices = (out.close_matrix, out.open_matrix, factor), None, None
    if out.aligned_signal_df is not None:
        panel = out.aligned_signal_df[["date", "ticker", "raw_pred", "y"]].copy()
    if noise:
        matrices = tuple(_noise(m, first_unknown, seed + i) for i, m in enumerate(matrices))
        if panel is not None:
            late = panel["date"] >= first_unknown
            panel.loc[late, "raw_pred"] = np.random.default_rng(seed).normal(size=int(late.sum()))
        if cfg.signal.signal_mode == "dynamic_capm":
            prices = pd.read_parquet(C.RAW_PRICES_FILE, columns=["ticker", "date", "adjClose"])
            days = pd.to_datetime(prices["date"]).dt.tz_localize(None)
            late = days >= first_unknown
            prices.loc[late, "adjClose"] *= np.random.default_rng(seed).uniform(0.3, 3.0, size=int(late.sum()))
    run = dict(signal_panel_override=panel, prices_df_override=prices, preloaded_matrices=matrices, preloaded_uni_provider=provider)
    if not noise:
        return run_qlib_backtest(cfg, **run)
    with _hidden_future(first_unknown, first_unknown == cutoff, seed) as hook:
        return run_qlib_backtest(cfg, strategy_hook=hook, **run)


def causality(out: QlibBacktestOutput, provider: Any, factor: pd.DataFrame, samples: int = SAMPLES, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Status: passed (no difference on the sampled days), failed, unstable (the same input gives another result), insufficient, error."""
    days = [r["trade_date"] for r in out.rebalance_audit]
    if len(days) < 2:
        return {"status": "insufficient", "checks": [], "note": "Fewer than two rebalance days."}
    picks = sorted({days[int(round(q * (len(days) - 1)))] for q in np.linspace(0, 1, samples + 1)[1:]})     # the last day too, or a late leak stays hidden
    repeat: int | None = None
    checks: list[dict[str, Any]] = []
    for i, day in enumerate(picks):
        if progress:
            progress(i, len(picks))
        cutoff = pd.Timestamp(day)
        try:
            base = _decisions(out, day)
            compared, n, examples = _differences(base, _decisions(_rerun(out, provider, cutoff, factor, 17 + i), day))
            check = {"cutoff": day, "compared_values": compared, "differences": n, "examples": examples, "status": "passed" if compared and not n else "insufficient" if not compared else "failed"}
            if n:            # an exact repeat tells future data from a result that is not repeatable
                if repeat is None:
                    repeat = _differences(_decisions(out, days[-1]), _decisions(_rerun(out, provider, None, factor, 0), days[-1]))[1]
                check["differences_with_unchanged_input"] = repeat
                check["status"] = "unstable" if repeat else "failed"
        except Exception as exc:                                                   # a check that cannot run is never a pass
            check = {"cutoff": day, "compared_values": 0, "differences": 0, "examples": [], "status": "error", "error": f"{type(exc).__name__}: {exc}"[:400]}
        checks.append(check)
    order = ("failed", "unstable", "error", "insufficient", "passed")
    return {"status": min((c["status"] for c in checks), key=order.index), "checks": checks, "tolerance": {"relative": RTOL, "absolute": ATOL, "target_weights": TARGET_ATOL}}


# ---------------------------------------------------------------- trades
def trade_checks(out: QlibBacktestOutput, provider: Any) -> dict[str, Any]:
    bc = out.config.backtest
    late, outside, price_off, priced = [], [], [], 0
    slip = bc.slippage_bps * 1e-4
    has_members = hasattr(provider, "members_on")
    members: dict[str, set[str]] = {}
    ref = out.open_matrix if bc.deal_price == "open" else out.close_matrix
    for o in out.executed_orders:
        name = f"{o['trade_date']} {o['side']} {o['ticker']}"
        # a signal uses the close of its day, so only a fill at that close may carry the same date
        same_day_ok = bc.deal_price == "close" and bc.signal_shift_days == 0
        if o["signal_date"] > o["trade_date"] or (o["signal_date"] == o["trade_date"] and not same_day_ok):
            late.append(name)
        if has_members and o["side"] == "BUY" and o["ticker"] != bc.benchmark.upper():
            day = o["signal_date"]
            if day not in members:
                members[day] = {str(t).upper() for t in provider.members_on(day)}
            if o["ticker"] not in members[day]:
                outside.append(name)
        day = pd.Timestamp(o["trade_date"])
        px = ref.at[day, o["ticker"]] if day in ref.index and o["ticker"] in ref.columns else np.nan
        if np.isfinite(px):
            priced += 1
            want = px * (1 + slip if o["side"] == "BUY" else 1 - slip)
            if not np.isclose(o["deal_price"], want, rtol=1e-4):
                price_off.append(name)
    def row(title: str, bad: list[str], n: int) -> dict[str, Any]:
        return {"title": title, "checked": n, "violations": len(bad), "examples": bad[:EXAMPLES]}
    n = len(out.executed_orders)
    return {"rows": [row("Signal was known when the order was filled", late, n),
                     row("Bought stock was in the universe on the signal day", outside, sum(o["side"] == "BUY" for o in out.executed_orders) if has_members else 0),
                     row(f"Fill is the {bc.deal_price} plus or minus slippage", price_off, priced)],
            "ok": not (late or outside or price_off)}


# ---------------------------------------------------------------- funnel
def funnel(out: QlibBacktestOutput) -> dict[str, Any] | None:
    """Summed over all rebalance days: one unit is one stock on one rebalance day."""
    audit = [r for r in out.rebalance_audit if r.get("holdings_count") is not None]
    if not audit:
        return None
    sc, sig = out.config.strategy, out.aligned_signal_df
    counts = sig.groupby(sig["date"].dt.strftime("%Y-%m-%d"))["score"].count().to_dict() if sig is not None else {}
    held_on = {pd.Timestamp(d).strftime("%Y-%m-%d"): {str(t).upper() for t in p.get_stock_list() if p.get_stock_amount(t) > 1e-9} for d, p in out.positions_dict.items()}
    ranked = sc.name.startswith("topk") and bool(counts)
    scored = sum(counts.get(r["signal_date"], 0) for r in audit)
    slots = sum(min(sc.top_k, counts.get(r["signal_date"], 0)) for r in audit) if ranked else None
    targets = sum(int(r["holdings_count"]) for r in audit)
    not_held = sum(max(0, int(r["holdings_count"]) - len(held_on.get(r["trade_date"], ()))) for r in audit)
    days = {r["trade_date"] for r in audit}
    orders = [o for o in out.executed_orders if o["trade_date"] in days]
    reasons = []
    if slots is not None and slots > targets:
        text = (f"No new stock ranked {sc.buy_rank_threshold} or better was available for the slot" if sc.name == "topk_rank_buffer" else "The weight limits left nothing for the stock")
        reasons.append({"reason": text, "count": slots - targets})
    if not_held:
        reasons.append({"reason": "Target was smaller than one share, or the stock did not trade that day", "count": not_held})
    cap_single, cap_sector = (sum(bool(r.get(k)) for r in audit) for k in ("binding_single_cap", "binding_sector_cap"))
    return {"rebalances": len(audit), "scored": scored or None, "slots": slots, "targets": targets, "held": targets - not_held,
            "buys": sum(o["side"] == "BUY" for o in orders), "sells": sum(o["side"] == "SELL" for o in orders), "reasons": reasons,
            "caps": {"single": {"limit": sc.max_single_weight, "rebalances": cap_single}, "sector": {"limit": sc.max_sector_weight, "rebalances": cap_sector}},
            "avg_target_cash": round(float(np.mean([r.get("target_cash_weight", 0.0) for r in audit])), 6)}


# ---------------------------------------------------------------- report
def build_evidence(out: QlibBacktestOutput, *, samples: int = SAMPLES, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    from qlib_engine.backtest.runner import _load_qlib_price_matrices

    provider = _resolve_universe_provider(out.config, str(C.QLIB_PROVIDER_URI))
    span = (out.config.backtest.start_time, f"{out.close_matrix.index[-1]:%Y-%m-%d}")
    factor = _load_qlib_price_matrices(list(out.close_matrix.columns), *span)[2]
    trades = trade_checks(out, provider)
    cause = causality(out, provider, factor, samples, progress)
    status = "failed" if not trades["ok"] or cause["status"] == "failed" else cause["status"]
    return {"status": status, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "causality": cause, "trades": trades, "funnel": funnel(out),
            "fingerprints": fingerprints(out, provider),
            "not_covered": ["How the predictions were trained (the file is taken as given)", "Data a strategy loaded before the run started, or reads from files by itself", "Errors in the vendor's prices or later corrections", "Rebalance days that were not sampled"]}
