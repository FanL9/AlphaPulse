"""Qlib-native portfolio strategies built on `WeightStrategyBase` and `TopkDropoutStrategy`.

Strict Point-in-Time & Constraint Guarantees:
  1. Temporal Separation:
     - On trade day `T` (`trade_start_time`), strategies strictly consume signal from
       `signal_date = T - signal_shift_days` (default `1` -> `T - 1` market close).
     - Historical volatilities and Ledoit-Wolf / HRP return covariances are computed strictly
       from daily adjusted closes `<= signal_date` (never peeking into `T` or `T + 1`).
     - Orders are sized using `T - 1` closing prices (`AlphaPulseOrderGenerator`, no intraday look-ahead)
       and filled by Qlib's native `Exchange` on `trade_date = T` open (`deal_price`).
  2. Hard Weight Caps & Cash Retention:
     - Every target weight dict is projected through `project_long_only_weights`.
     - If single-name (`max_single_weight`) and sector (`max_sector_weight`) caps bind before
       reaching `target_exposure`, the leftover weight stays strictly in **cash**; weights are
       NEVER re-normalized back to 100% over any cap.
  3. Rebalance Cadence & Start-Date Offset:
     - Rebalancing executes only when `(trade_step - rebalance_offset) % rebalance_period == 0`.
     - Non-rebalance days return an empty `TradeDecisionWO([], self)` so holdings drift naturally.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from qlib.backtest.decision import Order, TradeDecisionWO
from qlib.backtest.exchange import Exchange
from qlib.backtest.position import Position
from qlib.contrib.strategy.order_generator import OrderGenerator
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy, WeightStrategyBase

from qlib_engine.strategies.constraints import project_long_only_weights


# --------------------------------------------------------------------------- math helpers (pure PIT)
def _shrinkage_cov(returns: pd.DataFrame) -> np.ndarray:
    X = returns.fillna(0.0).to_numpy(dtype=np.float64)
    if len(X) < 20 or X.shape[1] < 2:
        v = np.nanvar(X, axis=0)
        v = np.where(np.isfinite(v) & (v > 1e-8), v, 1e-4)
        return np.diag(v)
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_
    if np.any(np.diag(cov) <= 1e-10):
        cov = cov + 1e-6 * np.eye(cov.shape[0])
    return cov


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.clip(np.diag(sub), 1e-8, None)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _hrp_raw_weights(cov: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    std = np.sqrt(np.clip(np.diag(cov), 1e-10, None))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="ward")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            vl, vr = _cluster_var(cov, left), _cluster_var(cov, right)
            alloc_l = 1.0 - vl / max(vl + vr, 1e-12)
            w[left] *= alloc_l
            w[right] *= 1.0 - alloc_l
            nxt.extend([left, right])
        clusters = nxt
    w = w * np.clip(tilt, 0.2, 3.0)
    return w / max(w.sum(), 1e-12)


def _mvo_raw_weights(
    cov_5d: np.ndarray,
    alpha_5d: np.ndarray,
    sectors: list[str],
    max_single: float,
    max_sector: float,
    target_exposure: float,
    risk_aversion: float = 12.0,
) -> np.ndarray:
    n = len(alpha_5d)
    if n == 0:
        return np.array([], dtype=np.float64)
    sec_arr = np.asarray(sectors)
    uniq_sec = np.unique(sec_arr)
    feasible = sum(min(max_sector, int(np.sum(sec_arr == s)) * max_single) for s in uniq_sec)
    eff_target = min(target_exposure, feasible)
    w0 = np.full(n, min(max_single, eff_target / max(n, 1)), dtype=np.float64)
    bounds = [(0.0, min(max_single, eff_target)) for _ in range(n)]
    # Inequality sum(w) <= eff_target allows retaining cash whenever sector caps bind
    cons = [{"type": "ineq", "fun": lambda w: eff_target - np.sum(w)}]
    # Also encourage utilizing feasible budget when alpha is positive via soft equality when feasible
    if feasible >= eff_target - 1e-9:
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - eff_target}]
    for s in uniq_sec:
        idx = np.where(sec_arr == s)[0]
        if len(idx) > 0:
            cons.append({"type": "ineq", "fun": lambda w, ix=idx: max_sector - np.sum(w[ix])})

    def obj(w: np.ndarray) -> float:
        return float(-(w @ alpha_5d) + 0.5 * risk_aversion * (w @ cov_5d @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        return -alpha_5d + risk_aversion * (cov_5d @ w)

    res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-9})
    return np.clip(res.x if res.success else w0, 0.0, max_single)


# --------------------------------------------------------------------------- zero-lookahead order generator
class AlphaPulseOrderGenerator(OrderGenerator):
    """Order generator without intraday look-ahead, preserving cash buffer for costs & slippage.

    - Estimates share targets strictly from `pred_start_time` closing prices (never using
      `trade_start_time` prices when `signal_shift_days >= 1`).
    - Reserves a small execution buffer (`cost_buffer`) on buy sizing so overnight gaps plus
      commissions/slippage rarely starve later buy orders of cash, while strictly honoring
      any intentional cash retention from `sum(target_weight_position) < 1.0`.
    """

    def __init__(
        self,
        cost_buffer: float = 0.004,
        use_trade_price_for_sizing: bool = False,
        pit_close_matrix: pd.DataFrame | None = None,
        pit_factor_matrix: pd.DataFrame | None = None,
        sticky_tickers_fn=None,
    ):
        self.cost_buffer = max(0.0, float(cost_buffer))
        self.use_trade_price_for_sizing = bool(use_trade_price_for_sizing)
        self.pit_close_matrix = pit_close_matrix
        self.pit_factor_matrix = pit_factor_matrix
        self.sticky_tickers_fn = sticky_tickers_fn

    def _pit_lookup(self, mat: pd.DataFrame | None, dt: pd.Timestamp, stock_id: str) -> float | None:
        if mat is None or mat.empty or stock_id not in mat.columns:
            return None
        ts = pd.Timestamp(dt).tz_localize(None).normalize()
        sub = mat.loc[:ts, stock_id].dropna()
        if sub.empty:
            return None
        val = float(sub.iloc[-1])
        return val if np.isfinite(val) and val > 0 else None

    def _resolve_ref_price(
        self,
        stock_id: str,
        current: Position,
        current_stocks: list[str],
        trade_exchange: Exchange,
        pred_start_time: pd.Timestamp,
        pred_end_time: pd.Timestamp,
        trade_start_time: pd.Timestamp,
        trade_end_time: pd.Timestamp,
    ) -> float | None:
        if self.use_trade_price_for_sizing:
            return trade_exchange.get_close(stock_id, start_time=trade_start_time, end_time=trade_end_time)
        ref_price = None
        try:
            ref_price = trade_exchange.get_close(stock_id, start_time=pred_start_time, end_time=pred_end_time)
        except Exception:
            ref_price = None
        if ref_price is None or not np.isfinite(ref_price) or ref_price <= 0:
            ref_price = self._pit_lookup(self.pit_close_matrix, pred_start_time, stock_id)
        if (ref_price is None or not np.isfinite(ref_price) or ref_price <= 0) and stock_id in current_stocks:
            ref_price = current.get_stock_price(stock_id)
        return ref_price

    def generate_order_list_from_target_weight_position(
        self,
        current: Position,
        trade_exchange: Exchange,
        target_weight_position: dict,
        risk_degree: float,
        pred_start_time: pd.Timestamp,
        pred_end_time: pd.Timestamp,
        trade_start_time: pd.Timestamp,
        trade_end_time: pd.Timestamp,
    ) -> list[Order]:
        if target_weight_position is None:
            return []

        # Total portfolio value as of prior close (current.calculate_value() uses latest known close)
        base_value = float(current.calculate_value())
        if base_value <= 0:
            return []

        current_stocks = current.get_stock_list()
        current_stock_set = set(current_stocks)
        raw_sticky = set(self.sticky_tickers_fn()) if callable(self.sticky_tickers_fn) else set()
        sticky_set = {
            tk
            for tk in raw_sticky
            if tk in target_weight_position
            and target_weight_position[tk] > 0
            and tk in current_stock_set
            and trade_exchange.is_stock_tradable(stock_id=tk, start_time=trade_start_time, end_time=trade_end_time)
        }

        amount_dict: dict[str, float] = {}
        sticky_value = 0.0
        for tk in sticky_set:
            amt = float(current.get_stock_amount(tk))
            if amt > 0:
                amount_dict[tk] = amt
                px = self._resolve_ref_price(
                    tk, current, current_stocks, trade_exchange, pred_start_time, pred_end_time, trade_start_time, trade_end_time
                )
                if px is None or not np.isfinite(px) or px <= 0:
                    px = float(current.get_stock_price(tk))
                sticky_value += amt * max(0.0, float(px))

        non_sticky_items = [(tk, float(w)) for tk, w in target_weight_position.items() if w > 0 and tk not in sticky_set]
        non_sticky_sum_w = float(sum(w for _, w in non_sticky_items))
        if sticky_set:
            max_non_sticky_val = max(0.0, base_value * (1.0 - self.cost_buffer) - sticky_value)
            desired_non_sticky_val = base_value * float(risk_degree) * non_sticky_sum_w
            if non_sticky_sum_w > 1e-12 and desired_non_sticky_val > max_non_sticky_val:
                scale = max_non_sticky_val / max(base_value * non_sticky_sum_w, 1e-12)
            else:
                scale = float(risk_degree)
        else:
            sum_w = float(sum(target_weight_position.values()))
            scale = float(risk_degree)
            if sum_w * scale > (1.0 - self.cost_buffer):
                scale = (1.0 - self.cost_buffer) / max(sum_w, 1e-12)
        deploy_value = base_value * scale

        for stock_id, weight in non_sticky_items:
            if not trade_exchange.is_stock_tradable(
                stock_id=stock_id, start_time=trade_start_time, end_time=trade_end_time
            ):
                if stock_id in current_stock_set:
                    amount_dict[stock_id] = current.get_stock_amount(stock_id)
                continue

            ref_price = self._resolve_ref_price(
                stock_id, current, current_stocks, trade_exchange, pred_start_time, pred_end_time, trade_start_time, trade_end_time
            )
            if ref_price is None or not np.isfinite(ref_price) or ref_price <= 0:
                continue

            raw_amt = deploy_value * float(weight) / float(ref_price)
            # Round down to valid US share units using strictly PIT factor
            factor_ts = trade_start_time if self.use_trade_price_for_sizing else pred_start_time
            factor = None
            try:
                factor = trade_exchange.get_factor(stock_id, start_time=factor_ts, end_time=factor_ts)
            except Exception:
                factor = None
            if factor is None or not np.isfinite(factor) or factor <= 0:
                factor = self._pit_lookup(self.pit_factor_matrix, factor_ts, stock_id)
            if factor is not None and np.isfinite(factor) and factor > 0:
                raw_amt = trade_exchange.round_amount_by_trade_unit(raw_amt, factor)
            if raw_amt > 0:
                amount_dict[stock_id] = float(raw_amt)

        # Preserve any non-tradable held stock unchanged
        for stock_id in current_stocks:
            if stock_id not in amount_dict and not trade_exchange.is_stock_tradable(
                stock_id=stock_id, start_time=trade_start_time, end_time=trade_end_time
            ):
                amount_dict[stock_id] = current.get_stock_amount(stock_id)

        order_list = trade_exchange.generate_order_for_target_amount_position(
            target_position=amount_dict,
            current_position=current.get_stock_amount_dict(),
            start_time=trade_start_time,
            end_time=trade_end_time,
        )
        # Execute sells before buys so freed cash funds new positions on the same trade step
        sells = [o for o in order_list if o.direction == Order.SELL]
        buys = [o for o in order_list if o.direction == Order.BUY]
        return sells + buys


# --------------------------------------------------------------------------- core WeightStrategyBase strategy
class AlphaPulseWeightStrategy(WeightStrategyBase):
    """Unified long-only strategy supporting TopK-Equal, TopK-InvVol, TopK-HRP, and TopK-MVO.

    Inherits directly from Qlib's `WeightStrategyBase` and enforces:
      - Exact `signal_date` -> `trade_date` -> `settlement_date` audit trail
      - Configurable `rebalance_period` & `rebalance_offset` (0..period-1)
      - Hard single-name & GICS sector caps with strict cash retention (never re-normalized over caps)
      - Pure Point-in-Time historical returns (`<= signal_date`) for volatility / HRP / MVO estimation
    """

    def __init__(
        self,
        *,
        signal,
        method: str = "topk_inv_vol",
        top_k: int = 12,
        rebalance_period: int = 5,
        rebalance_offset: int = 0,
        max_single_weight: float = 0.10,
        max_sector_weight: float = 0.30,
        target_exposure: float = 1.0,
        fill_from_next_rank: bool = False,
        vol_lookback: int = 60,
        cov_lookback: int = 120,
        risk_aversion: float = 12.0,
        rank_tilt: bool = True,
        signal_shift_days: int = 1,
        sector_map: dict[str, str] | None = None,
        close_matrix: pd.DataFrame | None = None,
        factor_matrix: pd.DataFrame | None = None,
        cost_buffer: float = 0.004,
        risk_degree: float = 1.0,
        **kwargs,
    ):
        order_gen = kwargs.pop(
            "order_generator_cls_or_obj",
            AlphaPulseOrderGenerator(
                cost_buffer=cost_buffer,
                use_trade_price_for_sizing=(signal_shift_days == 0),
                pit_close_matrix=close_matrix,
                pit_factor_matrix=factor_matrix,
            ),
        )
        super().__init__(
            signal=signal,
            order_generator_cls_or_obj=order_gen,
            risk_degree=risk_degree,
            **kwargs,
        )
        self.method = method
        self.top_k = int(top_k)
        self.rebalance_period = max(1, int(rebalance_period))
        self.rebalance_offset = int(rebalance_offset) % self.rebalance_period
        self.max_single_weight = float(max_single_weight)
        self.max_sector_weight = float(max_sector_weight)
        self.target_exposure = float(target_exposure)
        self.fill_from_next_rank = bool(fill_from_next_rank)
        self.vol_lookback = int(vol_lookback)
        self.cov_lookback = int(cov_lookback)
        self.risk_aversion = float(risk_aversion)
        self.rank_tilt = bool(rank_tilt)
        self.signal_shift_days = int(signal_shift_days)
        self.sector_map = dict(sector_map or {})
        self.close_matrix = close_matrix
        self.returns_matrix = (
            close_matrix.pct_change(fill_method=None) if close_matrix is not None and not close_matrix.empty else None
        )
        self.vol_matrix = (
            self.returns_matrix.rolling(self.vol_lookback, min_periods=20).std()
            if self.returns_matrix is not None
            else None
        )
        # Audit log recording every rebalance decision with exact 3-date lineage & constraint status
        self.rebalance_audit: list[dict[str, Any]] = []

    def _is_rebalance_step(self, trade_step: int) -> bool:
        return (trade_step - self.rebalance_offset) >= 0 and (trade_step - self.rebalance_offset) % self.rebalance_period == 0

    def _pit_returns_window(self, signal_dt: pd.Timestamp, tickers: list[str]) -> pd.DataFrame:
        if self.returns_matrix is None:
            return pd.DataFrame(columns=tickers)
        sub = self.returns_matrix.loc[:signal_dt, [t for t in tickers if t in self.returns_matrix.columns]]
        return sub.tail(self.cov_lookback)

    def _pit_vol_map(self, signal_dt: pd.Timestamp, tickers: list[str]) -> dict[str, float]:
        if self.vol_matrix is None:
            return {t: 0.02 for t in tickers}
        hist = self.vol_matrix.loc[:signal_dt]
        if hist.empty:
            return {t: 0.02 for t in tickers}
        row = hist.iloc[-1]
        out: dict[str, float] = {}
        for t in tickers:
            v = float(row.get(t, np.nan)) if t in row.index else np.nan
            out[t] = max(v, 0.008) if np.isfinite(v) and v > 0 else 0.02
        return out

    def _select_candidates(self, ranked: pd.Series) -> pd.Series:
        """Select Top-K stocks, optionally backfilling from next rank if a sector cap would saturate."""
        ranked = ranked.dropna().sort_values(ascending=False)
        if not self.fill_from_next_rank:
            return ranked.head(self.top_k)

        max_per_sec = max(1, int(np.ceil(self.max_sector_weight / max(self.max_single_weight, 1e-6))))
        chosen_idx: list[str] = []
        sec_counts: dict[str, int] = {}
        for tk in ranked.index:
            sec = self.sector_map.get(tk, "Unknown")
            if sec_counts.get(sec, 0) < max_per_sec:
                chosen_idx.append(tk)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            if len(chosen_idx) >= self.top_k:
                break
        return ranked.loc[chosen_idx]

    def _compute_raw_weights(self, selected: pd.Series, signal_dt: pd.Timestamp) -> dict[str, float]:
        tickers = list(selected.index)
        n = len(tickers)
        if n == 0:
            return {}

        if self.method == "topk_equal":
            return {t: 1.0 / n for t in tickers}

        if self.method == "topk_inv_vol":
            vol_map = self._pit_vol_map(signal_dt, tickers)
            iv = np.array([1.0 / vol_map[t] for t in tickers], dtype=np.float64)
            if self.rank_tilt and n > 1:
                rk = np.linspace(1.3, 0.7, n)
                raw = iv * rk
            else:
                raw = iv
            return {t: float(v) for t, v in zip(tickers, raw)}

        sub_ret = self._pit_returns_window(signal_dt, tickers)
        cov_1d = _shrinkage_cov(sub_ret.reindex(columns=tickers))
        cov_5d = cov_1d * 5.0
        scores = selected.to_numpy(dtype=np.float64)
        # Shift positive for relative tilt / MVO alpha strength
        pos_alpha = scores - np.min(scores) + max(float(np.std(scores)) * 0.25, 1e-4)

        if self.method == "topk_hrp":
            tilt = (pos_alpha / max(pos_alpha.mean(), 1e-9)).clip(0.3, 2.5) if self.rank_tilt else np.ones(n)
            w = _hrp_raw_weights(cov_5d, tilt)
            return {t: float(v) for t, v in zip(tickers, w)}

        if self.method == "topk_mvo":
            secs = [self.sector_map.get(t, "Unknown") for t in tickers]
            # Scale alpha vector gently if raw scores are near zero
            alpha_vec = np.maximum(scores, 0.0)
            if np.all(alpha_vec <= 1e-8):
                alpha_vec = pos_alpha * 1e-2
            w = _mvo_raw_weights(
                cov_5d=cov_5d,
                alpha_5d=alpha_vec,
                sectors=secs,
                max_single=self.max_single_weight,
                max_sector=self.max_sector_weight,
                target_exposure=self.target_exposure,
                risk_aversion=self.risk_aversion,
            )
            return {t: float(v) for t, v in zip(tickers, w)}

        raise ValueError(f"Unsupported portfolio method: {self.method}")

    def generate_target_weight_position(
        self,
        score: pd.Series,
        current: Position,
        trade_start_time: pd.Timestamp,
        trade_end_time: pd.Timestamp,
        signal_date: pd.Timestamp | None = None,
    ) -> dict[str, float]:
        sig_dt = pd.Timestamp(signal_date if signal_date is not None else trade_start_time).tz_localize(None).normalize()
        # Keep only stocks tradable on `trade_start_time` (never allocate weight to delisted/unlisted symbols)
        s = score.dropna()
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        tradable_idx = [
            tk
            for tk in s.index
            if self.trade_exchange.is_stock_tradable(stock_id=tk, start_time=trade_start_time, end_time=trade_end_time)
        ]
        if not tradable_idx:
            return {}

        selected = self._select_candidates(s.loc[tradable_idx])
        raw_w = self._compute_raw_weights(selected, sig_dt)
        proj = project_long_only_weights(
            raw_weights=raw_w,
            sector_map=self.sector_map,
            max_single_weight=self.max_single_weight,
            max_sector_weight=self.max_sector_weight,
            target_exposure=self.target_exposure,
        )
        self.rebalance_audit.append(
            {
                "signal_date": sig_dt.strftime("%Y-%m-%d"),
                "trade_date": pd.Timestamp(trade_start_time).strftime("%Y-%m-%d"),
                "settlement_date": pd.Timestamp(trade_end_time).strftime("%Y-%m-%d"),
                "holdings_count": len(proj.weights),
                "target_invested_weight": round(proj.invested_weight, 6),
                "target_cash_weight": round(proj.cash_weight, 6),
                "max_single_actual": round(max(proj.weights.values(), default=0.0), 6),
                "max_sector_actual": round(max(proj.sector_weights.values(), default=0.0), 6),
                "binding_single_cap": proj.binding_single_cap,
                "binding_sector_cap": proj.binding_sector_cap,
                "sector_weights": {k: round(v, 6) for k, v in sorted(proj.sector_weights.items())},
            }
        )
        return proj.weights

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if not self._is_rebalance_step(trade_step):
            return TradeDecisionWO([], self)

        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=self.signal_shift_days)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if pred_score is None or len(pred_score) == 0:
            return TradeDecisionWO([], self)

        current_temp = copy.deepcopy(self.trade_position)
        assert isinstance(current_temp, Position)

        target_weight_position = self.generate_target_weight_position(
            score=pred_score,
            current=current_temp,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
            signal_date=pred_start_time,
        )
        order_list = self.order_generator.generate_order_list_from_target_weight_position(
            current=current_temp,
            trade_exchange=self.trade_exchange,
            risk_degree=self.get_risk_degree(trade_step),
            target_weight_position=target_weight_position,
            pred_start_time=pred_start_time,
            pred_end_time=pred_end_time,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
        )
        return TradeDecisionWO(order_list, self)


# --------------------------------------------------------------------------- low-turnover rank-buffer strategy
class AlphaPulseRankBufferStrategy(AlphaPulseWeightStrategy):
    """Low-turnover Buy/Hold Rank-Buffer + Dropout strategy inheriting `AlphaPulseWeightStrategy`.

    Strict rules on each rebalance day `T` using strictly `T - signal_shift_days` (`T - 1`) close signal:
      1. Forced Exits: Any currently held stock no longer in the active tradable PIT universe
         is exited immediately (does NOT count toward `max_drop_per_rebalance`; zero zombie holdings).
      2. Hold Buffer Retention: Existing active holdings with `1-based rank <= hold_rank_buffer`
         are retained automatically.
      3. Voluntary Dropout Cap: Existing active holdings whose rank deteriorated beyond
         `hold_rank_buffer` are dropped worst-ranked first, capped at `max_drop_per_rebalance`
         per rebalance (when `hold_rank_buffer == top_k`, reduces to pure TopkDropout cap!).
      4. Buy Threshold Entry: Open slots (`top_k - len(retained)`) are filled ONLY by non-held
         candidates satisfying `1-based rank <= buy_rank_threshold`. If fewer qualify, slots stay
         unfilled and excess capital remains in cash.
      5. Hard Caps + No-Trade Weight Drift Band: Weights are computed with the identical base
         weighting (`topk_inv_vol` / `topk_equal`) and projected through `project_long_only_weights`
         (`max_single_weight`, `max_sector_weight`, strict cash retention). Retained holdings whose
         current PIT drifted weight is within `±weight_drift_band` of target AND strictly inside
         single/sector/exposure caps remain sticky (exact current shares -> zero micro-trades).
    """

    def __init__(
        self,
        *,
        hold_rank_buffer: int = 24,
        buy_rank_threshold: int = 12,
        max_drop_per_rebalance: int = 3,
        weight_drift_band: float = 0.025,
        base_weighting: str = "topk_inv_vol",
        **kwargs,
    ):
        self.hold_rank_buffer = max(1, int(hold_rank_buffer))
        self.buy_rank_threshold = max(1, int(buy_rank_threshold))
        self.max_drop_per_rebalance = max(1, int(max_drop_per_rebalance))
        self.weight_drift_band = max(0.0, float(weight_drift_band))
        self._sticky_holdings: set[str] = set()

        kwargs["method"] = base_weighting
        cost_buffer = kwargs.get("cost_buffer", 0.004)
        signal_shift_days = kwargs.get("signal_shift_days", 1)
        close_matrix = kwargs.get("close_matrix")
        factor_matrix = kwargs.get("factor_matrix")
        kwargs.setdefault(
            "order_generator_cls_or_obj",
            AlphaPulseOrderGenerator(
                cost_buffer=cost_buffer,
                use_trade_price_for_sizing=(signal_shift_days == 0),
                pit_close_matrix=close_matrix,
                pit_factor_matrix=factor_matrix,
                sticky_tickers_fn=lambda: self._sticky_holdings,
            ),
        )
        super().__init__(**kwargs)

    @staticmethod
    def _rank_series_deterministic(score: pd.Series) -> pd.Series:
        """Sort descending by score with ascending ticker tie-breaker for 100% deterministic ranks."""
        df = pd.DataFrame({"score": score.astype(float).values, "ticker": [str(t) for t in score.index]})
        df = df.sort_values(["score", "ticker"], ascending=[False, True], kind="mergesort")
        return pd.Series(df["score"].values, index=df["ticker"].values, dtype=np.float64)

    def _apply_weight_drift_band(
        self,
        proj_weights: dict[str, float],
        retained_set: set[str],
        current: Position,
    ) -> tuple[dict[str, float], set[str]]:
        """Keep retained holdings sticky if within drift band AND strictly inside all hard caps."""
        if self.weight_drift_band <= 0.0 or not retained_set:
            return dict(proj_weights), set()

        base_val = float(current.calculate_value())
        if not np.isfinite(base_val) or base_val <= 1e-6:
            return dict(proj_weights), set()

        adj_w: dict[str, float] = dict(proj_weights)
        sticky: set[str] = set()
        curr_w_map: dict[str, float] = {}

        for tk in proj_weights:
            if tk not in retained_set:
                continue
            amt = float(current.get_stock_amount(tk))
            px = float(current.get_stock_price(tk))
            cw = (amt * px) / base_val if (amt > 0 and px > 0) else 0.0
            curr_w_map[tk] = cw
            if (
                cw > 1e-6
                and abs(cw - proj_weights[tk]) <= self.weight_drift_band
                and cw <= self.max_single_weight - 1e-6
            ):
                adj_w[tk] = cw
                sticky.add(tk)

        if not sticky:
            return dict(proj_weights), set()

        # Hard-check sector caps: if any sector exceeds max_sector_weight, unstick overweight tickers in that sector
        sec_totals: dict[str, float] = {}
        for tk, w in adj_w.items():
            s = self.sector_map.get(tk, "Unknown")
            sec_totals[s] = sec_totals.get(s, 0.0) + w
        for s, stot in sec_totals.items():
            if stot > self.max_sector_weight + 1e-9:
                for tk in list(sticky):
                    if self.sector_map.get(tk, "Unknown") == s and adj_w[tk] > proj_weights[tk]:
                        adj_w[tk] = proj_weights[tk]
                        sticky.discard(tk)
                # Re-check sector sum; if still over (e.g., new buy + sticky), revert entire sector to projected weights
                rem_tot = sum(w for tk, w in adj_w.items() if self.sector_map.get(tk, "Unknown") == s)
                if rem_tot > self.max_sector_weight + 1e-9:
                    for tk in list(adj_w.keys()):
                        if self.sector_map.get(tk, "Unknown") == s:
                            adj_w[tk] = proj_weights[tk]
                            sticky.discard(tk)

        # Hard-check total exposure cap (never exceed target_exposure; leftover stays in cash)
        total_w = sum(adj_w.values())
        if total_w > self.target_exposure + 1e-9:
            # First revert any sticky names whose current drifted weight is larger than projected weight
            for tk in sorted(sticky, key=lambda x: adj_w[x] - proj_weights[x], reverse=True):
                if total_w <= self.target_exposure + 1e-9:
                    break
                if adj_w[tk] > proj_weights[tk]:
                    total_w -= adj_w[tk] - proj_weights[tk]
                    adj_w[tk] = proj_weights[tk]
                    sticky.discard(tk)
            # If still above target_exposure, scale down only non-sticky buys (or all if needed)
            if total_w > self.target_exposure + 1e-9:
                non_sticky = [tk for tk in adj_w if tk not in sticky]
                ns_sum = sum(adj_w[tk] for tk in non_sticky)
                sticky_sum = sum(adj_w[tk] for tk in sticky)
                avail_ns = max(0.0, self.target_exposure - sticky_sum)
                if ns_sum > 1e-12 and avail_ns >= 0.0:
                    ratio = min(1.0, avail_ns / ns_sum)
                    for tk in non_sticky:
                        adj_w[tk] *= ratio
                else:
                    adj_w = dict(proj_weights)
                    sticky.clear()

        return adj_w, sticky

    def generate_target_weight_position(
        self,
        score: pd.Series,
        current: Position,
        trade_start_time: pd.Timestamp,
        trade_end_time: pd.Timestamp,
        signal_date: pd.Timestamp | None = None,
    ) -> dict[str, float]:
        self._sticky_holdings = set()
        sig_dt = pd.Timestamp(signal_date if signal_date is not None else trade_start_time).tz_localize(None).normalize()
        s = score.dropna()
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]

        tradable_idx = [
            tk
            for tk in s.index
            if self.trade_exchange.is_stock_tradable(stock_id=tk, start_time=trade_start_time, end_time=trade_end_time)
        ]
        if not tradable_idx:
            return {}

        ranked = self._rank_series_deterministic(s.loc[tradable_idx])
        rank_map = {tk: idx + 1 for idx, tk in enumerate(ranked.index)}

        # Inspect active holdings as of T-1 close
        current_held = [
            str(tk)
            for tk in current.get_stock_list()
            if float(current.get_stock_amount(tk)) > 1e-9
        ]
        forced_exits = [tk for tk in current_held if tk not in rank_map]
        active_held = [tk for tk in current_held if tk in rank_map]

        # Partition active holdings by hold_rank_buffer
        in_buffer = sorted([tk for tk in active_held if rank_map[tk] <= self.hold_rank_buffer], key=lambda x: rank_map[x])
        out_buffer = sorted([tk for tk in active_held if rank_map[tk] > self.hold_rank_buffer], key=lambda x: rank_map[x], reverse=True)

        # Voluntary drops: worst-ranked holdings outside hold_rank_buffer, capped at max_drop_per_rebalance
        voluntary_drops = out_buffer[: self.max_drop_per_rebalance]
        kept_overflow = out_buffer[self.max_drop_per_rebalance :]
        retained = in_buffer + sorted(kept_overflow, key=lambda x: rank_map[x])
        if len(retained) > self.top_k:
            # Trim worst-ranked excess if portfolio ever exceeded top_k
            retained = sorted(retained, key=lambda x: rank_map[x])[: self.top_k]

        retained_set = set(retained)
        open_slots = max(0, self.top_k - len(retained))

        # Fill open slots ONLY with non-held candidates satisfying rank <= buy_rank_threshold
        bought: list[str] = []
        if open_slots > 0:
            max_per_sec = max(1, int(np.ceil(self.max_sector_weight / max(self.max_single_weight, 1e-6))))
            sec_counts: dict[str, int] = {}
            for tk in retained:
                sec = self.sector_map.get(tk, "Unknown")
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

            for tk in ranked.index:
                if len(bought) >= open_slots:
                    break
                if rank_map[tk] > self.buy_rank_threshold:
                    break
                if tk in retained_set:
                    continue
                if self.fill_from_next_rank:
                    sec = self.sector_map.get(tk, "Unknown")
                    if sec_counts.get(sec, 0) >= max_per_sec:
                        continue
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                bought.append(tk)

        chosen = sorted(retained + bought, key=lambda x: rank_map[x])
        if not chosen:
            return {}

        selected = ranked.loc[chosen]
        raw_w = self._compute_raw_weights(selected, sig_dt)
        proj = project_long_only_weights(
            raw_weights=raw_w,
            sector_map=self.sector_map,
            max_single_weight=self.max_single_weight,
            max_sector_weight=self.max_sector_weight,
            target_exposure=self.target_exposure,
        )

        final_weights, sticky_set = self._apply_weight_drift_band(proj.weights, retained_set, current)
        self._sticky_holdings = sticky_set

        invested_w = float(sum(final_weights.values()))
        cash_w = max(0.0, 1.0 - invested_w)
        sec_w: dict[str, float] = {}
        for tk, w in final_weights.items():
            sec = self.sector_map.get(tk, "Unknown")
            sec_w[sec] = sec_w.get(sec, 0.0) + w

        self.rebalance_audit.append(
            {
                "signal_date": sig_dt.strftime("%Y-%m-%d"),
                "trade_date": pd.Timestamp(trade_start_time).strftime("%Y-%m-%d"),
                "settlement_date": pd.Timestamp(trade_end_time).strftime("%Y-%m-%d"),
                "holdings_count": len(final_weights),
                "retained_count": len(retained),
                "sticky_no_trade_count": len(sticky_set),
                "bought_count": len(bought),
                "voluntary_sold_count": len(voluntary_drops),
                "forced_exit_count": len(forced_exits),
                "target_invested_weight": round(invested_w, 6),
                "target_cash_weight": round(cash_w, 6),
                "max_single_actual": round(max(final_weights.values(), default=0.0), 6),
                "max_sector_actual": round(max(sec_w.values(), default=0.0), 6),
                "binding_single_cap": proj.binding_single_cap,
                "binding_sector_cap": proj.binding_sector_cap,
                "sector_weights": {k: round(v, 6) for k, v in sorted(sec_w.items())},
            }
        )
        return final_weights


# --------------------------------------------------------------------------- passive benchmarks inside Qlib
class EqualWeightUniverseStrategy(AlphaPulseWeightStrategy):
    """Equal-weight all active PIT universe equities with periodic rebalancing inside Qlib."""

    def __init__(self, *, universe_tickers: list[str], members_fn=None, **kwargs):
        kwargs.setdefault("method", "topk_equal")
        kwargs["top_k"] = len(universe_tickers)
        super().__init__(**kwargs)
        self.universe_tickers = sorted(set(universe_tickers))
        self.members_fn = members_fn

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if not self._is_rebalance_step(trade_step):
            return TradeDecisionWO([], self)

        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=self.signal_shift_days)
        cands = self.members_fn(pred_start_time) if self.members_fn is not None else self.universe_tickers
        active = [
            tk
            for tk in cands
            if self.trade_exchange.is_stock_tradable(stock_id=tk, start_time=trade_start_time, end_time=trade_end_time)
        ]
        if not active:
            return TradeDecisionWO([], self)

        dummy_score = pd.Series(1.0, index=active, dtype=np.float64)
        current_temp = copy.deepcopy(self.trade_position)
        assert isinstance(current_temp, Position)

        target_weight_position = self.generate_target_weight_position(
            score=dummy_score,
            current=current_temp,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
            signal_date=pred_start_time,
        )
        order_list = self.order_generator.generate_order_list_from_target_weight_position(
            current=current_temp,
            trade_exchange=self.trade_exchange,
            risk_degree=self.get_risk_degree(trade_step),
            target_weight_position=target_weight_position,
            pred_start_time=pred_start_time,
            pred_end_time=pred_end_time,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
        )
        return TradeDecisionWO(order_list, self)


class SPYBuyHoldStrategy(AlphaPulseWeightStrategy):
    """Buy-and-hold SPY benchmark executed inside Qlib Exchange on the first rebalance step."""

    def __init__(self, *, benchmark_ticker: str = "SPY", **kwargs):
        kwargs["method"] = "topk_equal"
        kwargs["top_k"] = 1
        kwargs["max_single_weight"] = 1.0
        kwargs["max_sector_weight"] = 1.0
        super().__init__(**kwargs)
        self.benchmark_ticker = benchmark_ticker.upper()
        self._entered = False

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if self._entered or trade_step < self.rebalance_offset:
            return TradeDecisionWO([], self)

        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=self.signal_shift_days)
        if not self.trade_exchange.is_stock_tradable(
            stock_id=self.benchmark_ticker, start_time=trade_start_time, end_time=trade_end_time
        ):
            return TradeDecisionWO([], self)

        self._entered = True
        current_temp = copy.deepcopy(self.trade_position)
        assert isinstance(current_temp, Position)
        target_weight_position = {self.benchmark_ticker: self.target_exposure}
        self.rebalance_audit.append(
            {
                "signal_date": pd.Timestamp(pred_start_time).strftime("%Y-%m-%d"),
                "trade_date": pd.Timestamp(trade_start_time).strftime("%Y-%m-%d"),
                "settlement_date": pd.Timestamp(trade_end_time).strftime("%Y-%m-%d"),
                "holdings_count": 1,
                "target_invested_weight": self.target_exposure,
                "target_cash_weight": round(max(0.0, 1.0 - self.target_exposure), 6),
                "max_single_actual": self.target_exposure,
                "max_sector_actual": self.target_exposure,
                "binding_single_cap": False,
                "binding_sector_cap": False,
                "sector_weights": {"Benchmark": self.target_exposure},
            }
        )
        order_list = self.order_generator.generate_order_list_from_target_weight_position(
            current=current_temp,
            trade_exchange=self.trade_exchange,
            risk_degree=self.get_risk_degree(trade_step),
            target_weight_position=target_weight_position,
            pred_start_time=pred_start_time,
            pred_end_time=pred_end_time,
            trade_start_time=trade_start_time,
            trade_end_time=trade_end_time,
        )
        return TradeDecisionWO(order_list, self)


# --------------------------------------------------------------------------- Qlib native TopkDropout wrapper
class AlphaPulseTopkDropoutStrategy(TopkDropoutStrategy):
    """Thin subclass of Qlib's native `TopkDropoutStrategy` adding configurable rebalance period & audit trail."""

    def __init__(
        self,
        *,
        rebalance_period: int = 5,
        rebalance_offset: int = 0,
        sector_map: dict[str, str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rebalance_period = max(1, int(rebalance_period))
        self.rebalance_offset = int(rebalance_offset) % self.rebalance_period
        self.sector_map = dict(sector_map or {})
        self.rebalance_audit: list[dict[str, Any]] = []

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if (trade_step - self.rebalance_offset) < 0 or (trade_step - self.rebalance_offset) % self.rebalance_period != 0:
            return TradeDecisionWO([], self)
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, _ = self.trade_calendar.get_step_time(trade_step, shift=1)
        decision = super().generate_trade_decision(execute_result=execute_result)
        self.rebalance_audit.append(
            {
                "signal_date": pd.Timestamp(pred_start_time).strftime("%Y-%m-%d"),
                "trade_date": pd.Timestamp(trade_start_time).strftime("%Y-%m-%d"),
                "settlement_date": pd.Timestamp(trade_end_time).strftime("%Y-%m-%d"),
                "holdings_count": self.topk,
                "orders_submitted": len(decision.get_decision()) if hasattr(decision, "get_decision") else 0,
            }
        )
        return decision
