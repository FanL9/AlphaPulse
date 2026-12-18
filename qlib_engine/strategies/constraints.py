"""Hard portfolio weight constraint projection (long-only, single-name cap, GICS sector cap).

CRITICAL INVARIANT (User Specification):
  When single-stock (`max_single_weight`) and GICS sector (`max_sector_weight`) caps
  cannot accommodate full 100% deployment across the selected candidates, **remaining weight
  MUST stay in cash (`sum(weights) < target_exposure`)**. Re-normalizing capped weights back
  to 100% is strictly forbidden because it would violate the single-name or sector cap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeightConstraintResult:
    weights: dict[str, float]
    invested_weight: float
    cash_weight: float
    sector_weights: dict[str, float]
    binding_single_cap: bool
    binding_sector_cap: bool


def project_long_only_weights(
    raw_weights: dict[str, float],
    sector_map: dict[str, str],
    max_single_weight: float = 0.10,
    max_sector_weight: float = 0.30,
    target_exposure: float = 1.0,
    tol: float = 1e-9,
) -> WeightConstraintResult:
    """Water-filling projection onto long-only single-stock and sector caps without ever violating bounds.

    Algorithm:
      1. Clip negative/non-finite weights to 0.
      2. Compute the maximum feasible budget under the given stocks' caps:
         `feasible_max = sum_s min(max_sector_weight, count_s * max_single_weight)`.
         The effective target exposure is `min(target_exposure, feasible_max)`.
      3. Scale initial weights toward `effective_target`, then iteratively clamp single-name
         and sector caps and redistribute excess ONLY to stocks with strictly positive remaining
         headroom under BOTH single-name and sector caps.
      4. Stop immediately when no stock has headroom left -> leftover weight remains as **cash**.
      5. Final strict assertion guarantees 0 violations (never re-normalizes over caps).
    """
    if max_single_weight <= 0 or max_sector_weight <= 0 or target_exposure < 0:
        raise ValueError("Weight caps must be > 0 and target_exposure >= 0.")

    tickers = [t for t, v in raw_weights.items() if np.isfinite(v) and v > 0.0]
    if not tickers or target_exposure <= tol:
        return WeightConstraintResult(
            weights={},
            invested_weight=0.0,
            cash_weight=1.0,
            sector_weights={},
            binding_single_cap=False,
            binding_sector_cap=False,
        )

    w = np.array([float(raw_weights[t]) for t in tickers], dtype=np.float64)
    sectors = np.array([sector_map.get(t, "Unknown") for t in tickers], dtype=object)
    uniq_sectors = np.unique(sectors)

    # Upper bound achievable across these specific tickers without violating any cap
    feasible_max = 0.0
    for s in uniq_sectors:
        cnt = int(np.sum(sectors == s))
        feasible_max += min(max_sector_weight, cnt * max_single_weight)
    eff_target = min(float(target_exposure), feasible_max)

    # Initial proportional scaling
    w = w / w.sum() * eff_target

    for _ in range(100):
        # Step A: enforce single-name cap
        w = np.minimum(w, max_single_weight)

        # Step B: enforce sector cap proportionally inside each breaching sector
        for s in uniq_sectors:
            m = sectors == s
            s_sum = float(w[m].sum())
            if s_sum > max_sector_weight + tol:
                w[m] *= max_sector_weight / s_sum

        cur = float(w.sum())
        deficit = eff_target - cur
        if deficit <= 1e-10:
            break

        # Step C: compute exact remaining headroom per stock
        single_room = np.maximum(0.0, max_single_weight - w)
        sector_room = np.zeros_like(w)
        for s in uniq_sectors:
            m = sectors == s
            rem = max(0.0, max_sector_weight - float(w[m].sum()))
            sector_room[m] = rem

        # Eligible stocks must have positive headroom in BOTH single and sector constraints
        room = np.minimum(single_room, sector_room)
        eligible = room > 1e-11
        if not np.any(eligible):
            # All stocks hit either single cap or sector cap -> retain remaining exposure as cash
            break

        # Allocate proportionally to current weight (tie-broken uniformly), clamped by headroom
        basis = np.where(w[eligible] > 0, w[eligible], 1.0)
        share = basis / basis.sum()
        # Distribute cautiously per-sector so we do not overshoot sector_room in one pass
        proposed = np.zeros_like(w)
        proposed[eligible] = deficit * share
        # Clamp per stock by single_room
        proposed = np.minimum(proposed, single_room)
        # Clamp per sector by sector_room
        for s in uniq_sectors:
            m = sectors == s
            p_sum = float(proposed[m].sum())
            s_rem = max(0.0, max_sector_weight - float(w[m].sum()))
            if p_sum > s_rem and p_sum > 0:
                proposed[m] *= s_rem / p_sum

        added = float(proposed.sum())
        if added <= 1e-12:
            break
        w += proposed

    # Final defensive clamp (no re-normalization!)
    w = np.clip(w, 0.0, max_single_weight)
    for s in uniq_sectors:
        m = sectors == s
        s_sum = float(w[m].sum())
        if s_sum > max_sector_weight:
            w[m] *= max_sector_weight / s_sum

    weights_dict = {t: float(val) for t, val in zip(tickers, w) if val > 1e-10}
    sector_weights: dict[str, float] = {}
    for t, val in weights_dict.items():
        sec = sector_map.get(t, "Unknown")
        sector_weights[sec] = sector_weights.get(sec, 0.0) + val

    invested = float(sum(weights_dict.values()))
    cash = max(0.0, 1.0 - invested)

    assert_weight_constraints(
        weights_dict,
        sector_map=sector_map,
        max_single_weight=max_single_weight,
        max_sector_weight=max_sector_weight,
        max_total_weight=target_exposure,
    )

    return WeightConstraintResult(
        weights=weights_dict,
        invested_weight=invested,
        cash_weight=cash,
        sector_weights=sector_weights,
        binding_single_cap=any(v >= max_single_weight - 1e-6 for v in weights_dict.values()),
        binding_sector_cap=any(v >= max_sector_weight - 1e-6 for v in sector_weights.values()),
    )


def assert_weight_constraints(
    weights: dict[str, float],
    sector_map: dict[str, str],
    max_single_weight: float,
    max_sector_weight: float,
    max_total_weight: float = 1.0,
    tol: float = 1e-6,
) -> None:
    """Strictly verify long-only, single-name, sector, and total exposure constraints."""
    total = 0.0
    sec_totals: dict[str, float] = {}
    for tk, val in weights.items():
        if not np.isfinite(val):
            raise AssertionError(f"Non-finite weight for {tk}: {val}")
        if val < -tol:
            raise AssertionError(f"Negative weight violated long-only for {tk}: {val}")
        if val > max_single_weight + tol:
            raise AssertionError(f"Single-stock cap violated for {tk}: {val:.6f} > {max_single_weight:.6f}")
        total += val
        sec = sector_map.get(tk, "Unknown")
        sec_totals[sec] = sec_totals.get(sec, 0.0) + val

    for sec, sval in sec_totals.items():
        if sval > max_sector_weight + tol:
            raise AssertionError(f"Sector cap violated for {sec}: {sval:.6f} > {max_sector_weight:.6f}")

    if total > max_total_weight + tol:
        raise AssertionError(f"Total exposure violated: {total:.6f} > {max_total_weight:.6f}")
