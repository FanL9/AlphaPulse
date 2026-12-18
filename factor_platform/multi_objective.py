"""Pareto Multi-Objective Non-Dominated Optimization (NSGA-II Crowding + Hypervolume).

Avoids arbitrary hand-picked composite weights across conflicting quantitative objectives
(e.g., Top-K Long Alpha vs Downside Tail Avoidance vs Low-Turnover Net Sharpe vs Pool Synergy).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from factor_platform import config as C


def extract_objective_matrix(candidates: list[dict[str, Any]], objectives: list[str] | tuple[str, ...]) -> np.ndarray:
    """Extract `(N, M)` float64 objective matrix (all higher-is-better)."""
    if not candidates:
        return np.empty((0, len(objectives)), dtype=np.float64)
    mat = np.zeros((len(candidates), len(objectives)), dtype=np.float64)
    for i, c in enumerate(candidates):
        ov = c.get("objective_vector") or c
        for j, obj in enumerate(objectives):
            val = ov.get(obj, ov.get(obj.lower(), 0.0))
            mat[i, j] = float(val) if val is not None and np.isfinite(val) else -1e6
    return mat


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True iff vector `a` Pareto-dominates `b` (all >= and at least one >)."""
    return bool(np.all(a >= b) and np.any(a > b))


def fast_non_dominated_sort(obj_mat: np.ndarray) -> list[list[int]]:
    """NSGA-II fast non-dominated sorting returning list of fronts (Front 0 = Pareto-optimal)."""
    n = len(obj_mat)
    if n == 0:
        return []
    domination_count = np.zeros(n, dtype=int)
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            if dominates(obj_mat[p], obj_mat[q]):
                dominated_sets[p].append(q)
                domination_count[q] += 1
            elif dominates(obj_mat[q], obj_mat[p]):
                dominated_sets[q].append(p)
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return [f for f in fronts if f]


def crowding_distance(obj_mat: np.ndarray, front: list[int]) -> dict[int, float]:
    """NSGA-II crowding distance within a Pareto front (boundary specialists get +inf)."""
    k = len(front)
    if k == 0:
        return {}
    if k <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    m = obj_mat.shape[1]
    for j in range(m):
        order = sorted(front, key=lambda idx: obj_mat[idx, j])
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(obj_mat[order[-1], j] - obj_mat[order[0], j])
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            if math.isfinite(dist[order[pos]]):
                dist[order[pos]] += float(obj_mat[order[pos + 1], j] - obj_mat[order[pos - 1], j]) / span
    return dist


def compute_hypervolume(
    obj_mat: np.ndarray,
    ref_point: np.ndarray | None = None,
    upper_point: np.ndarray | None = None,
    n_samples: int = 4096,
    seed: int = C.SEED,
) -> float:
    """Deterministic hypervolume indicator of a front in normalized `[0, 1]^M` space.

    Uses exact 1D/2D formula when M <= 2, and deterministic Sobol/RNG Monte-Carlo integration
    in `[0, 1]^M` for M >= 3 so hypervolume reward ΔHV is fast, monotonic, and reproducible.
    """
    if len(obj_mat) == 0:
        return 0.0
    m = obj_mat.shape[1]
    # Filter to non-dominated front
    fronts = fast_non_dominated_sort(obj_mat)
    if not fronts:
        return 0.0
    f0 = obj_mat[fronts[0]]

    # Normalize into [0, 1]^M relative to a strictly dominated nadir reference floor
    # so 4D+ hypervolume is always strictly positive and monotonic on non-trivial fronts.
    if ref_point is None:
        min_v = np.min(f0, axis=0)
        ref = np.minimum(0.0, min_v) - 0.10 * np.maximum(np.abs(min_v), 1.0)
    else:
        ref = np.asarray(ref_point, dtype=np.float64)
    if upper_point is None:
        up = np.maximum(np.max(f0, axis=0), ref + 1.0)
    else:
        up = np.maximum(np.asarray(upper_point, dtype=np.float64), ref + 1e-6)

    norm = np.clip((f0 - ref[None, :]) / (up - ref)[None, :], 0.0, 1.0)
    valid = np.all(norm > 0.0, axis=1)
    if not valid.any():
        return 0.0
    norm = norm[valid]

    if m == 1:
        return float(np.max(norm[:, 0]))
    if m == 2:
        order = np.argsort(-norm[:, 0])
        pts = norm[order]
        hv = 0.0
        max_y = 0.0
        for x, y in pts:
            if y > max_y:
                hv += float(x) * float(y - max_y)
                max_y = float(y)
        return float(hv)

    rng = np.random.default_rng(seed)
    samples = rng.random((n_samples, m))
    # Point s is dominated if there exists p in norm with all(p >= s)
    dominated = np.zeros(n_samples, dtype=bool)
    for p in norm:
        dominated |= np.all(samples <= p[None, :], axis=1)
    return float(dominated.mean())


def rank_candidates_pareto(
    candidates: list[dict[str, Any]],
    objectives: list[str] | tuple[str, ...] = C.DEFAULT_PARETO_OBJECTIVES,
) -> list[dict[str, Any]]:
    """Annotate candidates in-place with `pareto_rank` and `crowding_distance`, sorted best-first."""
    if not candidates:
        return []
    mat = extract_objective_matrix(candidates, objectives)
    fronts = fast_non_dominated_sort(mat)
    annotated = [dict(c) for c in candidates]
    for rank_idx, front in enumerate(fronts):
        cd = crowding_distance(mat, front)
        for i in front:
            annotated[i]["pareto_rank"] = int(rank_idx)
            dist_val = cd[i]
            annotated[i]["crowding_distance"] = 9999.0 if not math.isfinite(dist_val) else round(float(dist_val), 5)

    annotated.sort(key=lambda c: (c["pareto_rank"], -c["crowding_distance"]))
    return annotated


def select_pareto_subset(
    candidates: list[dict[str, Any]],
    objectives: list[str] | tuple[str, ...] = C.DEFAULT_PARETO_OBJECTIVES,
    max_k: int = 8,
) -> list[dict[str, Any]]:
    """Select up to `max_k` diverse, high-utility factors from Pareto Front 0 (then Front 1 if needed).

    Balances:
    1. Knee point(s): closest normalized L2 distance to utopia point `(1, 1, ..., 1)`.
    2. Extreme specialists: top performer on each individual objective (e.g., best Top-K alpha,
       best downside avoidance, best net Sharpe, best pool synergy).
    3. Remaining slots filled by highest crowding distance for maximum trade-off diversity.
    """
    ranked = rank_candidates_pareto(candidates, objectives)
    if len(ranked) <= max_k:
        return ranked

    mat = extract_objective_matrix(ranked, objectives)
    lo = mat.min(axis=0)
    hi = mat.max(axis=0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    norm = (mat - lo) / span

    picked_idx: list[int] = []
    front0 = [i for i, c in enumerate(ranked) if c["pareto_rank"] == 0]
    pool_order = front0 if len(front0) >= max_k else list(range(len(ranked)))

    # 1. Pick knee point(s) closest to utopia (1,...,1) within Front 0
    if front0:
        utopia_dist = {i: float(np.linalg.norm(1.0 - norm[i])) for i in front0}
        best_knee = min(front0, key=lambda i: utopia_dist[i])
        picked_idx.append(best_knee)

    # 2. Pick top specialist for each objective within Front 0
    for j in range(len(objectives)):
        if len(picked_idx) >= max_k:
            break
        best_j = max(pool_order, key=lambda i: (0 if i in picked_idx else 1, norm[i, j]))
        if best_j not in picked_idx:
            picked_idx.append(best_j)

    # 3. Fill remaining slots by (pareto_rank asc, crowding_distance desc, utopia_dist asc)
    for i in range(len(ranked)):
        if len(picked_idx) >= max_k:
            break
        if i not in picked_idx:
            picked_idx.append(i)

    return [ranked[i] for i in picked_idx[:max_k]]
