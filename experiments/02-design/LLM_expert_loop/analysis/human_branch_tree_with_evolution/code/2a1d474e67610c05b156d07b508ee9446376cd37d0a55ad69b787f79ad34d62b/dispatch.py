# DISPATCH_STRATEGY: Use presolve LP inventory values as marginal opportunity
# costs for consuming real inventory. At period t, scaled opportunity cost is
# alpha * inventory_value[k, i], where alpha = (value_horizon - t) / value_horizon.
# For the current order, build a bounded candidate set of real facilities using
# per-item top alternatives and single-facility savings, then enumerate real-
# facility subsets of size at most the number of items, with optional fallback,
# to jointly optimize item assignment costs and per-order box fees.

from itertools import combinations
import numpy as np


def _extract_artifact(artifact, K, I, T):
    """Return (inventory_value, value_horizon) from the artifact, safely."""
    inv = np.zeros((K, I), dtype=float)
    value_horizon = max(0, int(T) - 1)

    data = artifact_data(artifact, default=None)
    if isinstance(data, dict):
        arr = data.get("inventory_value")
        if arr is not None:
            try:
                arr = np.asarray(arr, dtype=float)
                if arr.shape == (K, I) and np.all(np.isfinite(arr)):
                    inv = np.clip(arr, 0.0, None)
                else:
                    inv = np.zeros((K, I), dtype=float)
            except Exception:
                inv = np.zeros((K, I), dtype=float)

        try:
            vh = int(data.get("value_horizon", value_horizon))
            if vh >= 0:
                value_horizon = vh
        except Exception:
            pass

    inv[0, :] = 0.0
    return inv, value_horizon


def _base_cost(items, j, c, b):
    """Fallback-only cost for this order."""
    return sum(float(c[0, i, j]) for i in items) + float(b[0, j])


def _pick_max_candidates(K, m):
    """Bound the real-facility candidate pool size by order size."""
    if K <= 1:
        return 0
    if m <= 4:
        return min(K - 1, 18)
    if m <= 6:
        return min(K - 1, 16)
    return min(K - 1, 14)


def _select_candidates(items, j, S, c, b, inv, alpha, max_candidates):
    """Select promising real facilities for exact subset enumeration."""
    K = S.shape[0]
    if K <= 1 or max_candidates <= 0:
        return []

    N = min(K - 1, max_candidates)
    base = _base_cost(items, j, c, b)

    # Top two real facilities per item by effective item cost.
    top_lists = {}
    for i in items:
        cands = []
        for k in range(1, K):
            if S[k, i] > 0.5:
                ek = float(c[k, i, j]) + alpha * float(inv[k, i])
                cands.append((ek, k))
        cands.sort(key=lambda x: (x[0], x[1]))
        top_lists[i] = cands[:2]

    priority_rank = {}
    member_set = set()
    for i in items:
        for rank, (_, k) in enumerate(top_lists[i]):
            member_set.add(k)
            prev_rank = priority_rank.get(k, 999)
            if rank < prev_rank:
                priority_rank[k] = rank

    scored = {}
    for k in range(1, K):
        if not any(S[k, i] > 0.5 for i in items):
            continue

        total_single = 0.0
        can_single = True
        total_both = 0.0
        used_both = False
        pos_saving = 0.0
        avail_count = 0

        for i in items:
            e0 = float(c[0, i, j])
            if S[k, i] > 0.5:
                avail_count += 1
                ek = float(c[k, i, j]) + alpha * float(inv[k, i])
                total_single += ek

                saving = e0 - ek
                if saving > 1e-12:
                    pos_saving += saving
                    used_both = True
                    total_both += ek
                else:
                    total_both += e0
            else:
                can_single = False
                total_single += e0
                total_both += e0

        best_cost = base

        if can_single:
            cost_k = total_single + float(b[k, j])
            if cost_k < best_cost - 1e-12:
                best_cost = cost_k

        if used_both:
            cost_both = total_both + float(b[0, j]) + float(b[k, j])
            if cost_both < best_cost - 1e-12:
                best_cost = cost_both

        score = base - best_cost
        if score > 1e-12:
            member_set.add(k)

        rank = priority_rank.get(k, 999)
        scored[k] = (score, pos_saving, avail_count, rank)

    if not member_set:
        return []

    order = []
    for k in member_set:
        score, pos_saving, avail_count, rank = scored.get(k, (0.0, 0.0, 0, 999))
        order.append((rank == 999, rank, -score, -pos_saving, -avail_count, k))
    order.sort()

    return [item[-1] for item in order[:N]]


def _evaluate_set(real_ids, use_fallback, items, j, S, c, b, inv, alpha):
    """Evaluate an exact assignment with the given opened facilities."""
    total = 0.0
    assignment = {}
    opened = list(real_ids)
    if use_fallback:
        opened.append(0)

    for i in items:
        best_k = -1
        best_cost = float("inf")

        for k in opened:
            if k == 0 or S[k, i] > 0.5:
                cost = float(c[k, i, j])
                if k != 0:
                    cost += alpha * float(inv[k, i])

                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_k = k
                elif abs(cost - best_cost) <= 1e-12 and best_k == 0 and k != 0:
                    best_k = k

        if best_k < 0:
            return float("inf"), None

        assignment[i] = int(best_k)
        total += best_cost

    for k in opened:
        total += float(b[k, j])

    return total, assignment


def dispatch(q, j, S, rng, artifact, t, T):
    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)
    S_arr = np.asarray(S, dtype=float)

    K, I = S_arr.shape
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    inv, value_horizon = _extract_artifact(artifact, K, I, T)

    if value_horizon > 0:
        alpha = max(0.0, float(value_horizon - t)) / float(value_horizon)
    else:
        alpha = 0.0

    m = len(items)
    max_candidates = _pick_max_candidates(K, m)
    real_candidates = _select_candidates(
        items, j, S_arr, c, b, inv, alpha, max_candidates
    )

    best_total = float("inf")
    best_assignment = None
    N = len(real_candidates)

    # An optimal assignment opens at most one real facility per ordered item.
    max_real_open = min(N, m)

    for r in range(0, max_real_open + 1):
        for combo in combinations(range(N), r):
            real_ids = [real_candidates[idx] for idx in combo]

            # Option 1: no fallback facility is used.
            if r > 0:
                total, assignment = _evaluate_set(
                    real_ids, False, items, j, S_arr, c, b, inv, alpha
                )
                if total < best_total - 1e-12:
                    best_total = total
                    best_assignment = assignment

            # Option 2: fallback facility 0 may be used.
            if r <= m - 1:
                total, assignment = _evaluate_set(
                    real_ids, True, items, j, S_arr, c, b, inv, alpha
                )
                if total < best_total - 1e-12:
                    best_total = total
                    best_assignment = assignment

    if best_assignment is None:
        best_assignment = {i: 0 for i in items}

    return best_assignment