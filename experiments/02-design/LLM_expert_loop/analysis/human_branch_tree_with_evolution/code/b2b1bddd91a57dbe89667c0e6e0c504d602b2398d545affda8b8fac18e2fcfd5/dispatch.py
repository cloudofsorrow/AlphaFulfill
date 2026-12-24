# DISPATCH_STRATEGY:
#
# Decode the presolve artifact into per-unit scarcity penalties for every real
# facility/item:
#   penalty[k,i] = penalty_cap[k,i] * clipped(0, 1 - S[k,i] / (reference_rate[k,i] * remaining_periods))
#
# Then choose an order-level assignment that minimizes:
#   sum_i (c[k,i,j] + penalty[k,i]) + sum_{k used} b[k,j]
#
# The assignment is order-level: exact dynamic programming is used for small
# orders/facility sets, otherwise greedy marginal assignment with local search.
# Artifact scarcity penalties are the primary real-inventory guidance signal.
import numpy as np


def _get_penalties(inst, S, t, T, artifact):
    K = int(inst.n_facilities)
    I = int(S.shape[1])
    penalties = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return penalties

    curve = data.get("scarcity_curve")
    if curve is None:
        return penalties

    try:
        arr = np.asarray(curve, dtype=np.float64)
    except (TypeError, ValueError):
        return penalties

    if arr.ndim != 3 or arr.shape[0] < 2:
        return penalties
    if arr.shape[1] != max(0, K - 1) or arr.shape[2] != I:
        return penalties

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    remaining_periods = max(1.0, float(int(T) - int(t)))
    stock = np.asarray(S, dtype=np.float64)
    rate = arr[0]
    cap = arr[1]

    for k in range(1, K):
        r = k - 1
        for i in range(I):
            rr = float(rate[r, i])
            cc = float(cap[r, i])
            if rr > 1e-9 and cc > 0.0:
                threshold = rr * remaining_periods
                if threshold > 1e-9:
                    ratio = float(stock[k, i]) / threshold
                    penalty = cc * min(1.0, max(0.0, 1.0 - ratio))
                else:
                    penalty = 0.0
                penalties[k, i] = penalty

    return penalties


def _order_cost(inst, assignment, j, penalties):
    used = set()
    total = 0.0
    for i, k in assignment.items():
        total += float(inst.c[k, i, j]) + float(penalties[k, i])
        used.add(k)
    for k in used:
        total += float(inst.b[k, j])
    return total


def _greedy_assignment(inst, items, j, penalties, item_order, feasible):
    K = int(inst.n_facilities)
    used = set()
    assign = {}

    for i in item_order:
        best_k = 0
        best_val = float("inf")

        for k in range(K):
            if k > 0 and not feasible[k, i]:
                continue

            val = float(inst.c[k, i, j]) + float(penalties[k, i])
            if k not in used:
                val += float(inst.b[k, j])

            if val < best_val - 1e-12 or (
                val <= best_val + 1e-12 and k != 0 and best_k == 0
            ):
                best_val = val
                best_k = k

        assign[i] = best_k
        used.add(best_k)

    return assign


def _local_improve(inst, items, j, penalties, seed_assignment, feasible):
    K = int(inst.n_facilities)
    best = dict(seed_assignment)
    best_cost = _order_cost(inst, best, j, penalties)

    improved = True
    iterations = 0

    while improved and iterations < 8:
        improved = False
        iterations += 1

        # Single-item reassignments.
        for i in items:
            old_k = best[i]
            for k in range(K):
                if k == old_k:
                    continue
                if k > 0 and not feasible[k, i]:
                    continue

                cand = best.copy()
                cand[i] = k
                cost = _order_cost(inst, cand, j, penalties)

                if cost < best_cost - 1e-12:
                    best = cand
                    best_cost = cost
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Pair swaps help correct box-fee structure for moderate order sizes.
        if len(items) <= 25:
            for a_idx in range(len(items)):
                for b_idx in range(a_idx + 1, len(items)):
                    i1 = items[a_idx]
                    i2 = items[b_idx]
                    k1 = best[i1]
                    k2 = best[i2]

                    if k1 == k2:
                        continue
                    if k1 > 0 and not feasible[k1, i2]:
                        continue
                    if k2 > 0 and not feasible[k2, i1]:
                        continue

                    cand = best.copy()
                    cand[i1] = k2
                    cand[i2] = k1
                    cost = _order_cost(inst, cand, j, penalties)

                    if cost < best_cost - 1e-12:
                        best = cand
                        best_cost = cost
                        improved = True
                        break

                if improved:
                    break

    return best


def _exact_assignment(inst, items, j, penalties, feasible):
    K = int(inst.n_facilities)
    m = len(items)

    if m == 0:
        return {}
    if m > 10 or K > 12:
        return None

    memo = {}
    choice = {}

    def dp(idx, mask):
        if idx == m:
            return 0.0

        key = (idx, mask)
        if key in memo:
            return memo[key]

        i = items[idx]
        best_val = float("inf")
        best_k = 0

        for k in range(K):
            if k > 0 and not feasible[k, i]:
                continue

            add = float(inst.c[k, i, j]) + float(penalties[k, i])
            if not (mask & (1 << k)):
                add += float(inst.b[k, j])

            val = add + dp(idx + 1, mask | (1 << k))

            if val < best_val - 1e-12 or (
                val <= best_val + 1e-12 and k != 0 and best_k == 0
            ):
                best_val = val
                best_k = k

        memo[key] = best_val
        choice[key] = best_k
        return best_val

    dp(0, 0)

    assign = {}
    mask = 0
    for idx, i in enumerate(items):
        k = choice[(idx, mask)]
        assign[i] = k
        mask |= 1 << k

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    penalties = _get_penalties(inst, S, t, T, artifact)
    feasible = np.asarray(S, dtype=np.float64) > 0

    candidates = []

    exact = _exact_assignment(inst, items, j, penalties, feasible)
    if exact is not None:
        candidates.append(exact)

    # Consolidation candidates: all items to one facility.
    for k in range(K):
        if k == 0:
            candidates.append({i: 0 for i in items})
        else:
            if all(feasible[k, i] for i in items):
                candidates.append({i: k for i in items})

    # Greedy starts under different item orders, then local search.
    orders = []
    orders.append(list(items))
    orders.append(
        sorted(
            items,
            key=lambda i: (float(inst.c[0, i, j]) + float(penalties[0, i])),
            reverse=True,
        )
    )

    if K > 1:
        def real_best(i):
            vals = []
            for k in range(1, K):
                if feasible[k, i]:
                    vals.append(float(inst.c[k, i, j]) + float(penalties[k, i]))
            return min(vals) if vals else float("inf")

        orders.append(
            sorted(
                items,
                key=lambda i: real_best(i)
                - (float(inst.c[0, i, j]) + float(penalties[0, i])),
            )
        )

    orders.append(list(reversed(items)))

    for order in orders:
        greedy = _greedy_assignment(inst, items, j, penalties, order, feasible)
        candidates.append(greedy)
        candidates.append(
            _local_improve(inst, items, j, penalties, greedy, feasible)
        )

    best = None
    best_cost = float("inf")
    for cand in candidates:
        cost = _order_cost(inst, cand, j, penalties)
        if cost < best_cost - 1e-12:
            best = cand
            best_cost = cost

    if best is None:
        best = {i: 0 for i in items}

    return {int(i): int(k) for i, k in best.items()}