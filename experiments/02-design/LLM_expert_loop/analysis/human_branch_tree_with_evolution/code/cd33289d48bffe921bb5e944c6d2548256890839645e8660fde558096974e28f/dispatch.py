# DISPATCH_STRATEGY:
# Decode the artifact's future-only capacity target rates into a per-unit scarcity penalty:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# with future_periods = T - t - 1 (periods after the current order). The penalty is added
# only for real facility/item usage, so the order-level decision minimizes immediate item cost,
# per-order box fees, and future opportunity cost. Small orders are solved exactly by
# branch-and-bound; larger orders use greedy construction plus local search.

import numpy as np


def _artifact_penalty(artifact, S, t, T, K, I):
    """Return (penalty, shadow_cap, valid) from the Artifact.

    The true Artifact carries preferred_rate as (K, I) float32. The returned
    penalty array is zero for invalid/missing artifacts and zero in the last
    period where no future demand remains.
    """
    pref = np.zeros((K, I), dtype=np.float64)
    cap = 0.0
    valid = False

    data = artifact_data(artifact, None)
    if data is None or not isinstance(data, dict):
        return pref, cap, valid

    raw = data.get("preferred_rate", None)
    if raw is not None:
        try:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape == (K, I):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                arr = np.clip(arr, 0.0, None)
                pref[:, :] = arr
        except Exception:
            pass

    raw_cap = data.get("shadow_cap", 0.0)
    try:
        cap = float(raw_cap)
        if not np.isfinite(cap) or cap <= 0.0:
            cap = 0.0
    except Exception:
        cap = 0.0

    valid = cap > 0.0 and np.any(pref[1:, :] > 0)

    future_periods = max(0, int(T) - int(t) - 1)
    if cap <= 0.0 or future_periods <= 0:
        return pref, cap, valid

    penalty = np.zeros((K, I), dtype=np.float64)
    real_S = np.asarray(S, dtype=np.float64)[1:, :]
    real_pref = pref[1:, :]

    target = real_pref * future_periods
    mask = (real_S > 0) & (target > 0)
    ratio = np.zeros_like(target)
    np.divide(real_S, target, out=ratio, where=mask)

    penalty[1:, :] = np.where(mask, cap * np.maximum(0.0, 1.0 - ratio), 0.0)
    return np.clip(penalty, 0.0, cap), cap, valid


def _build_item_costs(inst, q, j, S, penalty):
    """Build per-item assignment costs and per-facility opening costs.

    Real facility k is allowed for item i only if S[k, i] > 0. Facility 0 is
    always allowed. The returned item_costs already include the future scarcity
    penalty for real facilities.
    """
    items = list(inst.order_types[q])
    K, I = S.shape

    if not items:
        return np.empty((0, K), dtype=np.float64), np.asarray(inst.b, dtype=np.float64)[:, j].copy(), items

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    n = len(items)
    item_costs = np.full((n, K), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0 or S[k, item] > 0:
                item_costs[idx, k] = float(c[k, item, j])
                if k > 0:
                    item_costs[idx, k] += float(penalty[k, item])

        # Fallback must always be a valid fallback for the optimizer.
        if not np.isfinite(item_costs[idx, 0]):
            item_costs[idx, 0] = 0.0

    open_costs = np.asarray(b[:, j], dtype=np.float64).copy()
    return item_costs, open_costs, items


def _greedy_assignment(item_costs, open_costs, order):
    """Greedy sequential assignment that charges each facility's box fee once."""
    n, K = item_costs.shape
    assign = [-1] * n
    counts = {}
    total = 0.0

    for idx in order:
        best_k = -1
        best_cost = np.inf

        for k in range(K):
            if not np.isfinite(item_costs[idx, k]):
                continue

            inc = float(item_costs[idx, k])
            if counts.get(k, 0) == 0:
                inc += float(open_costs[k])

            if inc < best_cost - 1e-12 or (inc <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = inc
                best_k = k

        if best_k < 0:
            best_k = 0
            best_cost = float(item_costs[idx, 0])
            if counts.get(0, 0) == 0:
                best_cost += float(open_costs[0])

        assign[idx] = int(best_k)
        counts[best_k] = counts.get(best_k, 0) + 1
        total += best_cost

    return assign, total, counts


def _local_search_improve(item_costs, open_costs, assign, cost, max_passes=8):
    """Improve an order-level assignment by single-item and whole-facility moves."""
    n, K = item_costs.shape
    assign = [int(k) for k in assign]
    counts = {}
    for k in assign:
        counts[k] = counts.get(k, 0) + 1

    cost = sum(float(item_costs[i, assign[i]]) for i in range(n)) + sum(float(open_costs[k]) for k in counts)

    for _ in range(max_passes):
        improved = False

        # Reassign one item at a time.
        for i in range(n):
            old = assign[i]

            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_costs[i, k]):
                    continue

                delta = float(item_costs[i, k] - item_costs[i, old])
                if counts.get(k, 0) == 0:
                    delta += float(open_costs[k])
                if counts.get(old, 0) == 1:
                    delta -= float(open_costs[old])

                if delta < -1e-9:
                    assign[i] = k
                    cost += delta
                    counts[old] -= 1
                    if counts[old] == 0:
                        del counts[old]
                    counts[k] = counts.get(k, 0) + 1
                    improved = True

        # Move every item from one used facility to another.
        if not improved:
            used_facs = list(counts.keys())
            for a in used_facs:
                if a not in counts:
                    continue

                items_a = [i for i, k in enumerate(assign) if k == a]
                for b in range(K):
                    if b == a:
                        continue
                    if any(not np.isfinite(item_costs[i, b]) for i in items_a):
                        continue

                    delta = 0.0
                    for i in items_a:
                        delta += float(item_costs[i, b] - item_costs[i, a])

                    if counts.get(b, 0) == 0:
                        delta += float(open_costs[b])
                    delta -= float(open_costs[a])

                    if delta < -1e-9:
                        for i in items_a:
                            assign[i] = b
                        cost += delta
                        counts.pop(a, None)
                        counts[b] = counts.get(b, 0) + len(items_a)
                        improved = True
                        break

                if improved:
                    break

        if not improved:
            break

    return assign, cost


def _branch_and_bound_small(item_costs, open_costs, assign, cost):
    """Exact branch-and-bound for small order types."""
    n, K = item_costs.shape
    if n == 0:
        return [], 0.0

    feasible_lists = []
    min_each = []

    for i in range(n):
        ks = [k for k in range(K) if np.isfinite(item_costs[i, k])]
        if not ks:
            ks = [0]
        ks.sort(key=lambda k: float(item_costs[i, k]) + (float(open_costs[k]) if open_costs[k] > 0 else 0.0))
        feasible_lists.append(ks)
        min_each.append(min(float(item_costs[i, k]) for k in ks))

    lb_rem = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        lb_rem[i] = lb_rem[i + 1] + min_each[i]

    best_assign = [int(k) for k in assign]
    best_cost = float(cost)

    # Iterative DFS (keeps the helper count easy to audit).
    stack = [(0, frozenset(), 0.0, [])]
    nodes = 0
    limit = 30000

    while stack:
        i, used, current_cost, current_assign = stack.pop()
        nodes += 1

        if nodes > limit:
            break

        if current_cost + lb_rem[i] >= best_cost - 1e-9:
            continue

        if i == n:
            if current_cost < best_cost - 1e-9:
                best_cost = current_cost
                best_assign = current_assign
            continue

        for k in feasible_lists[i]:
            inc = float(item_costs[i, k])
            if k not in used:
                inc += float(open_costs[k])

            nc = current_cost + inc
            if nc + lb_rem[i + 1] >= best_cost - 1e-9:
                continue

            new_used = used | {k}
            stack.append((i + 1, new_used, nc, current_assign + [int(k)]))

            if nodes > limit:
                break

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    K, I = S.shape
    S_arr = np.asarray(S, dtype=np.float64)

    penalty, _cap, _valid = _artifact_penalty(artifact, S_arr, t, T, K, I)
    item_costs, open_costs, items = _build_item_costs(inst, q, j, S_arr, penalty)

    n = len(items)
    if n == 0:
        return {}

    best_assign = None
    best_cost = np.inf

    # Initial solution 1: per-item best variable cost, then pay box fees actually used.
    assign_ind = []
    used_ind = set()
    for i in range(n):
        finite = np.where(np.isfinite(item_costs[i]))[0]
        if len(finite) == 0:
            k = 0
        else:
            k = int(finite[np.argmin(item_costs[i, finite])])
        assign_ind.append(k)
        used_ind.add(k)

    cost_ind = sum(float(item_costs[i, assign_ind[i]]) for i in range(n)) + sum(float(open_costs[k]) for k in used_ind)
    if cost_ind < best_cost:
        best_assign = assign_ind
        best_cost = cost_ind

    # Initial solutions 2: greedy with different item orders.
    orders = [
        list(range(n)),
        sorted(range(n), key=lambda i: int(np.sum(np.isfinite(item_costs[i]))))
    ]
    for order in orders:
        greedy_assign, greedy_cost, _ = _greedy_assignment(item_costs, open_costs, order)
        if greedy_cost < best_cost - 1e-12:
            best_assign = greedy_assign
            best_cost = greedy_cost

    # Initial solution 3: put the whole order in one facility.
    for k in range(K):
        if np.all(np.isfinite(item_costs[:, k])):
            single_cost = float(open_costs[k]) + float(np.sum(item_costs[:, k]))
            if single_cost < best_cost - 1e-12:
                best_assign = [k] * n
                best_cost = single_cost

    if best_assign is None:
        best_assign = [0] * n
        best_cost = 0.0
        for i in range(n):
            best_cost += float(item_costs[i, 0])
        best_cost += float(open_costs[0])

    # Improve with order-level local search.
    best_assign, best_cost = _local_search_improve(item_costs, open_costs, best_assign, best_cost, max_passes=8)

    # Exact search for small orders.
    if n <= 8:
        best_assign, best_cost = _branch_and_bound_small(item_costs, open_costs, best_assign, best_cost)

    allocation = {items[i]: int(best_assign[i]) for i in range(n)}
    return allocation