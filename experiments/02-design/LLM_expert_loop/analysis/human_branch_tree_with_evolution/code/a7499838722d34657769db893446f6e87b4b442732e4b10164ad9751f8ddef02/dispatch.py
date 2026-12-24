# DISPATCH_STRATEGY: Decode pair-specific scarcity penalties from the presolve artifact
# (preferred_rate and value_cap), zeroing all real-item penalties when t >= T-1.
# Then build adjusted item costs c[k,i,j] + penalty[k,i] for real stock and make an
# order-level assignment that minimizes item costs plus per-used-facility box fees.
# Assignment uses exact subset enumeration for small facility counts and multi-start
# greedy + local search otherwise.

import numpy as np


def _decode_artifact(artifact, shape):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None, None

    pref = data.get("preferred_rate")
    cap = data.get("value_cap")
    if pref is None or cap is None:
        return None, None

    try:
        pref = np.asarray(pref, dtype=np.float64)
        cap = np.asarray(cap, dtype=np.float64)
    except Exception:
        return None, None

    if pref.shape != shape or cap.shape != shape:
        return None, None

    if not (np.all(np.isfinite(pref)) and np.all(np.isfinite(cap))):
        return None, None

    pref = np.maximum(pref, 0.0)
    cap = np.maximum(cap, 0.0)
    return pref, cap


def _build_item_costs(inst, S, q, j, t, T, artifact):
    c = np.asarray(inst.c, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape

    items = list(inst.order_types[q])
    item_costs = np.full((len(items), K), np.inf, dtype=np.float64)

    # Facility 0 is always available.
    for idx, item in enumerate(items):
        item_costs[idx, 0] = float(c[0, item, j])

    # Terminal periods: no future, so no scarcity penalty.
    future_periods = max(0, int(T) - int(t) - 1)

    pref, cap = _decode_artifact(artifact, (K, I))
    penalty = np.zeros((K, I), dtype=np.float64)

    if pref is not None and cap is not None and future_periods > 0:
        target = pref * future_periods
        denom = np.where(target > 1e-12, target, 1.0)
        scarcity = np.clip(1.0 - S / denom, 0.0, 1.0)
        scarcity = np.where(target > 1e-12, scarcity, 0.0)
        penalty = cap * scarcity
        penalty[0, :] = 0.0

    for idx, item in enumerate(items):
        for k in range(1, K):
            if S[k, item] > 0:
                item_costs[idx, k] = float(c[k, item, j]) + float(penalty[k, item])

    return items, item_costs


def _order_cost(assign, item_costs, box):
    used = set()
    total = 0.0

    for i, k in enumerate(assign):
        if k < 0 or k >= item_costs.shape[1]:
            return np.inf
        val = item_costs[i, k]
        if not np.isfinite(val):
            return np.inf
        total += float(val)
        used.add(int(k))

    for k in used:
        total += float(box[k])

    return total


def _local_search(assign, item_costs, box):
    n, K = item_costs.shape
    current = _order_cost(assign, item_costs, box)
    improved = True

    while improved:
        improved = False

        # Single-item reassignment.
        for i in range(n):
            old_k = assign[i]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not np.isfinite(item_costs[i, new_k]):
                    continue

                new_assign = list(assign)
                new_assign[i] = new_k
                new_total = _order_cost(new_assign, item_costs, box)

                if new_total < current - 1e-12:
                    assign = new_assign
                    current = new_total
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Merge move: move all items from one facility to another.
        used_facs = set(assign)
        for old_k in used_facs:
            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_assign = [new_k if x == old_k else x for x in assign]

                if any(not np.isfinite(item_costs[i, k]) for i, k in enumerate(new_assign)):
                    continue

                new_total = _order_cost(new_assign, item_costs, box)
                if new_total < current - 1e-12:
                    assign = new_assign
                    current = new_total
                    improved = True
                    break

            if improved:
                break

    return assign, current


def _solve_item_costs(item_costs, box):
    n, K = item_costs.shape

    # Exact subset enumeration for small facility sets.
    if K <= 10:
        best_assign = None
        best_cost = np.inf

        for mask in range(1, 1 << K):
            used_cost = 0.0
            for k in range(K):
                if mask & (1 << k):
                    used_cost += float(box[k])

            if used_cost >= best_cost:
                continue

            total = used_cost
            assign = [0] * n
            feasible = True

            for i in range(n):
                best_k = -1
                best_c = np.inf
                for k in range(K):
                    if mask & (1 << k):
                        val = item_costs[i, k]
                        if val < best_c:
                            best_c = val
                            best_k = k

                if best_k < 0 or not np.isfinite(best_c):
                    feasible = False
                    break

                total += float(best_c)
                assign[i] = int(best_k)

                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_assign = assign

        if best_assign is None:
            return [0] * n, np.inf
        return best_assign, best_cost

    # Heuristic for larger facility sets.
    candidates = []

    # All items to the same facility.
    for k in range(K):
        if all(np.isfinite(item_costs[i, k]) for i in range(n)):
            candidates.append([k] * n)

    # Independent cheapest assignment.
    ind = []
    feasible = True
    for i in range(n):
        chosen = None
        order = np.argsort(item_costs[i])
        for k in order:
            if np.isfinite(item_costs[i, k]):
                chosen = int(k)
                break
        if chosen is None:
            feasible = False
            break
        ind.append(chosen)
    if feasible:
        candidates.append(ind)

    # Greedy original order.
    used = set()
    assign = []
    feasible = True
    for i in range(n):
        best_k = None
        best_add = np.inf
        for k in range(K):
            if not np.isfinite(item_costs[i, k]):
                continue
            add = item_costs[i, k] + (float(box[k]) if k not in used else 0.0)
            if add < best_add - 1e-12:
                best_add = add
                best_k = k
        if best_k is None:
            feasible = False
            break
        assign.append(int(best_k))
        used.add(int(best_k))
    if feasible:
        candidates.append(assign)

    # Greedy reversed order.
    used = set()
    assign_rev = []
    feasible = True
    for i in reversed(range(n)):
        best_k = None
        best_add = np.inf
        for k in range(K):
            if not np.isfinite(item_costs[i, k]):
                continue
            add = item_costs[i, k] + (float(box[k]) if k not in used else 0.0)
            if add < best_add - 1e-12:
                best_add = add
                best_k = k
        if best_k is None:
            feasible = False
            break
        assign_rev.append(int(best_k))
        used.add(int(best_k))
    if feasible:
        assign_orig = [0] * n
        for pos, i in enumerate(reversed(range(n))):
            assign_orig[i] = assign_rev[pos]
        candidates.append(assign_orig)

    best_assign = [0] * n
    best_cost = np.inf
    for cand in candidates:
        assign, cost = _local_search(cand, item_costs, box)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items, item_costs = _build_item_costs(inst, S, q, j, t, T, artifact)

    if not items:
        return {}

    K = item_costs.shape[1]
    b = np.asarray(inst.b, dtype=np.float64)
    box = [float(b[k, j]) for k in range(K)]

    assign, _ = _solve_item_costs(item_costs, box)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign[idx])
        if k < 0 or k >= K or not np.isfinite(item_costs[idx, k]):
            k = 0
        allocation[item] = k

    return allocation