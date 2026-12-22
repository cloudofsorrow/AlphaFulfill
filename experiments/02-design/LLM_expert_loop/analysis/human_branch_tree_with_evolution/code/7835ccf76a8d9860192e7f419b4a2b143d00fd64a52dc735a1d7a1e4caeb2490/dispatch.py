# DISPATCH_STRATEGY: Use the presolve artifact's preferred_rate[k, i] as the
# expected number of incoming orders per period served by real facility k for
# item i, and use the stored shadow_cap to decode a scarcity penalty. For the
# remaining horizon R = T - t, target demand is preferred_rate * R. The penalty
# for using one unit of real stock (k, i) is shadow_cap * max(0, 1 - S[k,i]/target).
# Then solve one order-level assignment minimizing per-item c + per-item scarcity
# penalty plus the per-order box fee b[k,j] for every used facility. If the
# artifact is missing or malformed, fall back to the same order-level assignment
# with zero scarcity penalties, but the true artifact remains the primary signal.

import numpy as np

EXACT_K_LIMIT = 12


def _compute_penalties(S_arr, artifact, t, T, K, I):
    """Return (K, I) scarcity penalties decoded with the stored shadow_cap."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    cap = data.get("shadow_cap")
    if pref is None or cap is None:
        return None

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
        cap_f = float(cap)
    except (TypeError, ValueError):
        return None

    if pref_arr.shape != (K, I):
        return None
    if not np.isfinite(pref_arr).all() or not np.isfinite(cap_f) or cap_f <= 0:
        return None

    R = max(1, T - t)
    target = np.maximum(pref_arr, 0.0) * R

    pen = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        denom = np.maximum(target[1:, :], 1e-10)
        with np.errstate(divide="ignore", invalid="ignore"):
            short = 1.0 - S_arr[1:, :] / denom
        pen[1:, :] = cap_f * np.clip(short, 0.0, 1.0)
        pen[1:, :] = np.where(target[1:, :] > 1e-9, pen[1:, :], 0.0)
    return pen


def _exact_assignment(c_arr, b_arr, items, j, pen, S_arr, K):
    """Exact order-level assignment over facility subsets when K is small."""
    n = len(items)
    item_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0 or S_arr[k, item] > 0:
                val = float(c_arr[k, item, j])
                if k > 0:
                    val += float(pen[k, item])
                item_cost[k, idx] = val

    box = [float(b_arr[k, j]) for k in range(K)]

    limit = 1 << K
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_costs = []
    for idx in range(n):
        arr = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = float(item_cost[k, idx])
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs.append(arr)

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        if mask.bit_count() > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(item_cost[k, idx])
            if val < best_c - 1e-12 or (abs(val - best_c) <= 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(c_arr, b_arr, items, j, pen, S_arr, K):
    """Fast order-level assignment with box-fee-aware local improvement."""
    n = len(items)
    item_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0 or S_arr[k, item] > 0:
                val = float(c_arr[k, item, j])
                if k > 0:
                    val += float(pen[k, item])
                item_cost[k, idx] = val

    box = [float(b_arr[k, j]) for k in range(K)]

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        for k in range(K):
            if k > 0 and S_arr[k, item] <= 0:
                continue
            val = item_cost[k, idx] + (0.0 if k in used else box[k])
            if val < best_c - 1e-12 or (abs(val - best_c) <= 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items):
            total += item_cost[a[item], idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Try moving one item at a time.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if k > 0 and S_arr[k, item] <= 0:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Try merging all items from one used facility into another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for item in items_old:
                    if new_k > 0 and S_arr[new_k, item] <= 0:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=np.float64)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    items = list(inst.order_types[q])
    if not items:
        return {}

    c_arr = np.asarray(inst.c)
    b_arr = np.asarray(inst.b)

    pen = _compute_penalties(S_arr, artifact, t, T, K, I)
    if pen is None:
        pen = np.zeros((K, I), dtype=np.float64)

    if K <= EXACT_K_LIMIT:
        assign = _exact_assignment(c_arr, b_arr, items, j, pen, S_arr, K)
    else:
        assign = _greedy_assignment(c_arr, b_arr, items, j, pen, S_arr, K)

    # Last-resort repair: never return an infeasible real-facility assignment.
    final = {}
    for item in items:
        k = int(assign.get(item, 0))
        if k != 0 and S_arr[k, item] <= 0:
            k = 0
        final[item] = k

    return final