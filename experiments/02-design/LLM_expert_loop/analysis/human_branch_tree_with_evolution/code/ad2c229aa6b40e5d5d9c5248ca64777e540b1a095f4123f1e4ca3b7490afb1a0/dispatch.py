# DISPATCH_STRATEGY: Reconstruct item-level Lagrangian capacity penalties from the presolve
# preferred_rate artifact. For each real facility/item, remaining target = preferred_rate*max(0,T-t-1).
# If stock is below target, add shadow penalty = shadow_cap * min(1, 1 - stock/target) to the item
# variable cost. Then solve order-level assignment including per-order box fees, exactly for K<=12
# by subset DP and by greedy+local search otherwise. Facility 0 has no capacity penalty. Missing/
# corrupted artifacts yield zero capacity penalties but still use order-level box-fee assignment.

def _extract_rate(artifact, K, I):
    if artifact is None:
        return None
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    raw = data.get("preferred_rate")
    if raw is None:
        return None
    try:
        rate = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if rate.ndim != 2 or rate.shape[0] != K or rate.shape[1] != I:
        return None
    if not np.all(np.isfinite(rate)):
        return None
    rate = rate.copy()
    rate[0, :] = 0.0
    np.maximum(rate, 0.0, out=rate)
    return rate


def _build_item_costs(items, j, S, preferred_rate, t, T, inst):
    K = int(inst.n_facilities)
    n = len(items)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    item_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, i in enumerate(items):
        item_cost[0, idx] = float(c[0, i, j])

    if K <= 1:
        return item_cost

    max_var_gap = 0.0
    if K > 1:
        min_real = np.min(c[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c[0, :, :] - min_real)))

    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    rem = max(0, T - t - 1)
    use_rate = preferred_rate is not None and rem > 0

    for idx, i in enumerate(items):
        for k in range(1, K):
            s = float(S_arr[k, i])
            if s <= 0.5:
                continue

            lam = 0.0
            if use_rate:
                target_rem = float(preferred_rate[k, i]) * rem
                if target_rem > 1e-12:
                    frac = 1.0 - s / target_rem
                    if frac > 0.0:
                        if frac > 1.0:
                            frac = 1.0
                        lam = shadow_cap * frac

            item_cost[k, idx] = float(c[k, i, j]) + lam

    return item_cost


def _exact_assignment(items, item_cost, box, K):
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K
    popcount = [0] * limit
    for m in range(1, limit):
        popcount[m] = popcount[m >> 1] + (m & 1)

    box_sum = [0.0] * limit
    for m in range(1, limit):
        lsb = m & -m
        k = lsb.bit_length() - 1
        box_sum[m] = box_sum[m ^ lsb] + box[k]

    inf = float("inf")
    item_mins = []
    for idx in range(n):
        arr = [inf] * limit
        arr[0] = inf
        for m in range(1, limit):
            lsb = m & -m
            k = lsb.bit_length() - 1
            prev = m ^ lsb
            v = item_cost[k, idx]
            pv = arr[prev]
            arr[m] = v if v < pv else pv
        item_mins.append(arr)

    best_mask = 0
    best_cost = inf
    for m in range(1, limit):
        if popcount[m] > n:
            continue
        total = box_sum[m]
        if total >= best_cost:
            continue
        feasible = True
        for arr in item_mins:
            v = arr[m]
            if v >= inf:
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break
        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = m

    if best_mask == 0:
        return {item: 0 for item in items}

    assignment = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            v = item_cost[k, idx]
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
            m ^= lsb
        assignment[item] = best_k

    return assignment


def _greedy_assignment(items, item_cost, box, K):
    n = len(items)
    if n == 0:
        return {}

    item_to_idx = {item: idx for idx, item in enumerate(items)}

    def total_cost(a):
        used = set(a.values())
        total = sum(box[k] for k in used)
        for item, k in a.items():
            total += float(item_cost[k, item_to_idx[item]])
        return total

    assign = {}
    used = set()
    inf = float("inf")

    for idx, item in enumerate(items):
        best_k = 0
        best_val = inf
        for k in range(K):
            v = item_cost[k, idx]
            if not np.isfinite(v):
                continue
            val = v + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        if not np.isfinite(best_val):
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False

        # Single-item moves.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_cost[k, idx]):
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

        # Move all items currently assigned to one facility to another single facility.
        used_facs = set(assign.values())
        for old_k in list(used_facs):
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                ok = True
                for item in items_old:
                    idx2 = item_to_idx[item]
                    if not np.isfinite(item_cost[new_k, idx2]):
                        ok = False
                        break
                    new_assign[item] = new_k
                if not ok:
                    continue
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
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])

    preferred_rate = _extract_rate(artifact, K, I)
    item_cost = _build_item_costs(items, j, S, preferred_rate, t, T, inst)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        allocation = _exact_assignment(items, item_cost, box, K)
    else:
        allocation = _greedy_assignment(items, item_cost, box, K)

    for item in items:
        if item not in allocation:
            allocation[item] = 0

    return {item: int(allocation[item]) for item in items}