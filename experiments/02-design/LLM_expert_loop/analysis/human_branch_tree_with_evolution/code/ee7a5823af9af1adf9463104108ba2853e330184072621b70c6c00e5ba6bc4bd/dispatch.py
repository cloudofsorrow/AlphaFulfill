# DISPATCH_STRATEGY: Convert the presolve preferred_rate into a per-facility-item
# scarcity penalty. For each real facility and item, expected remaining demand is
# rate * (T - t). When current stock covers less than expected demand, the
# uncovered fraction is priced by a shadow cap derived from the same cost-gap
# logic used by presolve. The resulting item costs are then used in an
# order-level assignment that explicitly charges each facility's box fee at
# most once per order. This makes the artifact the primary signal for rationing
# scarce real inventory while preserving the exact per-order cost model.


def _validate_rates(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    rates = data.get("preferred_rate")
    try:
        rates = np.asarray(rates, dtype=np.float64)
    except Exception:
        return None
    if rates.ndim != 2 or rates.shape != (K, I):
        return None
    if not np.all(np.isfinite(rates)):
        return None
    rates = np.clip(rates, 0.0, None)
    return rates


def _build_penalties(inst, S, rates, R):
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    if rates is None or K <= 1:
        return penalties

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    target = rates[1:, :] * float(max(1, R))
    pos = target > 1e-8

    coverage = np.ones_like(target)
    coverage[pos] = S[1:, :][pos] / target[pos]

    frac = np.clip(1.0 - coverage, 0.0, 1.0)
    penalties[1:, :] = shadow_cap * frac

    return penalties


def _exact_assignment_order(items, K, item_cost, box):
    inf = float("inf")
    n = len(items)
    limit = 1 << K

    box_sum = [0.0] * limit
    popcount = [0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        box_sum[mask] = box_sum[prev] + box[k]
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    item_min = []
    for idx in range(n):
        arr = [inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            arr[mask] = min(arr[prev], item_cost[idx][k])
        item_min.append(arr)

    best_mask = 0
    best_cost = inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_min:
            v = arr[mask]
            if v >= inf:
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
        best_c = inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_cost[idx][k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment_order(items, K, item_cost, box):
    inf = float("inf")
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = inf
        for k in range(K):
            val = item_cost[idx][k]
            if val >= inf:
                continue
            total = val + (0.0 if k in used else box[k])
            if total < best_val - 1e-12 or (total <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = total
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        u = set(a.values())
        total = sum(box[k] for k in u)
        for idx, item in enumerate(items):
            total += item_cost[idx][a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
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

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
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
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_float = np.asarray(S, dtype=np.float64)
    K, I = S_float.shape

    rates = _validate_rates(artifact, K, I)
    R = max(1, T - t)
    penalties = _build_penalties(inst, S_float, rates, R)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    item_cost = []
    for idx, item in enumerate(items):
        row = []
        for k in range(K):
            if k != 0 and S_float[k, item] <= 1e-12:
                row.append(float("inf"))
            else:
                row.append(float(c[k, item, j]) + float(penalties[k, item]))
        item_cost.append(row)

    box = [float(b[k, j]) for k in range(K)]

    if K <= 13:
        assign = _exact_assignment_order(items, K, item_cost, box)
    else:
        assign = _greedy_assignment_order(items, K, item_cost, box)

    return {int(item): int(k) for item, k in assign.items()}