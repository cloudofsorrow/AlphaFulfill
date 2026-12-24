# DISPATCH_STRATEGY: Use the artifact's preferred_rate table as a target demand rate.
# For each real facility/item, add a linear coverage opportunity penalty
# shadow_cap * max(0, 1 - stock / (preferred_rate * remaining_periods)) to the
# variable cost. Then solve the current order's facility-subset assignment
# minimizing modified variable cost plus per-order box fees. This protects
# scarce inventory early and falls back to facility 0 when real stock is too
# scarce or infeasible.

def _get_preferred_rate(artifact, K, I):
    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    pref = data.get("preferred_rate", None)
    if (
        isinstance(pref, np.ndarray)
        and pref.ndim == 2
        and pref.shape[0] == K
        and pref.shape[1] == I
        and np.all(np.isfinite(pref))
    ):
        return np.asarray(pref, dtype=np.float64)

    return np.zeros((K, I), dtype=np.float64)


def _shadow_cap(inst):
    K = inst.n_facilities
    c = np.asarray(inst.c, dtype=np.float64)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    b = np.asarray(inst.b, dtype=np.float64)
    max_box = float(np.max(b)) if b.size else 0.0

    return max(max_var_gap + max_box, 1e-6)


def _exact_order_assignment(item_cost, box, items):
    K = len(box)
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_best = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            arr[mask] = arr[prev]
            val = item_cost[k][idx]
            if val < arr[mask] - 1e-12:
                arr[mask] = val
        item_best.append(arr)

    best_mask = 0
    best_total = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_total:
            continue

        feasible = True
        for arr in item_best:
            if arr[mask] >= float("inf") - 1:
                feasible = False
                break
            total += arr[mask]
            if total >= best_total:
                feasible = False
                break

        if feasible and total < best_total - 1e-12:
            best_total = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_cost[k][idx]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _greedy_order_assignment(item_cost, box, items, rng=None):
    n = len(items)
    K = len(box)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        candidates = []
        best_cost = float("inf")

        for k in range(K):
            c = item_cost[k][idx]
            if c >= float("inf") - 1:
                continue

            v = c + (0.0 if k in used else box[k])
            if v < best_cost - 1e-12:
                best_cost = v
                candidates = [k]
            elif abs(v - best_cost) <= 1e-12:
                candidates.append(k)

        if candidates:
            if len(candidates) > 1 and rng is not None:
                best_k = candidates[int(rng.integers(0, len(candidates)))]
            else:
                best_k = candidates[0]
        else:
            best_k = 0

        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facilities = set(a.values())
        total = sum(box[k] for k in used_facilities)
        for idx, item in enumerate(items):
            c = item_cost[a[item]][idx]
            if c >= float("inf") - 1:
                return float("inf")
            total += c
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
                if item_cost[k][idx] >= float("inf") - 1:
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

        used_facilities = set(assign.values())
        for old_k in used_facilities:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                ok = True
                for item in items_old:
                    idx = items.index(item)
                    if item_cost[new_k][idx] >= float("inf") - 1:
                        ok = False
                        break
                if not ok:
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

    K = inst.n_facilities
    I = S.shape[1]
    R = max(1.0, float(T - t))

    preferred_rate = _get_preferred_rate(artifact, K, I)
    shadow_cap = _shadow_cap(inst)

    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0:
                row.append(float(inst.c[0, item, j]))
                continue

            inv = int(S[k, item])
            if inv <= 0:
                row.append(float("inf"))
                continue

            cost = float(inst.c[k, item, j])
            target_use = preferred_rate[k, item] * R

            if target_use > 1e-12:
                coverage = inv / target_use
                penalty = shadow_cap * max(0.0, 1.0 - coverage)
                cost += penalty

            row.append(cost)
        item_cost.append(row)

    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        return _exact_order_assignment(item_cost, box, items)
    else:
        return _greedy_order_assignment(item_cost, box, items, rng)