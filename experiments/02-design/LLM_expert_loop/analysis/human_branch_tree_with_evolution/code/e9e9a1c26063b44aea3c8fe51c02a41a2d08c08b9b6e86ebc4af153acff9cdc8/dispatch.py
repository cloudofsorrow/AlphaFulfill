# DISPATCH_STRATEGY: Use the artifact's preferred_rate[k,i] as a per-period target.
# Convert it to a dynamic Lagrangian-style stock-coverage penalty: for real facility k
# and item i, penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * rem)),
# where rem = T - t - 1 is the number of future periods after the current order.
# shadow_cap is inferred from the instance's fallback-real cost gap plus max box fee,
# matching the fixed presolve's dual cap. Then solve the current order-level assignment
# minimizing item variable costs plus these penalties plus true per-used-facility box fees.
# Exact subset DP is used for K<=12; greedy/local-search otherwise. Ties prefer real
# facilities with more available stock to preserve scarce stock.

def _get_artifact_rate(artifact, K, I):
    try:
        art_data = artifact_data(artifact, default=None)
    except Exception:
        return None

    if not isinstance(art_data, dict):
        return None

    pref = art_data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref_arr.shape != (K, I):
        return None

    if not np.all(np.isfinite(pref_arr)) or np.any(pref_arr < 0):
        return None

    return pref_arr


def _compute_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.shape[0] > 1:
        min_real = np.min(c[1:], axis=0)
        max_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        max_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_gap + max_box, 1e-6)


def _compute_dynamic_lam(S, pref, rem, shadow_cap):
    K = S.shape[0]
    lam = np.zeros_like(S, dtype=np.float64)

    if rem <= 0 or K <= 1:
        return lam

    p = np.asarray(pref[1:], dtype=np.float64)
    s = np.asarray(S[1:], dtype=np.float64)

    target = p * float(rem)
    target_safe = np.where(target > 1e-12, target, 1.0)
    ratio = s / target_safe
    shortage = np.clip(1.0 - ratio, 0.0, 1.0)
    shortage[target <= 1e-12] = 0.0

    lam[1:, :] = shadow_cap * shortage
    return lam


def _exact_order_assignment(inst, items, j, lam, S):
    K = S.shape[0]
    limit = 1 << K
    INF = 1e100

    popcount = [0] * limit
    real_pop = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)
        real_pop[mask] = popcount[mask] - (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(inst.b[k, j])

    item_costs = []
    for item in items:
        arr = [INF] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])
            prev = mask ^ lsb
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = INF

    for mask in range(1, limit):
        if popcount[mask] > len(items):
            continue

        total = box_sum[mask]
        if total > best_cost + 1e-12:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= INF / 2:
                feasible = False
                break
            total += v
            if total > best_cost + 1e-12:
                feasible = False
                break

        if feasible:
            if total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask
            elif total <= best_cost + 1e-12:
                if real_pop[mask] > real_pop[best_mask]:
                    best_cost = total
                    best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for item in items:
        best_k = 0
        best_c = INF
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])

            if val < best_c - 1e-12:
                best_c = val
                best_k = k
            elif val <= best_c + 1e-12:
                if best_k == 0 and k > 0:
                    best_c = val
                    best_k = k
                elif best_k > 0 and k > 0:
                    if float(S[k, item]) > float(S[best_k, item]):
                        best_c = val
                        best_k = k

            m ^= lsb

        assign[item] = int(best_k)

    return assign


def _greedy_order_assignment(inst, items, j, lam, S):
    K = S.shape[0]
    INF = 1e100
    box = [float(inst.b[k, j]) for k in range(K)]

    # Assign scarce items first: items with fewer real facilities with stock.
    items_sorted = sorted(
        items,
        key=lambda i: sum(1 for k in range(1, K) if float(S[k, i]) > 0)
    )

    item_cost = []
    for k in range(K):
        row = []
        for item in items_sorted:
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])
            row.append(val)
        item_cost.append(row)

    assign = {}
    used = set()

    for idx, item in enumerate(items_sorted):
        best_k = 0
        best_val = INF
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif val <= best_val + 1e-12:
                if best_k == 0 and k > 0:
                    best_val = val
                    best_k = k
                elif best_k > 0 and k > 0:
                    if float(S[k, item]) > float(S[best_k, item]):
                        best_val = val
                        best_k = k

        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items_sorted):
            total += item_cost[a[item]][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items_sorted):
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
            items_old = [item for item in items_sorted if assign[item] == old_k]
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

    K = S.shape[0]
    I = S.shape[1]

    pref = _get_artifact_rate(artifact, K, I)
    if pref is None:
        pref = np.zeros((K, I), dtype=np.float64)

    shadow_cap = _compute_shadow_cap(inst)
    rem = max(0, int(T) - int(t) - 1)

    lam = _compute_dynamic_lam(S, pref, rem, shadow_cap)

    if K <= 12:
        alloc = _exact_order_assignment(inst, items, j, lam, S)
    else:
        alloc = _greedy_order_assignment(inst, items, j, lam, S)

    return {int(item): int(alloc.get(item, 0)) for item in items}