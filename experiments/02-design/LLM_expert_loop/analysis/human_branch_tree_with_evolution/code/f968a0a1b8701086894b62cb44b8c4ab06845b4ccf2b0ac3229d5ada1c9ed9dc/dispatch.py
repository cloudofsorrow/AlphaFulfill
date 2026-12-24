# DISPATCH_STRATEGY: Convert the presolve preferred_rate into a time-remaining
# per-item scarcity penalty for real facilities. The penalty is an implied
# Lagrangian price: cap * max(0, 1 - stock / max(preferred_rate * future_periods, eps)),
# where future_periods is max(0, T - t - 1). This penalty is added to the item
# variable cost for real facilities with positive inventory. Then an order-level
# assignment (exact for small K, otherwise greedy with local search) optimizes
# the sum of effective item costs and per-order box fees, so box-fee interactions
# are respected. Stock-zero real facilities are made unavailable.

def _load_pref(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    raw = artifact_data(artifact, default=None)
    arr = None

    if isinstance(raw, dict):
        arr = raw.get("preferred_rate")
    elif isinstance(raw, np.ndarray):
        arr = raw
    elif hasattr(raw, "preferred_rate"):
        arr = raw.preferred_rate

    if arr is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if arr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.maximum(arr, 0.0)


def _global_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    K = c.shape[0]
    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _exact_assignment(eff_c, box, items):
    K = eff_c.shape[0]
    limit = 1 << K
    INF = float("inf")

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_min = []
    for item in items:
        arr = [INF] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = eff_c[k, item]
            pv = arr[prev]
            arr[mask] = val if val < pv else pv
        item_min.append(arr)

    best_mask = 0
    best_cost = INF

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_min:
            v = arr[mask]
            if v >= INF:
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible:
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
            val = eff_c[k, item]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = int(best_k)

    return assign


def _greedy_assignment(eff_c, box, items):
    K = eff_c.shape[0]
    INF = float("inf")

    assign = {}
    used = set()

    for item in items:
        best_k = 0
        best_cost = INF
        for k in range(K):
            val = float(eff_c[k, item])
            if k not in used:
                val += float(box[k])

            if val < best_cost - 1e-12:
                best_cost = val
                best_k = k

        assign[item] = int(best_k)
        used.add(int(best_k))

    def total_cost(a):
        total = 0.0
        for k in set(a.values()):
            total += float(box[k])
        for item, k in a.items():
            total += float(eff_c[k, item])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for item in items:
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
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item, kk in assign.items():
                    if kk == old_k:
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


def _solve_order_assignment(eff_c, box, items):
    K = eff_c.shape[0]
    if K <= 12 and len(items) <= 12:
        return _exact_assignment(eff_c, box, items)
    return _greedy_assignment(eff_c, box, items)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref = _load_pref(artifact, K, I)

    future_periods = max(0.0, float(T - t - 1))
    cap = _global_shadow_cap(inst)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    box = [float(b[k, j]) for k in range(K)]
    eff_c = c[:, :, j].copy()

    INF = float("inf")

    for k in range(1, K):
        for item in items:
            stock = S_arr[k, item]
            if stock <= 1e-9:
                eff_c[k, item] = INF
                continue

            base = float(eff_c[k, item])
            target = pref[k, item] * future_periods

            if target > stock + 1e-12:
                frac = 1.0 - stock / target
                frac = min(max(frac, 0.0), 0.999999)
                eff_c[k, item] = base + cap * frac

    assignment = _solve_order_assignment(eff_c, box, items)

    final = {}
    for item in items:
        k = int(assignment.get(item, 0))
        if k < 0 or k >= K:
            k = 0
        if k > 0 and S_arr[k, item] <= 1e-9:
            k = 0
        final[item] = k

    return final