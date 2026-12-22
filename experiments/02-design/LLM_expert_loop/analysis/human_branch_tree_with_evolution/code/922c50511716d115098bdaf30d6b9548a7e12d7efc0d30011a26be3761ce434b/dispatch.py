# DISPATCH_STRATEGY: Reconstruct per-facility-item scarcity penalties from the
# artifact's preferred_rate targets. For the current order, each real facility/item
# is priced as actual variable cost plus a shadow penalty derived from
# remaining target stock after this order. The order-level assignment then
# optimizes the sum of these priced items plus per-order box fees, using an
# exact subset DP when K <= 12 and a greedy/local-search facility-assignment
# heuristic for larger K. Thus the artifact is the primary guidance signal.

def _get_preferred_rate(artifact, S):
    if artifact is None:
        return None
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    pref = data.get("preferred_rate")
    if pref is None:
        return None
    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None
    if pref.shape != S.shape:
        return None
    pref = np.where(np.isfinite(pref), pref, 0.0)
    pref = np.maximum(pref, 0.0)
    return pref


def _compute_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    if c.shape[0] <= 1:
        return 1e-6
    max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _prepare_order_costs(inst, S, items, j, pref_rate, remaining_periods, shadow_cap):
    c = np.asarray(inst.c, dtype=np.float64)
    K = S.shape[0]
    n = len(items)
    item_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                item_cost[0, idx] = float(c[0, item, j])
            else:
                if S[k, item] <= 0:
                    continue
                penalty = 0.0
                if pref_rate is not None:
                    rate = float(pref_rate[k, item])
                    if np.isfinite(rate) and rate > 1e-12 and remaining_periods > 0:
                        target = rate * remaining_periods
                        if target > 1e-12:
                            frac = 1.0 - float(S[k, item]) / target
                            if frac > 0.0:
                                penalty = shadow_cap * min(frac, 1.0)
                item_cost[k, idx] = float(c[k, item, j]) + penalty

    return item_cost


def _exact_assignment(items, j, item_cost, b):
    K = item_cost.shape[0]
    n = len(items)
    limit = 1 << K

    box = [float(b[k, j]) for k in range(K)]
    box_sum = np.zeros(limit, dtype=np.float64)
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_mins = []
    for idx in range(n):
        arr = np.full(limit, np.inf, dtype=np.float64)
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = item_cost[k, idx]
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_mins.append(arr)

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        if mask.bit_count() > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for arr in item_mins:
            v = arr[mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break
        if feasible and total < best_cost:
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
            val = item_cost[k, idx]
            if np.isfinite(val) and (val < best_c - 1e-12 or
                                     (abs(val - best_c) <= 1e-12 and k > 0 and best_k == 0)):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _greedy_assignment(items, j, item_cost, b):
    K = item_cost.shape[0]
    n = len(items)
    box = [float(b[k, j]) for k in range(K)]

    assign = {}
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            val = item_cost[k, idx]
            if not np.isfinite(val):
                continue
            total = val + (0.0 if k in used else box[k])
            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = total
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx in range(n):
            total += item_cost[a[idx], idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_cost[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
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
            items_old = [idx for idx in range(n) if assign[idx] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                ok = True
                for idx in items_old:
                    if not np.isfinite(item_cost[new_k, idx]):
                        ok = False
                        break
                    new_assign[idx] = new_k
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

    return {items[idx]: int(assign[idx]) for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K = S_arr.shape[0]
    b = np.asarray(inst.b, dtype=np.float64)

    pref_rate = _get_preferred_rate(artifact, S_arr)
    shadow_cap = _compute_shadow_cap(inst)

    # Future periods after the current order is fulfilled.
    remaining_periods = max(0, T - t - 1)

    item_cost = _prepare_order_costs(
        inst, S_arr, items, j, pref_rate, remaining_periods, shadow_cap
    )

    if K <= 12:
        allocation = _exact_assignment(items, j, item_cost, b)
    else:
        allocation = _greedy_assignment(items, j, item_cost, b)

    return {int(item): int(k) for item, k in allocation.items()}