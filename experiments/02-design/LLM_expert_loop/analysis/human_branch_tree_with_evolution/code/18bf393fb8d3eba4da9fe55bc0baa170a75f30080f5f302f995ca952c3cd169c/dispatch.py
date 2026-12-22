# DISPATCH_STRATEGY: Build an order-level facility assignment by first computing adjusted
# item-to-facility costs. For each real facility and item, if current stock is below the
# remaining preferred_rate target (preferred_rate[k,i] * (T - t)), we add a capacity/scarcity
# penalty proportional to shadow_cap * (1 - stock / target). The fallback facility 0 has no
# stock penalty. Then we choose a set of used facilities and item assignments minimizing
# adjusted item costs plus per-order box fees. With K <= 15 we solve this exactly by subset DP;
# otherwise we use greedy assignment with local search. The artifact preferred_rate array is
# therefore the primary signal controlling which scarce real facilities are protected.

def _artifact_rate(artifact, K, I):
    """Return the preferred_rate array if the artifact is valid, else None."""
    if artifact is None:
        return None

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    rate = data.get("preferred_rate")
    if rate is None:
        return None

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if arr.shape != (K, I):
        return None

    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    return np.maximum(arr, 0.0)


def _compute_shadow_cap(inst):
    """Compute the same shadow-price scaling cap used by the presolve."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _build_cost_matrix(inst, S, items, j, t, T, rate):
    """Adjusted per-item costs including the preferred-rate stock-coverage penalty."""
    c = np.asarray(inst.c, dtype=np.float64)
    K, I = S.shape
    M = len(items)
    cost = np.zeros((K, M), dtype=np.float64)

    remaining = max(0, int(T - t))
    shadow_cap = _compute_shadow_cap(inst)

    for idx, item in enumerate(items):
        item = int(item)

        for k in range(K):
            if k == 0:
                if c.ndim >= 3:
                    cost[k, idx] = float(c[0, item, j])
                else:
                    cost[k, idx] = float(c[0, item])
                continue

            stock = float(S[k, item])
            if not np.isfinite(stock) or stock <= 0:
                cost[k, idx] = np.inf
                continue

            if c.ndim >= 3:
                base_cost = float(c[k, item, j])
            else:
                base_cost = float(c[k, item])

            target = float(rate[k, item]) * remaining
            penalty = 0.0
            if target > 1e-12:
                coverage = stock / target
                if coverage < 1.0:
                    penalty = shadow_cap * (1.0 - coverage)

            cost[k, idx] = base_cost + penalty

    return cost


def _exact_assignment(cost_matrix, box_fees, items):
    """Exact order-level assignment via subset DP over facilities."""
    K = cost_matrix.shape[0]
    M = cost_matrix.shape[1]
    limit = 1 << K

    item_min = []
    for idx in range(M):
        arr = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev_val = arr[mask ^ lsb]
            val = cost_matrix[k, idx]
            arr[mask] = val if val < prev_val else prev_val
        item_min.append(arr)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_fees[k]

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_min:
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
            val = cost_matrix[k, idx]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(cost_matrix, box_fees, items):
    """Greedy order-level assignment with local search for large K."""
    K = cost_matrix.shape[0]
    M = cost_matrix.shape[1]
    assign = [0] * M
    used = set()

    for idx in range(M):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            val = cost_matrix[k, idx]
            if not np.isfinite(val):
                continue
            added_box = 0.0 if k in used else box_fees[k]
            total = val + added_box
            if total < best_cost - 1e-12 or (total <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = total
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set(a)
        return sum(box_fees[k] for k in used_set) + sum(
            cost_matrix[a[idx], idx] for idx in range(M)
        )

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(M):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(cost_matrix[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
                c = total_cost(new_assign)
                if c < current - 1e-12:
                    assign = new_assign
                    current = c
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        for old_k in list(set(assign)):
            items_old = [idx for idx, k in enumerate(assign) if k == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not np.isfinite(cost_matrix[new_k, idx]) for idx in items_old):
                    continue
                new_assign = assign.copy()
                for idx in items_old:
                    new_assign[idx] = new_k
                c = total_cost(new_assign)
                if c < current - 1e-12:
                    assign = new_assign
                    current = c
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(M)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(item) for item in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    rate = _artifact_rate(artifact, K, I)
    if rate is None:
        rate = np.zeros((K, I), dtype=np.float64)

    cost_matrix = _build_cost_matrix(inst, S_arr, items, j, t, T, rate)

    b_arr = np.asarray(inst.b, dtype=np.float64)
    if b_arr.ndim >= 2:
        box_fees = [float(b_arr[k, j]) for k in range(K)]
    else:
        box_fees = [float(b_arr[k]) for k in range(K)]

    if K <= 15:
        allocation = _exact_assignment(cost_matrix, box_fees, items)
    else:
        allocation = _greedy_assignment(cost_matrix, box_fees, items)

    for item in items:
        allocation.setdefault(item, 0)

    return allocation