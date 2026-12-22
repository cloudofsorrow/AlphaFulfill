# DISPATCH_STRATEGY: Use the artifact's preferred_rate to build remaining-target stock coverage.
# For each real facility/item, if current stock is below preferred_rate[k,i]*(T-t), add an
# opportunity-cost penalty that increases linearly up to an instance-derived shadow cap. Then
# choose an order-level assignment by exact facility-subset enumeration for K<=12, or greedy
# with local search for larger K, explicitly accounting for per-order box fees.

def _get_preferred_rate(artifact, K, I):
    """Return a validated preferred_rate array, or zeros if artifact is missing/corrupted."""
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)

    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        rate = np.asarray(rate, dtype=np.float64)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)

    if rate.ndim != 2 or rate.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    if not np.all(np.isfinite(rate)):
        return np.zeros((K, I), dtype=np.float64)

    return np.clip(rate, 0.0, None)


def _compute_penalties(inst, S_arr, preferred_rate, t, T, c, b):
    """Return a (K,I) penalty matrix for using one unit of real inventory."""
    K, I = S_arr.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return penalty

    min_real = np.min(c[1:], axis=0)          # (I, J)
    var_gap = np.maximum(0.0, c[0] - min_real)
    max_var_gap = float(np.max(var_gap)) if var_gap.size else 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    remaining = max(1, T - t)
    target = preferred_rate * remaining

    stock_real = S_arr[1:, :]
    target_real = target[1:, :]
    below = (stock_real > 1e-9) & (stock_real < target_real)

    denom = np.maximum(target_real, 1e-12)
    ratio = np.zeros_like(stock_real)
    np.divide(stock_real, denom, out=ratio, where=below)

    pen = shadow_cap * np.clip(1.0 - ratio, 0.0, 1.0)
    penalty[1:, :] = np.where(below, pen, 0.0)
    return penalty


def _exact_assign(cost, box, items):
    """Exact facility-subset assignment. cost shape: (K, n_items)."""
    K = cost.shape[0]
    n = cost.shape[1]
    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + float(box[k])

    item_min = []
    for idx in range(n):
        arr = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = cost[k, idx]
            arr[mask] = v if v < arr[prev] else arr[prev]
        item_min.append(arr)

    best_mask = 0
    best_val = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_val:
            continue

        feasible = True
        for idx in range(n):
            v = item_min[idx][mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_val:
                feasible = False
                break

        if feasible and total < best_val - 1e-12:
            best_val = total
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
            val = cost[k, idx]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _greedy_assign(cost, box, items):
    """Greedy order-level assignment with local improvement for larger K."""
    K = cost.shape[0]
    n = cost.shape[1]
    if n == 0:
        return {}

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = np.inf
        for k in range(K):
            val = cost[k, idx]
            if not np.isfinite(val):
                continue
            if k not in used:
                val += box[k]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total_v = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total_v += cost[a[item], idx]
        return total_v

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        # Single-item moves
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(cost[k, idx]):
                    continue
                new_a = assign.copy()
                new_a[item] = k
                nc = total_cost(new_a)
                if nc < current - 1e-12:
                    assign = new_a
                    current = nc
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items assigned to one facility to another facility
        used_facs = set(assign.values())
        for old_k in used_facs:
            affected = [(idx, item) for idx, item in enumerate(items) if assign[item] == old_k]
            if not affected:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_a = assign.copy()
                feasible = True
                for idx, item in affected:
                    if not np.isfinite(cost[new_k, idx]):
                        feasible = False
                        break
                    new_a[item] = new_k
                if not feasible:
                    continue
                nc = total_cost(new_a)
                if nc < current - 1e-12:
                    assign = new_a
                    current = nc
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    preferred_rate = _get_preferred_rate(artifact, K, I)
    penalty = _compute_penalties(inst, S_arr, preferred_rate, t, T, c, b)

    n = len(items)
    cost = np.full((K, n), np.inf)
    for idx, item in enumerate(items):
        cost[0, idx] = c[0, item, j]
        for k in range(1, K):
            if S_arr[k, item] > 1e-9:
                cost[k, idx] = c[k, item, j] + penalty[k, item]

    box = np.array([b[k, j] for k in range(K)], dtype=np.float64)

    if K <= 12:
        return _exact_assign(cost, box, items)
    return _greedy_assign(cost, box, items)