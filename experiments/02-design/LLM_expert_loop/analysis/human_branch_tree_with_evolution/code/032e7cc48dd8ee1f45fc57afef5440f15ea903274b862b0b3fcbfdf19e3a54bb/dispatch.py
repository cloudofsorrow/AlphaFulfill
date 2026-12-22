# DISPATCH_STRATEGY: Use the presolve Artifact's preferred_rate as a target
# demand rate for each real facility/item. Convert the remaining expected target
# need into a marginal stockout penalty via the reconstructed fluid shadow cap,
# add that penalty to real-facility item costs, then solve the current order-level
# assignment (item costs + per-used-facility box fees) either exactly for small
# facility sets or greedily for larger sets. Scarce facility-item stock is
# therefore reserved for future expected demand rather than spent immediately.


def _artifact_rates(artifact, K, I):
    """Return a validated (K,I) preferred_rate array, or None if unusable."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    arr = data.get("preferred_rate")
    if arr is None:
        return None

    if hasattr(arr, "shape"):
        arr = np.asarray(arr, dtype=np.float64)
    elif isinstance(arr, (list, tuple)):
        arr = np.asarray(arr, dtype=np.float64)
    else:
        return None

    if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
        return None
    if not np.isfinite(arr).all():
        return None

    return arr


def _compute_shadow_cap(inst):
    """Reconstruct the same shadow-price upper bound used by the presolve."""
    c_arr = np.asarray(inst.c)
    K = c_arr.shape[0]

    if K > 1:
        min_real = np.min(c_arr[1:], axis=0)
        gap = np.maximum(0.0, c_arr[0] - min_real)
        max_gap = float(np.max(gap))
    else:
        max_gap = 0.0

    b_arr = np.asarray(inst.b)
    max_box = float(np.max(b_arr)) if b_arr.size else 0.0

    return max(max_gap + max_box, 1e-6)


def _build_item_costs(items, j, S, inst, rates, shadow_cap, t, T):
    """Return modified per-item facility costs, including scarcity penalties."""
    K = inst.n_facilities
    future_periods = max(0, T - t - 1)

    item_costs = []
    for item in items:
        row = []
        for k in range(K):
            if k == 0:
                row.append(float(inst.c[0, item, j]))
                continue

            stock = float(S[k, item])
            if stock <= 0:
                row.append(float("inf"))
                continue

            val = float(inst.c[k, item, j])

            if rates is not None and future_periods > 0:
                rate = float(rates[k, item])
                if rate > 0.0:
                    need = rate * future_periods
                    if stock < need:
                        coverage = stock / need
                        val += shadow_cap * (1.0 - coverage)

            row.append(val)

        item_costs.append(row)

    return item_costs


def _exact_assignment(items, item_costs, box):
    """Exact order-level assignment via facility subset enumeration."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    item_mins = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            cand = item_costs[idx][k]
            prev = arr[mask ^ lsb]
            arr[mask] = cand if cand < prev else prev
        item_mins.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            v = item_mins[idx][mask]
            if v >= float("inf"):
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

    assignment = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            cand = item_costs[idx][k]
            if cand < best_v - 1e-12 or (cand <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = cand
                best_k = k
            m ^= lsb
        assignment[item] = best_k

    return assignment


def _greedy_assignment(items, item_costs, box):
    """Greedy order-level assignment with bounded local improvement."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    assignment = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_v = float("inf")
        for k in range(K):
            cand = item_costs[idx][k] + (0.0 if k in used else box[k])
            if cand < best_v - 1e-12 or (cand <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = cand
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += item_costs[idx][a[item]]
        return total

    improved = True
    passes = 0
    while improved and passes < 6:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old_k = assignment[item]
            old_cost = total_cost(assignment)
            for k in range(K):
                if k == old_k:
                    continue
                new_assign = assignment.copy()
                new_assign[item] = k
                if total_cost(new_assign) < old_cost - 1e-12:
                    assignment = new_assign
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assignment.values())
        for old_k in used_facs:
            old_items = [item for item, kk in assignment.items() if kk == old_k]
            if not old_items:
                continue
            old_cost = total_cost(assignment)
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assignment.copy()
                for item in old_items:
                    new_assign[item] = new_k
                if total_cost(new_assign) < old_cost - 1e-12:
                    assignment = new_assign
                    improved = True
                    break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    K = inst.n_facilities
    I = S.shape[1] if hasattr(S, "shape") else len(S[0])

    rates = _artifact_rates(artifact, K, I)

    future_periods = max(0, T - t - 1)
    if rates is not None and future_periods > 0:
        shadow_cap = _compute_shadow_cap(inst)
    else:
        shadow_cap = 0.0

    item_costs = _build_item_costs(items, j, S, inst, rates, shadow_cap, t, T)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        return _exact_assignment(items, item_costs, box)

    return _greedy_assignment(items, item_costs, box)