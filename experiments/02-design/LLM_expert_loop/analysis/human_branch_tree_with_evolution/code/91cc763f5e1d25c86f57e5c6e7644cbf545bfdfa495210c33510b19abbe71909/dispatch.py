# DISPATCH_STRATEGY:
# Build adjusted per-item costs = variable shipping cost plus a scarcity penalty.
# The penalty is triggered when live stock S[k,i] is below the protected target
# preferred_rate[k,i]*(T-t) from the artifact. In that case we add
# scarcity_price[k,i] * min(1.0, (target - S[k,i])/target).
# Then solve the order-level assignment with per-order box fees b[k,j] by exact
# facility-subset enumeration for small K, otherwise by greedy + local search.
# The artifact is explicitly consumed and is the primary signal for conserving
# scarce real facility-item resources.

def _extract_artifact_signal(artifact, K, I):
    """Return (preferred_rate, scarcity_price) float64 arrays, or (None, None)."""
    data = artifact_data(artifact, None)
    if data is None or not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    price_raw = data.get("scarcity_price")
    if pref_raw is None or price_raw is None:
        return None, None

    if not isinstance(pref_raw, (np.ndarray, list, tuple)) or not isinstance(price_raw, (np.ndarray, list, tuple)):
        return None, None

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        price = np.asarray(price_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None, None

    if pref.shape != (K, I) or price.shape != (K, I):
        return None, None

    if not (np.isfinite(pref).all() and np.isfinite(price).all()):
        return None, None

    pref = np.maximum(pref, 0.0)
    price = np.maximum(price, 0.0)
    return pref, price


def _assignment_cost(assign, items, adj_c, box):
    total = 0.0
    used = set()
    for item in items:
        k = assign[item]
        total += adj_c[k][item]
        used.add(k)
    for k in used:
        total += box[k]
    return total


def _assign_exact(items, adj_c, box):
    """Exact facility-subset enumeration for small problem sizes."""
    n = len(items)
    K = len(box)
    limit = 1 << K

    # item_costs[item][mask] = min adjusted item cost using any facility in mask
    item_costs = []
    for item in items:
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = adj_c[k][item]
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs.append(arr)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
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

    assign = {}
    for item in items:
        best_k = 0
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = adj_c[k][item]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _assign_greedy(items, adj_c, box):
    """Greedy fixed-charge assignment followed by local improvement."""
    K = len(box)
    assign = {}
    used = set()

    # Initial greedy insertion
    for item in items:
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = adj_c[k][item]
            if val >= float("inf"):
                continue
            candidate = val + (0.0 if k in used else box[k])
            if candidate < best_val - 1e-12 or (candidate <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = candidate
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    current = _assignment_cost(assign, items, adj_c, box)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        # Try moving one item to another facility
        for item in items:
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if adj_c[k][item] >= float("inf"):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(new_assign, items, adj_c, box)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Try moving all items currently assigned to one facility to another facility
        for old_k in list(set(assign.values())):
            items_old = [it for it in items if assign[it] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for it in items_old:
                    if adj_c[new_k][it] >= float("inf"):
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for it in items_old:
                    new_assign[it] = new_k
                cost = _assignment_cost(new_assign, items, adj_c, box)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {item: int(k) for item, k in assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=np.float64)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    remaining = max(0, T - t)

    pref, price = _extract_artifact_signal(artifact, K, I)
    if pref is None or price is None:
        pref = np.zeros((K, I), dtype=np.float64)
        price = np.zeros((K, I), dtype=np.float64)

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    adj_c = np.empty((K, I), dtype=np.float64)

    # Facility 0 has unlimited stock and no scarcity penalty.
    adj_c[0, :] = c_arr[0, :, j].astype(np.float64)

    # Real facilities
    for k in range(1, K):
        for i in range(I):
            stock = float(S_arr[k, i])
            if stock <= 1e-12:
                adj_c[k, i] = float("inf")
                continue

            val = float(c_arr[k, i, j])

            target = float(pref[k, i]) * remaining
            if target > 1e-12 and stock < target:
                shortage = target - stock
                ratio = shortage / target
                if ratio > 1.0:
                    ratio = 1.0
                val += float(price[k, i]) * ratio

            adj_c[k, i] = val

    box = [float(b_arr[k, j]) for k in range(K)]

    if K <= 15 and (1 << K) * len(items) <= 800000:
        return _assign_exact(items, adj_c, box)
    return _assign_greedy(items, adj_c, box)