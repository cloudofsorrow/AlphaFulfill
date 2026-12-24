# DISPATCH_STRATEGY: Use the fixed presolve Artifact "preferred_rate" as a scarcity shadow-price signal.
# For each real facility/item, compare current stock S[k,i] to preferred_rate[k,i]*(T-t).
# If stock is below target, add a penalty derived from the implied shadow price:
# penalty = shadow_cap * (1 - S/target). This makes scarce facility-item combinations
# more expensive, then an order-level assignment minimizes variable cost + scarcity penalties
# plus per-facility box fees. The order-level assignment consolidates items when possible
# and splits only when scarcity or variable costs justify extra box fees.
def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref = _load_artifact(artifact, K, I)
    shadow_cap = _shadow_cap()
    remaining = max(1, T - t)

    # Build adjusted per-item cost for each facility: c[k,i,j] plus a scarcity penalty.
    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            stock = float(S_arr[k, item])

            # Real facilities with no stock are infeasible for this item.
            if k > 0 and stock <= 0.0:
                row.append(float("inf"))
                continue

            cost = float(inst.c[k, item, j])

            if k > 0 and pref is not None:
                target = float(pref[k, item]) * remaining
                if target > stock and target > 1e-12:
                    cost += shadow_cap * (1.0 - stock / target)

            row.append(cost)
        item_cost.append(row)

    return _solve_order(items, j, item_cost)


def _load_artifact(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref.ndim != 2 or pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None

    pref = np.maximum(pref, 0.0)
    if K > 0:
        pref[0, :] = 0.0

    return pref


def _shadow_cap():
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _solve_order(items, j, item_cost):
    if len(item_cost) <= 12:
        return _solve_order_exact(items, j, item_cost)
    return _solve_order_greedy(items, j, item_cost)


def _solve_order_exact(items, j, item_cost):
    K = len(item_cost)
    n = len(items)
    limit = 1 << K

    box = [float(inst.b[k, j]) for k in range(K)]
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    # For each item, min adjusted cost among facilities in every subset mask.
    item_mask_cost = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = item_cost[k][idx]
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_mask_cost.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_mask_cost:
            v = arr[mask]
            if v == float("inf"):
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
        best_k = -1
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


def _solve_order_greedy(items, j, item_cost):
    K = len(item_cost)
    n = len(items)
    box = [float(inst.b[k, j]) for k in range(K)]

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = -1
        best_val = float("inf")
        for k in range(K):
            if item_cost[k][idx] == float("inf"):
                continue
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        if best_k < 0:
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items):
            total += item_cost[a[item]][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Try moving one item to a different facility.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if item_cost[k][idx] == float("inf"):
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

        # Try moving all items currently served by one facility to another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_idxs = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            if not old_idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(item_cost[new_k][idx] == float("inf") for idx in old_idxs):
                    continue
                new_assign = assign.copy()
                for idx in old_idxs:
                    new_assign[items[idx]] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign