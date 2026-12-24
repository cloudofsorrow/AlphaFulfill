# DISPATCH_STRATEGY: Use the fixed presolve Artifact "preferred_rate" as a scarcity target.
# Since t is 0-based and the current order consumes stock in the current period, the stock
# should only be protected for future periods after this one: max(0, T - t - 1).
# For each real facility/item, compare live stock to preferred_rate[k,i] * future_periods.
# If stock is below that target, add a capped scarcity penalty, where the cap is the maximum
# per-unit value the item can save versus facility 0 (variable plus positive box-fee saving).
# Then an exact/greedy order-level assignment minimizes item cost plus scarcity penalties
# plus per-order box fees, consolidating items when profitable.
def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref = _load_artifact(artifact, K, I)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    shadow_cap = _shadow_cap(c, b)

    # Only periods after the current order can benefit from protecting inventory.
    future_periods = float(max(0, T - t - 1))

    caps = {}
    for k in range(1, K):
        for item in items:
            caps[(k, item)] = _item_value_cap(c, b, k, item)

    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            stock = float(S_arr[k, item])

            if k > 0 and stock <= 0.0:
                row.append(float("inf"))
                continue

            cost = float(c[k, item, j])

            if k > 0 and pref is not None and future_periods > 0.0:
                target = float(pref[k, item]) * future_periods
                if target > stock + 1e-12 and target > 1e-12:
                    raw_penalty = shadow_cap * (1.0 - stock / target)
                    cap = caps[(k, item)]
                    if cap > 0.0:
                        cost += min(raw_penalty, cap)

            row.append(cost)
        item_cost.append(row)

    if K <= 12:
        return _solve_order_exact(items, j, item_cost)
    return _solve_order_greedy(items, j, item_cost)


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


def _shadow_cap(c, b):
    K = c.shape[0]
    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _item_value_cap(c, b, k, item):
    vals = c[0, item, :] - c[k, item, :] + np.maximum(0.0, b[0, :] - b[k, :])
    return float(max(0.0, np.max(vals)))


def _solve_order_exact(items, j, item_cost):
    K = len(item_cost)
    n = len(items)
    limit = 1 << K

    box = [float(inst.b[k, j]) for k in range(K)]
    box_sum = [0.0] * limit
    popcount = [0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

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
        if popcount[mask] > n:
            continue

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

        if feasible:
            better = total < best_cost - 1e-12
            if not better and best_mask != 0 and abs(total - best_cost) <= 1e-12:
                better = popcount[mask] < popcount[best_mask]
            if better:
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