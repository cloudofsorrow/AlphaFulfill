# DISPATCH_STRATEGY: Use the fixed presolve Artifact "preferred_rate" as a future-scarcity target.
# For each real facility/item, the target for the remaining future periods is preferred_rate[k,i] * (T - t - 1).
# If current live stock is below that target, a scarcity penalty is added to the item cost. The penalty is
# truncated by the expected per-unit value of that facility-item, where the expected value is computed from
# the static arrival probabilities rather than the worst-case region value. Assignment then solves the
# order-level item-assignment problem with per-order box fees, consolidating items when beneficial.
def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref = _load_artifact(artifact, K, I)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    # Only periods after the current arrival are future periods for which stock should be protected.
    future_periods = T - t - 1
    remaining = float(max(0, future_periods))

    caps = _compute_item_caps(c, b, items, remaining)

    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            stock = float(S_arr[k, item])

            if k > 0 and stock <= 0.0:
                row.append(float("inf"))
                continue

            cost = float(c[k, item, j])

            if k > 0 and pref is not None and remaining > 0.0:
                target = float(pref[k, item]) * remaining
                if target > stock + 1e-12 and target > 1e-12:
                    raw_penalty = shadow_cap * (1.0 - stock / target)
                    cap = caps.get((k, item), 0.0)
                    if cap > 0.0:
                        cost += max(0.0, min(raw_penalty, cap))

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
        pref = np.array(pref, dtype=np.float64, copy=True)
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


def _compute_item_caps(c, b, items, remaining):
    """Expected per-unit future value for current items, weighted by arrival rates."""
    if remaining <= 0.0:
        return {}

    K = c.shape[0]
    J = b.shape[1]
    lam = np.asarray(inst.lam, dtype=np.float64)
    order_types = inst.order_types

    q_for_item = {item: [] for item in items}
    for q, ot in enumerate(order_types):
        for item in items:
            if item in ot:
                q_for_item[item].append(q)

    caps = {}
    for k in range(1, K):
        for item in items:
            num = 0.0
            den = 0.0
            for q in q_for_item[item]:
                for j in range(J):
                    d = float(lam[q, j])
                    if d <= 1e-12:
                        continue

                    saving = float(c[0, item, j] - c[k, item, j] + max(0.0, b[0, j] - b[k, j]))
                    if saving > 0.0:
                        num += d * saving
                    den += d

            caps[(k, item)] = num / den if den > 1e-12 else 0.0

    return caps


def _solve_order_exact(items, j, item_cost):
    K = len(item_cost)
    n = len(items)
    limit = 1 << K

    pop = [0] * limit
    for mask in range(1, limit):
        pop[mask] = pop[mask >> 1] + (mask & 1)

    box = [float(inst.b[k, j]) for k in range(K)]
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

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
    best_pop = K + 1

    for mask in range(1, limit):
        total = box_sum[mask]
        if total > best_cost + 1e-12:
            continue

        feasible = True
        for arr in item_mask_cost:
            v = arr[mask]
            if v >= float("inf"):
                feasible = False
                break
            total += v
            if total > best_cost + 1e-12:
                feasible = False
                break

        if feasible:
            if total < best_cost - 1e-12 or (abs(total - best_cost) <= 1e-12 and pop[mask] < best_pop):
                best_cost = total
                best_mask = mask
                best_pop = pop[mask]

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

    # In rare numerical cases, the enumerated mask may contain a facility not used by any item.
    # If so, rebuild from the actually used facilities.
    used = set(assign.values())
    if len(used) != pop[best_mask]:
        actual_mask = 0
        for k in used:
            actual_mask |= (1 << k)

        assign = {}
        for idx, item in enumerate(items):
            best_k = 0
            best_c = float("inf")
            m = actual_mask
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
    box = [float(inst.b[k, j]) for k in range(K)]

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            if item_cost[k][idx] == float("inf"):
                continue
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items):
            total += item_cost[a[item]][idx]
        return total

    def used_count(a):
        return len(set(a.values()))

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

                if cost < current - 1e-12 or (
                    abs(cost - current) <= 1e-12 and used_count(new_assign) < used_count(assign)
                ):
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

                if cost < current - 1e-12 or (
                    abs(cost - current) <= 1e-12 and used_count(new_assign) < used_count(assign)
                ):
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign