# DISPATCH_STRATEGY: Convert the presolve preferred_rate into a remaining
# target for each real facility/item: target = preferred_rate[k,i] * (T - t).
# If current stock is below that target, we add a scarcity penalty
# shadow_cap * (1 - stock / target) to the item's variable cost. Facilities
# with zero stock are infeasible. Then we solve the order-level assignment with
# per-order box fees (exact subset enumeration for small K, greedy+local search
# otherwise). The artifact is used directly through artifact_data(); if it is
# missing or malformed, the policy falls back to pure cost+stock assignment.

INF = 1e30


def _estimate_shadow_cap(inst):
    """Upper bound on marginal value of a real unit, same spirit as presolve."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.ndim == 3 and c.shape[0] > 1:
        gap = np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0)))
    else:
        gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(gap + max_box, 1e-6)


def _get_preferred_rate(artifact, K, I):
    """Return a valid (K, I) preferred_rate array, else None."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pr = data.get("preferred_rate")
    if pr is None:
        return None

    try:
        pr = np.asarray(pr, dtype=np.float64)
    except Exception:
        return None

    if pr.shape != (K, I) or not np.isfinite(pr).all():
        return None

    return np.clip(pr, 0.0, None)


def _build_item_cost(inst, S, j, items, R, pr):
    """Return item_cost[idx][k] = adjusted variable cost for item idx to facility k."""
    c = np.asarray(inst.c, dtype=np.float64)
    K = S.shape[0]

    shadow = _estimate_shadow_cap(inst)
    item_cost = []

    for idx, item in enumerate(items):
        row = []
        for k in range(K):
            if k == 0:
                row.append(float(c[0, item, j]))
            else:
                stock = float(S[k, item])
                if stock <= 0.0:
                    row.append(INF)
                    continue

                cost = float(c[k, item, j])
                if pr is not None:
                    rate = float(pr[k, item])
                    if rate > 1e-12:
                        target = rate * R
                        if target > 1e-9:
                            ratio = stock / target
                            if ratio < 1.0:
                                cost += shadow * (1.0 - ratio)
                row.append(cost)
        item_cost.append(row)

    return item_cost


def _exact_assignment(item_cost, box, items):
    """Exact subset enumeration over facilities; used when K <= 12."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    total_min = [0.0] * limit
    for row in item_cost:
        min_val = [float("inf")] * limit
        min_val[0] = float("inf")
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = row[k]
            min_val[mask] = val if val < min_val[prev] else min_val[prev]

        for mask in range(1, limit):
            total_min[mask] += min_val[mask]

    best_mask = 0
    best_cost = float("inf")
    for mask in range(1, limit):
        if popcount[mask] > n:
            continue
        total = box_sum[mask] + total_min[mask]
        if total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        row = item_cost[idx]
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = row[k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(item_cost, box, items):
    """Greedy + local search order assignment for larger K."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for idx, item in enumerate(items):
            total += item_cost[idx][assign[item]]
        return total

    best_assign = None
    best_cost = float("inf")

    # Try assigning all items to a single facility.
    for k in range(K):
        total = box[k]
        feasible = True
        assign = {}
        for idx, item in enumerate(items):
            val = item_cost[idx][k]
            if val >= INF:
                feasible = False
                break
            total += val
            assign[item] = k
        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_assign = assign

    # Sequential greedy opening facilities as needed.
    used = set()
    assign = {}
    total = 0.0
    for idx, item in enumerate(items):
        row = item_cost[idx]
        best_k = 0
        best_c = float("inf")
        for k in range(K):
            val = row[k] + (0.0 if k in used else box[k])
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)
        total += best_c

    if best_assign is None or total < best_cost - 1e-12:
        best_cost = total
        best_assign = assign.copy()

    if best_assign is None:
        best_assign = {item: 0 for item in items}
        best_cost = total_cost(best_assign)

    assign = best_assign.copy()
    current = total_cost(assign)

    improved = True
    passes = 0
    while improved and passes < 10:
        improved = False
        passes += 1

        # Move one item to another facility.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                new_cost = total_cost(new_assign)
                if new_cost < current - 1e-12:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge all items from one used facility into another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                new_cost = total_cost(new_assign)
                if new_cost < current - 1e-12:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    R = max(1, int(T - t))

    preferred_rate = _get_preferred_rate(artifact, K, I)
    item_cost = _build_item_cost(inst, S_arr, j, items, R, preferred_rate)

    b = np.asarray(inst.b, dtype=np.float64)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        allocation = _exact_assignment(item_cost, box, items)
    else:
        allocation = _greedy_assignment(item_cost, box, items)

    if allocation is None:
        allocation = {item: 0 for item in items}

    return allocation