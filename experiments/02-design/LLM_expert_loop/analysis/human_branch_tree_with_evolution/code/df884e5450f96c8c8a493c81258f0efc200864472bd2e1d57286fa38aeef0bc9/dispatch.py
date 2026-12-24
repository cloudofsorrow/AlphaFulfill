# DISPATCH_STRATEGY: Treat the presolve preferred_rate[k,i] as the expected
# per-period target. For each real facility/item, compare live stock S[k,i]
# against the remaining expected target rate*rem. When stock is below target,
# impose a per-unit scarcity penalty equal to a recomputed Lagrangian shadow
# cap times the fractional shortage. Then choose an order-level assignment
# minimizing immediate variable cost + per-facility box fee + scarcity
# penalties. Exact subset enumeration is used when K <= 12; otherwise a
# greedy + local-search assignment is used.



def _extract_rates(artifact, K, I):
    """Return validated float64 preferred_rate array, or None if unusable."""
    if artifact is None:
        return None

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    rates = data.get("preferred_rate")
    if rates is None:
        return None

    try:
        arr = np.asarray(rates, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if arr.shape != (K, I) or not np.isfinite(arr).all():
        return None

    return arr


def _compute_shadow_cap(inst):
    """Recompute the same global dual-price upper bound used by presolve."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.shape[0] > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _build_item_costs(inst, j, items, S, rates, shadow_cap, rem):
    """Return item_costs[idx][k] = c[k,i,j] + scarcity_penalty."""
    K = int(inst.n_facilities)
    I = int(S.shape[1])

    S_arr = np.asarray(S, dtype=np.float64)
    if rates is None:
        rate_arr = np.zeros((K, I), dtype=np.float64)
    else:
        rate_arr = np.asarray(rates, dtype=np.float64)

    BIG = 1e30

    penalty = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            stock = float(S_arr[k, i])
            if stock <= 0.0:
                penalty[k, i] = BIG
                continue

            target = float(rate_arr[k, i]) * float(rem)
            if target > 1e-9 and stock < target:
                frac = 1.0 - stock / target
                penalty[k, i] = shadow_cap * max(0.0, min(1.0, frac))

    item_costs = []
    for item in items:
        arr = []
        for k in range(K):
            cost = float(inst.c[k, item, j])
            if k > 0:
                cost += float(penalty[k, item])
            arr.append(cost)
        item_costs.append(arr)

    return item_costs


def _solve_assignment_exact(items, box, item_costs):
    """Exact subset enumeration over facilities, including the per-facility box fee."""
    K = len(box)
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_for_item = []
    for arr in item_costs:
        bfi = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            best_val = arr[k]
            if bfi[prev] < best_val:
                best_val = bfi[prev]
            bfi[mask] = best_val
        best_for_item.append(bfi)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for bfi in best_for_item:
            total += bfi[mask]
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
        arr = item_costs[idx]
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -mask if False else m & -m
            k = lsb.bit_length() - 1
            val = arr[k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assignment[item] = best_k

    return assignment


def _solve_assignment_greedy(items, box, item_costs):
    """Greedy order-level insertion plus local search for larger K."""
    K = len(box)
    assignment = {}
    used = set()

    for idx, item in enumerate(items):
        arr = item_costs[idx]
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = arr[k] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += item_costs[idx][a[item]]
        return total

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves
        for idx, item in enumerate(items):
            old_k = assignment[item]
            for k in range(K):
                if k == old_k:
                    continue
                new_assign = assignment.copy()
                new_assign[item] = k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assignment = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge all items from one used facility into another
        used_facs = set(assignment.values())
        for old_k in used_facs:
            items_old = [item for item in items if assignment[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assignment.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assignment = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])

    rates = _extract_rates(artifact, K, I)
    rem = max(1, int(T) - int(t))
    shadow_cap = _compute_shadow_cap(inst)

    item_costs = _build_item_costs(inst, j, items, S, rates, shadow_cap, rem)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        return _solve_assignment_exact(items, box, item_costs)
    else:
        return _solve_assignment_greedy(items, box, item_costs)