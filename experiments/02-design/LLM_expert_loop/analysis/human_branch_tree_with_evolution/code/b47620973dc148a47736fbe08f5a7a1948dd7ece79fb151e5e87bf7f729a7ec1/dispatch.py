# DISPATCH_STRATEGY: Use presolve bid prices as opportunity costs, scaled by a
# remaining-horizon coverage ratio derived from current stock, initial stock,
# expected remaining demand, and initial expected demand. Then solve the current
# order-level assignment exactly (for small K) or by greedy/local search with
# per-facility box fees, respecting live inventory and fallback facility 0.

def _extract_bid_prices(artifact, K, I):
    """Return a validated (K, I) float bid-price array from the artifact."""
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    bp = data.get("bid_price", None)
    if bp is None:
        return np.zeros((K, I), dtype=np.float64)

    bp = np.array(bp, dtype=np.float64, copy=True)
    if bp.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    if not np.all(np.isfinite(bp)):
        bp = np.nan_to_num(bp, nan=0.0, posinf=0.0, neginf=0.0)

    # Facility 0 is fallback and always has zero opportunity cost.
    if K > 0:
        bp[0, :] = 0.0

    return bp


def _compute_demand_rates(inst, items):
    """Compute expected per-period demand probability for the given items."""
    rates = {item: 0.0 for item in items}
    item_set = set(items)

    for q2, ot in enumerate(inst.order_types):
        if item_set.isdisjoint(ot):
            continue
        lam_sum = float(np.sum(inst.lam[q2]))
        if lam_sum <= 0.0:
            continue
        for item in item_set:
            if item in ot:
                rates[item] += lam_sum

    return rates


def _build_costs(inst, q, j, S, bid, t, T, rates):
    """Build item-cost matrix and box-fee vector for the current order."""
    items = [int(x) for x in inst.order_types[q]]
    n = len(items)
    K = inst.n_facilities

    item_costs = np.full((K, n), np.inf, dtype=np.float64)
    future_periods = max(0.0, float(T - t - 1))
    total_periods = max(1.0, float(T))

    for idx, item in enumerate(items):
        rate = rates.get(item, 0.0)

        S_i = 0.0
        S0_i = 0.0
        for k in range(1, K):
            S_i += float(S[k, item])
            S0_i += float(inst.S[k, item])

        D_future = future_periods * rate
        D_total = total_periods * rate

        if S_i <= 0.0:
            scale = 0.0
        elif D_future <= 1e-12:
            scale = 0.0
        elif S0_i <= 1e-12 or D_total <= 1e-12:
            scale = 1.0
        else:
            # Evaluate scarcity after hypothetically consuming one unit of this item.
            S_post = max(S_i - 1.0, 1e-9)
            coverage_post = S_post / D_future
            initial_coverage = S0_i / D_total

            if initial_coverage <= 1e-12:
                scale = 1.0
            else:
                scale = initial_coverage / coverage_post
                scale = min(3.0, max(0.1, scale))

        for k in range(K):
            if k == 0:
                item_costs[k, idx] = float(inst.c[0, item, j])
            else:
                if float(S[k, item]) > 0.0:
                    item_costs[k, idx] = (
                        float(inst.c[k, item, j]) + float(bid[k, item]) * scale
                    )

    box_fees = [float(inst.b[k, j]) for k in range(K)]
    return items, item_costs, box_fees


def _solve_assignment_exact(items, item_costs, box_fees, K):
    """Exact subset enumeration over facilities. Used only for small K."""
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_fees[k]

    skip_extra_facilities = min(box_fees) >= 0.0

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        if skip_extra_facilities and popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best_item = np.inf
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                v = item_costs[k, idx]
                if v < best_item:
                    best_item = v
                m ^= lsb

            if not np.isfinite(best_item):
                feasible = False
                break

            total += best_item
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
            v = item_costs[k, idx]
            if v < best_c - 1e-12 or (v <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = v
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _solve_assignment_greedy(items, item_costs, box_fees, K):
    """Greedy assignment plus local search for larger K."""
    n = len(items)
    assign = {}
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            v = item_costs[k, idx]
            if not np.isfinite(v):
                continue
            cost = v + (0.0 if k in used else box_fees[k])
            if cost < best_cost - 1e-12 or (cost <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cost
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set(a.values())
        total = sum(box_fees[k] for k in used_set)
        for idx, k in a.items():
            total += item_costs[k, idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Reassign one item at a time.
        for idx in range(n):
            old_k = assign[idx]
            for k in range(K):
                if k == old_k:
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

        # Try moving every item currently assigned to one used facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [idx for idx, k in assign.items() if k == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for idx in items_old:
                    new_assign[idx] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: k for idx, k in assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    q = int(q)
    j = int(j)
    K = int(inst.n_facilities)
    I = int(S.shape[1])

    bid = _extract_bid_prices(artifact, K, I)
    items = [int(x) for x in inst.order_types[q]]
    rates = _compute_demand_rates(inst, items)
    items, item_costs, box_fees = _build_costs(inst, q, j, S, bid, t, T, rates)

    if K <= 12:
        return _solve_assignment_exact(items, item_costs, box_fees, K)

    return _solve_assignment_greedy(items, item_costs, box_fees, K)