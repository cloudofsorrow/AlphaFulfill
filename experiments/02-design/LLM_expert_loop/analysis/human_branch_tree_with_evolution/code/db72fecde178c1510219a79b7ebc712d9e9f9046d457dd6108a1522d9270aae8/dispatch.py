# DISPATCH_STRATEGY:
# Build item-to-facility costs as variable cost c[k,i,j] plus an opportunity
# penalty bid_per_demand[k,i] * expected_future_demand_i for real facilities
# with positive current stock. Facility 0 has zero opportunity penalty and is
# always available; real facilities without stock are unavailable. Solve the
# order-level assignment minimizing the sum of those item costs plus the actual
# per-order box fees b[k,j] for every facility actually used.
#
# For K <= 12 and at most 24 order items, an exact dynamic program over the set
# of used facilities is used; otherwise a greedy assignment followed by local
# search is used. Ties are broken by lower total cost, then fewer fallback items,
# then more real facilities used, then a deterministic item-ordered facility
# tuple. Non-finite bid entries are treated as zero opportunity penalties.


def _get_bid_matrix(artifact, K, I, inst=None):
    """Return a validated bid_per_demand matrix of shape (K,I), zeros on malformed artifacts."""
    try:
        data = artifact_data(artifact, None)
    except Exception:
        try:
            data = getattr(artifact, "data", None)
        except Exception:
            data = None

    bid = np.zeros((K, I), dtype=np.float64)
    if not isinstance(data, dict):
        return bid

    arr = data.get("bid_per_demand")
    if arr is None:
        return bid

    try:
        arr = np.asarray(arr, dtype=np.float64)
        if arr.shape == (K, I):
            bid = arr.copy()
        elif arr.shape == (K - 1, I):
            bid[1:, :] = arr
        elif arr.size == K * I:
            bid = arr.reshape(K, I).copy()
        else:
            return bid
    except Exception:
        bid = np.zeros((K, I), dtype=np.float64)

    bid = np.where(np.isfinite(bid), bid, 0.0)
    bid[0, :] = 0.0

    if K > 1:
        bid[1:, :] = np.maximum(bid[1:, :], 0.0)
        if inst is not None:
            c = np.asarray(inst.c, dtype=np.float64)
            b = np.asarray(inst.b, dtype=np.float64)
            fallback = c[0]
            real_min = np.min(c[1:], axis=0)
            max_var_gap = float(np.max(np.maximum(0.0, fallback - real_min)))
            max_box = float(np.max(b)) if b.size else 0.0
            cap = max(max_var_gap + max_box, 1e-6)
            bid[1:, :] = np.minimum(bid[1:, :], cap)

    return bid


def _expected_future_demand(inst, items, H):
    """Return expected number of future arrivals containing each requested item."""
    if H <= 0:
        return {}

    lam = np.asarray(inst.lam, dtype=np.float64)
    row_sum = lam.sum(axis=1)

    order_sets = [set(inst.order_types[q]) for q in range(len(inst.order_types))]
    future = {}
    for item in items:
        a = 0.0
        for q, oset in enumerate(order_sets):
            if item in oset:
                a += float(row_sum[q])
        future[item] = a * H
    return future


def _build_item_costs(inst, items, j, S, bid, future_demand):
    K = inst.n_facilities
    costs = []
    for idx, item in enumerate(items):
        row = [float("inf")] * K
        for k in range(K):
            val = float(inst.c[k, item, j])
            if not np.isfinite(val):
                continue
            if k == 0:
                row[k] = val
            elif S[k, item] > 0:
                row[k] = val + bid[k, item] * future_demand.get(item, 0.0)
        costs.append(row)

    box = [float(inst.b[k, j]) for k in range(K)]
    return costs, box


def _assignment_cost(assign, items, costs, box):
    used = set(assign.values())
    total = sum(box[k] for k in used)
    for idx, item in enumerate(items):
        total += costs[idx][assign[item]]
    return total


def _solve_assignment(inst, items, j, costs, box):
    n = len(items)
    K = inst.n_facilities

    def better_tuple(new_t, new_cost, old_t, old_cost):
        if old_t is None:
            return True
        if new_cost < old_cost - 1e-12:
            return True
        if new_cost > old_cost + 1e-12:
            return False

        new_fb = sum(1 for k in new_t if k == 0)
        old_fb = sum(1 for k in old_t if k == 0)
        if new_fb < old_fb:
            return True
        if new_fb > old_fb:
            return False

        new_real = len({k for k in new_t if k > 0})
        old_real = len({k for k in old_t if k > 0})
        if new_real > old_real:
            return True
        if new_real < old_real:
            return False

        return new_t < old_t

    def tie_k_better(k, best_k, used):
        if best_k < 0:
            return True
        if k == best_k:
            return False
        if k > 0 and best_k == 0:
            return True
        if k == 0 and best_k > 0:
            return False
        if k > 0 and best_k > 0:
            k_used = k in used
            b_used = best_k in used
            if k_used != b_used:
                return not k_used
            return k < best_k
        return k < best_k

    # Exact order-level assignment by dynamic programming over used-facility masks.
    if K <= 12 and n <= 24:
        dp = {0: (0.0, ())}
        for idx, item in enumerate(items):
            ndp = {}
            for mask, (cost, ass_tuple) in dp.items():
                for k in range(K):
                    val = costs[idx][k]
                    if not np.isfinite(val):
                        continue

                    has_box = (mask >> k) & 1
                    add = val + (0.0 if has_box else box[k])
                    if not np.isfinite(add):
                        continue

                    nmask = mask | (1 << k)
                    ncost = cost + add
                    nass = ass_tuple + (k,)

                    old_state = ndp.get(nmask)
                    if old_state is None or better_tuple(nass, ncost, old_state[1], old_state[0]):
                        ndp[nmask] = (ncost, nass)
            dp = ndp
            if not dp:
                break

        if dp:
            best_t = None
            best_cost = float("inf")
            for cost, ass_tuple in dp.values():
                if better_tuple(ass_tuple, cost, best_t, best_cost):
                    best_t = ass_tuple
                    best_cost = cost
            if best_t is not None:
                return {item: best_t[idx] for idx, item in enumerate(items)}

        return {item: 0 for item in items}

    def better_assignment(new_assign, new_cost, old_assign, old_cost):
        if old_assign is None:
            return True
        new_t = tuple(new_assign[it] for it in items)
        old_t = tuple(old_assign[it] for it in items)
        return better_tuple(new_t, new_cost, old_t, old_cost)

    assignment = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = -1
        best_inc = float("inf")
        for k in range(K):
            val = costs[idx][k]
            if not np.isfinite(val):
                continue
            inc = val + (0.0 if k in used else box[k])
            if not np.isfinite(inc):
                continue
            if (best_k < 0 or
                    inc < best_inc - 1e-12 or
                    (abs(inc - best_inc) <= 1e-12 and tie_k_better(k, best_k, used))):
                best_k = k
                best_inc = inc
        if best_k < 0:
            best_k = 0
        assignment[item] = best_k
        used.add(best_k)

    current_cost = _assignment_cost(assignment, items, costs, box)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old_k = assignment[item]
            for k in range(K):
                if k == old_k:
                    continue
                val = costs[idx][k]
                if not np.isfinite(val):
                    continue
                new_assignment = assignment.copy()
                new_assignment[item] = k
                new_cost = _assignment_cost(new_assignment, items, costs, box)
                if np.isfinite(new_cost) and better_assignment(new_assignment, new_cost, assignment, current_cost):
                    assignment = new_assignment
                    current_cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = list(set(assignment.values()))
        for old_k in used_facs:
            item_indices = [idx for idx, item in enumerate(items) if assignment[item] == old_k]
            if not item_indices:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not np.isfinite(costs[idx][new_k]) for idx in item_indices):
                    continue

                new_assignment = assignment.copy()
                for idx in item_indices:
                    new_assignment[items[idx]] = new_k
                new_cost = _assignment_cost(new_assignment, items, costs, box)
                if np.isfinite(new_cost) and better_assignment(new_assignment, new_cost, assignment, current_cost):
                    assignment = new_assignment
                    current_cost = new_cost
                    improved = True
                    break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = inst.S.shape[1]

    bid = _get_bid_matrix(artifact, K, I, inst)
    H = max(T - t - 1, 0)

    future_demand = _expected_future_demand(inst, items, H)
    costs, box = _build_item_costs(inst, items, j, S, bid, future_demand)

    return _solve_assignment(inst, items, j, costs, box)