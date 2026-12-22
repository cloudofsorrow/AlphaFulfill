# DISPATCH_STRATEGY:
# Interpret the presolve Artifact as capacity-aware expected per-period target rates
# preferred_rate[k,i]. For the current order, each real facility/item option is given
# an opportunity-cost penalty when current stock S[k,i] is below the remaining target
# preferred_rate[k,i] * (T - t). The penalty is scaled by a local shadow cap derived
# from current order fallback-cost gaps and box fees. We then solve an order-level
# assignment to minimize adjusted per-item costs plus per-order facility box fees,
# using greedy multi-start local search. Facility 0 is always allowed and is treated
# as the fallback. If the Artifact is missing or malformed, the policy deliberately
# falls back to current-cost order-level assignment without scarcity penalties.


def _valid_preferred_rate(artifact, K, I):
    """Return a cleaned K x I preferred_rate array, or None if invalid."""
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref = np.array(pref, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        return None

    if pref.ndim != 2 or pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None

    pref = np.clip(pref, 0.0, None)
    pref[0, :] = 0.0
    return pref


def _shadow_scale_from_order(inst, items, j):
    """Local shadow cap for the current order: max fallback variable gap + max box fee."""
    c = np.asarray(inst.c)
    b = np.asarray(inst.b)
    K = inst.n_facilities

    max_gap = 0.0
    if K > 1:
        for item in items:
            fallback_cost = float(c[0, item, j])
            if not np.isfinite(fallback_cost):
                fallback_cost = 1e12
            real_costs = [
                float(c[k, item, j])
                for k in range(1, K)
                if np.isfinite(c[k, item, j])
            ]
            if real_costs:
                gap = max(0.0, fallback_cost - min(real_costs))
                max_gap = max(max_gap, gap)

    max_box = 0.0
    for k in range(K):
        v = float(b[k, j])
        if np.isfinite(v):
            max_box = max(max_box, v)

    return max(max_gap + max_box, 1e-6)


def _build_adjusted_cost(inst, S, items, j, pref, t, T):
    """Return adjusted cost array (K x n) and a list of allowed facilities per item."""
    c = np.asarray(inst.c)
    K = inst.n_facilities
    n = len(items)
    R = max(float(T - t), 1.0)

    shadow = _shadow_scale_from_order(inst, items, j)

    adj = np.full((K, n), np.inf, dtype=np.float64)
    allowed = []

    for idx, item in enumerate(items):
        allowed_k = [0]

        fallback_cost = float(c[0, item, j])
        if not np.isfinite(fallback_cost):
            fallback_cost = 1e12
        adj[0, idx] = fallback_cost

        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 0:
                continue

            val = float(c[k, item, j])
            if not np.isfinite(val):
                continue

            if pref is not None:
                rate = float(pref[k, item])
                if rate > 0.0:
                    target = rate * R
                    if target > 0.0:
                        coverage = min(stock, target) / target
                        if coverage < 1.0:
                            val += shadow * (1.0 - coverage)

            adj[k, idx] = val
            allowed_k.append(k)

        allowed.append(allowed_k)

    return adj, allowed


def _assignment_total(items, assign, adj, box):
    """Total order cost for an assignment: per-item adjusted cost + per-used-facility box."""
    used = set(assign[item] for item in items)
    total = sum(box[k] for k in used)
    for idx, item in enumerate(items):
        total += adj[assign[item], idx]
    return total


def _local_improve(items, allowed, adj, box, start_assign):
    """Item-wise and facility-group local search starting from start_assign."""
    assign = dict(start_assign)
    current = _assignment_total(items, assign, adj, box)

    improved = True
    passes = 0
    while improved and passes < 20:
        improved = False
        passes += 1

        # Single item moves.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in allowed[idx]:
                if k == old:
                    continue
                assign[item] = k
                cost = _assignment_total(items, assign, adj, box)
                if cost < current - 1e-12:
                    current = cost
                    improved = True
                    break
                assign[item] = old
            if improved:
                break

        if improved:
            continue

        # Move all items currently assigned to one facility to another facility,
        # if that alternative is allowed for every item in the group.
        used = set(assign[item] for item in items)
        for old_k in used:
            group = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            for new_k in range(adj.shape[0]):
                if new_k == old_k:
                    continue
                if all(new_k in allowed[idx] for idx in group):
                    new_assign = dict(assign)
                    for idx in group:
                        new_assign[items[idx]] = new_k
                    cost = _assignment_total(items, new_assign, adj, box)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
            if improved:
                break

    return assign, current


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = int(np.asarray(S).shape[1])

    pref = _valid_preferred_rate(artifact, K, I)

    adj, allowed = _build_adjusted_cost(inst, S, items, j, pref, t, T)

    b = np.asarray(inst.b)
    box = [float(b[k, j]) for k in range(K)]

    # Start 1: all items from fallback.
    start0 = {item: 0 for item in items}
    assign0, cost0 = _local_improve(items, allowed, adj, box, start0)

    # Start 2: item-wise best variable-cost real facility, then local search.
    start1 = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = adj[0, idx]
        for k in allowed[idx]:
            if k == 0:
                continue
            val = adj[k, idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and best_k == 0):
                best_val = val
                best_k = k
        start1[item] = best_k
    assign1, cost1 = _local_improve(items, allowed, adj, box, start1)

    # Start 3: greedy facility-consolidating pass, then local search.
    start2 = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf
        for k in allowed[idx]:
            val = adj[k, idx] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        start2[item] = best_k
        used.add(best_k)
    assign2, cost2 = _local_improve(items, allowed, adj, box, start2)

    best_assign = assign0
    best_cost = cost0

    for cand_assign, cand_cost in ((assign1, cost1), (assign2, cost2)):
        if cand_cost < best_cost - 1e-12:
            best_assign = cand_assign
            best_cost = cand_cost
        elif abs(cand_cost - best_cost) <= 1e-12:
            cand_real = sum(1 for k in cand_assign.values() if k > 0)
            best_real = sum(1 for k in best_assign.values() if k > 0)
            if cand_real > best_real:
                best_assign = cand_assign

    return {item: int(best_assign[item]) for item in items}