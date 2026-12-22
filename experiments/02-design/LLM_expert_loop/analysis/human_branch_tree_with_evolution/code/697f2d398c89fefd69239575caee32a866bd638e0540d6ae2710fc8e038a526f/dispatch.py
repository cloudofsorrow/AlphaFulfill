# DISPATCH_STRATEGY: Convert the fixed presolve Artifact's preferred_rate[k,i] into a
# scarcity penalty for consuming real facility-item stock. The penalty approximates the
# marginal value of stock over remaining future periods and is added to variable costs
# before solving an order-level assignment that accounts for both item costs and
# per-order box fees. The shadow_cap used to decode rates is reconstructed exactly the
# same way as in presolve: a global max variable-cost gap plus global max box fee,
# rather than an order/region-specific cap. Candidate facility subsets are enumerated
# (bounded) and then improved with local search. If the Artifact is missing/corrupt,
# the same assignment logic uses cost-only information.


def _extract_preferred_rate(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None
    pref = data.get('preferred_rate')
    if pref is None or not isinstance(pref, (np.ndarray, list, tuple)):
        return None
    try:
        arr = np.asarray(pref, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    arr = np.maximum(arr, 0.0)
    return arr


def _select_real_candidates(adj, base_box, K, n_items, max_real):
    cand_set = set()

    # Include the best few real facilities per item, since each item can be
    # placed independently once a facility subset is selected.
    for idx in range(n_items):
        vals = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                vals.append((v + base_box[k], k))
        vals.sort(key=lambda x: x[0])
        for _, k in vals[:3]:
            cand_set.add(k)
            if len(cand_set) >= max_real:
                return list(cand_set)

    # Fill remaining candidate slots with facilities that have any finite item.
    if len(cand_set) < max_real:
        scores = []
        for k in range(1, K):
            if k in cand_set:
                continue
            finite = adj[k]
            mask = np.isfinite(finite)
            if np.any(mask):
                scores.append((float(np.min(finite[mask])) + base_box[k], k))
        scores.sort(key=lambda x: x[0])
        for _, k in scores:
            if len(cand_set) >= max_real:
                break
            cand_set.add(k)

    return list(cand_set)


def _assignment_cost(assign, items, item_to_idx, adj, base_box):
    total = 0.0
    used = set()
    for item in items:
        k = assign[item]
        idx = item_to_idx[item]
        total += adj[k, idx]
        used.add(k)
    for k in used:
        total += base_box[k]
    return total


def _eval_mask(mask, cand_facilities, adj, base_box, n_items):
    best_v = [np.inf] * n_items
    best_k = [0] * n_items

    m = mask
    while m:
        lsb = m & -m
        k = cand_facilities[lsb.bit_length() - 1]
        for idx in range(n_items):
            v = adj[k, idx]
            if np.isfinite(v) and (
                v < best_v[idx] - 1e-12
                or (v <= best_v[idx] + 1e-12 and k > 0 and best_k[idx] == 0)
            ):
                best_v[idx] = v
                best_k[idx] = k
        m ^= lsb

    total = 0.0
    used = set()
    for idx in range(n_items):
        if best_v[idx] >= np.inf:
            return None, None
        total += best_v[idx]
        used.add(best_k[idx])

    for k in used:
        total += base_box[k]

    return total, best_k


def _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=3):
    current = _assignment_cost(assign, items, item_to_idx, adj, base_box)
    improved = True
    passes = 0

    while improved and passes < max_passes:
        improved = False
        passes += 1

        # Single-item reassignments.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old or not np.isfinite(adj[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(new_assign, items, item_to_idx, adj, base_box)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items currently assigned to one facility to another, which
        # can be useful when box fees dominate and a facility should be replaced.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_items = [item for item in items if assign[item] == old_k]
            if not old_items:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                feasible = True
                for item in old_items:
                    idx = item_to_idx[item]
                    if not np.isfinite(adj[new_k, idx]):
                        feasible = False
                        break
                    new_assign[item] = new_k
                if not feasible:
                    continue
                cost = _assignment_cost(new_assign, items, item_to_idx, adj, base_box)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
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
    c_arr = np.asarray(inst.c)
    b_arr = np.asarray(inst.b)

    K, I = S_arr.shape
    n_items = len(items)

    item_to_idx = {item: idx for idx, item in enumerate(items)}
    base_box = [float(b_arr[k, j]) for k in range(K)]

    pref = _extract_preferred_rate(artifact, K, I)

    # Reconstruct the same global shadow_cap that presolve used internally.
    # This is critical: preferred_rate was encoded with a global
    # max_var_gap + max_box, not an order/region-specific one.
    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c_arr[0] - np.min(c_arr[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b_arr)) if b_arr.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    future_periods = max(0, T - t - 1)

    adj = np.full((K, n_items), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        adj[0, idx] = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            if pref is not None:
                rate = float(pref[k, item])
            else:
                rate = 0.0

            penalty = 0.0
            if future_periods > 0 and rate > 1e-9:
                expected = rate * future_periods
                coverage = float(S_arr[k, item]) / expected
                if coverage < 1.0:
                    shortage = 1.0 - coverage
                    if shortage > 1.0:
                        shortage = 1.0
                    penalty = shadow_cap * shortage

            adj[k, idx] = float(c_arr[k, item, j]) + penalty

    best_assign = {item: 0 for item in items}
    best_cost = _assignment_cost(best_assign, items, item_to_idx, adj, base_box)

    if K > 1:
        max_real = 11
        if K - 1 <= max_real:
            real_candidates = list(range(1, K))
        else:
            real_candidates = _select_real_candidates(adj, base_box, K, n_items, max_real)
    else:
        real_candidates = []

    cand_facilities = [0] + real_candidates
    mask_limit = 1 << len(cand_facilities)
    popcount = [0] * mask_limit
    for mask in range(1, mask_limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    for mask in range(1, mask_limit):
        if popcount[mask] > n_items:
            continue
        total, assign_list = _eval_mask(mask, cand_facilities, adj, base_box, n_items)
        if total is not None and total < best_cost - 1e-12:
            best_cost = total
            best_assign = {items[idx]: assign_list[idx] for idx in range(n_items)}

    best_assign = _local_improve(
        best_assign, items, item_to_idx, adj, base_box, K, max_passes=3
    )

    return best_assign