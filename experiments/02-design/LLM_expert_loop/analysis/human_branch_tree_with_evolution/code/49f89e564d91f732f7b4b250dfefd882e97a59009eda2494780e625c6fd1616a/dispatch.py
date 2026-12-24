# DISPATCH_STRATEGY: Convert the fixed presolve Artifact's preferred_rate[k,i] into a
# scarcity penalty for consuming real facility-item stock. The penalty uses the same
# instance-wide shadow_cap scale that presolve used, so the decoded target rate is not
# order/local rescaled. The penalty approximates the marginal value of stock over the
# remaining future periods; it is added to variable costs before solving an order-level
# assignment that accounts for both item costs and per-order box fees. Candidate facility
# subsets are enumerated, and a best-improvement local search is then applied over all
# facilities.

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
    return arr


def _select_real_candidates(adj, base_box, K, n_items, max_real):
    cand_set = set()

    def add(k):
        cand_set.add(k)
        return len(cand_set) >= max_real

    # Facilities that look good when each item pays the box fee independently.
    for idx in range(n_items):
        vals = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                vals.append((v + base_box[k], k))
        vals.sort(key=lambda x: (x[0], x[1]))
        for _, k in vals[:2]:
            if add(k):
                return list(cand_set)

    # Facilities that look good if the box fee is shared across several items.
    for idx in range(n_items):
        vals = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                vals.append((v, k))
        vals.sort(key=lambda x: (x[0], x[1]))
        for _, k in vals[:2]:
            if add(k):
                return list(cand_set)

    # Facilities that could consolidate many items cheaply.
    cons = []
    for k in range(1, K):
        finite_mask = np.isfinite(adj[k])
        if np.any(finite_mask):
            total = float(np.sum(np.where(finite_mask, adj[k], 0.0)))
            count = int(np.sum(finite_mask))
            cons.append((total + base_box[k], -count, k))
    cons.sort(key=lambda x: (x[0], -x[1], x[2]))
    for _, _, k in cons[:4]:
        if add(k):
            return list(cand_set)

    # Cheap box facilities are useful for split-heavy orders.
    box_c = []
    for k in range(1, K):
        if np.any(np.isfinite(adj[k])):
            box_c.append((base_box[k], k))
    box_c.sort(key=lambda x: (x[0], x[1]))
    for _, k in box_c[:3]:
        if add(k):
            return list(cand_set)

    # Fill remaining slots with generally strong facilities.
    fill = []
    for k in range(1, K):
        finite = adj[k]
        mask = np.isfinite(finite)
        if np.any(mask):
            fill.append((float(np.min(finite[mask])) + base_box[k], k))
    fill.sort(key=lambda x: (x[0], x[1]))
    for _, k in fill:
        if add(k):
            return list(cand_set)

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

    for _ in range(max_passes):
        best_delta = 0.0
        best_move = None

        # Best single-item move.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old or not np.isfinite(adj[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(new_assign, items, item_to_idx, adj, base_box)
                delta = current - cost
                if delta > best_delta + 1e-12:
                    best_delta = delta
                    best_move = ('single', item, k)

        # Best whole-facility group move.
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
                delta = current - cost
                if delta > best_delta + 1e-12:
                    best_delta = delta
                    best_move = ('group', new_k, old_items)

        if best_move is None:
            break

        if best_move[0] == 'single':
            _, item, k = best_move
            assign[item] = k
        else:
            _, new_k, old_items = best_move
            for item in old_items:
                assign[item] = new_k

        current = _assignment_cost(assign, items, item_to_idx, adj, base_box)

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

    # Instance-wide shadow_cap, exactly matching presolve's decoding scale.
    if K > 1:
        real_min_all = np.min(c_arr[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c_arr[0, :, :] - real_min_all)))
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

            penalty = 0.0
            if pref is not None and future_periods > 0:
                rate = float(pref[k, item])
                if rate > 1e-9:
                    expected = rate * future_periods
                    if expected > 0.0:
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
        max_real = 12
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

    best_assign = _local_improve(best_assign, items, item_to_idx, adj, base_box, K, max_passes=3)

    return best_assign