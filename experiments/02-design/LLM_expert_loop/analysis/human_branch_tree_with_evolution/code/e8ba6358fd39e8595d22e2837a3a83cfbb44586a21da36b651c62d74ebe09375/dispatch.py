# DISPATCH_STRATEGY: Convert the presolve Artifact's preferred_rate[k,i] into a
# scarcity penalty for consuming real facility-item stock. The penalty uses the
# same global shadow_cap that presolve would compute, comparing live stock to
# the remaining target implied by preferred_rate over the remaining periods.
# The penalized item costs are then used in an order-level assignment that
# accounts for per-order box fees. The assignment search is improved by building
# a wider candidate set that includes both per-item attractive facilities and
# full-order consolidating facilities, then performing exact subset enumeration
# over that set followed by local search.

def _decode_artifact(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None
    pref = data.get("preferred_rate")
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
    if K <= 1:
        return []
    if K - 1 <= max_real:
        return list(range(1, K))

    item_top = []
    for idx in range(n_items):
        vals = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                vals.append((float(v) + base_box[k], k))
        vals.sort(key=lambda x: x[0])
        item_top.append(vals)

    full = []
    for k in range(1, K):
        total = base_box[k]
        feasible = True
        for idx in range(n_items):
            v = adj[k, idx]
            if not np.isfinite(v):
                feasible = False
                break
            total += float(v)
        if feasible:
            full.append((total, k))
    full.sort(key=lambda x: x[0])

    cand_set = set()

    # Reserve roughly half the candidate slots for full-order consolidators.
    full_slots = max(2, max_real // 2)
    for _, k in full[:full_slots]:
        if len(cand_set) >= max_real:
            break
        cand_set.add(k)

    # Per-item top candidates for good split assignments.
    for idx in range(n_items):
        if len(cand_set) >= max_real:
            break
        for _, k in item_top[idx][:1]:
            if len(cand_set) >= max_real:
                break
            cand_set.add(k)

    # Remaining full-order candidates.
    for _, k in full:
        if len(cand_set) >= max_real:
            break
        cand_set.add(k)

    # Second-best per-item facilities.
    for idx in range(n_items):
        if len(cand_set) >= max_real:
            break
        for _, k in item_top[idx][:2]:
            if len(cand_set) >= max_real:
                break
            cand_set.add(k)

    # Fill with the best remaining per-item options.
    if len(cand_set) < max_real:
        all_item = []
        for idx in range(n_items):
            for score, k in item_top[idx]:
                all_item.append((score, k))
        all_item.sort(key=lambda x: x[0])
        for _, k in all_item:
            if len(cand_set) >= max_real:
                break
            cand_set.add(k)

    # Last-resort fill using minimum adjusted variable cost per facility.
    if len(cand_set) < max_real:
        scores = []
        for k in range(1, K):
            vals = [float(adj[k, idx]) for idx in range(n_items) if np.isfinite(adj[k, idx])]
            if vals:
                scores.append((min(vals) + base_box[k], k))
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
        if not np.isfinite(best_v[idx]):
            return None, None
        total += best_v[idx]
        used.add(best_k[idx])

    for k in used:
        total += base_box[k]

    return total, best_k


def _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=5):
    current = _assignment_cost(assign, items, item_to_idx, adj, base_box)
    improved = True
    passes = 0

    while improved and passes < max_passes:
        improved = False
        passes += 1

        # Single-item move.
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

        if not improved:
            # Group move: move all items currently using one facility to another.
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
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    K, I = S_arr.shape
    n_items = len(items)

    item_to_idx = {item: idx for idx, item in enumerate(items)}
    base_box = [float(b_arr[k, j]) for k in range(K)]

    pref = _decode_artifact(artifact, K, I)

    # Same global shadow_cap that presolve uses.
    if K > 1:
        min_real = np.min(c_arr[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c_arr[0, :, :] - min_real)))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b_arr)) if b_arr.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    # Remaining periods including the current one, matching the rate-to-target
    # decoding used by presolve at the initial state.
    remaining_periods = max(T - t, 1)

    adj = np.full((K, n_items), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        adj[0, idx] = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            penalty = 0.0
            if pref is not None:
                rate = float(pref[k, item])
                if rate > 1e-9:
                    expected = rate * remaining_periods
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
        max_real = 13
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
        best_assign, items, item_to_idx, adj, base_box, K, max_passes=5
    )

    return best_assign