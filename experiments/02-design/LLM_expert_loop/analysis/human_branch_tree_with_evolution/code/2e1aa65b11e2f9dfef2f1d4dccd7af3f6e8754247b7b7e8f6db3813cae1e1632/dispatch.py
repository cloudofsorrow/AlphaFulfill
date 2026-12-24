# DISPATCH_STRATEGY: Decode the Artifact's preferred_rate[k,i] into a marginal stock-out penalty.
# The penalty uses the instance-wide shadow_cap from all items/regions:
#   shadow_cap = max(max(0, c0 - min_real_c), max(b)) over all items/regions + global max(b).
# For each real facility-item with current stock S and expected remaining usage
# rate*future_periods, penalty = shadow_cap * max(0, 1 - S/expected).
# The penalty is added to variable cost, then an order-level assignment minimizes
# adjusted item costs plus per-order box fees over candidate facility subsets and local search.
# If the Artifact is missing/corrupt, a cost-only version of the same assignment is used.


def _extract_preferred_rate(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    pref = data.get('preferred_rate')
    if pref is None:
        return None
    try:
        arr = np.asarray(pref, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
        return None
    if not np.all(np.isfinite(arr)):
        return None

    f_ids = data.get('facility_ids')
    if f_ids is not None:
        f_arr = np.asarray(f_ids).reshape(-1)
        if f_arr.shape[0] != K:
            return None
        if not np.array_equal(np.sort(f_arr), np.arange(K)):
            return None
        if not np.array_equal(f_arr, np.arange(K)):
            row_map = {int(fid): r for r, fid in enumerate(f_arr)}
            arr = arr[[row_map[k] for k in range(K)], :]

    i_ids = data.get('item_ids')
    if i_ids is not None:
        i_arr = np.asarray(i_ids).reshape(-1)
        if i_arr.shape[0] != I:
            return None
        if not np.array_equal(np.sort(i_arr), np.arange(I)):
            return None
        if not np.array_equal(i_arr, np.arange(I)):
            col_map = {int(iid): c for c, iid in enumerate(i_arr)}
            arr = arr[:, [col_map[i] for i in range(I)]]

    return arr


def _select_real_candidates(adj, base_box, K, n_items, max_real):
    top_per_item = []
    for idx in range(n_items):
        cand = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                cand.append((float(v) + base_box[k], k))
        cand.sort(key=lambda x: x[0])
        top_per_item.append([k for _, k in cand[:3]])

    info = {}
    for idx, ks in enumerate(top_per_item):
        for k in ks:
            d = info.get(k)
            if d is None:
                d = [0, np.inf]
                info[k] = d
            d[0] += 1
            v = float(adj[k, idx]) + base_box[k]
            if v < d[1]:
                d[1] = v

    ranked = sorted(info.keys(), key=lambda k: (-info[k][0], info[k][1]))

    selected = []
    seen = set()
    for k in ranked:
        if len(selected) >= max_real:
            break
        selected.append(k)
        seen.add(k)

    if len(selected) < max_real:
        remaining = []
        for k in range(1, K):
            if k in seen:
                continue
            finite = adj[k]
            mask = np.isfinite(finite)
            if np.any(mask):
                remaining.append((float(np.min(finite[mask])) + base_box[k], k))
        remaining.sort(key=lambda x: x[0])
        for _, k in remaining:
            if len(selected) >= max_real:
                break
            selected.append(k)
            seen.add(k)

    return selected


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
            if np.isfinite(v):
                if v < best_v[idx] - 1e-12 or (
                    v <= best_v[idx] + 1e-12 and k > 0 and best_k[idx] == 0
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


def _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=2):
    current = _assignment_cost(assign, items, item_to_idx, adj, base_box)
    improved = True
    passes = 0

    while improved and passes < max_passes:
        improved = False
        passes += 1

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

        if not improved:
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

    future_periods = max(0, T - t - 1)

    need_shadow = False
    if pref is not None and future_periods > 0 and K > 1:
        need_shadow = bool(np.any(pref[1:, :] > 1e-9))

    if need_shadow:
        real_min = np.min(c_arr[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c_arr[0, :, :] - real_min)))
        max_box = float(np.max(b_arr)) if b_arr.size else 0.0
        shadow_cap = max(max_var_gap + max_box, 1e-6)
    else:
        shadow_cap = 1e-6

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

    best_assign = _local_improve(best_assign, items, item_to_idx, adj, base_box, K, max_passes=2)

    # Safety: ensure no real facility-item combination is assigned more units than available.
    # This should never trigger under the problem's no-duplicate-items assumption, but it
    # protects against malformed order data and prevents simulator repairs.
    stock_use = {}
    for item in items:
        k = best_assign[item]
        if k > 0:
            key = (k, item)
            if stock_use.get(key, 0) + 1 > S_arr[k, item]:
                best_assign[item] = 0
            else:
                stock_use[key] = stock_use.get(key, 0) + 1

    return best_assign