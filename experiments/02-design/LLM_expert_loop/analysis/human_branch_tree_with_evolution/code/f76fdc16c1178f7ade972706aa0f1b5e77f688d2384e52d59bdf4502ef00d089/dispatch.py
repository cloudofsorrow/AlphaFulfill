# DISPATCH_STRATEGY: Convert the presolve Artifact's preferred_rate[k,i] into a
# scarcity penalty for consuming real facility-item stock. The penalty uses the
# same global shadow_cap presolve would compute, comparing live stock to the
# remaining expected target implied by preferred_rate. The penalized item costs
# are then used in an order-level assignment that accounts for per-order box
# fees. Assignment is solved exactly by an item-subset DP for small orders, by
# exact facility-subset enumeration for moderate facility counts, and by a
# bounded candidate subset plus local search otherwise. The artifact is the
# primary signal for scarcity penalties.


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


def _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=3):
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
                    break
            if improved:
                break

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
                        if not np.isfinite(adj[new_k, item_to_idx[item]]):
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


def _exact_facility_subset(cand_facilities, adj, base_box, items, item_to_idx, n_items):
    M = len(cand_facilities)
    size = 1 << M

    popcount = [0] * size
    for mask in range(1, size):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    best_assign = {item: 0 for item in items}
    best_cost = _assignment_cost(best_assign, items, item_to_idx, adj, base_box)

    for mask in range(1, size):
        if popcount[mask] > n_items:
            continue

        total = 0.0
        assign_list = [0] * n_items
        feasible = True

        for idx, item in enumerate(items):
            best_k = 0
            best_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                k = cand_facilities[pos]
                v = adj[k, idx]
                if np.isfinite(v) and (
                    v < best_c - 1e-12
                    or (v <= best_c + 1e-12 and k > 0 and best_k == 0)
                ):
                    best_c = v
                    best_k = k
                m ^= lsb

            if not np.isfinite(best_c):
                feasible = False
                break

            total += best_c
            assign_list[idx] = best_k

        if not feasible:
            continue

        used = set()
        for k in assign_list:
            used.add(k)
        for k in used:
            total += base_box[k]

        if total < best_cost - 1e-12:
            best_cost = total
            best_assign = {items[idx]: assign_list[idx] for idx in range(n_items)}

    return best_assign


def _solve_assignment(items, item_to_idx, adj, base_box, K, n_items):
    subset_dp_max_items = 10

    # Exact item-subset DP for small orders. This scales with 3^n_items rather
    # than 2^K, so it is exact even when K is large.
    if n_items <= subset_dp_max_items:
        size = 1 << n_items
        bit_to_idx = {1 << i: i for i in range(n_items)}

        sub_cost = [float("inf")] * size
        sub_fac = [-1] * size
        sub_cost[0] = 0.0

        for k in range(K):
            base = base_box[k]
            for mask in range(1, size):
                total = base
                m = mask
                feasible = True
                while m:
                    lsb = m & -m
                    idx = bit_to_idx[lsb]
                    v = adj[k, idx]
                    if not np.isfinite(v):
                        feasible = False
                        break
                    total += v
                    m ^= lsb
                if feasible and total < sub_cost[mask] - 1e-12:
                    sub_cost[mask] = total
                    sub_fac[mask] = k

        dp = [float("inf")] * size
        chosen_sub = [0] * size
        chosen_fac = [-1] * size
        dp[0] = 0.0

        for mask in range(1, size):
            sub = mask
            while sub:
                if sub_cost[sub] < float("inf") and dp[mask ^ sub] < float("inf"):
                    val = dp[mask ^ sub] + sub_cost[sub]
                    if val < dp[mask] - 1e-12:
                        dp[mask] = val
                        chosen_sub[mask] = sub
                        chosen_fac[mask] = sub_fac[sub]
                sub = (sub - 1) & mask

        assign = {}
        mask = size - 1
        while mask:
            sub = chosen_sub[mask]
            k = chosen_fac[mask]
            if k < 0:
                assign = {item: 0 for item in items}
                break
            m = sub
            while m:
                lsb = m & -m
                idx = bit_to_idx[lsb]
                assign[items[idx]] = k
                m ^= lsb
            mask ^= sub

        return _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=3)

    # Moderate number of facilities: exact facility-subset enumeration is cheap.
    if K <= 12:
        assign = _exact_facility_subset(
            list(range(K)), adj, base_box, items, item_to_idx, n_items
        )
        return _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=3)

    # Large K and large order: use a bounded candidate facility subset, then
    # local search over all facilities.
    max_real = 11
    cand_set = set()

    for idx in range(n_items):
        vals = []
        for k in range(1, K):
            v = adj[k, idx]
            if np.isfinite(v):
                vals.append((v + base_box[k], k))
        vals.sort(key=lambda x: x[0])
        for _, k in vals[:2]:
            cand_set.add(k)
            if len(cand_set) >= max_real:
                break
        if len(cand_set) >= max_real:
            break

    if len(cand_set) < max_real:
        scores = []
        for k in range(1, K):
            if k in cand_set:
                continue
            row = adj[k]
            finite = row[np.isfinite(row)]
            if finite.size:
                scores.append((float(np.min(finite)) + base_box[k], k))
        scores.sort(key=lambda x: x[0])
        for _, k in scores:
            if len(cand_set) >= max_real:
                break
            cand_set.add(k)

    cand_facilities = [0] + list(cand_set)
    assign = _exact_facility_subset(
        cand_facilities, adj, base_box, items, item_to_idx, n_items
    )
    return _local_improve(assign, items, item_to_idx, adj, base_box, K, max_passes=3)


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

    pref = _decode_artifact(artifact, K, I)

    # Same global shadow_cap presolve uses.
    if K > 1:
        min_real = np.min(c_arr[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c_arr[0, :, :] - min_real)))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b_arr)) if b_arr.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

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
                    if expected > 0.0:
                        coverage = float(S_arr[k, item]) / expected
                        if coverage < 1.0:
                            shortage = 1.0 - coverage
                            if shortage > 1.0:
                                shortage = 1.0
                            penalty = shadow_cap * shortage

            adj[k, idx] = float(c_arr[k, item, j]) + penalty

    return _solve_assignment(items, item_to_idx, adj, base_box, K, n_items)