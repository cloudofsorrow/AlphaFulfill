# DISPATCH_STRATEGY:
# Build an adjusted item cost matrix consisting of the true variable cost plus a
# linear scarcity penalty derived from the artifact. For each real facility-item,
# expected remaining demand is preferred_rate * (T - t). If current stock is below
# that target, the penalty is max_penalty * (1 - stock / expected_remaining).
# Then solve the current order-level assignment with box fees exactly for K <= 12,
# and with an order-level greedy/local-search heuristic for larger K.

def _get_artifact_arrays(artifact, K, I):
    """Return (preferred_rate, max_penalty) as float64 arrays, or zeros if malformed."""
    pref = np.zeros((K, I), dtype=np.float64)
    max_pen = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return pref, max_pen

    pref_raw = data.get("preferred_rate")
    if pref_raw is not None:
        try:
            arr = np.asarray(pref_raw, dtype=np.float64)
            if arr.shape == (K, I):
                pref = arr
        except Exception:
            pass

    max_raw = data.get("max_penalty")
    if max_raw is not None:
        try:
            arr = np.asarray(max_raw, dtype=np.float64)
            if arr.shape == (K, I):
                max_pen = arr
        except Exception:
            pass

    return pref, max_pen


def _build_adj_costs(inst, S, items, j, t, T, pref, max_pen):
    """Return adjusted item costs (K x n) and box fees for region j."""
    K = S.shape[0]
    remaining = T - t
    if remaining < 1:
        remaining = 1

    adj = []
    for k in range(K):
        row = []
        for idx, item in enumerate(items):
            base = float(inst.c[k][item][j])
            if k == 0:
                row.append(base)
            else:
                stock = float(S[k][item])
                if stock <= 0.0:
                    row.append(float("inf"))
                else:
                    p_rate = float(pref[k, item])
                    mp = float(max_pen[k, item])
                    penalty = 0.0
                    if p_rate > 1e-9 and mp > 1e-9:
                        expected_rem = p_rate * remaining
                        if expected_rem > 1e-9:
                            coverage = stock / expected_rem
                            if coverage < 1.0:
                                penalty = mp * (1.0 - coverage)
                                if penalty > mp:
                                    penalty = mp
                    row.append(base + penalty)
        adj.append(row)

    box_j = [float(inst.b[k][j]) for k in range(K)]
    return adj, box_j


def _exact_assign(adj, box_j, items, K):
    """Exact order-level assignment by subset enumeration; used when K is small."""
    n = len(items)
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_j[k]

    item_costs = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            val = adj[k][idx]
            prev = arr[mask ^ lsb]
            arr[mask] = val if val < prev else prev
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= float("inf"):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break
        if feasible:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = adj[k][idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assign(adj, box_j, items, K):
    """Order-level greedy assignment with local improvement for large K."""
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = adj[k][idx] + (0.0 if k in used else box_j[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    current = sum(box_j[k] for k in set(assign.values()))
    for idx, item in enumerate(items):
        current += adj[assign[item]][idx]

    passes = 0
    while passes < 6:
        passes += 1
        improved = False

        counts = {}
        for v in assign.values():
            counts[v] = counts.get(v, 0) + 1

        # Single-item moves
        for idx, item in enumerate(items):
            old_k = assign[item]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                var_delta = adj[new_k][idx] - adj[old_k][idx]
                box_delta = 0.0
                if counts.get(old_k, 0) == 1:
                    box_delta -= box_j[old_k]
                if counts.get(new_k, 0) == 0:
                    box_delta += box_j[new_k]
                new_cost = current + var_delta + box_delta
                if new_cost < current - 1e-12:
                    assign[item] = new_k
                    current = new_cost
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Whole-facility merges
        counts = {}
        for v in assign.values():
            counts[v] = counts.get(v, 0) + 1
        used_facs = set(counts.keys())

        for old_k in used_facs:
            old_items = [item for item in items if assign[item] == old_k]
            if not old_items:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                var_delta = 0.0
                for idx, item in enumerate(items):
                    if assign[item] == old_k:
                        var_delta += adj[new_k][idx] - adj[old_k][idx]
                box_delta = -box_j[old_k]
                if counts.get(new_k, 0) == 0:
                    box_delta += box_j[new_k]
                new_cost = current + var_delta + box_delta
                if new_cost < current - 1e-12:
                    for item in old_items:
                        assign[item] = new_k
                    current = new_cost
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        break

    return assign


def _solve_assignment(adj, box_j, items, K):
    """Choose exact enumeration for small K, otherwise heuristic."""
    if K <= 12:
        return _exact_assign(adj, box_j, items, K)
    return _greedy_assign(adj, box_j, items, K)


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = S.shape[0]
    I = S.shape[1]

    pref, max_pen = _get_artifact_arrays(artifact, K, I)
    adj, box_j = _build_adj_costs(inst, S, items, j, t, T, pref, max_pen)

    return _solve_assignment(adj, box_j, items, K)