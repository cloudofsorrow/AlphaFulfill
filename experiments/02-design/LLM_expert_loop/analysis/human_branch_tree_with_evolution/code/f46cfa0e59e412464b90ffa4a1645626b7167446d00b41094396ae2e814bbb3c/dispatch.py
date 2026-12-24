# DISPATCH_STRATEGY: Use the fixed presolve artifact's per-facility-item
# preferred_rate and shadow_cap to compute protection penalties.  For real
# facility k and item i the penalty is
# shadow_cap[k,i] * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(1, T-t))).
# Then choose an order-level assignment minimizing variable cost + penalty +
# per-used-facility box fee.  For small K we solve the facility-subset DP
# exactly; otherwise we use a greedy/local-search heuristic.  Corrupted
# artifacts fall back to zero penalties (raw cost minimization).


def _read_artifact(artifact, K, I):
    """Return clipped, finite (pref, cap) arrays, or (None, None) if malformed."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None
    if "preferred_rate" not in data or "shadow_cap" not in data:
        return None, None

    try:
        pref = np.asarray(data["preferred_rate"], dtype=np.float64)
        cap = np.asarray(data["shadow_cap"], dtype=np.float64)
    except (TypeError, ValueError):
        return None, None

    if pref.shape != (K, I) or cap.shape != (K, I):
        return None, None
    if not np.isfinite(pref).all() or not np.isfinite(cap).all():
        return None, None

    return np.maximum(pref, 0.0), np.maximum(cap, 0.0)


def _build_adjusted_costs(pref, cap, S, items, j, remaining):
    """Adjusted cost matrix adj[item_idx, facility_idx]."""
    K = S.shape[0]
    n = len(items)
    INF = 1e30

    adj = np.full((n, K), INF, dtype=np.float64)

    for idx, item in enumerate(items):
        # Facility 0 is always feasible (fallback) and has no inventory penalty.
        adj[idx, 0] = float(inst.c[0, item, j])

        for k in range(1, K):
            s = float(S[k, item])
            if s < 0.999999:
                continue

            val = float(inst.c[k, item, j])
            p = 0.0

            if cap[k, item] > 1e-12:
                target = float(pref[k, item]) * remaining
                if target > 1e-12 and s < target:
                    p = float(cap[k, item]) * (1.0 - s / target)
                    p = max(0.0, min(p, float(cap[k, item])))

            adj[idx, k] = val + p

    return adj


def _optimize_assignment(adj, b_j, n_items):
    """Order-level assignment minimizing adj item costs plus used-facility boxes."""
    n = n_items
    K = adj.shape[1]
    INF = 1e30
    b = [float(x) for x in b_j]

    if n == 0:
        return []

    def total_cost(assign):
        used = set()
        total = 0.0
        for idx, k in enumerate(assign):
            val = adj[idx, k]
            if val >= INF / 2:
                return INF
            total += val
            used.add(k)
        for k in used:
            total += b[k]
        return total

    # Exact subset DP for small facility sets.
    if K <= 12 and n <= 40:
        limit = 1 << K
        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + b[k]

        best_mask = 0
        best_cost = INF

        for mask in range(1, limit):
            if box_sum[mask] >= best_cost:
                continue

            total = box_sum[mask]
            feasible = True

            for idx in range(n):
                m = mask
                best_val = INF
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    val = adj[idx, k]
                    if val < best_val:
                        best_val = val
                    m -= lsb

                if best_val >= INF / 2:
                    feasible = False
                    break

                total += best_val
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask

        if best_mask == 0:
            return [0] * n

        assign = []
        for idx in range(n):
            m = best_mask
            best_k = 0
            best_val = INF
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = adj[idx, k]
                # In normal operation prefer lower facility index; fallback 0
                # is lowest, so this preserves real inventory on exact ties.
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
                m -= lsb
            assign.append(int(best_k))

        return assign

    # Large K / large n: greedy opening plus single-facility candidates, then
    # local search with single-item moves and facility group merges.
    assign = []
    used = set()

    for idx in range(n):
        best_k = 0
        best_c = INF
        for k in range(K):
            val = adj[idx, k]
            if val >= INF / 2:
                continue
            cand = val if k in used else val + b[k]
            if cand < best_c - 1e-12:
                best_c = cand
                best_k = k
        if best_c >= INF / 2:
            best_k = 0
        assign.append(int(best_k))
        used.add(int(best_k))

    current = total_cost(assign)

    # Try assigning the whole order to a single facility if feasible.
    for k in range(K):
        if all(adj[idx, k] < INF / 2 for idx in range(n)):
            cand_assign = [k] * n
            cand_cost = total_cost(cand_assign)
            if cand_cost < current - 1e-12:
                assign = cand_assign
                current = cand_cost

    improved = True
    passes = 0
    max_passes = 6

    while improved and passes < max_passes:
        improved = False
        passes += 1

        # Single item move.
        for idx in range(n):
            old_k = assign[idx]
            for k in range(K):
                if k == old_k:
                    continue
                if adj[idx, k] >= INF / 2:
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

        # Move every item currently assigned to one facility to another
        # facility.  This often finds beneficial consolidation/box savings.
        used_facs = set(assign)
        for old_k in list(used_facs):
            inds = [idx for idx, k in enumerate(assign) if k == old_k]
            if not inds:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if all(adj[idx, new_k] < INF / 2 for idx in inds):
                    new_assign = assign.copy()
                    for idx in inds:
                        new_assign[idx] = new_k

                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item->facility allocation for the current order."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = S.shape[0]
    I = S.shape[1]
    n = len(items)

    pref, cap = _read_artifact(artifact, K, I)
    if pref is None or cap is None:
        # Malformed artifact: use zero protection penalties, which reduces to
        # raw cost minimization against current inventory.
        pref = np.zeros((K, I), dtype=np.float64)
        cap = np.zeros((K, I), dtype=np.float64)

    remaining = max(1, int(T) - int(t))

    adj = _build_adjusted_costs(pref, cap, S, items, j, remaining)
    b_j = [float(inst.b[k, j]) for k in range(K)]

    assign_list = _optimize_assignment(adj, b_j, n)

    return {items[idx]: int(assign_list[idx]) for idx in range(n)}