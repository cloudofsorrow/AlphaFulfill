# DISPATCH_STRATEGY: Use the artifact's preferred_rate as a remaining expected target for each
# real facility/item. A facility-level shortage is computed from the current stock versus that
# target, and a system-level item shortage is computed from total expected future arrivals versus
# total real stock. The two are combined and multiplied by an expected future saving cap that is
# weighted by future region demand. The resulting per-item shadow penalties are added to real
# variable costs, and the order is allocated by an order-level assignment that accounts for
# per-order box fees, with exact enumeration for small facility sets, an improved local-search /
# candidate-exact heuristic for large sets, and a consistent preference for real facilities on ties.

def _read_pref(artifact, K, I):
    try:
        data = artifact_data(artifact, None)
        if isinstance(data, dict):
            pref = data.get("preferred_rate")
            if pref is not None:
                pref = np.asarray(pref, dtype=np.float64)
                if pref.shape == (K, I) and np.all(np.isfinite(pref)):
                    pref = np.clip(pref, 0.0, None)
                    pref = pref.copy()
                    if pref.shape[0] > 0:
                        pref[0, :] = 0.0
                    return pref
    except Exception:
        return None
    return None


def _compute_value_caps(c, b, items, K, I, lam_prob, order_types):
    """Expected future saving per real item, weighted by future region demand."""
    caps = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return caps

    J = lam_prob.shape[1]
    weights = np.zeros((I, J), dtype=np.float64)
    for q, ot in enumerate(order_types):
        for it in ot:
            weights[it] += lam_prob[q]

    for k in range(1, K):
        for item in items:
            gain = c[0, item, :] - c[k, item, :] + b[0, :]
            gain = np.maximum(gain, 0.0)
            w = weights[item]
            tw = float(w.sum())
            if tw > 1e-12:
                caps[k, item] = float(np.dot(gain, w) / tw)
            else:
                caps[k, item] = float(gain.max()) if gain.size else 0.0
    return caps


def _build_adjusted_costs(c, S, K, items, j, lam):
    adj = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0:
                row.append(float(c[k, item, j]))
            else:
                if S[k, item] > 0:
                    row.append(float(c[k, item, j] + lam[k, item]))
                else:
                    row.append(float("inf"))
        adj.append(row)
    return adj


def _exact_assignment(adj, box, n):
    K = len(adj)
    if K == 0:
        return [0] * n

    limit = 1 << K
    pop = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        pop[mask] = pop[mask ^ lsb] + 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")
    best_fallback = 2
    best_pop = n + 1

    for mask in range(1, limit):
        if pop[mask] > n:
            continue
        if box_sum[mask] > best_cost + 1e-12:
            continue

        total = box_sum[mask]
        feasible = True
        for idx in range(n):
            best_item = float("inf")
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                val = adj[k][idx]
                if val < best_item:
                    best_item = val
                mm ^= lsb

            if best_item >= float("inf"):
                feasible = False
                break
            total += best_item

        if not feasible:
            continue

        fallback_used = (mask & 1) != 0

        if total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask
            best_fallback = fallback_used
            best_pop = pop[mask]
        elif total <= best_cost + 1e-12:
            if fallback_used < best_fallback or (fallback_used == best_fallback and pop[mask] < best_pop):
                best_cost = total
                best_mask = mask
                best_fallback = fallback_used
                best_pop = pop[mask]

    if best_mask == 0:
        return [0] * n

    assignment = [0] * n
    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            val = adj[k][idx]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0:
                best_val = val
                best_k = k
            mm ^= lsb
        assignment[idx] = best_k

    return assignment


def _greedy_assignment(adj, box, n):
    K = len(adj)
    assignment = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = adj[k][idx] + (box[k] if k not in used else 0.0)
            if val < best_cost - 1e-12:
                best_cost = val
                best_k = k
            elif abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0 and val < float("inf"):
                best_cost = val
                best_k = k
        assignment[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a))
        for idx, k in enumerate(a):
            v = adj[k][idx]
            if v >= float("inf"):
                return float("inf")
            total += v
        return total

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        for idx in range(n):
            old = assignment[idx]
            for k in range(K):
                if k == old:
                    continue
                new = assignment.copy()
                new[idx] = k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assignment = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        for old_k in set(assignment):
            idxs = [idx for idx, k in enumerate(assignment) if k == old_k]
            if not idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new = assignment.copy()
                for idx in idxs:
                    new[idx] = new_k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assignment = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

    # For large K, run exact assignment on a carefully built candidate facility set.
    candidates = {0}
    top_n = max(1, 10 // n) if n > 0 else 1
    for idx in range(n):
        vals = []
        for k in range(1, K):
            v = adj[k][idx]
            if v < float("inf"):
                vals.append((v + box[k], k))
        vals.sort(key=lambda x: x[0])
        for _, k in vals[:top_n]:
            candidates.add(k)

    for k in assignment:
        candidates.add(k)

    if len(candidates) > 1 and len(candidates) <= 12 and len(candidates) < K:
        cand_list = [0] + sorted(k for k in candidates if k != 0)
        local_adj = [[adj[k][idx] for idx in range(n)] for k in cand_list]
        local_box = [box[k] for k in cand_list]
        local_assignment = _exact_assignment(local_adj, local_box, n)
        candidate_assignment = [cand_list[k] for k in local_assignment]
        candidate_cost = total_cost(candidate_assignment)
        if candidate_cost < current - 1e-12:
            assignment = candidate_assignment
            current = candidate_cost

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S, dtype=np.float64)
    K = int(S.shape[0])
    I = int(S.shape[1])
    items = [int(i) for i in inst.order_types[q]]
    n = len(items)

    if n == 0:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    pref = _read_pref(artifact, K, I)

    # Periods after the current order has been served.
    R = max(0, int(T) - int(t) - 1)

    value_cap = _compute_value_caps(c, b, items, K, I, lam_prob, inst.order_types)

    # Expected arrival rate for each item, regardless of region/order type.
    item_rate = np.zeros(I, dtype=np.float64)
    for qq, ot in enumerate(inst.order_types):
        for it in ot:
            item_rate[it] += float(lam_prob[qq].sum())

    lam = np.zeros((K, I), dtype=np.float64)
    if pref is not None and K > 1:
        for item in items:
            target = pref[1:, item] * R
            stock = S[1:, item]

            # Facility-level shortage against the artifact target.
            fac_short = np.where(
                target > 1e-9,
                np.clip(1.0 - stock / np.maximum(target, 1e-12), 0.0, 1.0),
                0.0,
            )

            # System-level shortage for the item: total stock vs total expected future demand.
            total_demand = item_rate[item] * R
            total_stock = float(stock.sum())
            sys_short = 0.0
            if total_demand > 1e-12:
                sys_short = float(np.clip(1.0 - total_stock / total_demand, 0.0, 1.0))

            shortage = np.maximum(fac_short, 0.5 * sys_short)
            lam[1:, item] = value_cap[1:, item] * shortage

    adj = _build_adjusted_costs(c, S, K, items, j, lam)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        assignment = _exact_assignment(adj, box, n)
    else:
        assignment = _greedy_assignment(adj, box, n)

    return {items[idx]: int(assignment[idx]) for idx in range(n)}