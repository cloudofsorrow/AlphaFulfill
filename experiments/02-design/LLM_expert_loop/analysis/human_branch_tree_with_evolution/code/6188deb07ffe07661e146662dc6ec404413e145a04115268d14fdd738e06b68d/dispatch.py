# DISPATCH_STRATEGY: Use the artifact's preferred_rate as price-encoded target rates for real
# facilities and items. For the current order, compute a per-real-item shadow penalty by mixing
# a linear depletion shortage with an initial-price anchored normal-tail hazard. The scale is
# based on the current order's fallback savings and box fees. The resulting penalties are added
# to real variable costs, and the order is allocated by an order-level assignment that accounts
# for per-order box fees. Exact enumeration is used for small facility sets; for large sets a
# local-search / candidate-exact heuristic is used, with a consistent tie preference for real
# facilities and equal-cost replacements that reduce fallback use.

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


def _compute_penalties(pref, c, b, S, items, j, t, T):
    """Compute real-facility item penalties from the preferred_rate artifact."""
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)
    if pref is None or K <= 1:
        return lam

    initial_S = np.asarray(inst.S, dtype=np.float64)
    Tf = float(T)
    Rt = max(Tf - float(t), 0.0)
    Rc = max(Tf - float(t) - 1.0, 0.0)

    # Current-order scale: max positive fallback variable saving and any box fee.
    scale = 1e-6
    for k in range(1, K):
        for it in items:
            if S[k, it] > 1e-12:
                diff = float(c[0, it, j]) - float(c[k, it, j])
                if diff > scale:
                    scale = diff
    for k in range(K):
        val = float(b[k, j])
        if val > scale:
            scale = val
    scale = max(scale, 1e-6)

    for k in range(1, K):
        for it in items:
            if S[k, it] <= 1e-12:
                continue

            r = float(pref[k, it])
            s = float(S[k, it])
            s0 = float(initial_S[k, it])

            if r <= 1e-12 or Rt <= 1e-12:
                old = 0.0
            else:
                x = 1.0 - s / (r * Rt)
                old = scale * float(np.clip(x, 0.0, 1.0))

            u = min(r, s0 / max(Tf, 1.0))
            price0 = scale * max(0.0, 1.0 - s0 / max(r * Tf, 1e-12))

            penalty = old
            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * Tf
                p0 = 0.5 * math.erfc((s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12)))
                muc = u * Rc

                if muc > 1e-12:
                    pc = 0.5 * math.erfc((s - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12)))
                else:
                    pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalty = 0.5 * old + 0.5 * hazard

            lam[k, it] = penalty

    return lam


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
    if K == 0:
        return [0] * n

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

    def is_better(cost, cand_assign, curr_cost, curr_assign):
        if cost < curr_cost - 1e-12:
            return True
        if cost <= curr_cost + 1e-12:
            cand_fallback = sum(1 for k in cand_assign if k == 0)
            curr_fallback = sum(1 for k in curr_assign if k == 0)
            if cand_fallback < curr_fallback:
                return True
        return False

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
                if is_better(cost, new, current, assignment):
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
                if is_better(cost, new, current, assignment):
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
        if is_better(candidate_cost, candidate_assignment, current, assignment):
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

    pref = _read_pref(artifact, K, I)
    lam = _compute_penalties(pref, c, b, S, items, j, t, T)

    adj = _build_adjusted_costs(c, S, K, items, j, lam)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        assignment = _exact_assignment(adj, box, n)
    else:
        assignment = _greedy_assignment(adj, box, n)

    return {items[idx]: int(assignment[idx]) for idx in range(n)}