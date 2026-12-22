# DISPATCH_STRATEGY: The artifact's preferred_rate is treated as a per-period target usage rate for
# each real facility/item. For the current order we compute the remaining expected target after the
# current period, preferred_rate[k,i] * max(0, T-t-1). If live inventory is below that remaining
# target, we add a shadow penalty to the real facility's variable cost, scaled from the same
# worst-case cost gap used by the fixed presolve. The penalty is used as an item-level cost in an
# order-level assignment that also accounts for per-order box fees. If the artifact is absent or
# corrupted, the same order-level assignment is used with zero shadow penalties.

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


def _compute_shadow_cap(c, b, K):
    max_box = float(np.max(b)) if b.size else 0.0
    if K > 1:
        min_real = np.min(c[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        max_var_gap = 0.0
    return max(max_var_gap + max_box, 1e-6)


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

    for mask in range(1, limit):
        if pop[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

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
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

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
            elif abs(val - best_val) <= 1e-12 and k == 0 and best_k != 0:
                best_k = k
                best_val = val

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
            elif abs(val - best_cost) <= 1e-12 and k == 0 and best_k != 0:
                best_k = k
                best_cost = val

        assignment[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a))
        for idx, k in enumerate(a):
            total += adj[k][idx]
        return total

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 3:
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

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = int(S.shape[0])
    I = int(S.shape[1])
    items = [int(i) for i in inst.order_types[q]]
    n = len(items)

    if n == 0:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref = _read_pref(artifact, K, I)

    # Remaining periods after the current order has been served.
    R = max(0, int(T) - int(t) - 1)

    lam = np.zeros((K, I), dtype=np.float64)
    if pref is not None and K > 1:
        cap = _compute_shadow_cap(c, b, K)
        for k in range(1, K):
            for item in items:
                target = float(pref[k, item]) * R
                if target > 1e-9 and S[k, item] > 0:
                    ratio = float(S[k, item]) / target
                    shortage = 1.0 - ratio
                    if shortage > 1e-12:
                        lam[k, item] = cap * min(shortage, 0.999999)

    adj = _build_adjusted_costs(c, S, K, items, j, lam)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        assignment = _exact_assignment(adj, box, n)
    else:
        assignment = _greedy_assignment(adj, box, n)

    return {items[idx]: int(assignment[idx]) for idx in range(n)}