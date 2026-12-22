# DISPATCH_STRATEGY: Use the artifact's preferred_rate as a capacity target per period.
# For each real facility/item, compute remaining target = preferred_rate * (T-t). If live
# stock is below target, add a shadow-price penalty proportional to the shortfall, where the
# shadow cap is the same global upper bound used by presolve (max variable gap vs fallback plus
# max box fee). The penalty is added to real variable costs; facility 0 has no penalty and
# out-of-stock real options are infeasible. An order-level assignment then optimizes the total
# adjusted cost including per-order box fees. Exact DP is used for K<=12 and greedy local search
# for larger K. Ties prefer fewer fallback shipments and more real facilities.


def _read_pref(artifact, K, I):
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None

    pref = np.clip(pref, 0.0, None).copy()
    if K > 0:
        pref[0, :] = 0.0
    return pref


def _compute_lam(pref, S, items, t, T, shadow_cap):
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)

    if pref is None or K <= 1:
        return lam

    R = max(0.0, float(T - t))
    if R <= 0.0:
        return lam

    for item in items:
        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 0.0:
                continue

            r = float(pref[k, item])
            if r <= 1e-12:
                continue

            # At most one order can arrive per period, so a per-period target rate
            # above 1 is not meaningful for a specific item.
            r = min(r, 1.0)

            target = r * R
            if target <= 0.0:
                continue

            if stock < target:
                shortage = 1.0 - stock / target
                lam[k, item] = shadow_cap * shortage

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
                    row.append(float(c[k, item, j]) + float(lam[k, item]))
                else:
                    row.append(float("inf"))
        adj.append(row)
    return adj


def _exact_assignment(adj, box, n):
    K = len(adj)
    limit = 1 << K
    eps = 1e-12
    INF = float("inf")

    pop_real = [0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        pop_real[mask] = pop_real[mask ^ lsb] + (1 if k > 0 else 0)

    dp_cost = [INF] * limit
    dp_fb = [0] * limit
    dp_cost[0] = 0.0

    choice_history = []
    prev_history = []

    for idx in range(n):
        new_cost = [INF] * limit
        new_fb = [n + 1] * limit
        new_prev = [-1] * limit
        new_choice = [-1] * limit

        for mask in range(limit):
            cur_cost = dp_cost[mask]
            if cur_cost >= INF:
                continue
            cur_fb = dp_fb[mask]

            for k in range(K):
                val = adj[k][idx]
                if val >= INF:
                    continue

                nm = mask | (1 << k)
                add = val
                if (mask & (1 << k)) == 0:
                    add += box[k]

                nc = cur_cost + add
                nfb = cur_fb + (1 if k == 0 else 0)

                old_c = new_cost[nm]
                if nc < old_c - eps:
                    new_cost[nm] = nc
                    new_fb[nm] = nfb
                    new_prev[nm] = mask
                    new_choice[nm] = k
                elif abs(nc - old_c) <= eps and nfb < new_fb[nm]:
                    new_cost[nm] = nc
                    new_fb[nm] = nfb
                    new_prev[nm] = mask
                    new_choice[nm] = k

        dp_cost = new_cost
        dp_fb = new_fb
        choice_history.append(new_choice)
        prev_history.append(new_prev)

    best_mask = -1
    best_cost = INF
    best_fb = n + 1
    best_real = -1

    for mask in range(limit):
        cost = dp_cost[mask]
        if cost >= INF:
            continue

        fb = dp_fb[mask]
        rc = pop_real[mask]

        better = False
        if cost < best_cost - eps:
            better = True
        elif abs(cost - best_cost) <= eps:
            if fb < best_fb:
                better = True
            elif fb == best_fb and rc > best_real:
                better = True

        if better:
            best_mask = mask
            best_cost = cost
            best_fb = fb
            best_real = rc

    if best_mask < 0:
        return [0] * n

    assignment = [0] * n
    m = best_mask
    for idx in range(n - 1, -1, -1):
        k = choice_history[idx][m]
        assignment[idx] = k
        m = prev_history[idx][m]

    return assignment


def _greedy_assignment(adj, box, n):
    K = len(adj)
    eps = 1e-12
    INF = float("inf")

    assignment = [0] * n
    used = set()

    # Initial greedy assignment.
    for idx in range(n):
        best_k = 0
        best_cost = INF
        for k in range(K):
            if adj[k][idx] >= INF:
                continue
            val = adj[k][idx]
            if k not in used:
                val += box[k]

            if val < best_cost - eps:
                best_cost = val
                best_k = k
            elif abs(val - best_cost) <= eps and k > 0 and best_k == 0:
                best_cost = val
                best_k = k

        assignment[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a))
        for idx, k in enumerate(a):
            total += adj[k][idx]
        return total

    def fallback_count(a):
        return sum(1 for k in a if k == 0)

    def is_better(new_a, new_cost, old_a, old_cost):
        if new_cost < old_cost - eps:
            return True
        if new_cost <= old_cost + eps:
            nf = fallback_count(new_a)
            of = fallback_count(old_a)
            if nf < of:
                return True
            if nf == of:
                nr = len(set(k for k in new_a if k > 0))
                oldr = len(set(k for k in old_a if k > 0))
                if nr > oldr:
                    return True
        return False

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        # Single-item moves.
        for idx in range(n):
            old = assignment[idx]
            for k in range(K):
                if k == old:
                    continue
                if adj[k][idx] >= INF:
                    continue

                new_a = assignment.copy()
                new_a[idx] = k
                cost = total_cost(new_a)

                if is_better(new_a, cost, assignment, current):
                    assignment = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items currently served by one facility together.
        for old_k in set(assignment):
            idxs = [idx for idx, k in enumerate(assignment) if k == old_k]
            if not idxs:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(adj[new_k][idx] >= INF for idx in idxs):
                    continue

                new_a = assignment.copy()
                for idx in idxs:
                    new_a[idx] = new_k

                cost = total_cost(new_a)
                if is_better(new_a, cost, assignment, current):
                    assignment = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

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

    # Same global shadow-cap upper bound used by presolve.
    if K > 1:
        min_real = c[1:].min(axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    lam = _compute_lam(pref, S, items, t, T, shadow_cap)
    adj = _build_adjusted_costs(c, S, K, items, j, lam)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        assignment = _exact_assignment(adj, box, n)
    else:
        assignment = _greedy_assignment(adj, box, n)

    return {items[idx]: int(assignment[idx]) for idx in range(n)}