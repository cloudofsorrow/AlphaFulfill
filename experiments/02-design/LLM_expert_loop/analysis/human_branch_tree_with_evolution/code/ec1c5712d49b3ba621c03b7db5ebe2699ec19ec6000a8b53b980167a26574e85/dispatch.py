# DISPATCH_STRATEGY: Use the fixed presolve preferred_rate as a future-stock protection target.
# For each real facility/item, future remaining periods are R = max(0, T - t - 1).
# If assigning item i to facility k would leave S[k,i]-1 below preferred_rate[k,i]*R,
# add a scarcity penalty proportional to the shortage, capped by the fallback variable gap
# plus fallback box fee. Then make an order-level assignment minimizing adjusted item costs
# plus per-used-facility box fees. Exact mask enumeration is used when cheap; otherwise a
# greedy local-search assignment is used.

def _validate_artifact(artifact, K, I):
    """Return a clipped, finite preferred_rate array if the artifact is usable, else None."""
    data = artifact_data(artifact, default=None)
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
    return np.maximum(pref, 0.0)


def _scarcity_penalty(inst, S, k, i, j, rate, R):
    """Approximate future-value penalty for using one unit of scarce stock."""
    if k == 0 or R <= 0 or rate is None:
        return 0.0

    try:
        rate = float(rate)
    except Exception:
        return 0.0

    if not np.isfinite(rate) or rate <= 0.0:
        return 0.0

    s = float(S[k, i])
    if s <= 0.0:
        return 0.0  # main dispatch assigns infinite cost to stock-outs

    target = rate * float(R)
    if target <= 1e-12:
        return 0.0

    post_stock = s - 1.0
    shortage = target - post_stock
    if shortage <= 0.0:
        return 0.0

    # Upper bound on the value of protecting this item at this facility.
    gap = float(inst.c[0, i, j]) - float(inst.c[k, i, j])
    box0 = float(inst.b[0, j])
    cap = gap + box0
    if cap <= 0.0:
        return 0.0

    ratio = shortage / max(1.0, target)
    if ratio > 1.0:
        ratio = 1.0
    return cap * ratio


def _assign_exact(items, adj, box):
    """Exact order-level assignment by enumerating facility masks."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = adj[k][idx]
                if val < best:
                    best = val
                m ^= lsb

            if best >= float("inf"):
                feasible = False
                break

            total += best
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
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
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _assign_greedy(items, adj, box):
    """Greedy/local-search order-level assignment for larger facility counts."""
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    assign = {}
    used = set()

    # Initial greedy insertion, accounting for box fee only once per used facility.
    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = adj[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = 0.0
        used_f = set(a.values())
        for k in used_f:
            total += box[k]
        for idx, item in enumerate(items):
            total += adj[a[item]][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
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

        # Whole-facility moves.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_idxs = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            if not old_idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for idx in old_idxs:
                    new_assign[items[idx]] = new_k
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
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = inst.n_facilities
    I = S.shape[1]

    pref = _validate_artifact(artifact, K, I)
    if pref is None:
        # Transparent fallback for corrupted artifact: use myopic costs.
        pref = np.zeros((K, I), dtype=np.float64)

    # Future periods after the current order is served.
    R = max(0, T - t - 1)

    adj = [[0.0] * len(items) for _ in range(K)]
    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                adj[k][idx] = float(inst.c[0, item, j])
            else:
                stock = float(S[k, item])
                if stock <= 0.0:
                    adj[k][idx] = float("inf")
                else:
                    penalty = _scarcity_penalty(inst, S, k, item, j, pref[k, item], R)
                    adj[k][idx] = float(inst.c[k, item, j]) + penalty

    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12 and (1 << K) * len(items) <= 120000:
        allocation = _assign_exact(items, adj, box)
    else:
        allocation = _assign_greedy(items, adj, box)

    return allocation