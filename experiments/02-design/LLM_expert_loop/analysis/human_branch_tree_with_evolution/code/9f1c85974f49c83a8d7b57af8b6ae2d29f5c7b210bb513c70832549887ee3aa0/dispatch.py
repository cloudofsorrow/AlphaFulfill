# DISPATCH_STRATEGY: Recover shadow prices from preferred_rate:
# lam[k,i] = shadow_cap * max(0, 1 - S[k,i] / (R * preferred_rate[k,i]))
# for real facilities with positive remaining target, where R = remaining future periods
# after the current arriving order. Add lam to real item costs, then make an order-level
# assignment minimizing sum of item costs plus per-used-facility box charges.
# Exact assignment is used for K<=12 (facility-subset DP) or for n<=5 (item-set DP);
# otherwise a greedy/local-search order-level heuristic is used.
# Invalid/nonfinite artifact data disables the shadow-price signal entirely.

def _artifact_rates(artifact, K, I):
    if artifact is None:
        return None
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None
    if not isinstance(data, dict):
        return None
    if "preferred_rate" not in data:
        return None
    try:
        arr = np.asarray(data["preferred_rate"], dtype=np.float64)
    except Exception:
        return None
    if arr.shape != (K, I):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _shadow_prices(pr, S, R, c, b):
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)
    if pr is None or K <= 1:
        return lam

    min_real = np.min(c[1:], axis=0)  # (I,J)
    max_var_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    if R <= 0:
        return lam

    target = R * pr[1:]
    stock = S[1:]
    above = target > stock + 1e-12
    denom = np.where(above & (target > 0), target, 1.0)
    frac = np.where(above & (stock > 0), 1.0 - stock / denom, 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    lam[1:] = shadow_cap * frac
    return lam


def _exact_by_facilities(adj, box, items):
    K, n = adj.shape
    limit = 1 << K
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_cost = float("inf")
    best_mask = 0

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for idx in range(n):
            m = mask
            best = float("inf")
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(adj[k, idx])
                if val < best - 1e-12 or (val <= best + 1e-12 and k > 0 and best == 0):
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

    assign = {}
    for idx, item in enumerate(items):
        m = best_mask
        best_k = 0
        best_val = float("inf")
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(adj[k, idx])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m ^= lsb
        assign[item] = best_k
    return assign


def _exact_by_items(adj, box, items):
    K, n = adj.shape
    N = 1 << n

    block_cost = [float("inf")] * N
    block_fac = [0] * N

    for mask in range(1, N):
        sum_costs = np.zeros(K, dtype=np.float64)
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            sum_costs += adj[:, idx]
            m ^= lsb

        with_box = sum_costs + box
        best_k = 0
        best_val = float(with_box[0])
        for k in range(1, K):
            val = float(with_box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and best_k == 0):
                best_val = val
                best_k = k
        block_cost[mask] = best_val
        block_fac[mask] = best_k

    dp = [float("inf")] * N
    part = [0] * N
    dp[0] = 0.0

    for mask in range(1, N):
        best = float("inf")
        best_sub = 0
        sub = mask
        while sub:
            val = dp[mask ^ sub] + block_cost[sub]
            if val < best - 1e-12:
                best = val
                best_sub = sub
            sub = (sub - 1) & mask
        dp[mask] = best
        part[mask] = best_sub

    assign = {}
    mask = N - 1
    while mask:
        sub = part[mask]
        k = block_fac[sub]
        m = sub
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            assign[items[idx]] = k
            m ^= lsb
        mask ^= sub

    return assign


def _greedy_order_assign(adj, box, items):
    K, n = adj.shape
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = float(adj[k, idx]) + (0.0 if k in used else float(box[k]))
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        u = set(a.values())
        total = sum(float(box[k]) for k in u)
        for idx, item in enumerate(items):
            total += float(adj[a[item], idx])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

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

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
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
    items = list(inst.order_types[q])
    if not items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    K = int(inst.n_facilities)
    I = S_arr.shape[1]
    future_periods = max(0, int(T) - int(t) - 1)

    pr = _artifact_rates(artifact, K, I)
    lam = _shadow_prices(pr, S_arr, future_periods, c, b)

    n = len(items)
    adj = np.empty((K, n), dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                adj[k, idx] = float(c[k, item, j])
            elif S_arr[k, item] > 0:
                adj[k, idx] = float(c[k, item, j]) + float(lam[k, item])
            else:
                adj[k, idx] = float("inf")

    box = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    if K <= 12:
        allocation = _exact_by_facilities(adj, box, items)
    elif n <= 5:
        allocation = _exact_by_items(adj, box, items)
    else:
        allocation = _greedy_order_assign(adj, box, items)

    for item in items:
        if item not in allocation or allocation[item] < 0 or allocation[item] >= K:
            allocation[item] = 0

    return allocation