# DISPATCH_STRATEGY: Use the preferred_rate artifact as a per-facility-item scarcity signal.
# For each real facility item, compare remaining target demand preferred_rate[k,i]*(T-t-1)
# against current stock S[k,i]; if stock is scarce, add a coverage penalty derived from the
# fluid shadow-price cap. Then solve an order-level min-cost assignment with per-order box fees,
# exact for up to 10 items and greedy/local-search otherwise. Invalid or corrupted artifacts
# fall back to zero penalties while still using true routing costs and box fees.
def _validate_rate(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)
    if "preferred_rate" not in data or "item_ids" not in data or "facility_ids" not in data:
        return np.zeros((K, I), dtype=np.float64)

    try:
        rate = np.asarray(data["preferred_rate"], dtype=np.float64)
        iids = np.asarray(data["item_ids"])
        fids = np.asarray(data["facility_ids"])
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if rate.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)
    if not np.all(np.isfinite(rate)):
        return np.zeros((K, I), dtype=np.float64)
    if np.any(rate < 0.0):
        return np.zeros((K, I), dtype=np.float64)

    if iids.shape != (I,) or not np.array_equal(iids, np.arange(I)):
        return np.zeros((K, I), dtype=np.float64)
    if fids.shape != (K,) or not np.array_equal(fids, np.arange(K)):
        return np.zeros((K, I), dtype=np.float64)

    rate = rate.copy()
    rate[0, :] = 0.0
    return rate


def _shadow_cap(inst, K):
    c = np.asarray(inst.c, dtype=np.float64)
    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    b = np.asarray(inst.b, dtype=np.float64)
    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _build_item_costs(inst, q, j, S, rate, R, K, I, shadow_cap):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    acost = np.full((K, I), np.inf, dtype=np.float64)
    acost[0, :] = c[0, :, j]

    if K > 1:
        D = rate * R
        denom = np.maximum(D, 1e-12)
        scarcity = np.clip((D - S) / denom, 0.0, 1.0)
        penalty = shadow_cap * scarcity

        available = S[1:, :] > 0
        acost[1:, :] = np.where(available, c[1:, :, j] + penalty[1:, :], np.inf)

    box = [float(b[k, j]) for k in range(K)]
    return acost, box


def _solve_exact(items, K, acost, box):
    n = len(items)
    full = 1 << n
    inf = float("inf")

    group_cost = [inf] * full
    group_fac = [0] * full

    item_cost_by_fac = []
    for k in range(K):
        item_cost_by_fac.append([float(acost[k, item]) for item in items])

    for k in range(K):
        arr = item_cost_by_fac[k]
        fac_cost = [0.0] * full
        fac_cost[0] = 0.0

        for mask in range(1, full):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = fac_cost[prev] + arr[idx]
            fac_cost[mask] = v if np.isfinite(v) else inf

        for mask in range(1, full):
            total = fac_cost[mask] + box[k]
            if total < group_cost[mask] - 1e-12 or (
                np.abs(total - group_cost[mask]) <= 1e-12 and k > 0 and group_fac[mask] == 0
            ):
                group_cost[mask] = total
                group_fac[mask] = k

    dp = [inf] * full
    dp_choice = [0] * full
    dp[0] = 0.0

    for mask in range(1, full):
        sub = mask
        while sub:
            other = mask ^ sub
            cand = group_cost[sub] + dp[other]
            if cand < dp[mask] - 1e-12:
                dp[mask] = cand
                dp_choice[mask] = sub
            sub = (sub - 1) & mask

    assign = {}
    mask = full - 1
    while mask:
        sub = dp_choice[mask]
        if sub == 0:
            break
        k = group_fac[sub]
        m = sub
        idx = 0
        while m:
            if m & 1:
                assign[items[idx]] = int(k)
            idx += 1
            m >>= 1
        mask ^= sub

    return assign


def _greedy(items, K, acost, box):
    assign = {}
    used = set()

    for item in items:
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = float(acost[k, item])
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_val - 1e-12 or (
                np.abs(cand - best_val) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_val = cand
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for item, k in a.items():
            total += float(acost[k, item])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for item in items:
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

        for old_k in set(assign.values()):
            items_old = [it for it in items if assign[it] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for it in items_old:
                    new_assign[it] = new_k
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
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])

    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S)
    rate = _validate_rate(artifact, K, I)

    R = max(0, int(T) - int(t) - 1)
    shadow_cap = _shadow_cap(inst, K)

    acost, box = _build_item_costs(inst, q, j, S_np, rate, R, K, I, shadow_cap)

    if len(items) <= 10:
        assign = _solve_exact(items, K, acost, box)
    else:
        assign = _greedy(items, K, acost, box)

    for item in items:
        k = assign.get(item, 0)
        if not isinstance(k, (int, np.integer)):
            try:
                k = int(k)
            except (TypeError, ValueError):
                k = 0
        if k < 0 or k >= K or (k > 0 and S_np[k, item] <= 0):
            k = 0
        assign[item] = int(k)

    return assign