# DISPATCH_STRATEGY: Use the artifact preferred_rate as item-level opportunity-cost targets.
# For the current order, compute adjusted per-item costs = variable cost + scarcity penalty when
# remaining real stock is below preferred_rate[k,i]*(T-t). Then solve an order-level assignment
# including per-order box fees (exact facility-subset DP for K<=12, greedy+local search otherwise).
def _loaded_artifact(artifact, K, I):
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None
    if data is None and isinstance(artifact, dict):
        data = artifact
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    pr = data.get('preferred_rate')
    if pr is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        pr = np.array(pr, dtype=np.float64)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)

    if pr.shape == (I, K):
        pr = pr.T
    if pr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    if not np.all(np.isfinite(pr)):
        pr = np.where(np.isfinite(pr), pr, 0.0)
    pr = np.maximum(pr, 0.0)
    if K > 0:
        pr[0, :] = 0.0
    return pr


def _compute_shadow_cap(inst):
    try:
        c = np.array(inst.c, dtype=np.float64)
        b = np.array(inst.b, dtype=np.float64)
    except Exception:
        return 1e-6

    K = c.shape[0]
    if K <= 1:
        return 1e-6

    best_real = np.min(c[1:], axis=0)
    gap = np.maximum(0.0, c[0] - best_real)
    max_var_gap = float(np.max(gap)) if gap.size else 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    return float(max(max_var_gap + max_box, 1e-6))


def _build_item_costs(inst, S_arr, pr, remaining, shadow_cap, q, j):
    items = list(inst.order_types[q])
    K = inst.n_facilities
    n = len(items)

    item_costs = np.full((K, n), np.inf, dtype=np.float64)
    if n == 0:
        return items, item_costs

    for idx, i in enumerate(items):
        item_costs[0, idx] = float(inst.c[0, i, j])
        for k in range(1, K):
            stock = S_arr[k, i]
            if stock <= 0.5:
                continue

            cost = float(inst.c[k, i, j])
            rate = float(pr[k, i])
            if rate > 0.0 and remaining > 0:
                need = rate * remaining
                if need > 0.0:
                    shortage = need - float(stock)
                    if shortage > 0.0:
                        frac = shortage / need
                        if frac > 1.0:
                            frac = 1.0
                        cost += shadow_cap * frac

            item_costs[k, idx] = cost

    return items, item_costs


def _solve_exact(items, K, item_costs, box):
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K

    popcount = [0] * limit
    for m in range(1, limit):
        popcount[m] = popcount[m >> 1] + (m & 1)

    box_sum = [0.0] * limit
    for m in range(1, limit):
        lsb = m & -m
        k = lsb.bit_length() - 1
        box_sum[m] = box_sum[m ^ lsb] + box[k]

    item_mask_cost = []
    for idx in range(n):
        arr = [float('inf')] * limit
        arr[0] = float('inf')
        for m in range(1, limit):
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_costs[k][idx]
            prev = arr[m ^ lsb]
            arr[m] = val if val < prev else prev
        item_mask_cost.append(arr)

    best_mask = 0
    best_cost = float('inf')

    for m in range(1, limit):
        if popcount[m] > n:
            continue

        total = box_sum[m]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_mask_cost:
            v = arr[m]
            if v >= float('inf'):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = m

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = float('inf')
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_costs[k][idx]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _solve_greedy(items, K, item_costs, box):
    n = len(items)
    if n == 0:
        return {}

    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float('inf')
        for k in range(K):
            val = item_costs[k, idx]
            if val >= float('inf'):
                continue
            cost = val + (0.0 if k in used else box[k])
            if cost < best_cost - 1e-12 or (cost <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cost
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(assign_arr):
        used_set = set(assign_arr)
        total = sum(box[k] for k in used_set)
        for idx, k in enumerate(assign_arr):
            total += item_costs[k, idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                val = item_costs[k, idx]
                if val >= float('inf'):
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

        used_facs = set(assign)
        for old_k in used_facs:
            indices = [idx for idx, k in enumerate(assign) if k == old_k]
            if not indices:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                ok = True
                for idx in indices:
                    if item_costs[new_k, idx] >= float('inf'):
                        ok = False
                        break
                if not ok:
                    continue

                new_assign = assign.copy()
                for idx in indices:
                    new_assign[idx] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S)
    K = inst.n_facilities
    I = S_arr.shape[1]

    preferred_rate = _loaded_artifact(artifact, K, I)
    remaining = max(0, int(T) - int(t))
    shadow_cap = _compute_shadow_cap(inst)

    items, item_costs = _build_item_costs(inst, S_arr, preferred_rate, remaining, shadow_cap, q, j)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        allocation = _solve_exact(items, K, item_costs.tolist(), box)
    else:
        allocation = _solve_greedy(items, K, item_costs, box)

    result = {}
    for item in items:
        k = int(allocation.get(item, 0))
        if k < 0 or k >= K:
            k = 0
        if k > 0 and S_arr[k, item] <= 0.5:
            k = 0
        result[item] = k

    return result