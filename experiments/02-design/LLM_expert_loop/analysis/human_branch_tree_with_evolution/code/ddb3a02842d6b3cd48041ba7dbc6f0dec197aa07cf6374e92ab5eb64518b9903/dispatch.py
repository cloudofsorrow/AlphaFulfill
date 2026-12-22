# DISPATCH_STRATEGY: Build effective per-item facility costs by adding a scarcity
# penalty derived from the fixed presolve target slope. The slope is interpreted
# as the per-future-period reserve: future_reserve = slope * max(0, T-t-1).
# Using one unit of a real facility now may consume a future-reserved unit; the
# marginal missing reserve is clip(future_reserve - stock + 1, 0, 1). That
# marginal quantity is multiplied by the expected future cost gap (fallback
# variable cost plus box-fee gap per item) to obtain the scarcity penalty.
# Assignment is then an order-level cost-minimization over current variable
# costs, current per-order box fees, and these scarcity penalties.

def _read_slope(artifact, K, I):
    slope = np.zeros((K, I), dtype=np.float64)
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return slope

    arr = data.get("target_slope")
    if arr is None:
        return slope

    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == K * I:
        arr = arr.reshape(K, I)
    if arr.shape != (K, I):
        return slope

    arr = np.where(np.isfinite(arr), arr, 0.0)
    slope = np.clip(arr, 0.0, 1.0)
    slope[0, :] = 0.0
    return slope


def _build_eff_matrix(items, j, stock, future_reserve, inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    lam = np.asarray(inst.lam, dtype=np.float64)
    order_types = inst.order_types

    K, I = stock.shape
    J = c.shape[2]
    n = len(items)

    # Future demand weights for the items in the current order.
    demand = np.zeros((n, J), dtype=np.float64)
    total_prob = np.zeros(n, dtype=np.float64)
    weighted_size = np.zeros(n, dtype=np.float64)

    for qi, items_q in enumerate(order_types):
        rate_q = float(lam[qi, :].sum())
        if rate_q <= 1e-12:
            continue
        for idx, i in enumerate(items):
            if i in items_q:
                demand[idx, :] += lam[qi, :]
                total_prob[idx] += rate_q
                weighted_size[idx] += rate_q * len(items_q)

    expected_size = np.where(
        total_prob > 1e-12,
        weighted_size / np.maximum(total_prob, 1e-12),
        1.0,
    )

    # Expected future fallback cost gap per reserved unit.
    weight = np.zeros((K, n), dtype=np.float64)
    for idx, i in enumerate(items):
        w = demand[idx, :]
        wsum = float(w.sum())
        if wsum <= 1e-12:
            continue
        inv_wsum = 1.0 / wsum
        for k in range(1, K):
            var_gap = float(np.dot(w, np.maximum(0.0, c[0, i, :] - c[k, i, :])) * inv_wsum)
            box_gap = float(np.dot(w, np.maximum(0.0, b[0, :] - b[k, :])) * inv_wsum)
            weight[k, idx] = var_gap + box_gap / max(1.0, expected_size[idx])

    eff = np.full((K, n), np.inf, dtype=np.float64)

    for idx, i in enumerate(items):
        eff[0, idx] = float(c[0, i, j])
        for k in range(1, K):
            s = stock[k, i]
            if s <= 1e-9:
                continue

            marginal = future_reserve[k, i] - s + 1.0
            if marginal < 0.0:
                marginal = 0.0
            elif marginal > 1.0:
                marginal = 1.0

            penalty = weight[k, idx] * marginal
            eff[k, idx] = float(c[k, i, j]) + penalty

    return eff


def _assignment_cost(eff, box, items, assign):
    used = set(assign.values())
    total = sum(float(box[k]) for k in used)
    for idx, item in enumerate(items):
        val = eff[assign[item], idx]
        if not np.isfinite(val):
            return np.inf
        total += val
    return total


def _exact_assign(eff, box, items):
    K = eff.shape[0]
    n = eff.shape[1]
    if n == 0:
        return {}

    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + float(box[k])

    item_costs = []
    for idx in range(n):
        arr = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = eff[k, idx]
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            v = item_costs[idx][mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if not feasible:
            continue

        if total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask
        elif total <= best_cost + 1e-12:
            # On an exact tie, prefer a solution that does not rely on facility 0.
            if (best_mask & 1) and not (mask & 1):
                best_cost = total
                best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = eff[k, idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _greedy_local_assign(eff, box, items):
    K = eff.shape[0]
    n = eff.shape[1]
    if n == 0:
        return {}

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = np.inf
        for k in range(K):
            val = eff[k, idx]
            if not np.isfinite(val):
                continue
            total = val + (0.0 if k in used else float(box[k]))
            if total < best_val - 1e-12 or (total <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = total
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    current = _assignment_cost(eff, box, items, assign)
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
                if not np.isfinite(eff[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(eff, box, items, new_assign)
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
            old_items = [item for idx, item in enumerate(items) if assign[item] == old_k]
            if not old_items:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in old_items:
                    new_assign[item] = new_k
                cost = _assignment_cost(eff, box, items, new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {item: int(assign[item]) for item in items}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    K = S.shape[0]
    I = S.shape[1]

    stock = np.asarray(S, dtype=np.float64)
    slope = _read_slope(artifact, K, I)

    remaining = max(0, T - t - 1)
    future_reserve = slope * remaining

    eff = _build_eff_matrix(items, j, stock, future_reserve, inst)
    box = np.asarray([float(inst.b[k, j]) for k in range(K)], dtype=np.float64)

    if K <= 12:
        return _exact_assign(eff, box, items)
    else:
        return _greedy_local_assign(eff, box, items)