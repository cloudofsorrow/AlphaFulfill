# DISPATCH_STRATEGY: This is an order-level assignment policy. It scores
# candidate facility/item assignments by variable cost, per-order box fee, and
# a scarcity penalty derived from the presolve preferred_rate. For a future
# horizon of T - t - 1 periods, preferred_rate * future_periods is treated as
# the remaining target stock for each real facility/item; stock below target is
# protected by a penalty equal to a global shadow cap times the shortage
# fraction. If the artifact is missing, nonnumeric, nonfinite, negative, or
# wrongly shaped, the entire penalty signal is treated as invalid and a pure
# cost + box-fee order-level optimizer is used instead.
def _get_valid_rate(artifact, K, I):
    try:
        data = artifact_data(artifact, None)
        if not isinstance(data, dict):
            return None
        pr = data.get("preferred_rate")
        if pr is None:
            return None
        pr = np.asarray(pr, dtype=np.float64)
        if pr.shape != (K, I):
            return None
        if not np.all(np.isfinite(pr)):
            return None
        if np.any(pr < 0.0):
            return None
        return pr
    except Exception:
        return None


def _build_penalties(pr, S, t, T, c, b, items):
    pen = {}
    if pr is None:
        return pen

    future_periods = float(T) - float(t) - 1.0
    if future_periods <= 0.0:
        return pen

    K = c.shape[0]
    if K <= 1:
        return pen

    # Match the presolve shadow-cap construction as closely as possible:
    # global maximum variable gap plus global maximum box fee.
    max_box = float(np.max(b))
    min_real = np.min(c[1:, :, :], axis=0)
    max_gap = float(np.max(np.maximum(0.0, c[0, :, :] - min_real)))
    base = max(0.0, max_box + max_gap)
    if base <= 1e-12:
        return pen

    for k in range(1, K):
        for item in items:
            stock = float(S[k, item])
            if stock < 1.0 - 1e-9:
                continue

            target = float(pr[k, item]) * future_periods
            if target <= 1e-9:
                continue

            ratio = (target - stock) / target
            if ratio <= 0.0:
                continue

            pen[(int(k), int(item))] = base * min(ratio, 1.0)

    return pen


def _assignment_cost(assign, c, b, pen, j, items):
    used = set()
    total = 0.0
    for item in items:
        k = int(assign[item])
        used.add(k)
        total += float(c[k, item, j])
        total += pen.get((k, int(item)), 0.0)

    for k in used:
        total += float(b[k, j])

    return total


def _exact_assign(c, b, S, pen, items, j):
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << n
    full = limit - 1

    block_cost = [float('inf')] * limit
    block_fac = [0] * limit
    block_cost[0] = 0.0

    for mask in range(1, limit):
        bits = []
        m = mask
        while m:
            lsb = m & -m
            bits.append(lsb.bit_length() - 1)
            m ^= lsb

        best = float('inf')
        best_k = 0
        K = c.shape[0]

        for k in range(K):
            feasible = True
            cost_k = float(b[k, j])

            for idx in bits:
                item = items[idx]
                if k > 0 and float(S[k, item]) < 1.0 - 1e-9:
                    feasible = False
                    break

                cost_k += float(c[k, item, j])
                if k > 0:
                    cost_k += pen.get((int(k), int(item)), 0.0)

            if not feasible:
                continue

            if cost_k < best - 1e-12 or (
                abs(cost_k - best) <= 1e-12 and k > 0 and best_k == 0
            ):
                best = cost_k
                best_k = k

        block_cost[mask] = best
        block_fac[mask] = best_k

    dp = [float('inf')] * limit
    dp[0] = 0.0

    for mask in range(1, limit):
        first = mask & -mask
        sub = mask
        best_val = float('inf')

        while sub:
            if sub & first:
                bc = block_cost[sub]
                if bc < float('inf'):
                    val = bc + dp[mask ^ sub]
                    if val < best_val:
                        best_val = val
            sub = (sub - 1) & mask

        dp[mask] = best_val

    if dp[full] >= float('inf'):
        return {item: 0 for item in items}

    rem = full
    assign = {}

    while rem:
        first = rem & -rem
        sub = rem
        best_sub = 0
        best_val = float('inf')

        while sub:
            if sub & first:
                bc = block_cost[sub]
                if bc < float('inf'):
                    val = bc + dp[rem ^ sub]
                    if val < best_val - 1e-12:
                        best_val = val
                        best_sub = sub
            sub = (sub - 1) & rem

        if best_sub == 0:
            m = rem
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                assign[items[idx]] = 0
                m ^= lsb
            rem = 0
        else:
            k = int(block_fac[best_sub])
            m = best_sub
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                assign[items[idx]] = k
                m ^= lsb
            rem ^= best_sub

    return assign


def _greedy_assign(c, b, S, pen, items, j):
    K = c.shape[0]
    n = len(items)

    cand = []
    for item in items:
        lst = [0]
        for k in range(1, K):
            if float(S[k, item]) >= 1.0 - 1e-9:
                lst.append(k)
        cand.append(lst)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float('inf')

        for k in cand[idx]:
            val = float(c[k, item, j]) + pen.get((int(k), int(item)), 0.0)
            if k not in used:
                val += float(b[k, j])

            if val < best_cost - 1e-12 or (
                abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = val
                best_k = k

        assign[item] = best_k
        used.add(best_k)

    current = _assignment_cost(assign, c, b, pen, j, items)
    item_to_idx = {item: idx for idx, item in enumerate(items)}

    improved = True
    passes = 0
    max_passes = 3 if n > 20 else 5

    while improved and passes < max_passes:
        improved = False
        passes += 1

        # Single-item moves.
        for idx, item in enumerate(items):
            old = int(assign[item])
            for k in cand[idx]:
                if k == old:
                    continue

                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(new_assign, c, b, pen, j, items)

                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Merge/move all items from one used facility to another.
        used_facs = set(int(v) for v in assign.values())
        for old_k in used_facs:
            items_old = [it for it in items if int(assign[it]) == old_k]
            if not items_old:
                continue

            common = set(cand[item_to_idx[items_old[0]]])
            for it in items_old[1:]:
                common &= set(cand[item_to_idx[it]])

            for new_k in common:
                if new_k == old_k:
                    continue

                new_assign = assign.copy()
                for it in items_old:
                    new_assign[it] = new_k

                cost = _assignment_cost(new_assign, c, b, pen, j, items)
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

    K = int(S_arr.shape[0])
    I = int(S_arr.shape[1])

    pr = _get_valid_rate(artifact, K, I)
    pen = _build_penalties(pr, S_arr, t, T, c, b, items)

    n = len(items)
    use_exact = (n <= 8) or (n <= 10 and K <= 800) or (n <= 12 and K <= 100)

    if use_exact:
        return _exact_assign(c, b, S_arr, pen, items, j)

    return _greedy_assign(c, b, S_arr, pen, items, j)