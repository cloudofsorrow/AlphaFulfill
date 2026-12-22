# DISPATCH_STRATEGY:
# Use the presolve Artifact's preferred_rate as an estimate of future item-facility demand.
# For each real facility/item, compute an expected future unit value from variable and per-item
# box savings, weighted by future arrival rates. Then add an opportunity penalty equal to
# future_value * P(future demand >= current stock), approximating future demand as Poisson.
# The order-level assignment then minimizes current variable costs plus current per-used-facility
# box fees plus these future opportunity costs, using exact subset enumeration when K is small
# and greedy/local-search otherwise.

def _safe_preferred_rate(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if arr.shape != (K, I) or not np.all(np.isfinite(arr)):
        return np.zeros((K, I), dtype=np.float64)

    return np.maximum(arr, 0.0)


def _poisson_tail_ge(s, mean):
    if mean <= 1e-12:
        return 0.0
    if s <= 0:
        return 1.0

    # Exact tail for small counts; normal approximation for larger counts.
    if s <= 80:
        term = math.exp(-mean)
        cdf = term
        for d in range(1, int(s)):
            term *= mean / d
            cdf += term
            if term < 1e-14 and cdf > 0.999:
                break
        return min(1.0, max(0.0, 1.0 - cdf))

    z = (float(s) - 0.5 - mean) / math.sqrt(mean)
    tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    return min(1.0, max(0.0, tail))


def _effective_costs(items, j, S, c, b, lam, order_types, rate, t, T, K):
    n = len(items)
    eff = np.full((n, K), np.inf, dtype=np.float64)
    remaining = max(0, T - t)

    order_membership = []
    for item in items:
        qs = []
        for q in range(len(order_types)):
            if item in order_types[q]:
                qs.append(q)
        order_membership.append(qs)

    future_value = {}

    # Compute expected future value of one unit of inventory for each real facility/item.
    for idx, item in enumerate(items):
        qs = order_membership[idx]
        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0.0:
                continue
            r = float(rate[k, item])
            if r <= 1e-12:
                continue

            num = 0.0
            den = 0.0
            for q in qs:
                nq = max(1, len(order_types[q]))
                for j2 in range(lam.shape[1]):
                    prob = lam[q, j2]
                    if prob <= 1e-12:
                        continue

                    var_gap = c[0, item, j2] - c[k, item, j2]
                    box_gap = b[0, j2] - b[k, j2]
                    benefit = var_gap + box_gap / nq
                    if benefit > 0.0:
                        num += prob * benefit
                    den += prob

            future_value[(k, item)] = (num / den) if den > 1e-12 else 0.0

    # Build effective variable costs.
    for idx, item in enumerate(items):
        eff[idx, 0] = float(c[0, item, j])

        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0.0:
                continue

            val = float(c[k, item, j])
            r = float(rate[k, item])

            if r > 1e-12 and remaining > 0:
                mean = r * remaining
                if mean > 1e-12:
                    p = _poisson_tail_ge(stock, mean)
                    val += future_value.get((k, item), 0.0) * p

            eff[idx, k] = val

    return eff


def _assign_exact(items, eff, box_vec, K):
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    min_cost = np.full((limit, n), np.inf, dtype=np.float64)

    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb

        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + box_vec[k]
        min_cost[mask] = np.minimum(min_cost[prev], eff[:, k])

    best_mask = 1
    best_total = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask] + float(np.sum(min_cost[mask]))
        if total < best_total:
            best_total = total
            best_mask = mask

    if not np.isfinite(best_total) or best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = eff[idx, k]
            if val < best_c:
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _assign_greedy(items, eff, box_vec, K):
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf

        for k in range(K):
            if not np.isfinite(eff[idx, k]):
                continue
            val = eff[idx, k] + (box_vec[k] if k not in used else 0.0)
            if val < best_cost:
                best_cost = val
                best_k = k

        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box_vec[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += eff[idx, a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0
    item_indices = {item: idx for idx, item in enumerate(items)}

    while improved and passes < 20:
        improved = False
        passes += 1

        # Single-item moves.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(eff[idx, k]):
                    continue

                new_a = assign.copy()
                new_a[item] = k
                cost = total_cost(new_a)

                if cost < current - 1e-12:
                    assign = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Group moves: move all items currently assigned to old_k to new_k.
        used_facs = list(set(assign.values()))
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_a = assign.copy()
                ok = True
                for item in items_old:
                    idx2 = item_indices[item]
                    if not np.isfinite(eff[idx2, new_k]):
                        ok = False
                        break
                    new_a[item] = new_k

                if not ok:
                    continue

                cost = total_cost(new_a)
                if cost < current - 1e-12:
                    assign = new_a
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

    S_np = np.asarray(S, dtype=np.float64)
    c_np = np.asarray(inst.c, dtype=np.float64)
    b_np = np.asarray(inst.b, dtype=np.float64)

    K = S_np.shape[0]
    I = S_np.shape[1]

    preferred_rate = _safe_preferred_rate(artifact, K, I)
    lam_np = np.asarray(inst.lam, dtype=np.float64)

    eff = _effective_costs(
        items,
        j,
        S_np,
        c_np,
        b_np,
        lam_np,
        inst.order_types,
        preferred_rate,
        t,
        T,
        K,
    )

    box_vec = [float(b_np[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 200:
        return _assign_exact(items, eff, box_vec, K)

    return _assign_greedy(items, eff, box_vec, K)