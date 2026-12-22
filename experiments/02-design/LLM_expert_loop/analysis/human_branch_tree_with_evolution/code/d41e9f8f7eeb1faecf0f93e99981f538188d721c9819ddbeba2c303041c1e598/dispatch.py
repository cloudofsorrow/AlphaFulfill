# DISPATCH_STRATEGY: Use the presolve preferred_rate as a per-period facility-item demand forecast.
# For each real facility/item, model the future demand after the current order as Binomial(
#   n=max(0, T-t-1), p=preferred_rate[k,i]
# ). If using one unit of stock now, the probability of causing an extra future
# fallback item is P(D >= current_stock). The expected future cost gap is computed
# as a demand-weighted average of variable cost differences plus the relevant box-fee
# impact, using the static instance data. Add that expected gap as a scarcity penalty
# to real-variable costs, then solve the current order's facility-subset assignment
# exactly for small K or via greedy/local-search otherwise.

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


def _binomial_exceed_prob(n, p, s):
    """P(D >= s) for D ~ Binomial(n, p)."""
    if s <= 0:
        return 1.0
    if n <= 0 or p <= 1e-15:
        return 0.0
    if p >= 1.0:
        return 1.0 if n >= s else 0.0

    mean = n * p
    var = mean * (1.0 - p)
    std = math.sqrt(max(var, 1e-300))

    if s > mean + 12.0 * std + 10.0:
        return 0.0

    use_normal = (n > 500 and mean > 30.0) or (mean > 30.0 and 0.005 < p < 0.995)
    if use_normal:
        z = (s - 0.5 - mean) / std
        return max(0.0, min(1.0, 0.5 * math.erfc(z / math.sqrt(2.0))))

    if p <= 0.5:
        q = 1.0 - p
        term = q ** n
        cdf = term
        for d in range(1, int(s)):
            term *= (n - d + 1.0) / d * p / q
            cdf += term
            if term < 1e-15 and d > mean:
                break
        return max(0.0, 1.0 - cdf)
    else:
        fail_prob = 1.0 - p
        m = n - int(s)
        if m < 0:
            return 0.0
        term = (1.0 - fail_prob) ** n
        cdf_fail = term
        fail_mean = n * fail_prob
        for d in range(1, m + 1):
            term *= (n - d + 1.0) / d * fail_prob / (1.0 - fail_prob)
            cdf_fail += term
            if term < 1e-15 and d > fail_mean:
                break
        return max(0.0, min(1.0, cdf_fail))


def _build_effective_costs(items, j, S, c, b, preferred_rate, inst, t, T, K, J):
    n = len(items)
    future_periods = max(0, T - t - 1)
    eff = np.full((n, K), np.inf, dtype=np.float64)

    item_to_idx = {item: idx for idx, item in enumerate(items)}
    demands = [[] for _ in range(n)]

    lam = np.asarray(inst.lam, dtype=np.float64)
    for q, oitems in enumerate(inst.order_types):
        q_items = list(oitems)
        qlen = len(q_items)
        for item in q_items:
            idx = item_to_idx.get(item)
            if idx is None:
                continue
            row = lam[q]
            for jj in range(J):
                w = float(row[jj])
                if w > 1e-12:
                    demands[idx].append((jj, w, qlen))

    for idx, item in enumerate(items):
        eff[idx, 0] = float(c[0, item, j])

        for k in range(1, K):
            stock = int(S[k, item])
            if stock <= 0:
                continue

            total_w = 0.0
            gap_sum = 0.0

            for jj, w, qlen in demands[idx]:
                var_gap = float(c[0, item, jj] - c[k, item, jj])

                if qlen == 1:
                    box_gap = float(b[0, jj] - b[k, jj])
                else:
                    # If the future order has other items still using k,
                    # b[k,jj] is retained and fallback adds b[0,jj].
                    box_gap = float(b[0, jj])

                g = var_gap + box_gap
                if g < 0.0:
                    g = 0.0

                gap_sum += w * g
                total_w += w

            if total_w > 1e-12:
                gap = gap_sum / total_w
            else:
                var_gap = float(c[0, item, j] - c[k, item, j])
                box_gap = float(b[0, j] - b[k, j])
                gap = max(0.0, var_gap + box_gap)

            p = float(preferred_rate[k, item])
            prob = _binomial_exceed_prob(future_periods, p, stock) if future_periods > 0 else 0.0
            eff[idx, k] = float(c[k, item, j]) + prob * gap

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
            m -= lsb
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

    while improved and passes < 10:
        improved = False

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
            passes += 1
            continue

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
                    idx_item = items.index(item)
                    if not np.isfinite(eff[idx_item, new_k]):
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

        passes += 1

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
    J = np.asarray(inst.lam).shape[1]

    preferred_rate = _safe_preferred_rate(artifact, K, I)
    eff = _build_effective_costs(
        items, j, S_np, c_np, b_np, preferred_rate, inst, t, T, K, J
    )

    box_vec = [float(b_np[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 200:
        return _assign_exact(items, eff, box_vec, K)

    return _assign_greedy(items, eff, box_vec, K)