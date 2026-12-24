# DISPATCH_STRATEGY: For current order (q,j), choose a set of used facilities and
# an item-to-facility assignment minimizing immediate variable cost + per-order box
# fee + stochastic inventory penalty. The fixed Artifact supplies stockout_cost and
# future_rate; the penalty for consuming one real unit of (k,i) is
#     stockout_cost[k,i] * P(Poisson(future_rate[k,i] * (T-t)) >= S[k,i]).
# Assignment is solved exactly over facility masks when K <= 12, otherwise by
# greedy insertion plus local search. Corrupted/missing Artifact yields zero
# penalties, but the true Artifact is the primary decision signal in normal use.

def _poisson_tail(mu, s):
    """P(Poisson(mu) >= s), computed exactly for moderate values and approximated
    with a normal CDF for larger ones."""
    mu = float(mu)
    s = int(s)
    if mu <= 0.0:
        return 0.0
    if s <= 0:
        return 1.0

    def _norm_cdf(z):
        if z < 0.0:
            return 1.0 - _norm_cdf(-z)
        x = z / np.sqrt(2.0)
        t = 1.0 / (1.0 + 0.3275911 * x)
        poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                 - 0.284496736) * t + 0.254829592)
        erf = 1.0 - poly * t * np.exp(-x * x)
        return 0.5 * (1.0 + erf)

    # Normal approximation with continuity correction for large means or targets.
    if mu > 60.0 or s > 120:
        if mu <= 0.0:
            return 0.0
        z = (s - 0.5 - mu) / np.sqrt(mu)
        return max(0.0, min(1.0, 1.0 - _norm_cdf(z)))

    # Exact summation of Poisson pmf up to s-1.
    pmf = np.exp(-mu)
    cdf = pmf
    for k in range(1, s):
        pmf = pmf * mu / k
        cdf += pmf
        if pmf < 1e-15 and k > mu:
            break
    return max(0.0, min(1.0, 1.0 - cdf))


def _order_cost(assign, items, item_costs, box):
    """Total cost for an assignment: item costs plus each used facility's box fee."""
    used = set()
    total = 0.0
    for idx, item in enumerate(items):
        k = assign[item]
        used.add(k)
        total += float(item_costs[idx][k])
    for k in used:
        total += float(box[k])
    return total


def _exact_assignment(items, item_costs, box, K):
    """Exact optimal assignment by enumerating used-facility subsets."""
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(box[k])

    item_mins = [[float("inf")] * limit for _ in items]
    for idx in range(n):
        arr = item_mins[idx]
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = float(item_costs[idx][k])
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for idx in range(n):
            v = item_mins[idx][mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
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
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(item_costs[idx][k])
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(items, item_costs, box, K):
    """Fast greedy assignment plus first-improvement local search."""
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = float(item_costs[idx][k])
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else float(box[k]))
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    current = _order_cost(assign, items, item_costs, box)
    improved = True
    passes = 0
    item_to_idx = {item: idx for idx, item in enumerate(items)}

    while improved and passes < 15:
        improved = False
        passes += 1

        # Try single-item moves.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_costs[idx][k]):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _order_cost(new_assign, items, item_costs, box)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Try moving all items currently at one facility to another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                feasible = True
                for item in items_old:
                    if not np.isfinite(item_costs[item_to_idx[item]][new_k]):
                        feasible = False
                        break
                if not feasible:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cost = _order_cost(new_assign, items, item_costs, box)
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

    K = inst.n_facilities
    I = S.shape[1]
    box = [float(inst.b[k, j]) for k in range(K)]

    # Explicitly consume the Artifact.
    ad = artifact_data(artifact, default=None)
    stockout_cost = None
    future_rate = None
    shadow_cap = 0.0

    if isinstance(ad, dict):
        sc_raw = ad.get("stockout_cost")
        fr_raw = ad.get("future_rate")
        if sc_raw is not None and fr_raw is not None:
            try:
                sc = np.asarray(sc_raw, dtype=np.float64)
                fr = np.asarray(fr_raw, dtype=np.float64)
                shadow_cap = float(ad.get("shadow_cap", 0.0))
                if (sc.shape == (K, I) and fr.shape == (K, I)
                        and np.all(np.isfinite(sc)) and np.all(np.isfinite(fr))
                        and np.isfinite(shadow_cap)):
                    stockout_cost = sc
                    future_rate = fr
                else:
                    stockout_cost = None
                    future_rate = None
            except Exception:
                stockout_cost = None
                future_rate = None

    if stockout_cost is None or future_rate is None:
        stockout_cost = np.zeros((K, I), dtype=np.float64)
        future_rate = np.zeros((K, I), dtype=np.float64)
        shadow_cap = 0.0

    stockout_cost = np.maximum(stockout_cost, 0.0)
    future_rate = np.maximum(future_rate, 0.0)
    if shadow_cap > 0.0:
        stockout_cost = np.minimum(stockout_cost, shadow_cap)

    remaining = max(0, T - t)

    item_costs = []
    for item in items:
        row = []
        for k in range(K):
            if k == 0:
                row.append(float(inst.c[0, item, j]))
            else:
                stock = S[k, item]
                if stock <= 1e-9:
                    row.append(float("inf"))
                else:
                    mu = float(future_rate[k, item]) * remaining
                    tail = _poisson_tail(mu, int(stock))
                    penalty = float(stockout_cost[k, item]) * tail
                    row.append(float(inst.c[k, item, j]) + float(penalty))
        item_costs.append(row)

    if K <= 12 and len(items) <= 30:
        alloc = _exact_assignment(items, item_costs, box, K)
    else:
        alloc = _greedy_assignment(items, item_costs, box, K)

    final = {}
    for idx, item in enumerate(items):
        k = alloc.get(item, 0)
        if k != 0 and S[k, item] <= 1e-9:
            k = 0
        if not np.isfinite(float(inst.c[k, item, j])):
            k = 0
        final[item] = int(k)

    return final