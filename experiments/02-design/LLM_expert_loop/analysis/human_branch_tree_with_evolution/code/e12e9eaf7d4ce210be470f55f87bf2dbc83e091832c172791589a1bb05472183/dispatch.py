# DISPATCH_STRATEGY: For each arriving order, build item-to-facility costs by adding
# the immediate variable shipping cost and a stock-protection penalty. The penalty is
# artifact.marginal_value[k,i] times a finite-horizon Poisson tail
# Prob(Poisson(future * artifact.usage_prob[k,i]) >= ceil(stock)), treating the
# artifact's usage_prob field as a per-period virtual intensity rather than a
# Bernoulli probability. Facility 0 and unstocked real facilities receive no
# protection penalty. The order-level assignment minimizes total item costs plus
# per-order box fees, solving exactly over facility subsets when K <= 12 and by
# greedy/local search otherwise.

def _norm_cdf(x):
    """Abramowitz-Stegun normal CDF approximation, avoiding scipy imports."""
    x = float(x)
    if x < -7.0:
        return 0.0
    if x > 7.0:
        return 1.0

    ax = abs(x) * 0.7071067811865476
    p_coef = 0.3275911
    t = 1.0 / (1.0 + p_coef * ax)

    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    erf_abs = 1.0 - poly * np.exp(-ax * ax)

    if x >= 0.0:
        return float(0.5 * (1.0 + erf_abs))
    return float(0.5 * (1.0 - erf_abs))


def _poisson_tail(mu, s):
    """
    Prob(X >= s) for X ~ Poisson(mu).

    mu is the total expected future virtual demand for a facility-item pair,
    s is the current stock level (rounded up to an integer threshold).
    """
    try:
        mu = float(mu)
        s = int(s)
    except Exception:
        return 0.0

    if s <= 0:
        return 1.0
    if mu <= 1e-15:
        return 0.0
    if not np.isfinite(mu):
        return 0.0

    sqrt_mu = float(np.sqrt(mu))
    # Negligible tail far into the upper tail.
    if s > mu + 12.0 * sqrt_mu + 20.0:
        return 0.0

    # Normal approximation with continuity correction for large mean.
    if mu > 200.0:
        z = (s - 0.5 - mu) / sqrt_mu
        if z > 8.0:
            return 0.0
        if z < -8.0:
            return 1.0
        return float(max(0.0, min(1.0, 1.0 - _norm_cdf(z))))

    # Exact CDF summation for moderate mu.
    L = s - 1
    term = float(np.exp(-mu))
    cdf = term
    for k in range(1, L + 1):
        term *= mu / k
        cdf += term
        if cdf >= 1.0 - 1e-15:
            cdf = 1.0
            break

    return float(max(0.0, min(1.0, 1.0 - cdf)))


def _extract_artifact(artifact, S):
    """Validate and copy the presolve Artifact, returning (mv, rate, cap) or None."""
    try:
        data = artifact_data(artifact, None)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    try:
        mv = np.array(data.get("marginal_value"), dtype=np.float64, copy=True)
        rate = np.array(data.get("usage_prob"), dtype=np.float64, copy=True)
    except Exception:
        return None

    if mv.ndim != 2 or rate.ndim != 2:
        return None

    K, I = S.shape
    if mv.shape != (K, I) or rate.shape != (K, I):
        return None

    if not np.all(np.isfinite(mv)) or not np.all(np.isfinite(rate)):
        return None

    # Keep nonnegative costs/rates and keep fallback entries zero. Deliberately
    # do not upper-clip the rate in dispatch; it is a virtual intensity, not a
    # Bernoulli probability.
    mv = np.where(mv < 0.0, 0.0, mv)
    rate = np.where(rate < 0.0, 0.0, rate)
    mv[0, :] = 0.0
    rate[0, :] = 0.0

    cap = data.get("shadow_cap")
    if cap is None or not np.isfinite(cap) or cap <= 0.0:
        cap = float(np.max(mv) + 1e-6)

    mv = np.clip(mv, 0.0, float(cap))

    return mv, rate, float(cap)


def _solve_subset(items, item_cost, open_cost):
    """Exact facility-subset DP for small K (<= 12)."""
    M = len(items)
    K = item_cost.shape[1]
    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + open_cost[k]

    min_by_item = []
    for i in range(M):
        arr = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = item_cost[i, k]
            arr[mask] = val if val < arr[prev] else arr[prev]
        min_by_item.append(arr)

    best_mask = -1
    best_total = np.inf

    for mask in range(1, limit):
        if popcount[mask] > M:
            continue
        total = box_sum[mask]
        if total >= best_total:
            continue

        feasible = True
        for i in range(M):
            v = min_by_item[i][mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_total:
                feasible = False
                break

        if feasible and total < best_total - 1e-12:
            best_total = total
            best_mask = mask

    if best_mask <= 0:
        return {item: 0 for item in items}

    allocation = {}
    for i, item in enumerate(items):
        best_k = -1
        best_val = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            m ^= lsb
            v = item_cost[i, k]
            if v < best_val - 1e-12 or (v <= best_val + 1e-12 and best_k == 0 and k > 0):
                best_val = v
                best_k = k
        allocation[item] = best_k if best_k >= 0 else 0

    return allocation


def _solve_allocation(items, item_cost, open_cost):
    """Order-level assignment: exact for small K, local search for larger K."""
    K = item_cost.shape[1]

    if K <= 12:
        return _solve_subset(items, item_cost, open_cost)

    M = len(items)
    assign = []
    used = set()

    # Greedy initial assignment, including box-fee opening costs.
    for i in range(M):
        best_k = -1
        best_c = np.inf
        for k in range(K):
            val = item_cost[i, k]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else open_cost[k])
            if cand < best_c - 1e-12:
                best_c = cand
                best_k = k
        if best_k < 0:
            best_k = 0
        assign.append(best_k)
        used.add(best_k)

    def total_cost(a):
        used_set = set()
        total = 0.0
        for idx, k in enumerate(a):
            used_set.add(k)
            total += item_cost[idx, k]
        for k in used_set:
            total += open_cost[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 15:
        improved = False
        passes += 1

        for idx in range(M):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_cost[idx, k]):
                    continue
                new = list(assign)
                new[idx] = k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign)
        for old_k in used_facs:
            old_indices = [idx for idx, kk in enumerate(assign) if kk == old_k]
            if not old_indices:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                feasible = True
                for idx in old_indices:
                    if not np.isfinite(item_cost[idx, new_k]):
                        feasible = False
                        break
                if not feasible:
                    continue
                new = list(assign)
                for idx in old_indices:
                    new[idx] = new_k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(M)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    extracted = _extract_artifact(artifact, S)
    if extracted is None:
        mv = np.zeros((S.shape[0], S.shape[1]), dtype=np.float64)
        rate = np.zeros((S.shape[0], S.shape[1]), dtype=np.float64)
    else:
        mv, rate, _cap = extracted

    future = max(0, int(T) - int(t) - 1)

    M = len(items)
    K = S.shape[0]
    item_cost = np.full((M, K), np.inf, dtype=np.float64)

    for i, item in enumerate(items):
        c0 = float(inst.c[0, item, j])
        item_cost[i, 0] = c0 if np.isfinite(c0) else np.inf

        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0:
                continue

            cval = float(inst.c[k, item, j])
            if not np.isfinite(cval):
                continue

            s = int(np.ceil(stock))
            mu = float(rate[k, item]) * future
            tail = _poisson_tail(mu, s)
            penalty = float(mv[k, item]) * tail
            if not np.isfinite(penalty):
                penalty = 0.0

            item_cost[i, k] = cval + penalty

    open_cost = [float(inst.b[k, j]) for k in range(K)]

    return _solve_allocation(items, item_cost, open_cost)