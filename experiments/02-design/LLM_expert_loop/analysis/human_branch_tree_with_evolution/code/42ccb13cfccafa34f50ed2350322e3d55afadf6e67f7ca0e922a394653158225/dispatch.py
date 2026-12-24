# DISPATCH_STRATEGY: For each arriving order, build item-to-facility costs by adding the immediate
# variable shipping cost and a stock-protection penalty. The penalty is artifact.marginal_value[k,i]
# times a finite-horizon Binomial tail Prob(FutureDemand >= current_stock), using artifact.usage_prob[k,i]
# as the per-period Bernoulli demand probability. Facility 0 and unstocked real facilities receive no
# protection penalty. The order-level assignment minimizes total item costs plus per-order box fees,
# solving exactly over facility subsets when the number of facilities is <=12 and by greedy/local search
# otherwise. This makes the fixed presolve Artifact the primary decision signal.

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


def _binomial_tail(n, p, s):
    """
    Prob(X >= s) for X ~ Binomial(n, p).

    n is the number of remaining Bernoulli periods, p is a per-period demand
    probability, and s is the current stock of the facility-item pair.
    """
    try:
        n = int(n)
        s = int(s)
        p = float(p)
    except Exception:
        return 0.0

    if s <= 0:
        return 1.0
    if n <= 0 or p <= 1e-15:
        return 0.0
    if p >= 1.0 - 1e-15:
        return 1.0 if s <= n else 0.0
    if s > n:
        return 0.0

    EXACT_MAX = 300

    if p <= 0.5:
        L = s - 1
        if L < 0:
            return 1.0
        if L > n:
            L = n

        if L <= EXACT_MAX:
            q = 1.0 - p
            term = q ** n
            cdf = term
            for k in range(1, L + 1):
                term *= (n - k + 1) / k * p / q
                cdf += term
                if cdf >= 1.0:
                    cdf = 1.0
                    break
            return float(max(0.0, min(1.0, 1.0 - cdf)))

        mean = n * p
        sd = np.sqrt(n * p * (1.0 - p))
        if sd < 1e-12:
            return 1.0 if s <= mean else 0.0
        z = (s - 0.5 - mean) / sd
        return float(max(0.0, min(1.0, 1.0 - _norm_cdf(z))))

    q = 1.0 - p
    L = n - s
    if L < 0:
        return 0.0
    if L > n:
        L = n

    if L <= EXACT_MAX:
        term = p ** n
        cdf = term
        for k in range(1, L + 1):
            term *= (n - k + 1) / k * q / p
            cdf += term
            if cdf >= 1.0:
                cdf = 1.0
                break
        return float(max(0.0, min(1.0, cdf)))

    mean = n * q
    sd = np.sqrt(n * q * (1.0 - q))
    if sd < 1e-12:
        return 1.0 if L >= mean else 0.0
    z = (L + 0.5 - mean) / sd
    return float(max(0.0, min(1.0, _norm_cdf(z))))


def _extract_artifact(artifact, S):
    """Validate and copy the presolve Artifact, returning (mv, up, cap) or None."""
    try:
        data = artifact_data(artifact, None)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    try:
        mv = np.array(data.get("marginal_value"), dtype=np.float64, copy=True)
        up = np.array(data.get("usage_prob"), dtype=np.float64, copy=True)
    except Exception:
        return None

    if mv.ndim != 2 or up.ndim != 2:
        return None

    K, I = S.shape
    if mv.shape != (K, I) or up.shape != (K, I):
        return None

    if not np.all(np.isfinite(mv)) or not np.all(np.isfinite(up)):
        return None

    # Keep nonnegative costs/rates and keep fallback entries zero. Deliberately
    # do not upper-clip usage_prob here; the tail computation handles p >= 1.
    mv = np.where(mv < 0.0, 0.0, mv)
    up = np.where(up < 0.0, 0.0, up)
    mv[0, :] = 0.0
    up[0, :] = 0.0

    cap = data.get("shadow_cap")
    if cap is None or not np.isfinite(cap) or cap <= 0.0:
        cap = float(np.max(mv) + 1e-6)

    return mv, up, float(cap)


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

        # Single-item reassignment.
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

        # Move all items currently assigned to one used facility to another.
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
        up = np.zeros((S.shape[0], S.shape[1]), dtype=np.float64)
    else:
        mv, up, _cap = extracted

    horizon = max(0, int(T) - int(t) - 1)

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
            tail = _binomial_tail(horizon, float(up[k, item]), s)
            penalty = float(mv[k, item]) * tail
            if not np.isfinite(penalty):
                penalty = 0.0

            item_cost[i, k] = cval + penalty

    open_cost = [float(inst.b[k, j]) for k in range(K)]

    return _solve_allocation(items, item_cost, open_cost)