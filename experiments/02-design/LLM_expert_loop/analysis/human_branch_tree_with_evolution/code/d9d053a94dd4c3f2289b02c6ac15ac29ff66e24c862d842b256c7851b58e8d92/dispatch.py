# DISPATCH_STRATEGY:
# Use the fixed presolve Artifact as an order-level scarce-inventory controller.
# For each candidate real facility k and item i with positive current stock, we add a
# stock-protection penalty equal to bid_price[k,i] * P(Binomial(future_periods, usage_prob[k,i]) >= S[k,i]).
# The penalty is added to variable shipping cost, and the usual per-order box fee is
# charged once per used facility. The assignment minimizes this adjusted order-level
# cost using exact subset enumeration when K <= 12 and a greedy/local-search order-level
# heuristic otherwise. bid_price is treated as a finite nonnegative value and is NEVER
# clipped to 1; usage_prob is used only as a Bernoulli probability. Fallback 0 receives
# no stock penalty and is available for every item.

def _load_artifact(artifact, K, I):
    zero_bp = np.zeros((K, I), dtype=np.float64)
    zero_up = np.zeros((K, I), dtype=np.float64)

    if artifact is None:
        return zero_bp, zero_up, 0.0

    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return zero_bp, zero_up, 0.0

    bid_price = data.get("bid_price")
    usage_prob = data.get("usage_prob")
    shadow_cap = data.get("shadow_cap", 0.0)

    if bid_price is None or usage_prob is None:
        return zero_bp, zero_up, 0.0

    bid_price = np.asarray(bid_price, dtype=np.float64)
    usage_prob = np.asarray(usage_prob, dtype=np.float64)

    if bid_price.shape != (K, I) or usage_prob.shape != (K, I):
        return zero_bp, zero_up, 0.0

    bid_price = np.nan_to_num(bid_price, nan=0.0, posinf=0.0, neginf=0.0)
    usage_prob = np.nan_to_num(usage_prob, nan=0.0, posinf=0.0, neginf=0.0)

    # Preserve finite nonnegative bid prices; do NOT clip to 1.
    bid_price = np.maximum(bid_price, 0.0)
    usage_prob = np.clip(usage_prob, 0.0, 1.0)

    try:
        shadow_cap = float(shadow_cap)
    except Exception:
        shadow_cap = 0.0
    if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
        shadow_cap = 0.0

    return bid_price, usage_prob, shadow_cap


def _normal_cdf(x):
    ax = abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    erf_abs = 1.0 - poly * np.exp(-ax * ax)
    if x >= 0:
        return 0.5 * (1.0 + erf_abs)
    else:
        return 0.5 * (1.0 - erf_abs)


def _binomial_tail(n, p, stock):
    """P(Binomial(n, p) >= ceil(stock)), clipped to [0, 1]."""
    n = int(n)
    stock = float(stock)

    if n <= 0 or p <= 0.0:
        return 0.0
    if stock <= 0.0:
        return 1.0

    h = int(np.ceil(stock - 1e-12))
    if h <= 0:
        return 1.0
    if h > n:
        return 0.0
    if p >= 1.0 - 1e-15:
        return 1.0 if h <= n else 0.0

    mean = n * p
    var = mean * (1.0 - p)

    # Exact binomial CDF for moderate n.
    if n <= 300:
        log1mp = np.log1p(-p)
        logp = np.log(p)
        logpmf = n * log1mp
        pmf = np.exp(logpmf)
        cdf = pmf
        for x in range(1, h):
            logpmf += np.log(n - x + 1) - np.log(x) + logp - log1mp
            pmf = np.exp(logpmf)
            cdf += pmf
            if cdf > 1.0 - 1e-15:
                break
        return max(0.0, min(1.0, 1.0 - cdf))

    # For large n with small mean, use the Poisson approximation.
    if mean < 30.0:
        if h > mean + 12.0 * np.sqrt(mean) + 20.0:
            return 0.0

        term = np.exp(-mean)
        cdf = term
        for x in range(1, h):
            term *= mean / x
            cdf += term
            if cdf > 1.0 - 1e-15:
                break
        return max(0.0, min(1.0, 1.0 - cdf))

    # Normal approximation with continuity correction.
    sd = np.sqrt(var)
    if sd <= 1e-12:
        return 1.0 if h <= int(round(mean)) else 0.0
    if h > mean + 12.0 * sd + 20.0:
        return 0.0

    z = (mean - h + 0.5) / sd
    return max(0.0, min(1.0, _normal_cdf(z)))


def _solve_assignment(items, j, S, bid_price, usage_prob, future, inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S)

    K = int(inst.n_facilities)
    n = len(items)

    box = [float(b[k, j]) for k in range(K)]
    vc = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        item = int(item)
        for k in range(K):
            if k == 0:
                vc[k, idx] = float(c[k, item, j])
            else:
                stock = float(S_arr[k, item])
                if stock <= 0.0:
                    continue
                if not np.isfinite(float(c[k, item, j])):
                    continue
                tail = _binomial_tail(future, float(usage_prob[k, item]), stock)
                penalty = float(bid_price[k, item]) * tail
                vc[k, idx] = float(c[k, item, j]) + penalty

    # Exact subset enumeration for small K: jointly minimizes variable costs,
    # stock penalties, and per-order box fees.
    if K <= 12:
        limit = 1 << K
        box_sums = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = int(lsb.bit_length() - 1)
            box_sums[mask] = box_sums[mask ^ lsb] + box[k]

        item_mins = []
        for idx in range(n):
            arr = [np.inf] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = int(lsb.bit_length() - 1)
                prev = mask ^ lsb
                arr[mask] = float(vc[k, idx]) if float(vc[k, idx]) < arr[prev] else arr[prev]
            item_mins.append(arr)

        best_mask = 0
        best_cost = np.inf

        for mask in range(1, limit):
            total = box_sums[mask]
            if total >= best_cost:
                continue
            feasible = True
            for idx in range(n):
                val = item_mins[idx][mask]
                if not np.isfinite(val):
                    feasible = False
                    break
                total += val
                if total >= best_cost:
                    feasible = False
                    break
            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask

        if best_mask == 0:
            return {int(item): 0 for item in items}

        assign = {}
        for idx, item in enumerate(items):
            item = int(item)
            best_k = 0
            best_v = np.inf
            mask = best_mask
            while mask:
                lsb = mask & -mask
                k = int(lsb.bit_length() - 1)
                val = float(vc[k, idx])
                if val < best_v - 1e-12 or (val <= best_v + 1e-12 and k > 0 and best_k == 0):
                    best_v = val
                    best_k = k
                mask ^= lsb
            assign[item] = best_k
        return assign

    # Large K fallback: order-level greedy + local search.
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            if not np.isfinite(vc[k, idx]):
                continue
            cand = float(vc[k, idx]) + (0.0 if k in used else box[k])
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set()
        total = 0.0
        for idx in range(n):
            k = a[idx]
            used_set.add(k)
            total += float(vc[k, idx])
        for k in used_set:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 12:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(vc[k, idx]):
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
                if any(not np.isfinite(vc[new_k, idx]) for idx in old_indices):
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

    return {int(items[idx]): int(assign[idx]) for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(np.asarray(S).shape[1])

    bid_price, usage_prob, _shadow_cap = _load_artifact(artifact, K, I)

    future = max(0, int(T) - int(t) - 1)

    return _solve_assignment(items, j, S, bid_price, usage_prob, future, inst)