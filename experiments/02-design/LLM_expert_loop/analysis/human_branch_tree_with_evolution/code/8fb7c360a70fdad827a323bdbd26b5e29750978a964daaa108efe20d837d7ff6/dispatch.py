# DISPATCH_STRATEGY: Order-level assignment with per-item capacity-protection penalties.
# The true Artifact is used as the primary signal: preferred_rate[k, i] is treated as a
# per-period target usage rate. For each real facility/item we compute a future-demand
# tail probability from a Binomial model with that rate, and a value estimate inferred
# from the normalized target via shadow_cap. The value estimate is then multiplied by
# the tail and added to the current variable cost. The final allocation minimizes
# immediately visible variable cost + box fee + protection penalty, using exact subset
# DP for small facility counts and a greedy local-search assignment otherwise.


def _normal_cdf(z):
    z = float(z)
    ax = abs(z) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    poly = a5 * t + a4
    poly = poly * t + a3
    poly = poly * t + a2
    poly = poly * t + a1
    poly *= t
    erf_abs = 1.0 - poly * np.exp(-ax * ax)
    cdf_abs = 0.5 * (1.0 + erf_abs)
    return cdf_abs if z >= 0 else 1.0 - cdf_abs


def _binomial_tail(n, p, stock):
    """P(Binomial(n, p) >= stock), clipped to [0, 1]."""
    if stock <= 0:
        return 1.0
    if n <= 0 or p <= 1e-15:
        return 0.0

    p = min(max(float(p), 0.0), 1.0)
    n = int(round(float(n)))
    if n <= 0:
        return 0.0

    h = int(np.ceil(float(stock)))
    if h > n:
        return 0.0

    if p >= 1.0 - 1e-15:
        return 1.0 if h <= n else 0.0

    # Exact Binomial CDF for modest remaining horizons.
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

    mu = n * p
    var = mu * (1.0 - p)
    if var <= 1e-12:
        return 1.0 if h <= int(round(mu)) else 0.0

    if h > mu + 12.0 * np.sqrt(var) + 20.0:
        return 0.0

    z = (h - 0.5 - mu) / np.sqrt(var)
    return max(0.0, min(1.0, 1.0 - _normal_cdf(z)))


def _greedy_solve(items, vc, box):
    K = len(box)
    n = len(items)

    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = vc[k, idx]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else box[k])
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
            total += vc[k, idx]
        for k in used_set:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 12:
        improved = False
        passes += 1

        # Single item moves.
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

        # Move all items currently at one facility to another facility.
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

    return {items[idx]: assign[idx] for idx in range(n)}


def _exact_solve(items, vc, box):
    K = len(box)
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

    item_mins = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = float(vc[k, idx])
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_mins.append(arr)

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
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(vc[k, idx])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _solve_order_assignment(items, vc, box):
    K = len(box)
    n = len(items)
    if K <= 12 and (1 << K) * n <= 300000:
        return _exact_solve(items, vc, box)
    return _greedy_solve(items, vc, box)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = inst.S.shape[1]
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    S0_arr = np.asarray(inst.S, dtype=np.float64)
    n = len(items)

    preferred_rate = None
    shadow_cap = None

    art = artifact_data(artifact, None)
    if isinstance(art, dict):
        pr = art.get("preferred_rate")
        sc = art.get("shadow_cap")
        if pr is not None and sc is not None:
            try:
                pr_arr = np.asarray(pr, dtype=np.float64)
                scv = float(sc)
                if pr_arr.ndim == 2 and pr_arr.shape[0] == K and pr_arr.shape[1] == I:
                    pr_arr = np.where(np.isfinite(pr_arr), np.clip(pr_arr, 0.0, 1.0), 0.0)
                    if np.isfinite(scv) and scv > 0:
                        preferred_rate = pr_arr
                        shadow_cap = scv
            except Exception:
                preferred_rate = None
                shadow_cap = None

    box = [float(b[k, j]) for k in range(K)]
    vc = np.full((K, n), np.inf, dtype=np.float64)

    if preferred_rate is not None and shadow_cap is not None:
        future_periods = max(0, int(T) - int(t) - 1)
        T_val = float(T)
        penalty = np.zeros((K, n), dtype=np.float64)

        for idx, item in enumerate(items):
            for k in range(1, K):
                if S_arr[k, item] <= 1e-9:
                    continue

                p = float(preferred_rate[k, item])
                if p <= 1e-12:
                    continue

                tail = _binomial_tail(future_periods, p, float(S_arr[k, item]))
                if tail <= 0.0:
                    continue

                target_total = p * T_val
                val_initial = 0.0
                if S0_arr[k, item] > 1e-9 and target_total > S0_arr[k, item] + 1e-12:
                    val_initial = shadow_cap * max(0.0, 1.0 - S0_arr[k, item] / target_total)

                val_current = 0.0
                if future_periods > 0:
                    future_mean = p * float(future_periods)
                    if future_mean > 1e-12 and S_arr[k, item] < future_mean:
                        val_current = shadow_cap * max(0.0, 1.0 - S_arr[k, item] / future_mean)

                value_est = min(max(val_initial, val_current), shadow_cap)
                penalty[k, idx] = value_est * tail

        for idx, item in enumerate(items):
            for k in range(K):
                if k == 0 or S_arr[k, item] > 1e-9:
                    vc[k, idx] = float(c[k, item, j]) + float(penalty[k, idx])
    else:
        for idx, item in enumerate(items):
            for k in range(K):
                if k == 0 or S_arr[k, item] > 1e-9:
                    vc[k, idx] = float(c[k, item, j])

    assignment = _solve_order_assignment(items, vc, box)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assignment.get(item, 0))
        if k != 0 and S_arr[k, item] <= 1e-9:
            k = 0
        allocation[item] = k

    return allocation