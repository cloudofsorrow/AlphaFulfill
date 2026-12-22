# DISPATCH_STRATEGY: Use the artifact's preferred_rate to estimate future
# shortage risk for each real facility-item unit. For each candidate current
# order assignment, solve an order-level facility-location problem exactly
# (DP over order-item subsets) when the order has at most 12 items, and with a
# greedy local-search fallback for larger orders. The artifact is the primary
# signal: preferred_rate[k,i] is used to form a binomial/Poisson future-shortage
# tail probability for every unit of current stock.

def _get_rate(artifact, K, I):
    """Return a validated preferred_rate matrix from the artifact."""
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    if not isinstance(rate, (list, tuple, np.ndarray)):
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if arr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.maximum(arr, 0.0)
    return arr


def _tail_prob(p, n, s):
    """P(Binomial(n,p) >= s), with Poisson/normal approximations for large n."""
    n = int(n)
    s = int(s)
    p = float(p)

    if n <= 0:
        return 1.0 if s <= 0 else 0.0
    if s <= 0:
        return 1.0
    if s > n:
        return 0.0

    p = min(1.0, max(0.0, p))
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0

    mu = n * p

    # Poisson approximation for rare demand over many periods.
    if n > 150 and mu <= 20.0:
        term = math.exp(-mu)
        cdf = term
        for x in range(1, s):
            term *= mu / x
            cdf += term
            if cdf > 1.0 - 1e-15:
                return 0.0
        return max(0.0, min(1.0, 1.0 - cdf))

    # Normal approximation with continuity correction for large n.
    if n > 150:
        sigma = math.sqrt(mu * (1.0 - p))
        if sigma <= 1e-15:
            return 0.0 if s > mu else 1.0
        z = (s - 0.5 - mu) / sigma
        if z > 6.0:
            return 0.0
        if z < -6.0:
            return 1.0
        return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))

    def binom_cdf(prob, k):
        if k < 0:
            return 0.0
        if k >= n:
            return 1.0
        term = (1.0 - prob) ** n
        total = term
        for x in range(1, k + 1):
            term *= (n - x + 1) / x * prob / (1.0 - prob)
            total += term
            if total > 1.0 - 1e-15:
                return 1.0
        return total

    # Use the shorter side for numerical accuracy.
    if s - 1 <= n - s:
        cdf = binom_cdf(p, s - 1)
        return max(0.0, min(1.0, 1.0 - cdf))
    else:
        tail = binom_cdf(1.0 - p, n - s)
        return max(0.0, min(1.0, tail))


def _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining):
    """Variable cost plus future-stockout shadow price for each facility-item."""
    K, I = S_arr.shape
    n = len(items)
    eff = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        c0 = float(inst.c[0][item][j])
        b0 = float(inst.b[0][j])
        eff[0, idx] = c0

        for k in range(1, K):
            stock = int(S_arr[k, item])
            if stock <= 0:
                continue

            base = float(inst.c[k][item][j])
            penalty = 0.0

            if remaining > 0:
                p = float(preferred_rate[k, item])
                if np.isfinite(p) and p > 1e-12:
                    p = min(1.0, max(0.0, p))
                    tail = _tail_prob(p, remaining, stock)
                    if tail > 0.0:
                        fallback_cost = c0 + b0
                        delta = fallback_cost - base
                        if delta > 0.0:
                            penalty = tail * delta

            eff[k, idx] = base + penalty

    return eff


def _solve_order_assignment(inst, items, j, eff):
    """Order-level assignment with exact box fees.

    For up to 12 items, solve exactly over item subsets using DP. For larger
    orders, use a strong candidate set and local-search order assignment.
    """
    K, n = eff.shape
    full = 1 << n

    # Usable real facilities are those with positive stock for at least one
    # current order item. Facility 0 is always usable.
    usable = [0]
    for k in range(1, K):
        if any(np.isfinite(eff[k, idx]) for idx in range(n)):
            usable.append(k)

    if n <= 12:
        # If many facilities are usable, keep a curated candidate set first.
        if len(usable) > 200:
            cands = {0}
            per_item_top = 10
            group_top = 30

            for idx in range(n):
                vals = []
                for k in usable:
                    if k == 0:
                        continue
                    v = float(eff[k, idx])
                    if np.isfinite(v):
                        vals.append((v, k))
                vals.sort(key=lambda x: x[0])
                for _, k in vals[:per_item_top]:
                    cands.add(k)

            group_vals = []
            for k in usable:
                if k == 0:
                    continue
                ok = True
                total = float(inst.b[k][j])
                for idx in range(n):
                    v = eff[k, idx]
                    if not np.isfinite(v):
                        ok = False
                        break
                    total += float(v)
                if ok:
                    group_vals.append((total, k))
            group_vals.sort(key=lambda x: x[0])
            for _, k in group_vals[:group_top]:
                cands.add(k)

            cands.add(0)
            usable = [k for k in usable if k in cands]

        # cover_cost[sub] = cheapest single-facility cost for that item subset.
        cover_cost = np.full(full, np.inf, dtype=np.float64)
        cover_fac = np.full(full, -1, dtype=np.int32)

        for k in usable:
            box = float(inst.b[k][j])
            costs = np.full(full, np.inf, dtype=np.float64)
            costs[0] = 0.0

            for sub in range(1, full):
                lsb = sub & -sub
                idx = lsb.bit_length() - 1
                prev = sub ^ lsb

                if costs[prev] < np.inf:
                    e = eff[k, idx]
                    if np.isfinite(e):
                        val = costs[prev] + float(e)
                        if val < np.inf:
                            costs[sub] = val

                if costs[sub] < np.inf:
                    val = box + costs[sub]
                    if val < cover_cost[sub]:
                        cover_cost[sub] = val
                        cover_fac[sub] = k

        # DP partition of the item set into facility groups.
        dp = np.full(full, np.inf, dtype=np.float64)
        dp[0] = 0.0
        choice = np.full(full, -1, dtype=np.int32)

        for mask in range(1, full):
            best = np.inf
            best_sub = -1
            sub = mask
            while sub:
                if cover_cost[sub] < np.inf and dp[mask ^ sub] < np.inf:
                    val = cover_cost[sub] + dp[mask ^ sub]
                    if val < best:
                        best = val
                        best_sub = sub
                sub = (sub - 1) & mask
            dp[mask] = best
            choice[mask] = best_sub

        alloc = {}
        mask = full - 1
        while mask:
            sub = int(choice[mask])
            if sub < 0:
                for idx in range(n):
                    if (mask >> idx) & 1:
                        alloc[items[idx]] = 0
                break

            k = int(cover_fac[sub])
            for idx in range(n):
                if (sub >> idx) & 1:
                    alloc[items[idx]] = k
            mask ^= sub

        for item in items:
            alloc.setdefault(item, 0)
        return alloc

    # Larger order: build a strong candidate set then greedy + local search.
    cands = {0}
    per_item_top = 10
    group_top = 25

    for idx in range(n):
        vals = []
        for k in usable:
            if k == 0:
                continue
            v = float(eff[k, idx])
            if np.isfinite(v):
                vals.append((v, k))
        vals.sort(key=lambda x: x[0])
        for _, k in vals[:per_item_top]:
            cands.add(k)

    group_vals = []
    for k in usable:
        if k == 0:
            continue
        ok = True
        total = float(inst.b[k][j])
        for idx in range(n):
            v = eff[k, idx]
            if not np.isfinite(v):
                ok = False
                break
            total += float(v)
        if ok:
            group_vals.append((total, k))
    group_vals.sort(key=lambda x: x[0])
    for _, k in group_vals[:group_top]:
        cands.add(k)

    cands.add(0)
    cands = list(cands)

    item_indices = {item: idx for idx, item in enumerate(items)}

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf
        for k in cands:
            v = eff[k, idx]
            if not np.isfinite(v):
                continue
            cost = float(v) + (0.0 if k in used else float(inst.b[k][j]))
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(float(inst.b[k][j]) for k in used_facs)
        for item in items:
            idx = item_indices[item]
            v = eff[a[item], idx]
            if not np.isfinite(v):
                return float("inf")
            total += float(v)
        return total

    current = total_cost(assign)
    improved = True
    passes = 0
    max_passes = 6

    while improved and passes < max_passes:
        improved = False
        passes += 1

        for item in items:
            old_k = assign[item]
            idx = item_indices[item]
            for k in cands:
                if k == old_k:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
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

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [i for i in items if assign[i] == old_k]
            if not items_old:
                continue
            for new_k in cands:
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S)
    K, I = S_arr.shape

    preferred_rate = _get_rate(artifact, K, I)
    items = list(inst.order_types[q])
    if not items:
        return {}

    # Future periods after the current arrival has been handled.
    remaining = max(0, int(T) - int(t) - 1)

    eff = _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining)
    allocation = _solve_order_assignment(inst, items, j, eff)
    return allocation