# DISPATCH_STRATEGY: Use the artifact's preferred_rate to score real inventory
# scarcity for the current order. The remaining future horizon is T - t - 1
# because the current period's arrival has already occurred. For each real
# facility-item unit, a penalty is added equal to the Binomial tail probability
# that future demand would need that unit times the estimated fallback cost of
# losing it. Then the current order assignment is solved at order level by
# exact subset enumeration over a curated candidate set (or greedy if the
# candidate set is large), including box fees exactly in the order-level cost.

def _get_preferred_rate(artifact, K, I):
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


def _binomial_tail_prob(p, n, s):
    """P(Binomial(n, p) >= s) for moderate n, with normal approximation for large n."""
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
    sigma = math.sqrt(n * p * (1.0 - p))

    if n > 150:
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
    K, I = S_arr.shape
    n = len(items)
    eff = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        c0 = inst.c[0][item][j]
        b0 = inst.b[0][j]

        for k in range(K):
            if k == 0:
                eff[0, idx] = c0
                continue

            stock = int(S_arr[k, item])
            if stock <= 0:
                continue

            base = inst.c[k][item][j]
            penalty = 0.0

            if remaining > 0:
                p = float(preferred_rate[k, item])
                if p > 1e-12:
                    p = min(1.0, max(0.0, p))
                    tail = _binomial_tail_prob(p, remaining, stock)
                    if tail > 0.0:
                        fallback_cost = c0 + b0
                        delta = fallback_cost - base
                        if delta > 0.0:
                            penalty = tail * delta

            eff[k, idx] = base + penalty

    return eff


def _select_candidates(inst, S_arr, items, j, eff):
    K = S_arr.shape[0]
    n = len(items)

    candidates = {0}

    per_item_top = 8
    for idx in range(n):
        vals = []
        for k in range(1, K):
            v = eff[k, idx]
            if np.isfinite(v):
                vals.append((v, k))
        vals.sort(key=lambda x: x[0])
        for _, k in vals[:per_item_top]:
            candidates.add(k)

    group_top = 10
    group_vals = []
    for k in range(1, K):
        total = inst.b[k][j]
        ok = True
        for idx in range(n):
            v = eff[k, idx]
            if not np.isfinite(v):
                ok = False
                break
            total += v
        if ok:
            group_vals.append((total, k))

    group_vals.sort(key=lambda x: x[0])
    for _, k in group_vals[:group_top]:
        candidates.add(k)

    return list(candidates)


def _order_assignment(inst, items, j, eff, candidates):
    n_c = len(candidates)

    if n_c <= 16:
        # Exact subset assignment over the candidate facilities.
        box_by_pos = [inst.b[k][j] for k in candidates]
        limit = 1 << n_c
        best_mask = None
        best_cost = float("inf")
        n_items = len(items)

        for mask in range(1, limit):
            total = 0.0
            m = mask
            feasible = True

            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                total += box_by_pos[pos]
                if total >= best_cost:
                    feasible = False
                    break
                m -= lsb

            if not feasible:
                continue

            for idx in range(n_items):
                best_c = float("inf")
                m = mask
                while m:
                    lsb = m & -m
                    pos = lsb.bit_length() - 1
                    cv = eff[candidates[pos], idx]
                    if cv < best_c:
                        best_c = cv
                    m -= lsb

                if best_c >= float("inf") or not np.isfinite(best_c):
                    feasible = False
                    break

                total += best_c
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost:
                best_cost = total
                best_mask = mask

        if best_mask is None:
            return {item: 0 for item in items}

        allocation = {}
        for idx, item in enumerate(items):
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                k = candidates[pos]
                cv = eff[k, idx]
                if cv < best_c:
                    best_c = cv
                    best_k = k
                m -= lsb
            allocation[item] = int(best_k)

        return allocation

    # Greedy fallback for larger candidate sets.
    cands = list(candidates)
    if 0 not in cands:
        cands.insert(0, 0)

    item_indices = {item: idx for idx, item in enumerate(items)}
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in cands:
            v = eff[k, idx]
            if not np.isfinite(v):
                continue
            add_box = 0.0 if k in used else inst.b[k][j]
            cost = v + add_box
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(inst.b[k][j] for k in used_facs)
        for item in items:
            idx = item_indices[item]
            k = a[item]
            v = eff[k, idx]
            if not np.isfinite(v):
                return float("inf")
            total += v
        return total

    current = total_cost(assign)
    improved = True
    passes = 0
    max_passes = 5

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

    preferred_rate = _get_preferred_rate(artifact, K, I)
    items = list(inst.order_types[q])
    if not items:
        return {}

    # Future periods after the current arrival has been handled.
    remaining = max(0, int(T) - int(t) - 1)

    eff = _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining)

    if K <= 15:
        candidates = list(range(K))
    else:
        candidates = _select_candidates(inst, S_arr, items, j, eff)
        if 0 not in candidates:
            candidates.insert(0, 0)

    allocation = _order_assignment(inst, items, j, eff, candidates)
    return allocation