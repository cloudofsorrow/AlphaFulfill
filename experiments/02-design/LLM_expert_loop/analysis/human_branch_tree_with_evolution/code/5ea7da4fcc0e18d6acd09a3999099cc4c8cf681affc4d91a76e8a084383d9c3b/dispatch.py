# DISPATCH_STRATEGY: Use the artifact's preferred_rate as expected per-period
# demand rates for each real facility/item. For each candidate real facility/item,
# compute the marginal probability that consuming one unit now causes a future
# shortage, using a binomial-survival model over the remaining periods. Add an
# expected-shortage penalty to the real facility's variable cost, then solve the
# current order assignment at order level by enumerating candidate facility
# subsets (or greedy when many candidates), explicitly accounting for per-order
# box fees. This conserves scarce inventory when the chance of future need is
# high, while still using real facilities when inventory is ample relative to
# expected remaining demand.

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


def _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining):
    K, I = S_arr.shape
    n = len(items)
    remaining = int(max(0, remaining))

    def _binomial_survival(n_trials, p, s):
        """P(Bin(n_trials, p) >= s), the marginal shortage probability."""
        if s <= 0:
            return 1.0
        if n_trials <= 0 or p <= 1e-15:
            return 0.0
        if s > n_trials:
            return 0.0

        p = min(max(float(p), 0.0), 1.0)
        if p >= 1.0 - 1e-12:
            return 1.0

        mu = n_trials * p
        sigma = math.sqrt(n_trials * p * (1.0 - p))

        if sigma <= 1e-12:
            return 0.0 if s > mu else 1.0

        # Very far upper tail: shortage is negligible.
        if s > mu + 12.0 * max(1.0, sigma):
            return 0.0

        # Very far lower tail: shortage is almost certain.
        if s < mu - 12.0 * max(1.0, sigma):
            return 1.0

        # Use the normal approximation when the exact tail is long or the
        # binomial distribution is too disperse for a stable short left-tail sum.
        if s > 200 or sigma > 12.0:
            z = (s - 0.5 - mu) / sigma
            if z > 6.0:
                return 0.0
            if z < -6.0:
                return 1.0
            return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))

        # Exact binomial lower-tail sum for small s and moderate dispersion.
        q = 1.0 - p
        term = math.pow(q, n_trials)
        cdf = term
        for d in range(1, int(s)):
            term *= (n_trials - d + 1) * p / (d * q)
            cdf += term
            if term < 1e-15 and cdf > 1.0 - 1e-12:
                break

        if cdf > 1.0:
            cdf = 1.0
        return 1.0 - cdf

    eff = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        c0 = inst.c[0][item][j]
        b0 = inst.b[0][j]
        eff[0, idx] = c0

        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            base = inst.c[k][item][j]
            lam = preferred_rate[k, item]
            penalty = 0.0

            if remaining > 0 and lam > 1e-12:
                stock = int(S_arr[k, item])
                short_prob = _binomial_survival(remaining, lam, stock)

                fallback_cost = c0 + b0
                delta = fallback_cost - base
                if delta > 1e-12:
                    penalty = short_prob * delta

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


def _exact_subset_assignment(inst, items, j, eff, candidates):
    n = len(candidates)
    limit = 1 << n
    box_by_pos = [inst.b[k][j] for k in candidates]

    best_mask = None
    best_cost = float("inf")
    item_count = len(items)

    for mask in range(1, limit):
        box_sum = 0.0
        m = mask
        while m:
            lsb = m & -m
            pos = lsb.bit_length() - 1
            box_sum += box_by_pos[pos]
            if box_sum >= best_cost:
                break
            m -= lsb

        if box_sum >= best_cost:
            continue

        total = box_sum
        feasible = True

        for idx in range(item_count):
            best_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                cv = eff[candidates[pos], idx]
                if cv < best_c:
                    best_c = cv
                m -= lsb

            if best_c >= float("inf"):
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


def _greedy_order_assignment(inst, items, j, eff, candidates):
    cands = list(candidates)
    if 0 not in cands:
        cands.append(0)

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

    remaining = max(0, T - t)
    eff = _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining)

    if K <= 14:
        candidates = list(range(K))
    else:
        candidates = _select_candidates(inst, S_arr, items, j, eff)
        if 0 not in candidates:
            candidates.insert(0, 0)

    if len(candidates) <= 16:
        allocation = _exact_subset_assignment(inst, items, j, eff, candidates)
    else:
        allocation = _greedy_order_assignment(inst, items, j, eff, candidates)

    return allocation