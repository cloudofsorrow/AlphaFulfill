# DISPATCH_STRATEGY: Use the artifact's preferred_rate to build Poisson-survival
# based inventory bid prices for each real facility-item pair. A possible current
# assignment is then solved at order level, exactly or greedily, minimizing
# per-order box fees plus item variable costs plus the expected future cost of
# consuming scarce inventory. The artifact is the primary signal for scarcity:
# preferred_rate[k,i] * (T - t - 1) is the expected remaining demand for that
# facility-item pair after the current arrival.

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
    eff = np.full((K, n), np.inf, dtype=np.float64)

    # Poisson survival function used as the scarcity probability.
    def _survival_prob(mu, s_int):
        if s_int <= 0:
            return 1.0
        if mu <= 1e-12:
            return 0.0

        # Exact computation for small means; normal approximation otherwise.
        if mu < 30.0:
            if s_int > 200:
                return 0.0
            cdf = 0.0
            term = math.exp(-mu)
            cdf = term
            for x in range(1, s_int):
                term *= mu / x
                cdf += term
                if cdf > 1.0 - 1e-15:
                    break
            return max(0.0, 1.0 - cdf)

        z = (s_int - 0.5 - mu) / math.sqrt(mu)
        return max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0)))

    for idx, item in enumerate(items):
        c0 = float(inst.c[0][item][j])
        b0 = float(inst.b[0][j])
        fallback_cost = c0 + b0

        # Facility 0 pays c0 here; its box fee is added by the subset search.
        eff[0, idx] = c0

        for k in range(1, K):
            s_val = S_arr[k, item]
            if s_val <= 0:
                continue

            s_int = int(s_val)
            base = float(inst.c[k][item][j])

            mu = float(preferred_rate[k, item]) * remaining
            prob = _survival_prob(mu, s_int)

            if prob <= 0.0:
                penalty = 0.0
            else:
                # Marginal future replacement cost: use fallback item cost
                # rather than the current item's real cost.
                delta = fallback_cost - base
                if delta <= 0.0:
                    penalty = 0.0
                else:
                    penalty = delta * prob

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
        total = float(inst.b[k][j])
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
    box_by_pos = [float(inst.b[k][j]) for k in candidates]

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
            add_box = 0.0 if k in used else float(inst.b[k][j])
            cost = v + add_box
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

    # Future periods exclude the current arrival period.
    remaining_future = max(0, T - t - 1)

    eff = _compute_effective_costs(
        inst, S_arr, items, j, preferred_rate, remaining_future
    )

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