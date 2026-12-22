# DISPATCH_STRATEGY: Use the presolve Artifact's preferred_rate as a facility/item-level
# future-demand rate. Convert each real facility/item stock level into a stochastic
# marginal-value penalty: penalty = expected_future_benefit * P(FutureDemand >= stock).
# Expected future benefit is computed from variable cost savings and positive box-fee
# savings, weighted by the item's region arrival mix. The assignment then minimizes
# actual current variable cost plus current per-used-facility box fees using exact
# subset enumeration when K is small and greedy/local-search otherwise.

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


def _poisson_ge_prob(mu, s):
    """P(Poisson(mu) >= s)."""
    if s <= 0:
        return 1.0
    if mu <= 0.0:
        return 0.0
    if s == 1:
        return 1.0 - math.exp(-mu)

    # Normal approximation for large mean and large stock threshold.
    if mu > 50.0 and s > 50:
        z = (s - 0.5 - mu) / math.sqrt(mu)
        res = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
        return max(0.0, min(1.0, res))

    # Exact sum of Poisson CDF from 0 to s-1.
    term = math.exp(-mu)
    cdf = term
    for k in range(1, s):
        term *= mu / k
        cdf += term
        if cdf > 1.0 - 1e-12:
            break

    ge = 1.0 - cdf
    return max(0.0, min(1.0, ge))


def _build_effective_costs(items, j, S, c_np, b_np, preferred_rate, t, T, K, inst):
    remaining = max(0, T - t)

    if K > 1:
        real_min = np.min(c_np[1:], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c_np[0] - real_min)))
        max_box = float(np.max(b_np)) if b_np.size else 0.0
        shadow_cap = max(max_var_gap + max_box, 1e-6)
    else:
        shadow_cap = 1e-6

    J = inst.lam.shape[1]
    eff = np.full((len(items), K), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        eff[idx, 0] = float(c_np[0, item, j])

        # Region-mix of future arrivals of this item.
        region_rates = np.zeros(J, dtype=np.float64)
        for q, qitems in enumerate(inst.order_types):
            if item in qitems:
                region_rates += np.asarray(inst.lam[q], dtype=np.float64)
        total_reg = float(region_rates.sum())
        weights = region_rates / total_reg if total_reg > 1e-12 else None

        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0.0:
                continue

            val = float(c_np[k, item, j])
            rate = preferred_rate[k, item]

            if rate > 1e-12 and remaining > 0:
                mu = float(rate) * remaining
                prob = _poisson_ge_prob(mu, int(stock))

                if weights is not None:
                    benefit = 0.0
                    for jj, w in enumerate(weights):
                        if w <= 0.0:
                            continue
                        var_save = float(c_np[0, item, jj] - c_np[k, item, jj])
                        if var_save < 0.0:
                            var_save = 0.0
                        box_save = float(b_np[0, jj] - b_np[k, jj])
                        if box_save < 0.0:
                            box_save = 0.0
                        benefit += w * min(var_save + box_save, shadow_cap)
                else:
                    var_save = float(c_np[0, item, j] - c_np[k, item, j])
                    if var_save < 0.0:
                        var_save = 0.0
                    box_save = float(b_np[0, j] - b_np[k, j])
                    if box_save < 0.0:
                        box_save = 0.0
                    benefit = min(var_save + box_save, shadow_cap)

                val += benefit * prob

            eff[idx, k] = val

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
    n = len(items)
    idx_map = {item: idx for idx, item in enumerate(items)}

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
                    idx_item = idx_map[item]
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

    preferred_rate = _safe_preferred_rate(artifact, K, I)
    eff = _build_effective_costs(
        items, j, S_np, c_np, b_np, preferred_rate, t, T, K, inst
    )

    box_vec = [float(b_np[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 200:
        return _assign_exact(items, eff, box_vec, K)

    return _assign_greedy(items, eff, box_vec, K)