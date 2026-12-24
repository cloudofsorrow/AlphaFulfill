# DISPATCH_STRATEGY:
# The artifact carries (K,I) per-unit inventory protection values (shadow prices) and
# (K,I) per-period Bernoulli demand probabilities. For each candidate real assignment we add
# a future opportunity penalty:
#     protection_value[k,i] * Pr(future demand >= current stock S[k,i])
# with future demand ~ Binomial(max(0, T-t-1), demand_prob[k,i]) (Poisson/normal approximations
# are used only for numerical efficiency). protection_value is used in cost units and is NOT
# clipped to [0,1]. We then solve the current order-level assignment minimizing item variable
# costs + future penalties + per-used-facility box fees.

def _normal_tail(z):
    """P(Z > z) for a standard normal, using a stable approximation."""
    if z > 8.0:
        return 0.0
    if z < -8.0:
        return 1.0

    az = abs(z) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * az)
    erf_abs = 1.0 - (((((1.061405429 * t - 1.453152027) * t)
                        + 1.421413741) * t - 0.284496736) * t
                     + 0.254829592) * t * np.exp(-az * az)
    erf_z = erf_abs if z >= 0 else -erf_abs
    return 0.5 * (1.0 - erf_z)


def _binomial_tail_weight(stock, p, F):
    """Pr(Binomial(F, p) >= ceil(stock)) with robust numerical approximations."""
    if stock <= 0:
        return 1.0
    if F <= 0 or p <= 0:
        return 0.0
    if p >= 1.0:
        return 1.0 if int(np.ceil(stock)) <= F else 0.0

    s = int(np.ceil(stock))
    if s > F:
        return 0.0

    # Exact Binomial summation when cheap.
    if F <= 80 or (s - 1) <= 40 or (F - s + 1) <= 40:
        q = 1.0 - p

        # Sum the CDF up to s-1 if that side is shorter.
        if s <= F // 2:
            term = q ** F
            cdf = term
            for x in range(1, s):
                term *= (F - x + 1) * p / (x * q)
                cdf += term
                if cdf >= 1.0:
                    break
            return float(np.clip(1.0 - cdf, 0.0, 1.0))

        # Sum the upper tail directly from x=F down to x=s.
        term = p ** F
        tail = 0.0
        x = int(F)
        while x >= s:
            tail += term
            if x == 0:
                break
            term *= (x * q) / ((F - x + 1) * p)
            x -= 1
        return float(np.clip(tail, 0.0, 1.0))

    mu = F * p

    # Poisson approximation for rare Bernoulli demand.
    if p <= 0.05 and mu <= 50.0:
        if s > mu + 12.0 * np.sqrt(mu) + 20.0:
            return 0.0
        term = np.exp(-mu)
        cdf = term
        for x in range(1, s):
            term *= mu / x
            cdf += term
            if cdf >= 1.0:
                break
        return float(np.clip(1.0 - cdf, 0.0, 1.0))

    # Normal approximation with continuity correction for the Binomial tail.
    sigma = np.sqrt(F * p * (1.0 - p))
    if sigma < 1e-12:
        return 1.0 if mu >= s else 0.0
    z = (s - 0.5 - mu) / sigma
    return float(np.clip(_normal_tail(z), 0.0, 1.0))


def _solve_order_assignment(item_costs, b_j, items):
    """Solve the current order assignment with per-used-facility box fees."""
    K = item_costs.shape[0]
    n = len(items)
    if n == 0:
        return {}

    if K <= 12:
        limit = 1 << K
        box_sum = np.zeros(limit, dtype=np.float64)

        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + float(b_j[k])

        best_mask = 0
        best_cost = np.inf

        for mask in range(1, limit):
            if bin(mask).count("1") > n:
                continue

            total = float(box_sum[mask])
            if total >= best_cost:
                continue

            feasible = True
            for idx in range(n):
                min_val = np.inf
                m = mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    val = float(item_costs[k, idx])
                    if val < min_val:
                        min_val = val
                    m ^= lsb

                if not np.isfinite(min_val):
                    feasible = False
                    break

                total += min_val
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
            best_val = np.inf
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(item_costs[k, idx])
                if (val < best_val - 1e-12 or
                        (abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0)):
                    best_val = val
                    best_k = k
                m ^= lsb
            assign[item] = int(best_k)

        return assign

    return _solve_order_assignment_large(item_costs, b_j, items)


def _solve_order_assignment_large(item_costs, b_j, items):
    """Greedy + local-search order-level solver for larger facility counts."""
    K = item_costs.shape[0]
    idx_of = {item: idx for idx, item in enumerate(items)}

    assign = {}
    used = set()

    # Greedy insertion with incremental box fees.
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        for k in range(K):
            val = float(item_costs[k, idx])
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else float(b_j[k]))
            if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = cand
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = 0.0
        for item, k in a.items():
            total += float(item_costs[k, idx_of[item]])
        for k in set(a.values()):
            total += float(b_j[k])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        # Single-item moves.
        for item in items:
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_costs[k, idx_of[item]]):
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

        # Move all items currently served by one facility to another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not np.isfinite(item_costs[new_k, idx_of[item]])
                       for item in items_old):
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
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    # Load and validate artifact arrays.
    pv = np.zeros((K, I), dtype=np.float64)
    dp = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if isinstance(data, dict):
        pv_raw = data.get("protection_value")
        dp_raw = data.get("demand_prob")

        if pv_raw is not None:
            pv = np.asarray(pv_raw, dtype=np.float64)
            if pv.ndim != 2 or pv.shape[0] != K or pv.shape[1] != I:
                pv = np.zeros((K, I), dtype=np.float64)

        if dp_raw is not None:
            dp = np.asarray(dp_raw, dtype=np.float64)
            if dp.ndim != 2 or dp.shape[0] != K or dp.shape[1] != I:
                dp = np.zeros((K, I), dtype=np.float64)

    # Sanitize: protection_value is a cost shadow price and may exceed 1.
    pv = np.where(np.isfinite(pv), pv, 0.0)
    pv = np.maximum(pv, 0.0)

    # demand_prob is a true Bernoulli probability.
    dp = np.where(np.isfinite(dp), dp, 0.0)
    dp = np.clip(dp, 0.0, 1.0)

    if K > 0:
        pv[0, :] = 0.0
        dp[0, :] = 0.0

    future_periods = max(0, int(T) - int(t) - 1)

    # Build effective per-item facility costs for this order.
    item_costs = np.full((K, len(items)), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        item_costs[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            stock = float(S_arr[k, item])
            if stock <= 1e-9:
                item_costs[k, idx] = np.inf
            else:
                tail_weight = _binomial_tail_weight(
                    stock, float(dp[k, item]), future_periods
                )
                item_costs[k, idx] = (
                    float(c[k, item, j])
                    + float(pv[k, item]) * tail_weight
                )

    b_j = np.asarray(b[:, j], dtype=np.float64)
    return _solve_order_assignment(item_costs, b_j, items)