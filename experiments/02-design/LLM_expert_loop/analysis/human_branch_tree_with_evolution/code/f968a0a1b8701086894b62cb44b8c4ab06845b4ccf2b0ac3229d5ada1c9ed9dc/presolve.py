# PRESOLVE_PURPOSE: Provide capacity- and variance-aware expected per-period target rates by facility and item.
# These targets convert fluid shadow prices plus a Poisson safety-stock bid price into the dispatch-side
# stock-coverage penalty. The resulting rate is the single decision-relevant signal for online rationing.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
# "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected
# number of arriving orders per period that should be used as a target for real facility k and item i.}


def _exact_assignment(c, items, j, lam, popcount, box_sum, forced=None):
    forced = {} if forced is None else forced
    K = c.shape[0]
    n = len(items)
    limit = len(box_sum)

    item_costs = []
    for item in items:
        if item in forced:
            fk = int(forced[item])
            bit = 1 << fk
            val = float(c[fk][item][j]) + (float(lam[fk, item]) if fk > 0 else 0.0)
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                if mask & bit:
                    arr[mask] = val
            item_costs.append(arr)
            continue

        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = float(c[k][item][j]) + (float(lam[k, item]) if k > 0 else 0.0)
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= float("inf"):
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
    for item in items:
        if item in forced:
            assign[item] = int(forced[item])
            continue

        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(c[k][item][j]) + (float(lam[k, item]) if k > 0 else 0.0)
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k
    return assign


def _greedy_assignment(c, b, items, j, lam, forced=None):
    forced = {} if forced is None else forced
    K = c.shape[0]
    box = [float(b[k][j]) for k in range(K)]
    item_to_idx = {item: idx for idx, item in enumerate(items)}

    item_cost = []
    for k in range(K):
        row = []
        lam_k = lam[k] if k > 0 else None
        for item in items:
            val = float(c[k][item][j])
            if lam_k is not None:
                val += float(lam_k[item])
            row.append(val)
        item_cost.append(row)

    assign = {}
    used = set()

    # Force all forced items first so their box fees are visible to others.
    for item in items:
        if item in forced:
            k = int(forced[item])
            assign[item] = k
            used.add(k)

    for item in items:
        if item in forced:
            continue
        idx = item_to_idx[item]
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for item, k in a.items():
            idx = item_to_idx[item]
            total += item_cost[k][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for item in items:
            if item in forced:
                continue
            old = assign[item]
            idx = item_to_idx[item]
            for k in range(K):
                if k == old:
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
            has_forced = any(item in forced and assign[item] == old_k for item in items)
            if has_forced:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item, k in assign.items():
                    if k == old_k:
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


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j, forced=None):
    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j], forced)
    return _greedy_assignment(c, b, items, j, lam, forced)


def _poisson_survival(mean, stock):
    if mean <= 1e-12:
        return 0.0
    stock = float(stock)
    if stock <= 0.0:
        return 1.0

    std = np.sqrt(mean)
    if stock > mean + 12.0 * std + 20.0:
        return 0.0

    if mean > 200.0:
        z = (stock - 0.5 - mean) / std

        def normal_cdf(x):
            ax = abs(x) / np.sqrt(2.0)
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
            return cdf_abs if x >= 0 else 1.0 - cdf_abs

        return max(0.0, min(1.0, 1.0 - normal_cdf(z)))

    limit = int(np.floor(stock - 1.0))
    if limit < 0:
        return 1.0

    log_pmf = -mean
    pmf = np.exp(log_pmf)
    cdf = pmf
    for x in range(1, limit + 1):
        log_pmf += np.log(mean / x)
        pmf = np.exp(log_pmf)
        cdf += pmf
        if cdf > 1.0 - 1e-15:
            break
    return max(0.0, min(1.0, 1.0 - cdf))


def _compute_fluid_preferred_rate(inst, max_iter=240, tail_avg=60):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = lam_prob[q, j] * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders:
        return np.zeros((K, I), dtype=np.float32)

    popcount = None
    box_sum_by_j = None
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sum_by_j = []
        for j in range(J):
            box = [float(b[k, j]) for k in range(K)]
            bs = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                bs[mask] = bs[mask ^ lsb] + box[k]
            box_sum_by_j.append(bs)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    # Unconstrained first-choice demand and exact marginal item-saving estimates.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)

        base_used = set(assign.values())
        base_cost = sum(float(b[k, j]) for k in base_used)
        for item, k in assign.items():
            base_cost += float(c[k, item, j])

        for item, k in assign.items():
            usage0[k, item] += d
            if k <= 0:
                continue

            # Marginal opportunity cost of routing this item to fallback, while
            # allowing all other items to be reassigned optimally. This preserves
            # per-order box-fee interactions exactly.
            forced_assign = _solve_order_assignment(
                c, b, items, j, lam_zero, popcount, box_sum_by_j,
                forced={item: 0}
            )
            forced_used = set(forced_assign.values())
            forced_cost = sum(float(b[kk, j]) for kk in forced_used)
            for it, kk in forced_assign.items():
                forced_cost += float(c[kk, it, j])

            saving = max(0.0, forced_cost - base_cost)
            value_sum[k, item] += d * saving
            value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)

    # Poisson safety-stock bid price: value * P(demand >= stock).
    lam_stoch = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                mean = usage0[k, i]
                stock = S[k, i]
                val = resource_value[k, i]
                if mean > 1e-12 and stock > 1e-9 and val > 1e-12:
                    p = _poisson_survival(mean, stock)
                    if p > 1e-12:
                        lam_stoch[k, i] = min(val * p, shadow_cap)

    # Fluid Lagrangian shadow-price iteration.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :][zero_stock] = shadow_cap

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for items, j, d in orders:
            assign = _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j)
            for item, k in assign.items():
                usage[k, item] += d

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.0, 1.0)
            step = 0.5 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, shadow_cap)
            lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

    avg_usage /= tail_avg
    avg_lam /= tail_avg

    preferred_total = avg_usage.copy()
    if K > 1:
        S_real = S[1:, :]
        usage0_real = usage0[1:, :]
        lam_fluid = avg_lam[1:, :]
        lam_eff = np.maximum(lam_fluid, lam_stoch[1:, :])

        base = avg_usage[1:, :]
        excess = np.maximum(usage0_real - S_real, 0.0)
        frac = np.clip(lam_eff / shadow_cap, 0.0, 0.999999)

        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)
        max_target = S_real + 100.0 * np.maximum(excess, S_real)
        target_from_lam = np.minimum(target_from_lam, max_target)

        use_scarcity = (S_real > 1e-9) & (lam_eff > 1e-8)

        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(use_scarcity, np.maximum(chosen, S_real), chosen)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    return (preferred_total / T).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="variance_aware_fluid_rate",
        description=(
            "Capacity- and variance-aware expected per-period target rates by facility and item. "
            "Rates are computed from a Lagrangian fluid relaxation of deterministic expected demand, "
            "then combined with a Poisson safety-stock bid price that protects inventory against "
            "stochastic demand variance. Marginal item-saving values are estimated exactly with respect "
            "to per-order box-fee interactions, including cases where a facility still ships other items."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number "
            "of incoming orders per period that should be used as the target for real facility k "
            "and item i. Facility 0 rates are zero. Real-facility rates incorporate fluid scarcity "
            "prices and stochastic safety stock."
        ),
        data=data,
    )