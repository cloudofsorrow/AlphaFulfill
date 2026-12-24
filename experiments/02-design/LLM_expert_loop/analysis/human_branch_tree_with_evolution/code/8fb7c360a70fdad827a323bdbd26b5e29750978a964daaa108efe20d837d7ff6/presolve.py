# PRESOLVE_PURPOSE: Provide capacity- and stochastic-variance-aware expected per-period target rates by facility and item.
# These targets convert fluid Lagrangian shadow prices and a Binomial safety-stock bid price into the dispatch-side
# stock-coverage penalty. The Binomial safety term models the exact finite-period arrival variance better than a Poisson
# approximation, especially when per-period demand probabilities are not small.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
# "shadow_cap": float scalar auxiliary used to interpret the normalized rates; "item_ids": (I,) int32;
# "facility_ids": (K,) int32. preferred_rate[k,i] is the expected number of arriving orders per period that should be
# used as a target for real facility k and item i. Facility 0 rates are zero.}


def _exact_assignment(c, items, j, lam, popcount, box_sum):
    K = c.shape[0]
    n = len(items)
    limit = len(box_sum)

    item_costs = []
    for idx, item in enumerate(items):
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
    for idx, item in enumerate(items):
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


def _greedy_assignment(c, b, items, j, lam):
    K = c.shape[0]
    box = [float(b[k][j]) for k in range(K)]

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

    def total_cost(a):
        used = set()
        total = 0.0
        for idx, item in enumerate(items):
            k = a[item]
            used.add(k)
            total += item_cost[k][idx]
        for k in used:
            total += box[k]
        return total

    assign = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = item_cost[k][idx]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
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
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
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


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j])
    return _greedy_assignment(c, b, items, j, lam)


def _binomial_survival(T, p, stock):
    """P(Binomial(round(T), p) >= stock), capped to [0,1]."""
    if T <= 1e-12 or p <= 1e-12:
        return 0.0

    n = int(round(T))
    if n <= 0:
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

    # Normal approximation for high counts, matching the previous Poisson routine's cutoff.
    if mean > 200.0 or n > 5000:
        if var <= 1e-12:
            return 1.0 if h <= int(mean) else 0.0
        std = np.sqrt(var)
        if h > mean + 12.0 * std + 20.0:
            return 0.0

        z = (h - 0.5 - mean) / std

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

    # Exact Binomial CDF up to h-1.
    if var <= 1e-12:
        return 1.0 if h <= int(mean) else 0.0

    # Very conservative tail cutoff; exact summation below is also stopped early.
    if h > mean + 12.0 * np.sqrt(var) + 20.0:
        return 0.0

    log_one_minus_p = np.log1p(-p)
    log_p = np.log(p)
    log_pmf = n * log_one_minus_p
    pmf = np.exp(log_pmf)
    cdf = pmf

    for x in range(1, h):
        log_pmf += np.log(n - x + 1) - np.log(x) + log_p - log_one_minus_p
        pmf = np.exp(log_pmf)
        cdf += pmf
        if cdf > 1.0 - 1e-15:
            break

    return max(0.0, min(1.0, 1.0 - cdf))


def _compute_fluid_preferred_rate(inst, max_iter=360, tail_avg=90):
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

    # Unconstrained first-choice demand and marginal item-saving estimates.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    prob_usage = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        p_order = d / T
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)
        used = set(assign.values())
        box_j = [float(b[k, j]) for k in range(K)]
        old_box = sum(box_j[k] for k in used)

        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            usage0[k, item] += d
            prob_usage[k, item] += p_order
            if k <= 0:
                continue

            # Fixed-other-items replacement set: keep all currently used facilities,
            # except k when no other item in this order is assigned to k.
            U_minus = set(used)
            if count_by_facility.get(k, 0) <= 1:
                U_minus.discard(k)

            best_increment = float("inf")
            for l in range(K):
                if l == k:
                    continue
                if l != 0 and S[l, item] <= 1e-12:
                    continue
                if not np.isfinite(c[l, item, j]):
                    continue

                cand_used = set(U_minus)
                cand_used.add(l)
                box_delta = sum(box_j[kk] for kk in cand_used) - old_box
                delta_l = float(c[l, item, j]) - float(c[k, item, j]) + box_delta
                if delta_l < best_increment:
                    best_increment = delta_l

            if np.isfinite(best_increment):
                saving = max(0.0, float(best_increment))
            else:
                saving = 0.0

            value_sum[k, item] += d * saving
            value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)

    # Finite-period Binomial safety-stock bid price: value * P(demand >= stock).
    lam_stoch = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                p = prob_usage[k, i]
                stock = S[k, i]
                val = resource_value[k, i]
                if p > 1e-12 and stock > 1e-9 and val > 1e-12:
                    tail = _binomial_survival(T, p, stock)
                    if tail > 1e-12:
                        lam_stoch[k, i] = min(val * tail, shadow_cap)

    # Fluid Lagrangian shadow-price iteration, initialized from the safety-stock bid price.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.clip(lam_stoch[1:, :], 1e-4 * shadow_cap, shadow_cap)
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
            rel = np.clip(violation / scale, -1.5, 1.5)
            step = 0.7 / np.sqrt(1.0 + it)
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
        base = np.maximum(avg_usage[1:, :], usage0_real)

        excess = np.maximum(usage0_real - S_real, 0.0)
        lam_eff = np.maximum(avg_lam[1:, :], lam_stoch[1:, :])

        frac = np.clip(lam_eff / shadow_cap, 0.0, 0.999999)
        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)

        max_target = S_real + 200.0 * np.maximum(excess, np.maximum(S_real, 1e-6))
        target_from_lam = np.minimum(target_from_lam, max_target)

        use_scarcity = (S_real > 1e-9) & (lam_eff > 1e-8)

        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(use_scarcity, np.maximum(chosen, S_real), chosen)
        chosen = np.minimum(chosen, max_target)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    return (preferred_total / T).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    preferred_rate = _compute_fluid_preferred_rate(inst)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = float(max(max_var_gap + max_box, 1e-6))

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": shadow_cap,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="g012_binomial_safety_v1",
        description=(
            "Capacity- and variance-aware expected per-period target rates by facility and item. "
            "Rates are computed from a Lagrangian fluid relaxation of deterministic expected demand, "
            "then combined with a finite-period Binomial safety-stock bid price. The safety-stock value "
            "for an item is estimated against the best available alternative facility, including real "
            "facilities with initial stock, not only the fictitious fallback. A scalar shadow_cap is "
            "included so the normalized target can be interpreted consistently by the dispatch stage."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), K=inst.n_facilities, "
            "I=number of items), shadow_cap (float), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number of "
            "incoming orders per period that should be used as the target for real facility k and item i. "
            "Facility 0 rates are zero. Real-facility rates incorporate fluid scarcity prices and "
            "stochastic safety stock."
        ),
        data=data,
    )