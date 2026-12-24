# PRESOLVE_PURPOSE: Provide a capacity- and variance-aware target consumption rate by facility and item,
# calibrated with per-facility-item maximum opportunity cost so the dispatch-side linear scarcity penalty
# uses item-specific marginal values instead of a single global upper bound.
# ARTIFACT_DATA_SCHEMA: {
#   "preferred_rate": (K, I) float32 numpy array; expected number of arriving orders per period that should
#        be used as the target for real facility k and item i. Facility 0 rates are zero.
#   "max_penalty": (K, I) float32 numpy array; maximum per-item marginal cost of consuming one unit from
#        real facility k for item i. This is the penalty applied when stock is exhausted.
#   "item_ids": (I,) int32 numpy array;
#   "facility_ids": (K,) int32 numpy array.
# }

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

    assign = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items):
            total += item_cost[a[item]][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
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


def _compute_fluid_preferred_rate(inst, max_iter=480, tail_avg=120):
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

    # Per-facility-item maximum marginal value of a real unit.
    shadow_cap = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            var_save = 0.0
            box_save = 0.0
            for j in range(J):
                var_save = max(var_save, float(c[0, i, j]) - float(c[k, i, j]))
                box_save = max(box_save, float(b[0, j]) - float(b[k, j]))
            cap = max(var_save, 0.0) + max(box_save, 0.0)
            shadow_cap[k, i] = max(cap, 1e-6)

    if not orders:
        return np.zeros((K, I), dtype=np.float32), shadow_cap.astype(np.float32)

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

    # Unconstrained first-choice demand and marginal item-saving estimates.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)
        used = set(assign.values())
        old_box = sum(float(b[k, j]) for k in used)

        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            usage0[k, item] += d
            if k > 0:
                new_used = set(used)
                if count_by_facility.get(k, 0) <= 1:
                    new_used.discard(k)
                new_used.add(0)
                new_box = sum(float(b[kk, j]) for kk in new_used)
                box_delta = new_box - old_box
                var_delta = float(c[0, item, j]) - float(c[k, item, j])
                saving = max(0.0, var_delta + box_delta)

                value_sum[k, item] += d * saving
                value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)

    # Poisson safety-stock bid price: value * P(demand >= stock).
    lam_stoch = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            mean = usage0[k, i]
            stock = S[k, i]
            val = resource_value[k, i]
            if mean > 1e-12 and stock > 1e-9 and val > 1e-12:
                p = _poisson_survival(mean, stock)
                if p > 1e-12:
                    lam_stoch[k, i] = min(val * p, shadow_cap[k, i])

    # Fluid Lagrangian shadow-price iteration, initialized from safety-stock bid prices.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        low = 1e-4 * shadow_cap[1:, :]
        lam[1:, :] = np.clip(lam_stoch[1:, :], low, shadow_cap[1:, :])
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :][zero_stock] = shadow_cap[1:, :][zero_stock]

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg
    tail_count = 0

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for items, j, d in orders:
            assign = _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j)
            for item, k in assign.items():
                usage[k, item] += d

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.tanh(violation / scale)
            step = 0.45 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, shadow_cap[1:, :])
            lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap[1:, :][S[1:, :] <= 1e-9]

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam
            tail_count += 1

    avg_usage /= max(1, tail_count)
    avg_lam /= max(1, tail_count)

    preferred_total = avg_usage.copy()
    if K > 1:
        S_real = S[1:, :]
        usage0_real = usage0[1:, :]
        lam_fluid = avg_lam[1:, :]
        lam_eff = np.maximum(lam_fluid, lam_stoch[1:, :])
        lam_eff = np.minimum(lam_eff, shadow_cap[1:, :])

        cap_real = shadow_cap[1:, :]
        base = avg_usage[1:, :]
        excess = np.maximum(usage0_real - S_real, 0.0)
        frac = np.clip(lam_eff / cap_real, 0.0, 0.999999)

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
    shadow_cap[0, :] = 0.0

    return (preferred_total / T).astype(np.float32), shadow_cap.astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate, max_penalty = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate,
        "max_penalty": max_penalty,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="per_item_cap_fluid_target_rate",
        description=(
            "Capacity- and variance-aware expected per-period target rates by facility and item. "
            "Each real facility-item also carries its maximum marginal opportunity cost, so the "
            "consumer can apply an item-specific linear scarcity penalty instead of relying on a "
            "single global cost upper bound."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I)), "
            "max_penalty (float32 array shape (K, I)), item_ids (int32 shape (I,)), "
            "facility_ids (int32 shape (K,)). preferred_rate[k,i] is the target expected number "
            "of incoming orders per period for real facility k and item i. max_penalty[k,i] is "
            "the per-item maximum penalty applied as stock approaches zero. Facility 0 entries are zero."
        ),
        data=data,
    )