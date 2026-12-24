# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates and per-resource
# scarcity prices. Dispatch should compare live stock S[k,i] with preferred_rate[k,i]*(T-t);
# when stock is below target it should add a penalty scaled by scarcity_price[k,i] instead of
# any global ad-hoc cap. This keeps the stochastic-protection signal but gives every
# facility-item its own economically meaningful penalty ceiling.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K,I) float32 numpy array, K=inst.n_facilities, I=number of items;
# "scarcity_price": (K,I) float32 numpy array; "item_ids": (I,) int32; "facility_ids": (K,) int32.
# preferred_rate[k,i] is the target protected stock per remaining period for real facility k and item i.
# scarcity_price[k,i] is the maximum scarcity penalty for that resource. Facility 0 is always zero.}


def _normal_sf(z):
    """Standard normal survival function, computed without importing math."""
    if z < -8.0:
        return 1.0
    if z > 8.0:
        return 0.0
    x = abs(z) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    erfc_approx = (a1 * t + a2 * t * t + a3 * t**3 + a4 * t**4 + a5 * t**5) * np.exp(-x * x)
    if z >= 0:
        cdf = 1.0 - 0.5 * erfc_approx
    else:
        cdf = 0.5 * erfc_approx
    return float(max(0.0, min(1.0, 1.0 - cdf)))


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


def _compute_fluid_preferred_rate(inst, max_iter=250, tail_avg=75):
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
        return np.zeros((K, I), dtype=np.float32), np.zeros((K, I), dtype=np.float32)

    # Per-item value caps used as upper bounds in the Lagrangian update.
    naive_cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0, :]
        for k in range(1, K):
            var_gap = c[0] - c[k]  # (I, J)
            box_saving = np.maximum(0.0, b0[None, :] - b[k][None, :])  # (1, J)
            item_cap = np.maximum(0.0, var_gap + box_saving)
            naive_cap[k] = np.max(item_cap, axis=1)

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

    # Unconstrained first-choice demand, average incremental values, and per-facility/item saving caps.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)
    max_saving = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)

        used = set(assign.values())
        base_cost = sum(float(b[k, j]) for k in used)
        for item in items:
            base_cost += float(c[assign[item], item, j])

        for item, k in assign.items():
            usage0[k, item] += d

        for item, k in assign.items():
            if k == 0:
                continue
            new_assign = dict(assign)
            new_assign[item] = 0
            new_used = set(new_assign.values())
            new_cost = sum(float(b[kk, j]) for kk in new_used)
            for it in items:
                new_cost += float(c[new_assign[it], it, j])
            saving = max(0.0, new_cost - base_cost)
            if saving > 0.0:
                value_sum[k, item] += d * saving
                value_weight[k, item] += d
                if saving > max_saving[k, item]:
                    max_saving[k, item] = saving

    avg_value = np.zeros((K, I), dtype=np.float64)
    mask_w = value_weight > 0
    avg_value[mask_w] = value_sum[mask_w] / value_weight[mask_w]

    lam_cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam_cap[1:, :] = np.maximum(max_saving[1:, :], naive_cap[1:, :])
    avg_value = np.minimum(avg_value, lam_cap)

    # Lagrangian/fluid iteration.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * lam_cap[1:, :]
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :][zero_stock] = lam_cap[1:, :][zero_stock]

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

            new_lam = lam[1:, :] * np.exp(step * rel)
            new_lam = np.minimum(lam_cap[1:, :], np.maximum(1e-6, new_lam))
            new_lam[lam_cap[1:, :] <= 1e-12] = 0.0
            lam[1:, :] = new_lam

            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :][zero_stock] = lam_cap[1:, :][zero_stock]

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

    avg_usage /= tail_avg
    avg_lam /= tail_avg

    preferred_total = avg_usage.copy()

    if K > 1:
        for k in range(1, K):
            for i in range(I):
                stock = float(S[k, i])
                item_cap = float(lam_cap[k, i])

                if stock <= 1e-9:
                    preferred_total[k, i] = 0.0
                    continue

                mean_d = float(usage0[k, i])
                p0 = min(max(mean_d / T, 0.0), 1.0)
                var_un = T * p0 * (1.0 - p0)
                std_un = float(np.sqrt(var_un)) if var_un > 1e-12 else 0.0

                if std_un <= 1e-12:
                    prob_ge = 1.0 if mean_d + 0.5 >= stock else 0.0
                else:
                    z = (stock - 0.5 - mean_d) / std_un
                    prob_ge = _normal_sf(z)

                prob_ge = float(np.clip(prob_ge, 0.0, 1.0))
                avg_val = float(avg_value[k, i])
                lam_det = float(avg_lam[k, i])
                base = float(avg_usage[k, i])

                if item_cap <= 1e-12:
                    preferred_total[k, i] = base
                    continue

                lam_stoch = min(avg_val * prob_ge, item_cap)
                lam_eff = min(max(lam_det, lam_stoch), item_cap)

                excess = max(mean_d - stock, 0.0)
                use_scarcity = (excess > 1e-12) or (lam_eff > max(1e-6, 0.02 * item_cap))
                if not use_scarcity:
                    preferred_total[k, i] = base
                    continue

                frac = min(lam_eff / item_cap, 0.999999)
                if frac <= 0.0:
                    preferred_total[k, i] = base
                    continue

                target_from_lam = stock / (1.0 - frac)

                p_base = min(max(base / T, 0.0), 1.0)
                std_base = float(np.sqrt(base * (1.0 - p_base))) if base > 0.0 else 0.0

                max_target = max(
                    stock * 100.0,
                    stock + 100.0 * excess,
                    mean_d + 10.0 * std_un,
                    base + 10.0 * std_base,
                )

                chosen = min(target_from_lam, max_target)
                chosen = max(chosen, base)
                preferred_total[k, i] = chosen

    preferred_total[0, :] = 0.0

    scarcity_price = np.zeros((K, I), dtype=np.float32)
    if K > 1:
        scarcity_price[1:, :] = lam_cap[1:, :].astype(np.float32)

    return (preferred_total / T).astype(np.float32), scarcity_price


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate, scarcity_price = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "scarcity_price": scarcity_price.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="stochastic_fluid_protection_rate_v2",
        description=(
            "Capacity-aware expected per-period target rates and per-resource scarcity prices. "
            "The rates combine a Lagrangian/fluid relaxation with a Binomial stochastic-protection "
            "adjustment. Dispatch should compare stock to preferred_rate*(T-t) and, when stock is "
            "below target, add a penalty scaled by the corresponding scarcity_price entry. The "
            "per-resource ceiling replaces the previous global ad-hoc penalty cap and gives each "
            "facility-item an economically meaningful maximum marginal value."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I)), "
            "scarcity_price (float32 array shape (K, I)), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the target protected "
            "stock per remaining period for real facility k and item i. scarcity_price[k,i] is "
            "the maximum scarcity penalty for that real facility-item. Facility 0 entries are zero."
        ),
        data=data,
    )