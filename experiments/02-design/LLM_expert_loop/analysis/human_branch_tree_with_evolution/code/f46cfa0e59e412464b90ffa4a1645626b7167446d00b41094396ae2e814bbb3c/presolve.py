# PRESOLVE_PURPOSE: Provide per-facility-item inventory-protection targets and per-item maximum penalty caps.
# The target and cap together define a linear opportunity-cost penalty for dispatch.  Fluid Lagrangian
# duals are initialized with a binomial safety-stock bid price, and the final target rate is built from
# the cheapest-alternative saving distribution so low-value or no-demand items are not over-protected.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 array where K=inst.n_facilities and I=number of items;
# "shadow_cap": (K, I) float32 array of per-facility-item maximum penalty caps used to interpret preferred_rate;
# "item_ids": (I,) int32; "facility_ids": (K,) int32. preferred_rate[k,i] is the expected number of arriving
# orders per period that should be used as a target for real facility k and item i.  Facility 0 entries are zero.
# For a real facility k with current stock s, a dispatcher may use penalty = shadow_cap[k,i] * max(0, 1 - s / (preferred_rate[k,i] * max(1, T-t))).
#}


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


def _binomial_survival(n, p, stock):
    if stock <= 0.0:
        return 1.0
    if p <= 1e-12 or n <= 0:
        return 0.0
    if stock > n:
        return 0.0
    if p >= 1.0 - 1e-12:
        return 1.0 if stock <= n else 0.0

    stock_int = int(np.floor(stock))
    if stock_int > n:
        return 0.0

    mean = n * p
    std = np.sqrt(n * p * (1.0 - p))
    if std <= 1e-12:
        return 1.0 if stock_int <= mean else 0.0

    if stock_int > mean + 12.0 * std + 20.0:
        return 0.0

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

    if n > 200 or stock_int > 200 or p > 0.999:
        z = (stock_int - 0.5 - mean) / std
        tail = 1.0 - normal_cdf(z)
        return max(0.0, min(1.0, tail))

    q = 1.0 - p
    log_pmf = n * np.log(q)
    pmf = np.exp(log_pmf)
    cdf = pmf
    limit = stock_int - 1
    if limit < 0:
        return 1.0

    for x in range(1, limit + 1):
        pmf *= (n - x + 1.0) / x * (p / q)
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
    n_periods = int(inst.T)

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

    def solve_order(items, j, lam):
        if popcount is not None and box_sum_by_j is not None:
            return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j])
        return _greedy_assignment(c, b, items, j, lam)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    global_cap = max(max_var_gap + max_box, 1e-6)

    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)
    max_saving = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        assign = solve_order(items, j, lam_zero)
        used = set(assign.values())
        old_box = sum(float(b[k, j]) for k in used)

        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            usage0[k, item] += d
            if k > 0:
                u_minus = set(used)
                if count_by_facility.get(k, 0) <= 1:
                    u_minus.discard(k)

                best_delta = float("inf")
                for alt_k in range(K):
                    if alt_k == k:
                        continue
                    if alt_k != 0 and S[alt_k, item] <= 1e-9:
                        continue

                    alt_used = set(u_minus)
                    alt_used.add(alt_k)
                    new_box = sum(float(b[kk, j]) for kk in alt_used)
                    delta = float(c[alt_k, item, j]) - float(c[k, item, j]) + (new_box - old_box)
                    if delta < best_delta:
                        best_delta = delta

                saving = max(0.0, best_delta)
                value_sum[k, item] += d * saving
                value_weight[k, item] += d
                if saving > max_saving[k, item]:
                    max_saving[k, item] = saving

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)

    lam_stoch = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                mean = usage0[k, i]
                stock = S[k, i]
                val = resource_value[k, i]
                if mean > 1e-12 and stock > 1e-9 and val > 1e-12:
                    p_total = min(mean / T, 1.0)
                    p = _binomial_survival(n_periods, p_total, stock)
                    if p > 1e-12:
                        lam_stoch[k, i] = min(val * p, global_cap)

    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.clip(lam_stoch[1:, :], 1e-4 * global_cap, global_cap)
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :][zero_stock] = global_cap

    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for items, j, d in orders:
            assign = solve_order(items, j, lam)
            for item, k in assign.items():
                usage[k, item] += d

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.5, 1.5)
            step = 0.7 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, global_cap)
            lam[1:, :][S[1:, :] <= 1e-9] = global_cap

        if it >= tail_start:
            avg_lam += lam

    avg_lam /= tail_avg

    preferred_total = np.zeros((K, I), dtype=np.float64)
    shadow_cap_matrix = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        S_real = S[1:, :]
        lam_eff = np.maximum(avg_lam[1:, :], lam_stoch[1:, :])
        raw_cap = max_saving[1:, :]
        per_cap = np.maximum(raw_cap, 3.0 * lam_eff)
        per_cap = np.maximum(per_cap, 0.0)

        lam_cut = max(1e-4 * global_cap, 1e-8)
        active = (S_real > 1e-9) & (per_cap > 1e-12) & (lam_eff > lam_cut)

        safe_cap = np.where(per_cap > 1e-12, per_cap, 1.0)
        frac = np.where(per_cap > 1e-12, lam_eff / safe_cap, 0.0)
        frac = np.clip(frac, 0.0, 0.999999)

        target = np.zeros_like(S_real)
        denom = np.maximum(1.0 - frac, 1e-6)
        np.divide(S_real, denom, out=target, where=active)

        target = np.minimum(target, 3.0 * S_real)
        target = np.where(active, target, 0.0)

        preferred_total[1:, :] = target
        shadow_cap_matrix[1:, :] = per_cap

    preferred_total[0, :] = 0.0
    shadow_cap_matrix[0, :] = 0.0

    return (preferred_total / T).astype(np.float32), shadow_cap_matrix.astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate, shadow_cap = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate,
        "shadow_cap": shadow_cap,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="per_item_fluid_target_v4",
        description=(
            "Per-facility-item inventory-protection target rates and per-item maximum penalty caps. "
            "Targets are derived from a fluid Lagrangian relaxation initialized with a binomial "
            "safety-stock bid price.  The marginal inventory value used for the safety-stock bid is "
            "the cheapest available alternative facility for that item with all other items in the "
            "order held fixed.  The per-item cap is built from the largest observed alternative "
            "saving and the fluid dual, so low-value or no-demand items are not over-protected."
        ),
        form=(
            "Artifact.data keys: preferred_rate (float32 array shape (K, I), K=inst.n_facilities, "
            "I=number of items), shadow_cap (float32 array shape (K, I)), item_ids (int32 shape (I,)), "
            "facility_ids (int32 shape (K,)). preferred_rate[k,i] is the expected number of arriving "
            "orders per period that should be used as a target for real facility k and item i. "
            "shadow_cap[k,i] is the corresponding maximum penalty cap.  Facility 0 entries are zero."
        ),
        data=data,
    )