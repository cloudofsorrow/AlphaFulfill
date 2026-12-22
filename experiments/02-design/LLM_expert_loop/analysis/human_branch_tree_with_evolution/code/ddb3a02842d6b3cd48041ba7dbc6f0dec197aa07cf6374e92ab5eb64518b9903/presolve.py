# PRESOLVE_PURPOSE: Provide a per-future-period target stock accumulation slope for each real facility/item.
# The target before serving the current order is 1 + slope * max(0, T - t - 1), which accounts
# for the current item, expected future demand, and a fluid scarcity reserve. This keeps the
# dispatcher from overusing scarce stock early, while avoiding an excessive penalty in the last period.
# ARTIFACT_DATA_SCHEMA: {"target_slope": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
# "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array.
# target_slope[k,i] is used by dispatch as: target_stock = 1 + target_slope[k,i] * max(0, T - t - 1).
# Facility 0 is always zero.}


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
            m ^= lsb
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


def _compute_target_slope(inst, max_iter=250, tail_avg=50):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    if K <= 1:
        return np.zeros((K, I), dtype=np.float32)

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

    # Unconstrained first-choice demand.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)
        for item, k in assign.items():
            usage0[k, item] += d

    # Lagrangian/fluid shadow prices for real inventory.
    lam = np.zeros((K, I), dtype=np.float64)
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

    target_slope = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        S_real = S[1:, :]
        base = avg_usage[1:, :]
        usage0_real = usage0[1:, :]
        lam_avg = avg_lam[1:, :]

        excess = np.maximum(usage0_real - S_real, 0.0)
        frac = np.clip(lam_avg / shadow_cap, 0.0, 0.999999)

        # Target stock that gives an initial penalty approximately equal to the
        # fluid shadow price, capped for numerical sanity.
        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)
        max_target = S_real + 100.0 * excess
        target_from_lam = np.minimum(target_from_lam, max_target)

        use_scarcity = (S_real > 1e-9) & (excess > 1e-12) & (lam_avg > 1e-8)
        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(use_scarcity, np.maximum(chosen, S_real), chosen)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        if T > 1:
            # Slope for target = 1 + slope * max(0, remaining-1).
            # At minimum, use the unconstrained first-choice rate, which fixes
            # the current-order correction: target_base = 1 + rate*(T-1).
            slope_base = usage0_real / T
            slope_scarcity = (chosen - 1.0) / (T - 1.0)
            slope_real = np.maximum(slope_base, slope_scarcity)
        else:
            slope_real = np.zeros_like(usage0_real)

        # At most one order per period can need a given item, so a slope above 1
        # would imply a virtual target bigger than total possible future demand.
        slope_real = np.clip(slope_real, 0.0, 1.0)
        slope_real[S_real <= 1e-9] = 0.0

        target_slope[1:, :] = slope_real

    target_slope[0, :] = 0.0
    return target_slope.astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    target_slope = _compute_target_slope(inst)
    target_slope = np.where(np.isfinite(target_slope), target_slope, 0.0).astype(np.float32)

    data = {
        "target_slope": target_slope,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="current_corrected_fluid_slope",
        description=(
            "Per future-period target accumulation slope for each real facility and item. "
            "The target stock before serving the current order is computed as "
            "1 + target_slope[k,i] * max(0, T - t - 1). This counts the current unit, "
            "the unconstrained first-choice future demand rate, and a fluid scarcity reserve. "
            "Slopes are capped at 1.0 because a specific item can be demanded at most once per period."
        ),
        form=(
            "Artifact.data has keys: target_slope (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). For real facility k and item i, dispatch should use "
            "target_stock = 1 + target_slope[k,i] * max(0, T - t - 1). Facility 0 is always zero."
        ),
        data=data,
    )