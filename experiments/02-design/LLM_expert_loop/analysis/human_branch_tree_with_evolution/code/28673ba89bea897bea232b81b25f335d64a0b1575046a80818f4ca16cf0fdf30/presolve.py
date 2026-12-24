# PRESOLVE_PURPOSE: Provide a per-facility-item stockout cost and an expected
# future demand rate. Together they let dispatch compute a time- and stock-aware
# bid penalty of the form:
#     penalty = stockout_cost[k, i] * P(Poisson(future_rate[k, i] * remaining_periods) >= S[k, i])
# This separates the per-unit opportunity cost of a future stockout from the
# stochastic probability of needing that unit, avoiding the linear target approximation.
# ARTIFACT_DATA_SCHEMA: {
#   "stockout_cost": (K, I) float32 numpy array; main signal. stockout_cost[k, i] is
#                    the expected per-unit opportunity cost if future demand for item i
#                    cannot use real facility k. Facility 0 values are zero.
#   "future_rate": (K, I) float32 numpy array; auxiliary. future_rate[k, i] is the
#                  expected number of arriving orders per period that would use real
#                  facility k for item i under the unconstrained cost-minimizing assignment.
#                  Facility 0 values are zero.
#   "shadow_cap": float; auxiliary numeric cap used to keep bid penalties bounded.
#   "item_ids": (I,) int32 array; auxiliary index key.
#   "facility_ids": (K,) int32 array; auxiliary index key.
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


def _compute_stockout_bid_params(inst):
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

    if K > 1:
        min_real = np.min(c[1:, :], axis=0)
        real_max = np.max(c[1:, :], axis=0)
        fallback_gap = float(np.max(np.maximum(0.0, c[0, :] - min_real)))
        real_gap = float(np.max(np.maximum(0.0, real_max - min_real)))
        max_var_gap = max(fallback_gap, real_gap)
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    if not orders:
        return (
            np.zeros((K, I), dtype=np.float32),
            np.zeros((K, I), dtype=np.float32),
            shadow_cap,
        )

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
            if k <= 0:
                continue

            usage0[k, item] += d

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
                var_delta = float(c[alt_k, item, j]) - float(c[k, item, j])
                delta = var_delta + (new_box - old_box)
                if delta < best_delta:
                    best_delta = delta

            saving = max(0.0, best_delta)
            value_sum[k, item] += d * saving
            value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)
    resource_value = np.nan_to_num(resource_value, 0.0)
    resource_value = np.minimum(resource_value, shadow_cap)

    future_rate = (usage0 / T).astype(np.float32)
    future_rate[0, :] = 0.0

    stockout_cost = resource_value.astype(np.float32)
    stockout_cost[0, :] = 0.0

    return stockout_cost, future_rate, shadow_cap


def presolve(inst):
    stockout_cost, future_rate, shadow_cap = _compute_stockout_bid_params(inst)
    K, I = stockout_cost.shape

    data = {
        "stockout_cost": stockout_cost,
        "future_rate": future_rate,
        "shadow_cap": shadow_cap,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="stochastic_stockout_bid_poisson_v1",
        description=(
            "Per-facility-item stochastic stockout bid parameters. The main signal is "
            "stockout_cost: the expected per-unit opportunity cost if future demand for an item "
            "cannot use a real facility. future_rate is the auxiliary expected per-period demand "
            "for that facility-item under the unconstrained cost-minimizing assignment. Dispatch "
            "can use these to form a time- and inventory-aware penalty by multiplying stockout_cost "
            "by the Poisson tail probability that future demand reaches the current stock."
        ),
        form=(
            "Artifact.data has keys: stockout_cost (float32 array shape (K, I)), "
            "future_rate (float32 array shape (K, I)), shadow_cap (float), "
            "item_ids (int32 array shape (I,)), facility_ids (int32 array shape (K,)). "
            "K = inst.n_facilities, I = number of items. stockout_cost[k,i] is nonnegative for real "
            "facilities and zero for facility 0. future_rate[k,i] is the expected number of arriving "
            "orders per period that would use real facility k for item i. A dispatch consumer should "
            "compute a Poisson tail survival probability with mean future_rate[k,i] * remaining_periods "
            "and multiply by stockout_cost[k,i] to obtain the inventory bid penalty."
        ),
        data=data,
    )