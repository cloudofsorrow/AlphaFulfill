# PRESOLVE_PURPOSE: Provide per-unit inventory protection values (fluid shadow prices) and
# separate per-period Bernoulli demand probabilities for real facility/item combinations.
# This removes the ambiguity of earlier target-rate artifacts: protection values are in cost
# units (not probabilities) and may exceed one, while demand probabilities are true [0,1]
# probabilities used only for Binomial tail calculations on the dispatch side.
# ARTIFACT_DATA_SCHEMA: {
#   "protection_value": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items,
#       protection_value[k,i] is the per-unit expected cost of consuming one unit of inventory
#       at real facility k for item i. Facility 0 is zero.
#   "demand_prob": (K, I) float32 numpy array, the estimated per-period Bernoulli probability
#       that a future order will need item i from facility k under the fluid-informed policy.
#       Bounded in [0,1]. Facility 0 is zero.
#   "item_ids": (I,) int32 auxiliary index key,
#   "facility_ids": (K,) int32 auxiliary index key.
# }


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    K = c.shape[0]
    n = len(items)
    if n == 0:
        return {}

    # Exact subset DP for small facility counts.
    if popcount is not None and box_sum_by_j is not None:
        limit = len(popcount)
        item_mins = []
        for idx, item in enumerate(items):
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                prev_val = arr[prev]
                arr[mask] = val if val < prev_val else prev_val
            item_mins.append(arr)

        best_mask = 0
        best_cost = float("inf")

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue
            total = float(box_sum_by_j[mask])
            if total >= best_cost:
                continue
            feasible = True
            for arr in item_mins:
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
            best_val = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                    best_val = val
                    best_k = k
                m -= lsb
            assign[item] = best_k
        return assign

    # Larger K: greedy with local search, still order-level box-fee aware.
    box = [float(b[k, j]) for k in range(K)]
    item_cost = []
    for k in range(K):
        row = []
        lam_k = lam[k] if k > 0 else None
        for item in items:
            val = float(c[k, item, j])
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


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K, I = S.shape[0], S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = float(lam_prob[q, j]) * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders:
        data = {
            "protection_value": np.zeros((K, I), dtype=np.float32),
            "demand_prob": np.zeros((K, I), dtype=np.float32),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="g013_bid_prob_zero_demand",
            description="No expected demand. All protection values and demand probabilities are zero.",
            form="protection_value (K,I) float32, demand_prob (K,I) float32, item_ids (I,) int32, facility_ids (K,) int32",
            data=data,
        )

    popcount = None
    box_sum_by_j = None
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sum_by_j = []
        for jj in range(J):
            box = [float(b[k, jj]) for k in range(K)]
            bs = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                bs[mask] = bs[mask ^ lsb] + box[k]
            box_sum_by_j.append(bs)

    # Unconstrained first-choice demand and marginal cost-saving value per facility/item.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    prob_usage = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        p_order = d / T
        assign = _solve_order_assignment(
            c, b, items, j, lam_zero, popcount,
            box_sum_by_j[j] if box_sum_by_j is not None else None
        )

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

            # Marginal saving if this item cannot use facility k.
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

            saving = max(0.0, float(best_increment)) if np.isfinite(best_increment) else 0.0
            value_sum[k, item] += d * saving
            value_weight[k, item] += d

    base_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=base_value, where=value_weight > 1e-12)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    base_value = np.clip(base_value, 0.0, shadow_cap)

    # Fluid Lagrangian shadow-price iteration.
    max_iter = 400
    tail_avg = 100
    tail_start = max_iter - tail_avg

    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        S_real = S[1:, :]
        usage0_real = usage0[1:, :]

        # A cheap, demand-scarcity-aware initialization; no stochastic tail is baked in.
        excess_ratio = np.clip(
            (usage0_real - S_real) / np.maximum(usage0_real, 1.0),
            0.0,
            1.0,
        )
        lam0 = base_value[1:, :] * excess_ratio
        lam0 = np.clip(lam0, 1e-4 * shadow_cap, shadow_cap)
        lam0[S_real <= 1e-9] = shadow_cap
        lam[1:, :] = lam0

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for items, j, d in orders:
            assign = _solve_order_assignment(
                c, b, items, j, lam, popcount,
                box_sum_by_j[j] if box_sum_by_j is not None else None
            )
            for item, kk in assign.items():
                usage[kk, item] += d

        if K > 1:
            S_real = S[1:, :]
            violation = usage[1:, :] - S_real
            scale = np.maximum(S_real, 1.0)
            rel = np.clip(violation / scale, -1.5, 1.5)
            step = 0.7 / np.sqrt(1.0 + it)

            new_lam = lam[1:, :] * np.exp(step * rel)
            new_lam = np.clip(new_lam, 1e-6, shadow_cap)
            new_lam[S_real <= 1e-9] = shadow_cap
            lam[1:, :] = new_lam

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

    avg_usage /= tail_avg
    avg_lam /= tail_avg

    protection_value = np.zeros((K, I), dtype=np.float64)
    demand_prob = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        protection_value[1:, :] = np.maximum(base_value[1:, :], avg_lam[1:, :])
        protection_value[1:, :] = np.clip(protection_value[1:, :], 0.0, shadow_cap)
        protection_value[1:, :][S[1:, :] <= 1e-9] = shadow_cap

        demand_fluid = avg_usage / T
        demand_prob[1:, :] = np.clip(
            np.maximum(prob_usage[1:, :], demand_fluid[1:, :]),
            0.0,
            1.0,
        )

    protection_value[0, :] = 0.0
    demand_prob[0, :] = 0.0

    data = {
        "protection_value": protection_value.astype(np.float32),
        "demand_prob": demand_prob.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="g013_shadow_price_demand_prob_v1",
        description=(
            "Per-unit inventory protection values (fluid Lagrangian shadow prices) for real "
            "facility/item inventory units. A separate per-period Bernoulli demand probability "
            "array allows the dispatcher to scale protection values by remaining-future-demand "
            "tail risk without treating cost-scale shadow prices as probabilities."
        ),
        form=(
            "Artifact.data keys: protection_value (float32 shape (K,I)), demand_prob (float32 "
            "shape (K,I)), item_ids (int32 shape (I,)), facility_ids (int32 shape (K,)). "
            "protection_value[k,i] is in cost units and may exceed one. demand_prob[k,i] is a "
            "true per-period Bernoulli probability in [0,1]. Facility 0 entries are zero."
        ),
        data=data,
    )