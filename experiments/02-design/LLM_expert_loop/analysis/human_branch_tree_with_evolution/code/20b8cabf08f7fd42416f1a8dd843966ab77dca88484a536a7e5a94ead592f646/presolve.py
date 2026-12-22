# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# These rates are derived from a stochastic Lagrangian shadow-price estimate. The assignment
# subproblem is minimized exactly for all facility counts: small K uses facility-subset
# enumeration, while large K uses an exact set-partition DP over the current order's items.
# This keeps the Lagrangian objective used for shadow-price selection a valid minimization.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities
# and I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array.
# preferred_rate[k,i] is the expected number of arriving orders per period that should be used as
# the target for real facility k and item i. Facility 0 is always zero.}


def _exact_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    K = c.shape[0]
    n = len(items)

    if n == 0:
        return {}

    # Facility-subset exact enumeration for small K.
    if popcount is not None and box_sum_by_j is not None and K <= 12:
        limit = 1 << K
        box_sum = box_sum_by_j[j]

        item_costs = []
        for item in items:
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                prev = arr[mask ^ lsb]
                arr[mask] = val if val < prev else prev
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
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
                m ^= lsb
            assign[item] = int(best_k)
        return assign

    # Exact set-partition DP over items for large K.
    size = 1 << n
    INF = float("inf")

    G = np.full(size, INF, dtype=np.float64)
    best_fac = np.zeros(size, dtype=np.int64)

    for k in range(K):
        box = float(b[k, j])
        costs = [
            float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
            for item in items
        ]
        sums = np.zeros(size, dtype=np.float64)

        for mask in range(1, size):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            sums[mask] = sums[mask ^ lsb] + costs[idx]

            val = box + sums[mask]
            if val < G[mask] - 1e-12 or (val <= G[mask] + 1e-12 and k > 0 and best_fac[mask] == 0):
                G[mask] = val
                best_fac[mask] = k

    dp = np.full(size, INF, dtype=np.float64)
    best_sub = np.zeros(size, dtype=np.int64)
    dp[0] = 0.0

    for mask in range(1, size):
        sub = mask
        best_val = INF
        best_s = 0

        while sub:
            g = G[sub]
            if g < INF:
                candidate = g + dp[mask ^ sub]
                if candidate < best_val - 1e-12:
                    best_val = candidate
                    best_s = sub
                elif candidate <= best_val + 1e-12:
                    # Tie-break toward the largest available submask.
                    if sub == mask:
                        best_val = candidate
                        best_s = sub
            sub = (sub - 1) & mask

        dp[mask] = best_val
        best_sub[mask] = best_s

    assign = {item: 0 for item in items}
    mask = (1 << n) - 1

    while mask:
        sub = int(best_sub[mask])
        if sub == 0:
            m = mask
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                assign[items[idx]] = 0
                m ^= lsb
            break

        k = int(best_fac[sub])
        m = sub
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            assign[items[idx]] = k
            m ^= lsb

        mask ^= sub

    return assign


def _solve_lp(orders, S, c, b, K, I, shadow_cap, popcount, box_sum_by_j,
              warm=None, max_iter=200, item_demand_mask=None):
    lam = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        if warm is not None:
            lam = warm.copy()
        else:
            lam[1:, :] = 1e-4 * shadow_cap
            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(zero_stock, shadow_cap, lam[1:, :])

        if item_demand_mask is not None:
            update_mask = np.broadcast_to(item_demand_mask.reshape(1, I), (K - 1, I)).copy()
        else:
            update_mask = np.ones((K - 1, I), dtype=bool)

        lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
    else:
        update_mask = None

    best_bound = -np.inf
    best_lam = lam.copy()
    best_usage = np.zeros((K, I), dtype=np.float64)

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)
        bound_obj = 0.0

        for items, j, d in orders:
            assign = _exact_assignment(c, b, items, j, lam, popcount, box_sum_by_j)
            used = set()
            order_cost = 0.0

            for item, k in assign.items():
                usage[k, item] += d
                order_cost += float(c[k, item, j])
                if k > 0:
                    order_cost += float(lam[k, item])
                used.add(k)

            for k in used:
                order_cost += float(b[k, j])

            bound_obj += d * order_cost

        if K > 1:
            bound_obj -= float(np.sum(lam[1:, :] * S[1:, :]))

        if bound_obj > best_bound:
            best_bound = bound_obj
            best_lam = lam.copy()
            best_usage = usage.copy()

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.0, 1.0)
            eta = 0.2 * shadow_cap / (1.0 + 0.05 * it)

            lam[1:, :] = np.clip(lam[1:, :] + eta * rel, 0.0, shadow_cap)

            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)

    # Evaluate the final lambda after the last projected update.
    final_usage = np.zeros((K, I), dtype=np.float64)
    bound_final = 0.0

    for items, j, d in orders:
        assign = _exact_assignment(c, b, items, j, lam, popcount, box_sum_by_j)
        used = set()
        order_cost = 0.0

        for item, k in assign.items():
            final_usage[k, item] += d
            order_cost += float(c[k, item, j])
            if k > 0:
                order_cost += float(lam[k, item])
            used.add(k)

        for k in used:
            order_cost += float(b[k, j])

        bound_final += d * order_cost

    if K > 1:
        bound_final -= float(np.sum(lam[1:, :] * S[1:, :]))

    if bound_final > best_bound:
        best_bound = bound_final
        best_lam = lam.copy()
        best_usage = final_usage.copy()

    return best_usage, best_lam


def _compute_preferred_rate(inst, n_scenarios=30):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)
    T_int = int(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = lam_prob[q, j] * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders or K <= 1:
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

    item_demand_mask0 = np.zeros(I, dtype=bool)
    for items, j, d in orders:
        for item in items:
            item_demand_mask0[item] = True

    usage_expected, lam_expected = _solve_lp(
        orders, S, c, b, K, I, shadow_cap, popcount, box_sum_by_j,
        warm=None, max_iter=200, item_demand_mask=item_demand_mask0
    )

    rng = np.random.default_rng(20250701)
    probs = np.concatenate(([float(inst.lam0)], lam_prob.ravel())).astype(np.float64)
    probs = np.clip(probs, 0.0, None)
    probs_sum = float(probs.sum())
    if probs_sum > 1e-12:
        probs = probs / probs_sum
    else:
        probs[:] = 1.0 / len(probs)

    total_lam = np.zeros((K, I), dtype=np.float64)
    valid = 0
    warm = lam_expected.copy()

    for _ in range(n_scenarios):
        counts = rng.multinomial(T_int, probs)

        orders_m = []
        for q in range(Q):
            items = list(inst.order_types[q])
            if not items:
                continue
            for j in range(J):
                cnt = counts[1 + q * J + j]
                if cnt > 0:
                    orders_m.append((items, j, float(cnt)))

        if not orders_m:
            valid += 1
            continue

        item_demand_mask_m = np.zeros(I, dtype=bool)
        for items, j, d in orders_m:
            for item in items:
                item_demand_mask_m[item] = True

        _, lam_m = _solve_lp(
            orders_m, S, c, b, K, I, shadow_cap, popcount, box_sum_by_j,
            warm=warm, max_iter=40, item_demand_mask=item_demand_mask_m
        )

        total_lam += lam_m
        valid += 1
        warm = 0.5 * lam_expected + 0.5 * (total_lam / valid)

    lam_saa = total_lam / valid if valid else lam_expected.copy()

    preferred_total = usage_expected.copy()

    if K > 1:
        S_real = S[1:, :]
        lam_avg = lam_saa[1:, :]
        base = usage_expected[1:, :]

        frac = np.clip(lam_avg / shadow_cap, 0.0, 0.999999)
        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)

        use_scarcity = (S_real > 1e-9) & (lam_avg > 1e-6)
        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    return (preferred_total / T).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate = _compute_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="projected_subgradient_shadow_rate_v2",
        description=(
            "Capacity-aware expected per-period target rates by facility and item. Rates are "
            "computed from a stochastic-sampling Lagrangian fluid relaxation. The multiplier "
            "iteration uses projected additive subgradient updates and retains the price vector "
            "with the best Lagrangian objective; every assignment minimization is exact, with "
            "facility-subset enumeration for small K and an exact set-partition item DP for "
            "large K. Multiple demand scenarios are warm-started from the deterministic "
            "bound-best price vector, and the average marginal stock value is converted into a "
            "target-rate signal."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number "
            "of incoming orders per period that should be used as the target for real facility k "
            "and item i. Facility 0 is always zero."
        ),
        data=data,
    )