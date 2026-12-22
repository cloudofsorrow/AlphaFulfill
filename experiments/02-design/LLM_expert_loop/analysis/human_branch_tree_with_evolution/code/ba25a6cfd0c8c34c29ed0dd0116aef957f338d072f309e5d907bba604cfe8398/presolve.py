# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# Prices come from an additive projected-subgradient Lagrangian relaxation. For K<=12 the
# order-assignment oracle is exact subset DP. For K>12 all orders are solved by a fast
# greedy/local-search oracle; the Lagrangian lower bound for price retention then uses a valid
# one-box-charge valid lower bound, never an exactness claim for the greedy oracle.
# The presolve keeps the full shadow-price vector with the best valid Lagrangian lower bound,
# then converts expected prices into target-rate signals that a dispatch-side stock-coverage
# penalty can consume.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities
# and I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array.
# preferred_rate[k,i] is the expected number of arriving orders per period that should be used
# as a target for real facility k and item i. Facility 0 is always zero.}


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
            val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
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
            val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = best_k
    return assign


def _greedy_assignment(c, b, items, j, lam):
    K = c.shape[0]
    n = len(items)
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

    assign = [0] * n
    used = {0}
    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        return sum(box[k] for k in set(a)) + sum(
            item_cost[a[idx]][idx] for idx in range(n)
        )

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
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

        used_facs = set(assign)
        for old_k in used_facs:
            indices = [idx for idx in range(n) if assign[idx] == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for idx in indices:
                    new_assign[idx] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(n)}


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j]), True

    return _greedy_assignment(c, b, items, j, lam), False


def _solve_lp(orders, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
              warm=None, max_iter=200, tail_avg=50, item_demand_mask=None):
    lam = np.zeros((K, I), dtype=np.float64)

    if warm is not None:
        lam = warm.copy()
    else:
        if K > 1:
            lam[1:, :] = 0.0

    lam[0, :] = 0.0

    if K > 1:
        if item_demand_mask is not None:
            update_mask = np.broadcast_to(item_demand_mask.reshape(1, I), (K - 1, I)).copy()
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
        else:
            update_mask = np.ones((K - 1, I), dtype=bool)

        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
        lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
    else:
        update_mask = None

    avg_usage = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg
    if tail_start < 0:
        tail_start = 0
        tail_avg = max_iter

    best_lam = lam.copy()
    best_bound = -np.inf

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)
        bound = 0.0

        for items, j, d in orders:
            assign, exact = _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j)

            if exact:
                order_bound = 0.0
                used = set()
                for item in items:
                    k = assign[item]
                    order_bound += float(c[k, item, j])
                    if k > 0:
                        order_bound += float(lam[k, item])
                    used.add(k)
                    usage[k, item] += d
                for k in used:
                    order_bound += float(b[k, j])
            else:
                for item in items:
                    k = assign[item]
                    usage[k, item] += d

                min_v = []
                for item in items:
                    min_v.append(min(
                        float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                        for k in range(K)
                    ))

                order_bound = sum(min_v)
                for idx, item in enumerate(items):
                    cand = min(
                        float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0) + float(b[k, j])
                        for k in range(K)
                    )
                    cand += sum(min_v) - min_v[idx]
                    if cand > order_bound:
                        order_bound = cand

            bound += d * order_bound

        bound -= float(np.sum(lam[1:, :] * S[1:, :]))

        if bound > best_bound:
            best_bound = bound
            best_lam = lam.copy()

        if it >= tail_start:
            avg_usage += usage

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.0, 1.0)
            eta = 0.2 * shadow_cap / (1.0 + 0.05 * it)
            lam[1:, :] = np.clip(lam[1:, :] + eta * rel, 0.0, shadow_cap)

            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)

    if tail_avg > 0:
        avg_usage /= tail_avg

    return avg_usage, best_lam


def _compute_target_rates(inst):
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

    item_demand_mask0 = np.zeros(I, dtype=bool)
    for items, j, d in orders:
        for item in items:
            item_demand_mask0[item] = True

    usage_expected, lam_expected = _solve_lp(
        orders, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
        warm=None, max_iter=200, tail_avg=50, item_demand_mask=item_demand_mask0
    )

    rng = np.random.default_rng(20250701)
    probs = np.concatenate(([float(inst.lam0)], lam_prob.ravel())).astype(np.float64)
    probs = np.clip(probs, 0.0, None)
    probs = probs / np.sum(probs)

    total_lam = np.zeros((K, I), dtype=np.float64)
    total_usage = np.zeros((K, I), dtype=np.float64)
    valid = 0
    warm = lam_expected.copy()

    for _ in range(30):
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

        usage_m, lam_m = _solve_lp(
            orders_m, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
            warm=warm, max_iter=40, tail_avg=15, item_demand_mask=item_demand_mask_m
        )

        total_lam += lam_m
        total_usage += usage_m
        valid += 1
        warm = 0.5 * lam_expected + 0.5 * (total_lam / valid)

    if valid:
        lam_saa = total_lam / valid
        usage_saa = total_usage / valid
    else:
        lam_saa = np.zeros_like(lam_expected)
        usage_saa = np.zeros_like(usage_expected)

    usage_base = 0.5 * usage_expected + 0.5 * usage_saa
    preferred_total = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        S_real = S[1:, :]
        lam_avg = lam_saa[1:, :]

        base = np.minimum(usage_base[1:, :], S_real)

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

    preferred_rate = _compute_target_rates(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="additive_subgradient_target_rate",
        description=(
            "Capacity-aware expected per-period target rates by facility and item. Prices are "
            "obtained from an additive projected-subgradient Lagrangian fluid relaxation. "
            "For K<=12 the order-assignment oracle is exact subset DP; for K>12 a greedy/"
            "local-search oracle supplies the subgradient direction. Sampled demand scenarios "
            "capture stochastic shortage risk, and the dispatch-side coverage penalty "
            "approximates the marginal value of real facility-item stock."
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