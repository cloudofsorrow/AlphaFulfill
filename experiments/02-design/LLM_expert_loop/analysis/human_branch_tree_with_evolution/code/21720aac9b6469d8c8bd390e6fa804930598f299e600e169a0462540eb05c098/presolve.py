# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are produced by a projected-subgradient / Adam Lagrangian relaxation of the fluid
# expected-demand problem, followed by a sample-average approximation over stochastic demand
# scenarios. The retained rate is the main decision signal for online order-level assignment.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities
# and I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array.
# preferred_rate[k,i] is the expected number of arriving orders per period that should be used as
# a target for real facility k and item i. Facility 0 is always zero.}


def _exact_assignment(c, items, j, lam, popcount, box_sum):
    K = c.shape[0]
    n = len(items)
    limit = len(box_sum)

    item_costs = []
    for item in items:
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
        assign[item] = best_k
    return assign


def _greedy_assignment(c, b, items, j, lam):
    K = c.shape[0]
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


def _solve_lp(orders, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
              warm=None, max_iter=250, tail_avg=100, item_demand_mask=None,
              lr_scale=1.0):
    lam = np.zeros((K, I), dtype=np.float64)

    if warm is not None:
        lam = warm.copy()
    else:
        lam[1:, :] = 0.0

    lam[0, :] = 0.0

    update_mask = None
    zero_stock = None

    if K > 1:
        if item_demand_mask is not None:
            update_mask = np.broadcast_to(item_demand_mask.reshape(1, I), (K - 1, I)).copy()
        else:
            update_mask = np.ones((K - 1, I), dtype=bool)

        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
        lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)

        m = np.zeros((K - 1, I), dtype=np.float64)
        v = np.zeros((K - 1, I), dtype=np.float64)
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        lr = 0.05 * shadow_cap * lr_scale

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg
    if tail_start < 0:
        tail_start = 0
        tail_avg = max_iter

    best_lam = lam.copy()
    best_score = -np.inf

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)
        score = 0.0

        for items, j, d in orders:
            assign = _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j)

            used = set()
            order_cost = 0.0
            for item in items:
                k = assign[item]
                order_cost += float(c[k, item, j])
                if k > 0:
                    order_cost += float(lam[k, item])
                used.add(k)
                usage[k, item] += d

            for k in used:
                order_cost += float(b[k, j])

            score += d * order_cost

        score -= float(np.sum(lam[1:, :] * S[1:, :]))

        if score > best_score:
            best_score = score
            best_lam = lam.copy()

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

        if K > 1:
            grad = usage[1:, :] - S[1:, :]
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad * grad
            mhat = m / (1.0 - beta1 ** (it + 1))
            vhat = v / (1.0 - beta2 ** (it + 1))
            step = lr * mhat / (np.sqrt(vhat) + eps)

            lam[1:, :] = np.clip(lam[1:, :] + step, 0.0, shadow_cap)
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])

    if tail_avg > 0:
        avg_usage /= tail_avg
        avg_lam /= tail_avg

    return avg_usage, avg_lam, best_lam


def _compute_fluid_preferred_rate(inst, n_scenarios=None):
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

    if T_int <= 0:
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

    item_demand_mask0 = np.zeros(I, dtype=bool)
    for items, j, d in orders:
        for item in items:
            item_demand_mask0[item] = True

    usage_expected, lam_expected, _ = _solve_lp(
        orders, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
        warm=None, max_iter=250, tail_avg=100,
        item_demand_mask=item_demand_mask0, lr_scale=1.0
    )

    if n_scenarios is None:
        n_scenarios = int(np.clip(1200 // max(1, len(orders)), 25, 45))

    rng = np.random.default_rng(20250701)
    probs = np.concatenate(([float(inst.lam0)], lam_prob.ravel())).astype(np.float64)
    probs = np.clip(probs, 0.0, None)
    probs = probs / np.sum(probs)

    total_usage = np.zeros((K, I), dtype=np.float64)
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

        usage_m, lam_m, _ = _solve_lp(
            orders_m, S, c, b, K, I, popcount, box_sum_by_j, shadow_cap,
            warm=warm, max_iter=50, tail_avg=25,
            item_demand_mask=item_demand_mask_m, lr_scale=0.6
        )

        total_usage += usage_m
        total_lam += lam_m
        valid += 1
        warm = 0.5 * lam_expected + 0.5 * (total_lam / valid)

    if valid > 0:
        usage_saa = total_usage / valid
        lam_saa = total_lam / valid
    else:
        usage_saa = usage_expected
        lam_saa = lam_expected

    preferred_total = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        S_real = S[1:, :]
        base = 0.5 * usage_expected[1:, :] + 0.5 * usage_saa[1:, :]
        lam_avg = 0.5 * lam_expected[1:, :] + 0.5 * lam_saa[1:, :]

        frac = np.clip(lam_avg / shadow_cap, 0.0, 0.999999)
        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)

        use_scarcity = (S_real > 1e-9) & (lam_avg > 1e-6)
        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    return (preferred_total / max(T, 1.0)).astype(np.float32)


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
        id="adam_saa_fluid_target_rate",
        description=(
            "Capacity-aware expected per-period target rates by real facility and item. "
            "The rates are obtained from a projected Adam Lagrangian relaxation of the fluid "
            "expected-demand problem, refined by sample-average approximation over multinomial "
            "stochastic demand scenarios. The rates are selected to guide online order-level "
            "assignment: dispatch-side scarcity penalties compare current inventory to the "
            "remaining target implied by preferred_rate * remaining_periods."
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