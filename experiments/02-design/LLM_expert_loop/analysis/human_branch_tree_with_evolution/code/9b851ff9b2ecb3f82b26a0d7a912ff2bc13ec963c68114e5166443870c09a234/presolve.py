# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# These rates are obtained from stochastic total-demand scenarios. For each scenario the fluid
# allocation problem is solved with slightly reduced nonnegative real-facility capacity, so the
# resulting shadow prices approximate the opportunity cost of consuming one unit of inventory
# rather than the value of an additional unit. The dispatch-side stock-coverage penalty then
# approximates the expected marginal shadow price.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
# "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected
# number of arriving orders per period that should be used as a target for real facility k and item i.
# The target is calibrated so that if current stock is below preferred_rate[k,i]*(T-t), dispatch adds
# an opportunity-cost-like scarcity penalty.}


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
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j)
    return _greedy_assignment(c, b, items, j, lam)


def _compute_scenario_shadow_rates(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    if K <= 1 or I == 0:
        return np.zeros((K, I), dtype=np.float32)

    order_items = [list(inst.order_types[q]) for q in range(Q)]

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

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
    assign0 = {}

    for q in range(Q):
        items = order_items[q]
        if not items:
            continue
        for j in range(J):
            p = float(lam_prob[q, j])
            if p <= 1e-12:
                continue
            box_j = box_sum_by_j[j] if box_sum_by_j is not None else None
            assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_j)
            assign0[(q, j)] = assign

            d = p * T
            for item, k in assign.items():
                usage0[k, item] += d

    probs = np.zeros(1 + Q * J, dtype=np.float64)
    probs[0] = float(inst.lam0)
    for q in range(Q):
        for j in range(J):
            probs[1 + q * J + j] = float(lam_prob[q, j])

    rng = np.random.default_rng(20240701)

    n_scen = 16
    max_iter_scen = 50
    tail_start = 30

    # Reduced effective capacity must be nonnegative.  Using max(S - 0.5, 0)
    # keeps the claimed reduced-capacity fluid allocation feasible for every
    # coordinate, including zero-stock coordinates.
    C = np.maximum(S[1:, :] - 0.5, 0.0)

    lam_sum = np.zeros((K, I), dtype=np.float64)
    T_int = int(inst.T)

    for scen in range(n_scen):
        counts = rng.multinomial(T_int, probs)
        demand = counts[1:].reshape(Q, J).astype(np.float64)

        scenario_orders = []
        for q in range(Q):
            for j in range(J):
                d = demand[q, j]
                if d > 1e-12:
                    scenario_orders.append((q, j, d))

        usage0_scen = np.zeros((K, I), dtype=np.float64)
        for q, j, d in scenario_orders:
            assign = assign0.get((q, j))
            if assign is None:
                continue
            for item, k in assign.items():
                usage0_scen[k, item] += d

        lam = np.zeros((K, I), dtype=np.float64)
        lam[1:, :] = 1e-3 * shadow_cap
        zero_stock = S[1:, :] <= 1e-9

        init_frac = np.where(usage0_scen[1:, :] > C + 1e-9, 0.4, 0.0)
        lam[1:, :] = np.maximum(lam[1:, :], shadow_cap * init_frac)
        lam[1:, :][zero_stock] = shadow_cap

        lam_tail_sum = np.zeros((K, I), dtype=np.float64)
        tail_count = 0

        for it in range(max_iter_scen):
            usage = np.zeros((K, I), dtype=np.float64)

            for q, j, d in scenario_orders:
                box_j = box_sum_by_j[j] if box_sum_by_j is not None else None
                assign = _solve_order_assignment(c, b, order_items[q], j, lam, popcount, box_j)
                for item, k in assign.items():
                    usage[k, item] += d

            violation = usage[1:, :] - C
            rel = np.clip(violation, -1.0, 1.0)
            step = 0.5 / np.sqrt(1.0 + it)

            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, shadow_cap)
            lam[1:, :][zero_stock] = shadow_cap

            if it >= tail_start:
                lam_tail_sum += lam
                tail_count += 1

        if tail_count > 0:
            lam_sum += lam_tail_sum / tail_count

    lam_avg = lam_sum / n_scen

    preferred_total = np.zeros((K, I), dtype=np.float64)
    S_real = S[1:, :]
    lam_real = lam_avg[1:, :]

    frac = np.clip(lam_real / shadow_cap, 0.0, 0.999999)
    target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)

    max_target = np.maximum(
        S_real + 100.0 * np.maximum(usage0[1:, :], S_real),
        S_real + 1.0,
    )
    target_from_lam = np.minimum(target_from_lam, max_target)

    use_scarcity = (S_real > 1e-9) & (lam_real > 1e-8)
    chosen = np.where(use_scarcity, np.maximum(target_from_lam, S_real), 0.0)
    chosen = np.where(S_real <= 1e-9, 0.0, chosen)

    preferred_total[1:, :] = chosen
    preferred_total[0, :] = 0.0

    return (preferred_total / T).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate = _compute_scenario_shadow_rates(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="stochastic_shadow_price_rates",
        description=(
            "Capacity-aware expected per-period target rates by facility and item. Rates are "
            "computed by solving a fluid allocation problem on sampled total-demand scenarios, "
            "using slightly reduced nonnegative real-facility capacity so the shadow prices "
            "approximate the opportunity cost of consuming one unit. This captures stochastic "
            "tail risk better than a single expected-demand fluid solution."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number "
            "of incoming orders per period that should be used as the target for real facility k "
            "and item i. Facility 0 is always zero; real-facility rates are calibrated against "
            "current stock and stochastic shadow prices."
        ),
        data=data,
    )