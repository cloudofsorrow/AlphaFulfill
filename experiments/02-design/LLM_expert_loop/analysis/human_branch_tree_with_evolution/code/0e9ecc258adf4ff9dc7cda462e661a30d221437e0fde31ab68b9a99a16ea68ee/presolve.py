# PRESOLVE_PURPOSE: Provide an estimated marginal cost per unit of expected remaining demand
# for each real facility-item pair. The values are computed with a stochastic Lagrangian
# relaxation over sampled demand scenarios, using an assignment oracle that is exact for
# small K and a local-search heuristic for large K. The result is a compact bid-price table
# that an online dispatcher can multiply by the item's remaining expected demand.
# ARTIFACT_DATA_SCHEMA:
#   data["bid_per_demand"] : float32 array shape (K, I), K=inst.n_facilities, I=number of items
#       bid_per_demand[k, i] is the estimated marginal cost per unit of expected remaining
#       demand for real facility k and item i. Facility 0 entries are always zero.
#   data["item_ids"]      : int32 array shape (I,)
#   data["facility_ids"]  : int32 array shape (K,)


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
        for item in items:
            val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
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

    while improved and passes < 6:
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


def _assignment_oracle(c, b, items, j, lam, popcount, box_sum_by_j):
    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j])
    return _greedy_assignment(c, b, items, j, lam)


def _lagrangian_prices(inst):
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
        fallback = c[0]
        real_min = np.min(c[1:], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, fallback - real_min)))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    item_demand_mask0 = np.zeros(I, dtype=bool)
    for items, j, d in orders:
        for item in items:
            item_demand_mask0[item] = True

    def solve_lp(orders_arg, warm, max_iter, tail_avg, item_mask):
        lam = np.zeros((K, I), dtype=np.float64)
        if warm is not None:
            lam = warm.copy()

        if K > 1:
            update_mask = np.broadcast_to(item_mask.reshape(1, I), (K - 1, I)).copy()
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
        else:
            update_mask = None

        tail_sum = np.zeros((K, I), dtype=np.float64)
        tail_count = 0
        tail_start = max(0, max_iter - tail_avg)

        for it in range(max_iter):
            usage = np.zeros((K, I), dtype=np.float64)

            for items, j, d in orders_arg:
                assign = _assignment_oracle(c, b, items, j, lam, popcount, box_sum_by_j)
                for item, k in assign.items():
                    usage[k, item] += d

            if K > 1:
                violation = usage[1:, :] - S[1:, :]
                scale = np.maximum(S[1:, :], 1.0)
                rel = np.clip(violation / scale, -1.0, 1.0)
                eta = 0.35 * shadow_cap / (1.0 + 0.04 * it)
                new_lam = lam[1:, :] + eta * rel
                lam[1:, :] = np.clip(new_lam, 0.0, shadow_cap)

                zero_stock = S[1:, :] <= 1e-9
                lam[1:, :] = np.where(zero_stock, shadow_cap, lam[1:, :])
                if update_mask is not None:
                    lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)

            if it >= tail_start:
                tail_sum += lam.copy()
                tail_count += 1

        if tail_count == 0:
            return lam, lam
        return tail_sum / tail_count, lam

    lam_det_avg, _ = solve_lp(
        orders,
        warm=None,
        max_iter=250,
        tail_avg=80,
        item_mask=item_demand_mask0,
    )

    rng = np.random.default_rng(20250701)
    probs = np.concatenate(([float(inst.lam0)], lam_prob.ravel())).astype(np.float64)
    probs = np.clip(probs, 0.0, None)
    psum = np.sum(probs)
    if psum <= 0:
        probs = probs / 1.0
    else:
        probs = probs / psum

    n_scenarios = 30
    total_lam = np.zeros((K, I), dtype=np.float64)
    valid = 0
    warm = lam_det_avg.copy()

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

        item_mask_m = np.zeros(I, dtype=bool)
        for items, j, d in orders_m:
            for item in items:
                item_mask_m[item] = True

        lam_m_avg, _ = solve_lp(
            orders_m,
            warm=warm,
            max_iter=30,
            tail_avg=12,
            item_mask=item_mask_m,
        )

        total_lam += lam_m_avg
        valid += 1
        warm = 0.5 * lam_det_avg + 0.5 * (total_lam / valid)

    lam_saa = total_lam / valid if valid else lam_det_avg

    D_item = np.zeros(I, dtype=np.float64)
    for items, j, d in orders:
        for item in items:
            D_item[item] += d

    bid = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for i in range(I):
            denom = D_item[i]
            if denom > 1e-12:
                bid[1:, i] = np.clip(lam_saa[1:, i] / denom, 0.0, shadow_cap)
            else:
                bid[1:, i] = 0.0

    bid[0, :] = 0.0
    return bid.astype(np.float32)


def presolve(inst):
    bid_per_demand = _lagrangian_prices(inst)
    K, I = bid_per_demand.shape

    data = {
        "bid_per_demand": bid_per_demand.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="stochastic_lagrangian_bid_per_demand",
        description=(
            "Estimated marginal cost per unit of expected remaining demand for each real "
            "facility-item pair. Computed from a stochastic Lagrangian relaxation over sampled "
            "demand scenarios; for small K the assignment oracle is exact, for larger K it is "
            "a local-search heuristic. Dispatch can add bid_per_demand[k,i] times the item's "
            "remaining expected demand to the cost of using a real unit."
        ),
        form=(
            "Artifact.data has keys: bid_per_demand float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items; item_ids int32 array shape (I,); "
            "facility_ids int32 array shape (K,). bid_per_demand[k,i] is the cost per unit "
            "of expected remaining demand for real facility k and item i. Facility 0 entries "
            "are always zero."
        ),
        data=data,
    )