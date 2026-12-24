# PRESOLVE_PURPOSE: Provide a per-facility/item target-rate and a per-facility/item value cap.
# The target-rate and cap encode a linear bid-price curve for online rationing:
# penalty = cap * max(0, 1 - S[k,i] / (rate[k,i] * rem)). The cap is the marginal value of
# one unit when scarce; the rate sets the initial scarcity penalty from fluid and stochastic
# safety-stock logic.
# ARTIFACT_DATA_SCHEMA: {"target_rate": (K, I) float32 numpy array; "value_cap": (K, I) float32 numpy array;
# "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. K=inst.n_facilities,
# I=number of items. target_rate[k,i] is expected arrivals per period used to scale remaining
# expected target usage; value_cap[k,i] is the maximum per-unit scarcity penalty for real facility k
# and item i. Facility 0 entries are zero.}


def _poisson_survival(mean, stock):
    if mean <= 1e-12:
        return 0.0
    stock = float(stock)
    if stock <= 0.0:
        return 1.0

    std = np.sqrt(mean)
    if stock > mean + 12.0 * std + 20.0:
        return 0.0

    if mean > 200.0:
        z = (stock - 0.5 - mean) / std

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

        return max(0.0, min(1.0, 1.0 - normal_cdf(z)))

    limit = int(np.floor(stock - 1.0))
    if limit < 0:
        return 1.0

    log_pmf = -mean
    pmf = np.exp(log_pmf)
    cdf = pmf
    for x in range(1, limit + 1):
        log_pmf += np.log(mean / x)
        pmf = np.exp(log_pmf)
        cdf += pmf
        if cdf > 1.0 - 1e-15:
            break
    return max(0.0, min(1.0, 1.0 - cdf))


def _exact_assignment(c, items, j, lam, popcount, box_sum):
    K = c.shape[0]
    limit = 1 << K

    item_costs = []
    for item in items:
        arr = [0.0] * K
        for k in range(K):
            val = float(c[k, item, j])
            if k > 0:
                val += float(lam[k, item])
            arr[k] = val
        item_costs.append(arr)

    best_for_item = []
    for arr in item_costs:
        bfi = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = arr[k]
            if bfi[prev] < val:
                val = bfi[prev]
            bfi[mask] = val
        best_for_item.append(bfi)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > len(items):
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue
        feasible = True
        for bfi in best_for_item:
            total += bfi[mask]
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
        arr = item_costs[idx]
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = arr[k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(c, b, items, j, lam):
    K = c.shape[0]
    item_costs = []
    for item in items:
        arr = [0.0] * K
        for k in range(K):
            val = float(c[k, item, j])
            if k > 0:
                val += float(lam[k, item])
            arr[k] = val
        item_costs.append(arr)

    box = [float(b[k, j]) for k in range(K)]

    assign = {}
    used = set()
    for idx, item in enumerate(items):
        arr = item_costs[idx]
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = arr[k] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += item_costs[idx][a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old_k = assign[item]
            for k in range(K):
                if k == old_k:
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
    if c.shape[0] <= 12 and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j])
    return _greedy_assignment(c, b, items, j, lam)


def _eval_cost(assign, items, j, c, b):
    used = set(assign.values())
    total = sum(float(b[k, j]) for k in used)
    for item in items:
        k = assign[item]
        total += float(c[k, item, j])
    return total


def presolve(inst):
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

    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    imm_value_sum = np.zeros((K, I), dtype=np.float64)
    imm_weight = np.zeros((K, I), dtype=np.float64)

    # Unconstrained assignments and immediate marginal values.
    for items, j, d in orders:
        base_assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)
        base_cost = _eval_cost(base_assign, items, j, c, b)

        for item, k in base_assign.items():
            if k <= 0:
                continue
            usage0[k, item] += d
            lam_cons = lam_zero.copy()
            lam_cons[k, item] = 1e100
            cons_assign = _solve_order_assignment(c, b, items, j, lam_cons, popcount, box_sum_by_j)
            cons_cost = _eval_cost(cons_assign, items, j, c, b)
            diff = cons_cost - base_cost
            if diff < 0.0:
                diff = 0.0
            imm_value_sum[k, item] += d * diff
            imm_weight[k, item] += d

    imm_value = np.zeros((K, I), dtype=np.float64)
    np.divide(imm_value_sum, imm_weight, out=imm_value, where=imm_weight > 1e-12)

    # Poisson safety-stock bid prices.
    lam_stoch = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                val = imm_value[k, i]
                mean = usage0[k, i]
                stock = S[k, i]
                if val > 1e-12 and mean > 1e-12 and stock > 1e-9:
                    p = _poisson_survival(mean, stock)
                    if p > 1e-12:
                        lam_stoch[k, i] = min(val * p, shadow_cap)

    # Fluid Lagrangian shadow-price iteration.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        zero_stock = S[1:, :] <= 1e-9
        lam[1:, :][zero_stock] = shadow_cap

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    max_iter = 240
    tail_avg = 60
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
    lam_fluid = avg_lam

    # Convert dual/stochastic signals into a per-item linear bid-price curve.
    target_rate = np.zeros((K, I), dtype=np.float64)
    value_cap = np.zeros((K, I), dtype=np.float64)

    for k in range(1, K):
        for i in range(I):
            cap = max(imm_value[k, i], lam_fluid[k, i])
            if cap <= 1e-8:
                continue

            p0 = max(lam_fluid[k, i], lam_stoch[k, i])
            p0 = min(p0, cap)
            frac = min(p0 / cap, 0.999999)

            stock = S[k, i]
            if stock <= 1e-9:
                continue

            target = stock / max(1.0 - frac, 1e-6)
            if avg_usage[k, i] > target:
                target = avg_usage[k, i]

            value_cap[k, i] = cap
            target_rate[k, i] = target / T

    data = {
        "target_rate": target_rate.astype(np.float32),
        "value_cap": value_cap.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="per_item_bid_curve",
        description=(
            "Per-facility/item linear bid-price curve. Dispatch should compute a scarcity penalty "
            "for real facility k/item i as value_cap[k,i] * max(0, 1 - S[k,i]/(target_rate[k,i]*rem)), "
            "then add this penalty to the immediate per-item shipping cost before choosing the "
            "order-level assignment. Facility 0 entries are zero."
        ),
        form=(
            "Artifact.data keys: target_rate (float32 array shape (K,I)); value_cap (float32 array shape (K,I)); "
            "item_ids (int32 shape (I,)); facility_ids (int32 shape (K,)). K=inst.n_facilities, "
            "I=number of items. For real k>0, rem is the remaining-period count available at dispatch time."
        ),
        data=data,
    )