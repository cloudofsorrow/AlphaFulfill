# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates and the
# facility-item-specific penalty caps needed to decode those rates. The rates are
# derived from a stochastic-sampling Lagrangian fluid relaxation: multiple demand
# scenarios are generated from the multinomial arrival distribution, and the average
# marginal value of real facility-item stock is converted into a target-rate signal.
# The per-item caps are stored alongside the rates so dispatch can reconstruct the
# same scarcity penalty on the correct scale without recomputing a global cap.
# ARTIFACT_DATA_SCHEMA: {
#   "preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
#   "shadow_cap": (K, I) float32 numpy array with the facility-item-specific penalty cap;
#   "item_ids": (I,) int32 numpy array;
#   "facility_ids": (K,) int32 numpy array.
#   preferred_rate[k,i] is the expected number of arriving orders per period that should be used
#   as a target for real facility k and item i. Facility 0 is always zero.
#   shadow_cap[k,i] is the maximum penalty used to decode preferred_rate[k,i] into a
#   linear per-unit scarcity penalty for facility k and item i. Facility 0 is always zero.
# }

import numpy as np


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
              warm=None, max_iter=200, tail_avg=50, item_demand_mask=None):
    lam = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        if item_demand_mask is not None:
            update_mask = np.broadcast_to(item_demand_mask.reshape(1, I), (K - 1, I)).copy()
        else:
            update_mask = np.ones((K - 1, I), dtype=bool)

        if warm is None:
            lam[1:, :] = 1e-4 * shadow_cap
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
        else:
            lam = warm.copy()
            # Seed the warm start with a small positive value for all demanded
            # real-facility items.  Without this, items that were slack in the
            # deterministic expected solution cannot ever develop a positive
            # shadow price in a stochastic scenario, because multiplicative
            # updates do not move a zero.
            floor = 1e-4 * shadow_cap
            lam[1:, :] = np.where(update_mask & (lam[1:, :] <= 1e-12), floor, lam[1:, :])
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)
            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
    else:
        update_mask = None

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg
    if tail_start < 0:
        tail_start = 0
        tail_avg = max_iter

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

            new_lam = lam[1:, :] * np.exp(step * rel)
            lam[1:, :] = np.clip(new_lam, 1e-8, shadow_cap)

            zero_stock = S[1:, :] <= 1e-9
            lam[1:, :] = np.where(update_mask & zero_stock, shadow_cap, lam[1:, :])
            lam[1:, :] = np.where(update_mask, lam[1:, :], 0.0)

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

    avg_usage /= tail_avg
    avg_lam /= tail_avg

    if K > 1:
        slack = S[1:, :] - avg_usage[1:, :]
        tol = 1e-6 * np.maximum(S[1:, :], 1.0)
        noise_cut = 1e-3 * shadow_cap
        # Only suppress numerical noise.  A small but robust shadow price is
        # retained when stochastic scenarios frequently put an item at risk.
        avg_lam[1:, :] = np.where((slack > tol) & (avg_lam[1:, :] < noise_cut),
                                  0.0, avg_lam[1:, :])

    return avg_usage, avg_lam


def _compute_fluid_preferred_rate(inst, n_scenarios=30):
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
        return (np.zeros((K, I), dtype=np.float32),
                np.zeros((K, I), dtype=np.float32))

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
    global_shadow_cap = max(max_var_gap + max_box, 1e-6)

    # Facility-item-specific penalty caps.  These are upper bounds on the
    # marginal value of a unit of real facility-item stock: the best variable
    # cost saving versus the fallback plus the fallback box fee that can be
    # removed by avoiding facility 0.
    item_cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = np.asarray(b[0, :], dtype=np.float64)
        benefit = np.maximum(0.0, c[0] - c[1:] + b0[np.newaxis, :])
        item_cap[1:, :] = np.max(benefit, axis=2)
    item_cap = np.maximum(item_cap, 1e-8)
    item_cap[0, :] = 0.0

    item_demand_mask0 = np.zeros(I, dtype=bool)
    for items, j, d in orders:
        for item in items:
            item_demand_mask0[item] = True

    usage_expected, lam_expected = _solve_lp(
        orders, S, c, b, K, I, popcount, box_sum_by_j, global_shadow_cap,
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

        usage_m, lam_m = _solve_lp(
            orders_m, S, c, b, K, I, popcount, box_sum_by_j, global_shadow_cap,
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
        lam_saa = lam_expected.copy()
        usage_saa = usage_expected.copy()

    # Blend the deterministic expected solution with the sample average.
    # The deterministic solution is lower-variance, while the SAA solution
    # carries the stochastic-shortage signal.
    lam_final = 0.5 * lam_expected + 0.5 * lam_saa
    usage_base = usage_saa.copy()

    preferred_total = np.zeros((K, I), dtype=np.float64)
    shadow_cap_matrix = np.zeros((K, I), dtype=np.float64)

    for k in range(1, K):
        for i in range(I):
            S_val = float(S[k, i])
            lam_val = float(lam_final[k, i])
            base_usage = float(usage_base[k, i])
            cap = float(item_cap[k, i])

            if S_val <= 1e-9:
                target = 0.0
                shadow_cap_matrix[k, i] = max(cap, 1e-8)
            elif lam_val > 1e-6:
                # Clamp the estimated shadow price to the physical per-item cap.
                # Then choose the decoding cap consistently so the same
                # shadow price is reconstructed at the initial stock.
                if cap > 1e-9 and lam_val > 0.95 * cap:
                    lam_val = 0.95 * cap
                cap_for_rate = max(cap, lam_val * 1.05, 1e-8)
                frac = min(lam_val / cap_for_rate, 0.999999)
                target = S_val / max(1.0 - frac, 1e-6)
                shadow_cap_matrix[k, i] = cap_for_rate
            else:
                # No meaningful scarcity signal: keep a light expected-usage
                # target only, with the physical cap stored for decoding.
                target = min(base_usage, S_val)
                shadow_cap_matrix[k, i] = max(cap, 1e-8)

            preferred_total[k, i] = target

    preferred_total[0, :] = 0.0
    shadow_cap_matrix[0, :] = 0.0

    return (preferred_total / T).astype(np.float32), shadow_cap_matrix.astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate, shadow_cap = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": shadow_cap.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="stochastic_shadow_price_rate_with_item_caps",
        description=(
            "Capacity-aware expected per-period target rates by facility and item, plus the "
            "facility-item-specific penalty caps needed to decode those rates. Rates are computed "
            "from a stochastic-sampling Lagrangian fluid relaxation: multiple demand scenarios are "
            "generated from the multinomial arrival distribution, and the average marginal value "
            "of real facility-item stock is converted into a target-rate signal. Each cap is the "
            "physical upper bound for the corresponding facility-item's scarcity penalty."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), shadow_cap (float32 array shape (K, I)), "
            "item_ids (int32 array shape (I,)), facility_ids (int32 array shape (K,)). "
            "preferred_rate[k,i] is the expected number of incoming orders per period used as the "
            "target for real facility k and item i. shadow_cap[k,i] is the maximum penalty used to "
            "decode that target into a linear per-unit scarcity penalty. Facility 0 rows are zero."
        ),
        data=data,
    )