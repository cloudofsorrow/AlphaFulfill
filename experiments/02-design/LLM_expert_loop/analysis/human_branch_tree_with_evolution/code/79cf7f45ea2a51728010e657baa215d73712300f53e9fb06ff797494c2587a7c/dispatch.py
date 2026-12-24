# DISPATCH_STRATEGY:
# The artifact's preferred_rate is converted into a remaining-future target:
#   target[k,i] = preferred_rate[k,i] * max(0, T - t - 1).
# The -1 is because the current period's order is already observed and should
# not be reserved for future arrivals. For each real facility/item with
# stock < target, a per-unit scarcity penalty is added:
#   penalty[k,i] = value_cap[k,i] * (target - stock) / target.
# value_cap is a demand-weighted upper bound on the value of a saved unit,
# computed from fallback cost + fallback box fee, capped by the artifact
# shadow_cap. The penalized costs are used in an order-level assignment that
# minimizes item costs plus per-used-facility box fees via exact subset
# enumeration for K <= 12, otherwise greedy + local search.

def _compute_item_value_cap(inst, K, I, J, shadow):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    lam = np.asarray(inst.lam, dtype=np.float64)

    rates = np.zeros((I, J), dtype=np.float64)
    for q, items_q in enumerate(inst.order_types):
        for i in items_q:
            rates[i, :] += lam[q, :]

    total_rate = rates.sum(axis=1)

    cap = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return cap

    for k in range(1, K):
        # Upper bound on the value of a saved unit of facility k:
        # fallback variable cost + fallback box fee minus this facility's
        # variable cost. Box fee for k is not subtracted; this is an upper
        # bound when facility k is already used by a future order.
        raw = c[0, :, :] + b[0, :] - c[k, :, :]
        raw = np.maximum(0.0, raw)

        weighted = np.where(
            total_rate > 1e-12,
            (raw * rates).sum(axis=1) / np.maximum(total_rate, 1e-12),
            0.0,
        )
        cap[k, :] = np.minimum(weighted, shadow)

    return cap


def _build_penalty_from_artifact(inst, S_arr, artifact, t, T):
    K = S_arr.shape[0]
    I = S_arr.shape[1]
    penalty = np.zeros((K, I), dtype=np.float64)

    if artifact is None:
        return penalty

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return penalty

    pref_raw = data.get("preferred_rate", None)
    shadow_raw = data.get("shadow_cap", None)
    if pref_raw is None or shadow_raw is None:
        return penalty

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        shadow = float(shadow_raw)
    except (TypeError, ValueError):
        return penalty

    if pref.shape != (K, I):
        return penalty
    if not np.isfinite(shadow) or shadow <= 0.0:
        return penalty

    pref = np.where(np.isfinite(pref), pref, 0.0)
    pref = np.maximum(pref, 0.0)

    # Future periods after the current order.
    R = max(0.0, float(T - t - 1))
    if R <= 0.0 or K <= 1:
        return penalty

    target = pref[1:, :] * R
    stock = S_arr[1:, :].astype(np.float64)

    short = stock < target
    if not np.any(short):
        return penalty

    J = np.asarray(inst.c).shape[2]
    cap = _compute_item_value_cap(inst, K, I, J, shadow)
    cap_real = cap[1:, :]

    denom = np.maximum(target, 1e-12)
    frac = np.zeros_like(target)
    frac[short] = (target[short] - stock[short]) / denom[short]
    frac = np.minimum(frac, 1.0)

    penalty[1:, :] = cap_real * frac
    return penalty


def _solve_exact_mask(item_cost, box, K, items):
    n = len(items)
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(box[k])

    best_mask = 0
    best_total = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_total:
            continue

        feasible = True
        for idx in range(n):
            best_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = item_cost[idx, k]
                if val < best_c:
                    best_c = val
                m ^= lsb

            if not np.isfinite(best_c):
                feasible = False
                break

            total += best_c
            if total >= best_total:
                feasible = False
                break

        if feasible and total < best_total - 1e-12:
            best_total = total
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
            val = item_cost[idx, k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _solve_greedy_order(item_cost, box, K, items):
    n = len(items)
    if n == 0:
        return {}

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_c = float("inf")
        for k in range(K):
            val = item_cost[idx, k]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else float(box[k]))
            if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = cand
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        used_set = set(a.values())
        total = 0.0
        for k in used_set:
            total += float(box[k])
        for idx, item in enumerate(items):
            total += item_cost[idx, a[item]]
        return total

    current = total_cost(assign)

    for _ in range(20):
        improved = False

        # single-item moves
        for idx, item in enumerate(items):
            old_k = assign[item]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                new_assign[item] = new_k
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

        # move all items from one facility to another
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

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    penalty = _build_penalty_from_artifact(inst, S_arr, artifact, t, T)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    n = len(items)
    item_cost = np.full((n, K), np.inf, dtype=np.float64)

    for idx, i in enumerate(items):
        for k in range(K):
            if k != 0 and S_arr[k, i] <= 1e-8:
                continue
            val = float(c[k, i, j]) + float(penalty[k, i])
            if np.isfinite(val):
                item_cost[idx, k] = val

    box = b[:, j].astype(np.float64, copy=False)

    if K <= 12:
        return _solve_exact_mask(item_cost, box, K, items)
    return _solve_greedy_order(item_cost, box, K, items)