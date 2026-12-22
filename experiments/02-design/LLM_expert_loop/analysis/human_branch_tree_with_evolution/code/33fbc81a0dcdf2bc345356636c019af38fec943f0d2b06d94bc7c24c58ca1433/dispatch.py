# DISPATCH_STRATEGY: Decode the presolve preferred_rate into an item-level inventory penalty
# using the artifact's single stored shadow_cap. Future demand is measured over T - t - 1
# remaining periods, because the current period's order is already observed and is not part of
# the future target:
#   lam[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(T - t - 1, 0)))
# when the remaining target exceeds current stock. Then solve the current order as an order-level
# assignment minimizing variable item costs plus these penalties plus the once-per-order box fee
# for each used facility. Facility 0 has no inventory penalty and unlimited stock. If the artifact
# is malformed, fall back to myopic cost-based assignment without penalties.

def _decode_penalties(pref, shadow_cap, S, t, T):
    K, I = S.shape
    lam = np.zeros((K, I), dtype=float)

    remaining = max(T - t - 1, 0)
    if remaining <= 0:
        return lam

    for k in range(1, K):
        for i in range(I):
            rate = float(pref[k, i])
            if rate <= 1e-12:
                continue

            target = rate * remaining
            if target <= 1e-12:
                continue

            stock = float(S[k, i])
            if stock <= 1e-12:
                continue

            if stock < target:
                lam[k, i] = shadow_cap * (1.0 - stock / target)

    return np.clip(lam, 0.0, shadow_cap)


def _build_item_cost(inst, items, j, S, lam):
    K = inst.n_facilities
    n = len(items)

    item_cost = np.full((K, n), np.inf, dtype=float)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                item_cost[k, idx] = float(inst.c[k][item][j])
            else:
                if S[k, item] > 1e-12:
                    item_cost[k, idx] = float(inst.c[k][item][j]) + float(lam[k, item])

    return item_cost


def _exact_assignment_order(item_cost, box):
    K, n = item_cost.shape
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = -1
    best_total = float("inf")

    for mask in range(1, limit):
        total = float(box_sum[mask])
        if total >= best_total:
            continue

        feasible = True
        for idx in range(n):
            min_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(item_cost[k, idx])
                if val < min_c:
                    min_c = val
                m ^= lsb

            if not np.isfinite(min_c):
                feasible = False
                break

            total += min_c
            if total >= best_total:
                feasible = False
                break

        if feasible and total < best_total - 1e-12:
            best_total = total
            best_mask = mask

    if best_mask < 0:
        return {idx: 0 for idx in range(n)}

    assign = {}
    for idx in range(n):
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(item_cost[k, idx])
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[idx] = best_k

    return assign


def _greedy_assignment_order(item_cost, box):
    K, n = item_cost.shape
    box_arr = np.asarray(box, dtype=float)

    assign = {}
    used = set()

    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            if not np.isfinite(item_cost[k, idx]):
                continue
            add_box = 0.0 if k in used else box_arr[k]
            val = float(item_cost[k, idx]) + add_box
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set(a.values())
        total = sum(box_arr[k] for k in used_set)
        for idx in range(n):
            total += float(item_cost[a[idx], idx])
        return total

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
                if not np.isfinite(item_cost[k, idx]):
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

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [idx for idx in range(n) if assign[idx] == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not all(np.isfinite(item_cost[new_k, idx]) for idx in items_old):
                    continue

                new_assign = assign.copy()
                for idx in items_old:
                    new_assign[idx] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def _solve_assignment(inst, items, j, S, lam):
    K = inst.n_facilities
    item_cost = _build_item_cost(inst, items, j, S, lam)
    box = [float(inst.b[k][j]) for k in range(K)]

    if K <= 12:
        assign_idx = _exact_assignment_order(item_cost, box)
    else:
        assign_idx = _greedy_assignment_order(item_cost, box)

    return {item: int(assign_idx[idx]) for idx, item in enumerate(items)}


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=float)
    K, I = S_arr.shape

    items = list(inst.order_types[q])
    if not items:
        return {}

    pref = None
    shadow_cap = None

    data = artifact_data(artifact, default=None)
    if isinstance(data, dict):
        pref_raw = data.get("preferred_rate")
        cap_raw = data.get("shadow_cap")
        if pref_raw is not None and cap_raw is not None:
            try:
                pref = np.asarray(pref_raw, dtype=float)
                shadow_cap = float(cap_raw)
                if pref.shape != (K, I) or not np.isfinite(shadow_cap) or shadow_cap <= 0:
                    pref = None
                    shadow_cap = None
            except Exception:
                pref = None
                shadow_cap = None

    if pref is None:
        lam = np.zeros((K, I), dtype=float)
    else:
        lam = _decode_penalties(pref, shadow_cap, S_arr, t, T)

    return _solve_assignment(inst, items, j, S_arr, lam)