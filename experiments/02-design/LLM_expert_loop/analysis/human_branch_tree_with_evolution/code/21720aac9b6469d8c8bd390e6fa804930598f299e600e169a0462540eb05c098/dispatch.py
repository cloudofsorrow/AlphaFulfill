# DISPATCH_STRATEGY: Use the preferred_rate artifact as the primary scarcity signal.
# For the current order, compute item-facility penalties. For each available real
# facility/item pair we form old = scale * clip(1 - S/(r*(T-t)), 0, 1) and, when
# the initial-price anchor is informative, blend it with a normal-tail depletion
# hazard h = scale * price0 * pc / p0; penalty = 0.5*old + 0.5*h. Then solve an
# order-level assignment minimizing sum_i (c[k,i,j] + penalty[k,i]) plus per-used
# facility box fee b[k,j]. K <= 12 uses exact subset enumeration; otherwise a
# greedy + local-improvement order-level solver is used. Facility 0 has no penalty
# and is always feasible.

def _get_preferred(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=float)

    raw = artifact_data(artifact, default=None)
    if raw is None:
        return np.zeros((K, I), dtype=float)

    if not isinstance(raw, dict):
        if hasattr(raw, "data"):
            raw = raw.data
        else:
            return np.zeros((K, I), dtype=float)

    pref = raw.get("preferred_rate")
    if pref is None:
        return np.zeros((K, I), dtype=float)

    try:
        pref = np.asarray(pref, dtype=float)
    except Exception:
        return np.zeros((K, I), dtype=float)

    if pref.ndim != 2:
        return np.zeros((K, I), dtype=float)

    if pref.shape[0] >= K and pref.shape[1] >= I:
        pref = pref[:K, :I]
    elif pref.shape[0] == I and pref.shape[1] == K:
        pref = pref.T[:K, :I]
    else:
        return np.zeros((K, I), dtype=float)

    pref = np.where(np.isfinite(pref), pref, 0.0)
    if K > 0:
        pref[0, :] = 0.0
    return pref


def _compute_penalties(items, j, S, S0, preferred, t, T, c, b):
    K = S.shape[0]
    I = S.shape[1]
    penalty = np.zeros((K, I), dtype=float)

    remaining = max(int(T - t), 0)
    Tf = float(T)

    # Current-order scale: largest c0-c[k] gap among available real items,
    # largest per-order box fee, and a small floor.
    scale = 1e-6
    for i in items:
        c0 = float(c[0, i, j])
        for k in range(1, K):
            if S[k, i] > 0:
                gap = c0 - float(c[k, i, j])
                if gap > scale:
                    scale = gap

    for k in range(K):
        val = float(b[k, j])
        if val > scale:
            scale = val

    if scale < 1e-6:
        scale = 1e-6

    for i in items:
        for k in range(1, K):
            s = float(S[k, i])
            if s <= 0:
                continue

            s0 = float(S0[k, i])
            r = float(preferred[k, i])

            old = 0.0
            if r > 1e-12 and remaining > 0:
                denom = r * float(remaining)
                if denom > 1e-12:
                    old = scale * min(1.0, max(0.0, 1.0 - s / denom))

            penalty[k, i] = old

            u = min(r, s0 / max(Tf, 1.0))
            if r <= 1e-12:
                price0 = 0.0
            else:
                price0 = scale * max(0.0, 1.0 - s0 / max(r * Tf, 1e-12))

            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * Tf
                p0 = 0.0
                if mu0 > 0.0:
                    denom0 = math.sqrt(max(2.0 * mu0, 1e-12))
                    p0 = 0.5 * math.erfc((s0 - 0.5 - mu0) / denom0)

                muc = u * max(Tf - float(t) - 1.0, 0.0)
                pc = 0.0
                if muc > 1e-12:
                    denomc = math.sqrt(max(2.0 * muc, 1e-12))
                    pc = 0.5 * math.erfc((s - 0.5 - muc) / denomc)

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalty[k, i] = 0.5 * old + 0.5 * hazard

    return penalty


def _exact_assign(items, j, S, b_col, penalty, c):
    K = c.shape[0]
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + float(b_col[k])

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for item in items:
            minv = float("inf")
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                mm ^= lsb
                if k == 0 or S[k, item] > 0:
                    v = float(c[k, item, j]) + float(penalty[k, item])
                    if v < minv:
                        minv = v

            if minv >= float("inf") / 2:
                feasible = False
                break

            total += minv
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assignment = {}
    for item in items:
        best_k = -1
        best_v = float("inf")
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            mm ^= lsb
            if k == 0 or S[k, item] > 0:
                v = float(c[k, item, j]) + float(penalty[k, item])
                if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                    best_v = v
                    best_k = k
        if best_k < 0:
            best_k = 0
        assignment[item] = best_k

    return assignment


def _greedy_assign(items, j, S, b_col, penalty, c):
    K = c.shape[0]

    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0 or S[k, item] > 0:
                row.append(float(c[k, item, j]) + float(penalty[k, item]))
            else:
                row.append(float("inf"))
        item_cost.append(row)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = -1
        best_val = float("inf")
        for k in range(K):
            v = item_cost[k][idx]
            if v >= float("inf") / 2:
                continue
            total = v + (0.0 if k in used else float(b_col[k]))
            if total < best_val - 1e-12 or (total <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = total
                best_k = k
        if best_k < 0:
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(float(b_col[k]) for k in used_facs)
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
                if item_cost[k][idx] >= float("inf") / 2:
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
                if new_k != 0:
                    if any(S[new_k, item] <= 0 for item in items_old):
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


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=float)
    S0_arr = np.asarray(inst.S, dtype=float)
    c_arr = np.asarray(inst.c, dtype=float)
    b_arr = np.asarray(inst.b, dtype=float)

    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred = _get_preferred(artifact, K, I)
    penalty = _compute_penalties(items, j, S_arr, S0_arr, preferred, t, T, c_arr, b_arr)

    if K <= 12:
        return _exact_assign(items, j, S_arr, b_arr[:, j], penalty, c_arr)
    return _greedy_assign(items, j, S_arr, b_arr[:, j], penalty, c_arr)