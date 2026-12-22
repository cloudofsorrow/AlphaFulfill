# DISPATCH_STRATEGY: Use the artifact's preferred_rate[k,i] as a target rate. Convert it to
# dynamic stock-coverage penalties with a probability mixture: old = order-scale * max(0, 1 - S/(r*rem)),
# and hazard = initial price anchored shortage probability ratio. Exact subset DP is used for K<=12;
# greedy/local-search otherwise. Artifact corruption falls back to zero penalties after validation.

def _get_artifact_rate(artifact, K, I):
    try:
        art_data = artifact_data(artifact, default=None)
    except Exception:
        return None

    if not isinstance(art_data, dict):
        return None

    pref = art_data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref_arr.shape != (K, I):
        return None

    if not np.all(np.isfinite(pref_arr)) or np.any(pref_arr < 0):
        return None

    return pref_arr


def _compute_order_scale(inst, S, items, j):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = S.shape[0]

    max_gap = 0.0
    for item in items:
        c0 = float(c[0, item, j])
        for k in range(1, K):
            if float(S[k, item]) > 0:
                diff = c0 - float(c[k, item, j])
                if diff > max_gap:
                    max_gap = diff

    max_box = 0.0
    for k in range(K):
        val = float(b[k, j])
        if val > max_box:
            max_box = val

    return max(max_gap, max_box, 1e-6)


def _compute_dynamic_lam(inst, S, pref, items, j, t, T):
    K = S.shape[0]
    I = S.shape[1]
    lam = np.zeros((K, I), dtype=np.float64)

    rem = max(0, int(T) - int(t))
    if K <= 1 or rem <= 0:
        return lam

    scale = _compute_order_scale(inst, S, items, j)
    Tf = max(float(T), 1.0)

    for item in items:
        for k in range(1, K):
            s = float(S[k, item])
            if s <= 0:
                continue

            r = float(pref[k, item])
            if r <= 0:
                continue

            old = scale * float(np.clip(1.0 - s / (r * float(rem)), 0.0, 1.0))

            s0 = float(inst.S[k, item])
            u = min(r, s0 / Tf)
            price0 = scale * max(0.0, 1.0 - s0 / max(r * float(T), 1e-12))

            if price0 <= 1e-9 or u <= 1e-12:
                penalty = old
            else:
                mu0 = u * Tf
                den0 = max(2.0 * mu0, 1e-12)
                z0 = (s0 - 0.5 - mu0) / math.sqrt(den0)
                p0 = 0.5 * math.erfc(z0)

                muc = u * max(float(T) - float(t) - 1.0, 0.0)
                if muc > 0.0:
                    denc = max(2.0 * muc, 1e-12)
                    zc = (s - 0.5 - muc) / math.sqrt(denc)
                    pc = 0.5 * math.erfc(zc)
                else:
                    pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalty = 0.5 * old + 0.5 * hazard

            lam[k, item] = float(penalty)

    return lam


def _exact_order_assignment(inst, items, j, lam, S):
    K = S.shape[0]
    limit = 1 << K
    INF = 1e100

    popcount = [0] * limit
    real_pop = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)
        real_pop[mask] = popcount[mask] - (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(inst.b[k, j])

    item_costs = []
    for item in items:
        arr = [INF] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])
            prev = mask ^ lsb
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = INF

    for mask in range(1, limit):
        if popcount[mask] > len(items):
            continue

        total = box_sum[mask]
        if total > best_cost + 1e-12:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= INF / 2:
                feasible = False
                break
            total += v
            if total > best_cost + 1e-12:
                feasible = False
                break

        if feasible:
            if total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask
            elif total <= best_cost + 1e-12 and real_pop[mask] > real_pop[best_mask]:
                best_cost = total
                best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for item in items:
        best_k = 0
        best_c = INF
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _greedy_order_assignment(inst, items, j, lam, S):
    K = S.shape[0]
    INF = 1e100
    box = [float(inst.b[k, j]) for k in range(K)]

    item_cost = []
    for k in range(K):
        row = []
        for item in items:
            val = float(inst.c[k, item, j])
            if k > 0:
                if float(S[k, item]) <= 0:
                    val = INF
                else:
                    val += float(lam[k, item])
            row.append(val)
        item_cost.append(row)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = INF
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = int(best_k)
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


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = S.shape[0]
    I = S.shape[1]

    pref = _get_artifact_rate(artifact, K, I)
    if pref is None:
        pref = np.zeros((K, I), dtype=np.float64)

    lam = _compute_dynamic_lam(inst, S, pref, items, j, t, T)

    if K <= 12:
        alloc = _exact_order_assignment(inst, items, j, lam, S)
    else:
        alloc = _greedy_order_assignment(inst, items, j, lam, S)

    return {int(item): int(alloc.get(item, 0)) for item in items}