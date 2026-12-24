# DISPATCH_STRATEGY: Convert the presolved per-period target rates into a per-unit future-scarcity
# penalty. For each real facility/item, if future target = preferred_rate*(T-t-1) > 0 then
# penalty = shadow_cap * max(0, 1 - S / future_target). Then choose an order-level assignment
# minimizing sum_i (c[k,i,j] + penalty[k,i]) + sum_{used k} b[k,j]. Exact DP is used for small
# K and small orders; otherwise a greedy local-search assignment is used. Invalid/missing
# artifacts fall back explicitly to current-cost-only assignment.

def _extract_artifact(artifact, K, I):
    raw = artifact_data(artifact, None)
    if not isinstance(raw, dict):
        return None, None
    if "preferred_rate" not in raw or "shadow_cap" not in raw:
        return None, None

    pref_raw = raw.get("preferred_rate")
    shadow_raw = raw.get("shadow_cap")
    if pref_raw is None or shadow_raw is None:
        return None, None

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        shadow = float(shadow_raw)
    except (ValueError, TypeError, OverflowError):
        return None, None

    if pref.shape != (K, I):
        return None, None
    if not np.all(np.isfinite(pref)):
        return None, None
    if not np.isfinite(shadow) or shadow <= 0:
        return None, None

    pref = np.maximum(pref, 0.0)
    pref[0, :] = 0.0
    return pref, shadow


def _exact_assignment(items, item_cost, box, K):
    n = len(items)
    limit = 1 << K

    arrs = []
    for row in item_cost:
        arr = [np.inf] * limit
        arr[0] = np.inf
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = row[k]
            arr[mask] = val if val < arr[prev] else arr[prev]
        arrs.append(arr)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = np.inf
    for mask in range(1, limit):
        total = box_sum[mask]
        for arr in arrs:
            total += arr[mask]
            if total >= best_cost:
                break
        if total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    allocation = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_cost[idx][k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        allocation[item] = best_k

    return allocation


def _greedy_assignment(items, item_cost, box):
    K = len(box)
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        for k in range(K):
            val = item_cost[idx][k]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = cand
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set()
        total = 0.0
        for idx, item in enumerate(items):
            k = a[item]
            used_set.add(k)
            total += item_cost[idx][k]
        for k in used_set:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for idx, item in enumerate(items) if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = S.shape[0]
    I = S.shape[1]

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow = _extract_artifact(artifact, K, I)

    if pref is None:
        lam = np.zeros((K, I), dtype=np.float64)
    else:
        remaining_periods = max(0, T - t - 1)
        need = pref * remaining_periods
        lam = np.zeros((K, I), dtype=np.float64)
        positive_need = need > 1e-9

        if K > 1:
            frac = np.zeros((K, I), dtype=np.float64)
            frac[positive_need] = np.clip(
                1.0 - S[positive_need] / need[positive_need],
                0.0,
                1.0,
            )
            lam[positive_need] = shadow * frac[positive_need]

        lam[0, :] = 0.0

    item_cost = []
    for item in items:
        row = []
        for k in range(K):
            if k == 0:
                row.append(float(c[k, item, j]))
            elif S[k, item] > 0:
                row.append(float(c[k, item, j]) + float(lam[k, item]))
            else:
                row.append(np.inf)
        item_cost.append(row)

    box = [float(b[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 200:
        allocation = _exact_assignment(items, item_cost, box, K)
    else:
        allocation = _greedy_assignment(items, item_cost, box)

    return allocation