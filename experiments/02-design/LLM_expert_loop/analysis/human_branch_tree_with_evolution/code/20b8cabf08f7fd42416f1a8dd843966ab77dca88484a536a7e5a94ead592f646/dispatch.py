# DISPATCH_STRATEGY:
# Convert the preferred_rate artifact into per-facility/item marginal inventory
# penalties by inverting the fluid target relation: if remaining target demand
# exceeds current stock, a shadow-like penalty is applied to using that real
# facility/item. The current order is then assigned to minimize adjusted item
# costs plus order-level box fees. For up to 10 items an exact set-partition DP
# is used; for larger orders a local-search heuristic is used. All tie-breaking
# prefers real facilities over fallback.

def _validate_artifact(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
    except Exception:
        return None
    if pref.ndim != 2 or pref.shape[0] != K or pref.shape[1] != I:
        return None
    if not np.all(np.isfinite(pref)):
        return None
    pref = np.maximum(pref, 0.0)
    return pref


def _estimate_lambda(inst, pref, S_arr, t, T):
    K, I = S_arr.shape
    lam = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or t >= T:
        return lam

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    if c_arr.ndim == 3:
        c0 = c_arr[0]
        c_real = c_arr[1:]
        min_real = np.min(c_real, axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c0 - min_real)))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b_arr)) if b_arr.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    rem_periods = max(T - t, 0)
    if rem_periods <= 0:
        return lam

    target_rem = pref[1:, :] * rem_periods
    S_real = S_arr[1:, :]

    frac = 1.0 - S_real / np.maximum(target_rem, 1e-12)
    frac = np.clip(frac, 0.0, 1.0)

    lam_real = shadow_cap * frac
    lam_real = np.where(target_rem > 1e-9, lam_real, 0.0)

    lam[1:, :] = lam_real
    return lam


def _key_better(candidate, current):
    c_cost, c_fb_items, c_fb_fac = candidate
    cur_cost, cur_fb_items, cur_fb_fac = current

    if c_cost < cur_cost - 1e-12:
        return True
    if c_cost > cur_cost + 1e-12:
        return False
    if c_fb_items < cur_fb_items:
        return True
    if c_fb_items > cur_fb_items:
        return False
    return c_fb_fac < cur_fb_fac


def _exact_order_assignment(items, j, S_arr, item_cost, b_arr):
    K = item_cost.shape[0]
    n = len(items)
    INF = 1e100
    size = 1 << n

    popcount = [0] * size
    for mask in range(1, size):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    G_cost = np.full(size, INF, dtype=np.float64)
    G_fb_items = np.zeros(size, dtype=np.int32)
    G_fb_fac = np.zeros(size, dtype=np.int32)
    G_fac = np.zeros(size, dtype=np.int64)

    for k in range(K):
        box = float(b_arr[k, j])
        sums = np.zeros(size, dtype=np.float64)

        for mask in range(1, size):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            add = item_cost[k, idx]
            prev = mask ^ lsb
            if add >= INF or sums[prev] >= INF:
                sums[mask] = INF
            else:
                sums[mask] = sums[prev] + add

        for mask in range(1, size):
            if sums[mask] >= INF:
                continue

            val = box + sums[mask]
            if k == 0:
                fb_items = popcount[mask]
                fb_fac = 1
            else:
                fb_items = 0
                fb_fac = 0

            better = False
            if val < G_cost[mask] - 1e-12:
                better = True
            elif val <= G_cost[mask] + 1e-12:
                if fb_items < G_fb_items[mask]:
                    better = True
                elif fb_items == G_fb_items[mask] and fb_fac < G_fb_fac[mask]:
                    better = True
                elif fb_items == G_fb_items[mask] and fb_fac == G_fb_fac[mask]:
                    if k > 0 and G_fac[mask] == 0:
                        better = True
                    elif k > 0 and G_fac[mask] > 0 and k < G_fac[mask]:
                        better = True

            if better:
                G_cost[mask] = val
                G_fb_items[mask] = fb_items
                G_fb_fac[mask] = fb_fac
                G_fac[mask] = k

    dp_cost = np.full(size, INF, dtype=np.float64)
    dp_fb_items = np.zeros(size, dtype=np.int32)
    dp_fb_fac = np.zeros(size, dtype=np.int32)
    dp_best_sub = np.zeros(size, dtype=np.int64)
    dp_cost[0] = 0.0

    for mask in range(1, size):
        sub = mask
        best_cost = INF
        best_fb_i = 10**9
        best_fb_f = 10**9
        best_sub = 0

        while sub:
            rest = mask ^ sub
            if G_cost[sub] < INF and dp_cost[rest] < INF:
                cand = G_cost[sub] + dp_cost[rest]
                if cand < best_cost - 1e-12:
                    best_cost = cand
                    best_fb_i = G_fb_items[sub] + dp_fb_items[rest]
                    best_fb_f = G_fb_fac[sub] + dp_fb_fac[rest]
                    best_sub = sub
                elif cand <= best_cost + 1e-12:
                    c_fb_i = G_fb_items[sub] + dp_fb_items[rest]
                    c_fb_f = G_fb_fac[sub] + dp_fb_fac[rest]
                    if c_fb_i < best_fb_i or (c_fb_i == best_fb_i and c_fb_f < best_fb_f):
                        best_cost = cand
                        best_fb_i = c_fb_i
                        best_fb_f = c_fb_f
                        best_sub = sub
            sub = (sub - 1) & mask

        dp_cost[mask] = best_cost
        dp_fb_items[mask] = best_fb_i
        dp_fb_fac[mask] = best_fb_f
        dp_best_sub[mask] = best_sub

    assign = {}
    mask = size - 1

    while mask:
        sub = int(dp_best_sub[mask])
        if sub == 0:
            m = mask
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                assign[items[idx]] = 0
                m ^= lsb
            break

        k = int(G_fac[sub])
        m = sub
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            assign[items[idx]] = k
            m ^= lsb

        mask ^= sub

    return assign


def _heuristic_order_assignment(items, j, S_arr, item_cost, b_arr):
    K = item_cost.shape[0]
    n = len(items)
    INF = 1e100

    assign = np.zeros(n, dtype=np.int64)

    for idx in range(n):
        best_k = 0
        best_cost = item_cost[0, idx]
        for k in range(1, K):
            cost = item_cost[k, idx]
            if cost < best_cost - 1e-12:
                best_k = k
                best_cost = cost
            elif cost <= best_cost + 1e-12 and k > 0 and best_k == 0:
                best_k = k
        assign[idx] = best_k

    counts = np.zeros(K, dtype=np.int64)
    for k in assign:
        counts[int(k)] += 1

    total_item = 0.0
    for idx in range(n):
        total_item += item_cost[int(assign[idx]), idx]

    total_box = 0.0
    for k in range(K):
        if counts[k] > 0:
            total_box += float(b_arr[k, j])

    cur_key = (total_item + total_box, int(counts[0]), 1 if counts[0] > 0 else 0)

    max_passes = 8
    for _ in range(max_passes):
        changed = False

        # Single-item moves.
        for idx in range(n):
            old_k = int(assign[idx])
            old_item_cost = item_cost[old_k, idx]

            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_item_cost = item_cost[new_k, idx]
                if new_item_cost >= INF:
                    continue

                item_delta = new_item_cost - old_item_cost
                box_delta = 0.0
                if counts[old_k] == 1:
                    box_delta -= float(b_arr[old_k, j])
                if counts[new_k] == 0:
                    box_delta += float(b_arr[new_k, j])

                cand_cost = total_item + item_delta + total_box + box_delta
                cand_fb_items = int(counts[0])
                if old_k == 0:
                    cand_fb_items -= 1
                if new_k == 0:
                    cand_fb_items += 1
                cand_fb_fac = 1 if cand_fb_items > 0 else 0
                cand = (cand_cost, cand_fb_items, cand_fb_fac)

                if _key_better(cand, cur_key):
                    total_item += item_delta
                    if counts[old_k] == 1:
                        total_box -= float(b_arr[old_k, j])
                    if counts[new_k] == 0:
                        total_box += float(b_arr[new_k, j])

                    counts[old_k] -= 1
                    counts[new_k] += 1
                    assign[idx] = new_k
                    cur_key = (total_item + total_box, int(counts[0]), 1 if counts[0] > 0 else 0)
                    changed = True
                    break

        if changed:
            continue

        # Merge moves: move every item of an old facility to a new facility.
        items_by_fac = [[] for _ in range(K)]
        for idx, k in enumerate(assign):
            items_by_fac[int(k)].append(idx)

        for old_k in range(K):
            old_items = items_by_fac[old_k]
            if not old_items:
                continue
            old_count = len(old_items)

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                item_delta = 0.0
                for idx in old_items:
                    new_item_cost = item_cost[new_k, idx]
                    if new_item_cost >= INF:
                        feasible = False
                        break
                    item_delta += new_item_cost - item_cost[old_k, idx]

                if not feasible:
                    continue

                box_delta = 0.0
                if counts[old_k] == old_count:
                    box_delta -= float(b_arr[old_k, j])
                if counts[new_k] == 0:
                    box_delta += float(b_arr[new_k, j])

                cand_cost = total_item + item_delta + total_box + box_delta
                cand_fb_items = int(counts[0])
                if old_k == 0:
                    cand_fb_items -= old_count
                if new_k == 0:
                    cand_fb_items += old_count
                cand_fb_fac = 1 if cand_fb_items > 0 else 0
                cand = (cand_cost, cand_fb_items, cand_fb_fac)

                if _key_better(cand, cur_key):
                    total_item += item_delta
                    if counts[old_k] == old_count:
                        total_box -= float(b_arr[old_k, j])
                    if counts[new_k] == 0:
                        total_box += float(b_arr[new_k, j])

                    counts[old_k] -= old_count
                    counts[new_k] += old_count
                    for idx in old_items:
                        assign[idx] = new_k

                    cur_key = (total_item + total_box, int(counts[0]), 1 if counts[0] > 0 else 0)
                    changed = True
                    break

            if changed:
                break

        if not changed:
            break

    return {item: int(assign[idx]) for idx, item in enumerate(items)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    K = S_arr.shape[0]
    I = S_arr.shape[1]

    pref = _validate_artifact(artifact, K, I)
    if pref is None:
        lam = np.zeros((K, I), dtype=np.float64)
    else:
        lam = _estimate_lambda(inst, pref, S_arr, t, T)

    INF = 1e100
    item_cost = np.full((K, len(items)), INF, dtype=np.float64)

    for idx, item in enumerate(items):
        item_cost[0, idx] = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 1e-12:
                item_cost[k, idx] = float(c_arr[k, item, j]) + float(lam[k, item])

    if len(items) <= 10:
        return _exact_order_assignment(items, j, S_arr, item_cost, b_arr)
    else:
        return _heuristic_order_assignment(items, j, S_arr, item_cost, b_arr)