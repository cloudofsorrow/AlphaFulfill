# DISPATCH_STRATEGY: Use the artifact's preferred_rate as a per-period usage target.
# For each available real facility-item, build an order-level adjusted cost by combining:
#   1) a target-coverage penalty
#        old = scale * clip(1 - S / (rate * H), 0, 1) with H = max(T - t - 1, 0)
#   2) an arrival-capped normal-tail stockout hazard
#        u = min(rate, a_i), where a_i is the per-period probability that any
#        order containing item i arrives; the hazard is scaled by the additive
#        order-level scale = max current-order fallback-real variable gap + max box fee.
# Then solve an order-level assignment that includes per-order box fees exactly
# for <=12 candidate facilities and greedily otherwise. Facility 0 is always
# available and is charged with its usual per-item and per-order costs.
# The function never mutates S or inst.


def _extract_rate(artifact, inst):
    """Return a sanitized (K,I) preferred_rate array, or None if unavailable."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if pref_arr.ndim != 2:
        return None

    pref_arr = np.where(np.isfinite(pref_arr), pref_arr, 0.0)
    pref_arr = np.clip(pref_arr, 0.0, None)

    S_arr = np.asarray(inst.S)
    K, I = S_arr.shape

    if pref_arr.shape == (K, I):
        return pref_arr.copy()

    fac_ids = data.get("facility_ids")
    item_ids = data.get("item_ids")
    if fac_ids is None or item_ids is None:
        return None

    fac_arr = np.asarray(fac_ids)
    item_arr = np.asarray(item_ids)

    if fac_arr.ndim != 1 or item_arr.ndim != 1:
        return None
    if fac_arr.shape[0] != pref_arr.shape[0] or item_arr.shape[0] != pref_arr.shape[1]:
        return None

    out = np.zeros((K, I), dtype=np.float64)
    for kk, k in enumerate(fac_arr):
        try:
            k_int = int(k)
        except (TypeError, ValueError):
            continue
        if k_int < 0 or k_int >= K:
            continue
        for ii, i in enumerate(item_arr):
            try:
                i_int = int(i)
            except (TypeError, ValueError):
                continue
            if i_int < 0 or i_int >= I:
                continue
            val = pref_arr[kk, ii]
            if np.isfinite(val) and val > 0.0:
                out[k_int, i_int] = val

    return np.clip(out, 0.0, None)


def _compute_penalties(items, j, S_arr, inst, rate, t, T):
    """Build full (K,n_items) adjusted cost matrix using the dynamic penalty."""
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S0_arr = np.asarray(inst.S, dtype=np.float64)

    K, I = S_arr.shape
    n = len(items)

    # Additive order-level scale: max current-order fallback-real variable gap
    # plus the maximum current region box fee.
    max_gap = 0.0
    for item in items:
        c0 = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 1e-9:
                gap = c0 - float(c_arr[k, item, j])
                if gap > max_gap:
                    max_gap = gap

    max_box = float(np.max(b_arr[:, j])) if b_arr.size else 0.0
    scale = max(max_gap + max_box, 1e-6)

    # Per-period arrival probability upper bound for each item in the current order.
    lam_prob = np.asarray(inst.lam, dtype=np.float64)
    lam_by_q = np.sum(lam_prob, axis=1)
    a_map = {item: 0.0 for item in items}
    for q_idx, items_q in enumerate(inst.order_types):
        add = float(lam_by_q[q_idx])
        if add <= 1e-12:
            continue
        for item in items_q:
            if item in a_map:
                a_map[item] += add

    adj_full = np.full((K, n), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        adj_full[0, idx] = float(c_arr[0, item, j])

    T_float = float(max(int(T), 1))
    H = float(max(int(T) - int(t) - 1, 0))

    for idx, item in enumerate(items):
        for k in range(1, K):
            stock = S_arr[k, item]
            if stock <= 1e-9:
                continue

            r = float(rate[k, item])
            s0 = float(S0_arr[k, item])

            # Target-coverage component, using future horizon T - t - 1.
            old = 0.0
            if r > 1e-12 and H > 0.0:
                target_rem = r * H
                if target_rem > 1e-12:
                    old = scale * min(max(1.0 - stock / target_rem, 0.0), 1.0)
                else:
                    old = scale

            # Arrival-capped normal-tail hazard component.
            price0 = scale * max(0.0, 1.0 - s0 / max(r * T_float, 1e-12))
            u = min(r, a_map.get(item, 0.0))

            penalty = old
            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * T_float
                muc = u * H

                p0 = 0.5 * math.erfc(
                    (s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12))
                )

                if muc > 0.0:
                    pc = 0.5 * math.erfc(
                        (stock - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12))
                    )
                else:
                    pc = 0.0

                hazard = min(scale, max(0.0, price0 * pc / max(p0, 1e-6)))
                penalty = 0.5 * old + 0.5 * hazard

            adj_full[k, idx] = float(c_arr[k, item, j]) + penalty

    return adj_full


def _exact_assignment(items, adj_local, cand, box):
    """Exact order-level assignment by facility subset enumeration."""
    n = len(items)
    C = len(cand)
    limit = 1 << C
    INF = float("inf")

    popcount = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        kix = lsb.bit_length() - 1
        prev = mask ^ lsb
        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + box[kix]

    item_min = []
    for idx in range(n):
        arr = [INF] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            kix = lsb.bit_length() - 1
            prev = arr[mask ^ lsb]
            val = adj_local[kix, idx]
            arr[mask] = val if val < prev else prev
        item_min.append(arr)

    best_mask = 0
    best_cost = INF

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_min:
            val = arr[mask]
            if val >= INF:
                feasible = False
                break
            total += val
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: cand[0] for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_kix = 0
        best_val = INF
        m = best_mask
        while m:
            lsb = m & -m
            kix = lsb.bit_length() - 1
            val = adj_local[kix, idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and cand[kix] > 0 and best_kix == 0):
                best_val = val
                best_kix = kix
            m ^= lsb
        assign[item] = cand[best_kix]

    return assign


def _greedy_assignment(items, adj_local, cand, box):
    """Greedy order-level assignment followed by local search."""
    n = len(items)
    C = len(cand)
    INF = float("inf")

    assign = [0] * n
    used = set()

    for idx in range(n):
        best_kix = 0
        best_cost = INF
        for kix in range(C):
            val = adj_local[kix, idx]
            if val >= INF:
                continue
            total = val + (box[kix] if kix not in used else 0.0)
            if total < best_cost - 1e-12 or (total <= best_cost + 1e-12 and cand[kix] > 0 and best_kix == 0):
                best_cost = total
                best_kix = kix
        assign[idx] = best_kix
        used.add(best_kix)

    def total_cost(a):
        used_here = set(a)
        total = 0.0
        for kix in used_here:
            total += box[kix]
        for idx, kix in enumerate(a):
            val = adj_local[kix, idx]
            if val >= INF:
                return INF
            total += val
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for kix in range(C):
                if kix == old:
                    continue
                new = assign.copy()
                new[idx] = kix
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        for old_kix in list(set(assign)):
            if old_kix == 0:
                continue
            inds = [idx for idx, kix in enumerate(assign) if kix == old_kix]
            if not inds:
                continue
            for new_kix in range(C):
                if new_kix == old_kix:
                    continue
                new = assign.copy()
                for idx in inds:
                    new[idx] = new_kix
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {item: cand[assign[idx]] for idx, item in enumerate(items)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    rate = _extract_rate(artifact, inst)
    if rate is None or rate.shape != (K, I):
        rate = np.zeros((K, I), dtype=np.float64)

    adj_full = _compute_penalties(items, j, S_arr, inst, rate, t, T)

    cand = [0]
    for k in range(1, K):
        if np.any(np.isfinite(adj_full[k])):
            cand.append(k)

    C = len(cand)
    adj_local = np.zeros((C, len(items)), dtype=np.float64)
    box = [0.0] * C

    b_arr = np.asarray(inst.b, dtype=np.float64)
    for kix, k in enumerate(cand):
        adj_local[kix, :] = adj_full[k, :]
        box[kix] = float(b_arr[k, j])

    if C <= 12:
        return _exact_assignment(items, adj_local, cand, box)
    return _greedy_assignment(items, adj_local, cand, box)