# DISPATCH_STRATEGY: Use the artifact's preferred_rate as a per-period usage target.
# For each available real facility/item, the dispatch penalty is a 50/50 mix of:
#   1) old = order-local shadow price * max(0, 1 - stock / remaining_target)
#   2) a hazard term anchored by the initial stock, current stock, and the
#      normal-tailed stockout probability implied by the planned usage rate.
# The order-local shadow price is max over current-order variable-cost gaps and
# box fees, not a global shadow cap. Then solve an order-level assignment that
# charges each used facility's box fee exactly once (exact subset enumeration
# for small candidates, greedy/local-search otherwise). Facility 0 is fallback.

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

    # Try to align by provided id arrays if the shape is not directly (K,I).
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


def _erfc(x):
    """erfc using math if available, otherwise a numerically stable polynomial fallback."""
    try:
        return math.erfc(x)
    except (NameError, AttributeError):
        pass

    x = float(x)
    y = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * y)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erfc_pos = poly * np.exp(-y * y)
    if x >= 0.0:
        return erfc_pos
    return 2.0 - erfc_pos


def _compute_penalties(inst, items, j, S_arr, rate, t, T):
    """Build adjusted per-item/facility costs using the hybrid stockout heuristic."""
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)

    K = S_arr.shape[0]
    T_total = max(int(T), 1)
    R = max(int(T) - int(t), 0)

    # Order-local scale: max variable gap among current-order available real
    # facility/item pairs, max box fee, or 1e-6.
    max_gap = 0.0
    for idx, item in enumerate(items):
        c0 = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 1e-9:
                diff = c0 - float(c_arr[k, item, j])
                if diff > max_gap:
                    max_gap = diff

    max_box = 0.0
    box_col = b_arr[:, j]
    if box_col.size > 0:
        max_box = float(np.max(box_col))
        if max_box < 0.0:
            max_box = 0.0

    scale = max(max_gap, max_box, 1e-6)

    adj = np.full((K, len(items)), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        # Facility 0 is always available and has zero inventory penalty.
        adj[0, idx] = float(c_arr[0, item, j])

        for k in range(1, K):
            s = float(S_arr[k, item])
            if s <= 1e-9:
                continue

            r = float(rate[k, item])
            s0 = float(S0[k, item])

            old = 0.0
            if r > 1e-12 and R > 0:
                target_rem = r * R
                if target_rem > 1e-12:
                    frac = max(0.0, 1.0 - s / target_rem)
                    old = scale * min(frac, 1.0)

            u = min(r, s0 / max(T_total, 1))
            price0 = scale * max(0.0, 1.0 - s0 / max(r * T_total, 1e-12))

            penalty = old

            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * T_total
                muc = u * max(int(T) - int(t) - 1, 0)

                denom0 = max(2.0 * mu0, 1e-12)
                p0 = 0.5 * _erfc((s0 - 0.5 - mu0) / np.sqrt(denom0))

                if muc > 0.0:
                    denomc = max(2.0 * muc, 1e-12)
                    pc = 0.5 * _erfc((s - 0.5 - muc) / np.sqrt(denomc))
                else:
                    pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalty = 0.5 * old + 0.5 * hazard

            adj[k, idx] = float(c_arr[k, item, j]) + penalty

    return adj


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
        used_here = set()
        total = 0.0
        for kix in a:
            used_here.add(kix)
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

        for old in list(set(assign)):
            if old == 0:
                continue
            inds = [idx for idx, kix in enumerate(assign) if kix == old]
            if not inds:
                continue
            for new_kix in range(C):
                if new_kix == old:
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

    adj_full = _compute_penalties(inst, items, j, S_arr, rate, t, T)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    cand = [0]
    for k in range(1, K):
        if np.any(np.isfinite(adj_full[k])):
            cand.append(k)

    C = len(cand)
    adj_local = np.zeros((C, len(items)), dtype=np.float64)
    box = [0.0] * C

    for kix, k in enumerate(cand):
        adj_local[kix, :] = adj_full[k, :]
        box[kix] = float(b_arr[k, j])

    if C <= 12:
        return _exact_assignment(items, adj_local, cand, box)
    else:
        return _greedy_assignment(items, adj_local, cand, box)