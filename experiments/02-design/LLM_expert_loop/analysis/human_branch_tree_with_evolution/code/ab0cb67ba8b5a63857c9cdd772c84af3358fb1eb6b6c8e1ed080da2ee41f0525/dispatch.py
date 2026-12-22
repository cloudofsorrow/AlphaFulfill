# DISPATCH_STRATEGY: Decode the fixed presolve Artifact's preferred_rate into a per-item
# scarcity penalty using the stored shadow_cap. Specifically, for each real facility k and
# item i, the remaining expected need is preferred_rate[k,i]*(T-t); if live stock is below
# that, a penalty of shadow_cap * (1 - S[k,i] / expected_need) is applied. Costs then become
# variable cost + decoded scarcity penalty, and we make an order-level assignment minimizing
# total item costs plus per-used-facility box fees. Real facilities with zero stock are
# forbidden. Exact subset DP is used for small K; otherwise greedy + local search.

def _extract_artifact(artifact, K, I):
    """Return a validated (preferred_rate, shadow_cap) pair or (None, None)."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None

    pref = data.get("preferred_rate")
    cap = data.get("shadow_cap")
    if pref is None or cap is None:
        return None, None

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
        cap_float = float(cap)
    except (TypeError, ValueError):
        return None, None

    if pref_arr.shape != (K, I):
        return None, None
    if not np.all(np.isfinite(pref_arr)):
        pref_arr = np.where(np.isfinite(pref_arr), pref_arr, 0.0)
    pref_arr = np.clip(pref_arr, 0.0, None)

    if not np.isfinite(cap_float) or cap_float <= 0.0:
        return None, None

    return pref_arr, cap_float


def _fallback_guidance(inst, K, I):
    """Sensible artifact-free fallback: no scarcity penalties, but a valid cap."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    cap = max(max_var_gap + max_box, 1e-6)
    rate = np.zeros((K, I), dtype=np.float64)
    return rate, cap


def _decode_scarcity_penalties(S, pref_rate, shadow_cap, T_rem):
    """Convert preferred_rate into per-facility-item scarcity penalties."""
    K, I = S.shape
    T_rem = float(max(1, int(T_rem)))
    pen = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        real_S = S[1:, :]
        real_rate = pref_rate[1:, :]
        real_pen = pen[1:, :]

        real_pen[real_S <= 0.0] = np.inf

        expected = real_rate * T_rem
        short = np.zeros_like(expected)
        scarce = (real_S > 0.0) & (expected > 1e-12) & (real_S < expected)
        short[scarce] = 1.0 - real_S[scarce] / expected[scarce]
        real_pen[scarce] = shadow_cap * np.clip(short[scarce], 0.0, 1.0)

    return pen


def _order_exact(c, b, items, j, pen):
    """Exact subset DP over facilities for small K."""
    K = c.shape[0]
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box = [float(b[k, j]) for k in range(K)]
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_cost = np.zeros((n, K), dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            val = float(c[k, item, j])
            if k > 0:
                val += pen[k, item]
            item_cost[idx, k] = val

    min_cost = np.full((limit, n), np.inf, dtype=np.float64)
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        for idx in range(n):
            v = min_cost[prev, idx]
            v2 = item_cost[idx, k]
            min_cost[mask, idx] = v if v < v2 else v2

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            v = min_cost[mask, idx]
            if not np.isfinite(v):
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
        return {int(item): 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            v = item_cost[idx, k]
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
            m ^= lsb
        assign[int(item)] = int(best_k)

    return assign


def _order_greedy(c, b, items, j, pen):
    """Greedy assignment with box-aware local search for larger K."""
    K = c.shape[0]
    n = len(items)

    box = [float(b[k, j]) for k in range(K)]
    item_cost = np.zeros((n, K), dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            val = float(c[k, item, j])
            if k > 0:
                val += pen[k, item]
            item_cost[idx, k] = val

    assign_idx = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_val = np.inf
        for k in range(K):
            val = item_cost[idx, k]
            if k not in used:
                val += box[k]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign_idx[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        facs = set(a)
        total = sum(box[k] for k in facs)
        for idx, k in enumerate(a):
            total += item_cost[idx, k]
        return total

    current = total_cost(assign_idx)

    improved = True
    passes = 0
    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(n):
            old_k = assign_idx[idx]
            for k in range(K):
                if k == old_k:
                    continue
                new_a = assign_idx.copy()
                new_a[idx] = k
                cost = total_cost(new_a)
                if cost < current - 1e-12:
                    assign_idx = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign_idx)
        for old_k in used_facs:
            item_indices = [idx for idx in range(n) if assign_idx[idx] == old_k]
            if not item_indices:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_a = assign_idx.copy()
                for idx in item_indices:
                    new_a[idx] = new_k
                cost = total_cost(new_a)
                if cost < current - 1e-12:
                    assign_idx = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {int(items[idx]): int(assign_idx[idx]) for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    pref_rate, shadow_cap = _extract_artifact(artifact, K, I)
    if pref_rate is None or shadow_cap is None:
        pref_rate, shadow_cap = _fallback_guidance(inst, K, I)

    T_rem = max(1, int(T - t))
    pen = _decode_scarcity_penalties(S_arr, pref_rate, shadow_cap, T_rem)

    c = np.asarray(inst.c)
    b = np.asarray(inst.b)

    if K <= 12:
        return _order_exact(c, b, items, j, pen)
    return _order_greedy(c, b, items, j, pen)