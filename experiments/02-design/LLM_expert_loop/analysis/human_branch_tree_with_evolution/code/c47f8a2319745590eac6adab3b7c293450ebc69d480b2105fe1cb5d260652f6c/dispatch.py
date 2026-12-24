# DISPATCH_STRATEGY: Use the Artifact's preferred_rate as an item/facility future-usage rate.
# For each real facility/item, the remaining future mean after the current order is
# mu = preferred_rate[k,i] * max(0, T-t-1).  The scarcity add-on is an expected marginal
# future fallback cost: it equals the average future cost difference for that item
# (variable + box) times P(Poisson(mu) >= current stock).  This stockout probability is
# the expected increase in future fallback units caused by consuming one unit now.
# Assignment then minimizes current variable costs plus real per-order box fees, using
# exact subset enumeration for small K and greedy/local-search otherwise.

def _safe_preferred_rate(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if arr.shape != (K, I) or not np.all(np.isfinite(arr)):
        return np.zeros((K, I), dtype=np.float64)

    return np.maximum(arr, 0.0)


def _poisson_sf(s, mu):
    """P(Poisson(mu) >= s), with normal approximation for large mu."""
    if s <= 0:
        return 1.0
    if mu <= 0:
        return 0.0

    s_int = int(s)

    if mu > 30.0:
        z = (s_int - 0.5 - mu) / np.sqrt(mu)
        exp_term = np.exp(0.07056 * z * z * z + 1.5976 * z)
        return float(np.clip(1.0 / (1.0 + exp_term), 0.0, 1.0))

    if s_int > 200:
        return 0.0

    term = np.exp(-mu)
    cdf = term
    for k in range(1, s_int):
        term *= mu / k
        cdf += term
        if cdf > 1.0 - 1e-12:
            return 0.0

    return float(max(0.0, 1.0 - cdf))


def _build_effective_costs(items, j, S, c, b, preferred_rate, lam, order_types, t, T, K):
    remaining_after = max(0, T - t - 1)
    eff = np.full((len(items), K), np.inf, dtype=np.float64)

    # Upper bound used only as a cap for the expected future unit value.
    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    for idx, item in enumerate(items):
        eff[idx, 0] = float(c[0, item, j])

        unit_vals = np.zeros(K, dtype=np.float64)
        if K > 1:
            qs = [q2 for q2, items2 in enumerate(order_types) if item in items2]
            if qs:
                lam_sub = lam[qs]  # (m, J)
                w = float(lam_sub.sum())
                if w > 1e-15:
                    c0_item = c[0, item, :]                # (J,)
                    ck_item = c[1:, item, :]               # (K-1, J)
                    avg_var = np.einsum(
                        "mj,kj->k", lam_sub, c0_item[None, :] - ck_item
                    ) / w

                    b0_arr = b[0, :][None, :]              # (1, J)
                    bk_arr = b[1:, :]                      # (K-1, J)
                    avg_box = np.einsum(
                        "mj,kj->k", lam_sub, b0_arr - bk_arr
                    ) / w

                    vals = np.maximum(0.0, avg_var) + np.maximum(0.0, avg_box)
                    for kk in range(1, K):
                        unit_vals[kk] = min(shadow_cap, float(vals[kk - 1]))

        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0.0:
                continue

            val = float(c[k, item, j])
            mu = float(preferred_rate[k, item]) * remaining_after
            if mu > 0.0:
                p = _poisson_sf(stock, mu)
                if p > 0.0:
                    val += unit_vals[k] * p

            eff[idx, k] = val

    return eff


def _assign_exact(items, eff, box_vec, K):
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    box_sum = [0.0] * limit
    min_cost = np.full((limit, n), np.inf, dtype=np.float64)

    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb

        popcount[mask] = popcount[prev] + 1
        box_sum[mask] = box_sum[prev] + box_vec[k]
        min_cost[mask] = np.minimum(min_cost[prev], eff[:, k])

    best_mask = 1
    best_total = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask] + float(np.sum(min_cost[mask]))
        if total < best_total:
            best_total = total
            best_mask = mask

    if not np.isfinite(best_total) or best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = eff[idx, k]
            if val < best_c:
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = int(best_k)

    return assign


def _assign_greedy(items, eff, box_vec, K):
    n = len(items)
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf

        for k in range(K):
            if not np.isfinite(eff[idx, k]):
                continue
            val = eff[idx, k] + (box_vec[k] if k not in used else 0.0)
            if val < best_cost:
                best_cost = val
                best_k = k

        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box_vec[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += eff[idx, a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False

        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(eff[idx, k]):
                    continue

                new_a = assign.copy()
                new_a[item] = k
                cost = total_cost(new_a)

                if cost < current - 1e-12:
                    assign = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            passes += 1
            continue

        used_facs = list(set(assign.values()))
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_a = assign.copy()
                ok = True
                for item in items_old:
                    idx_item = items.index(item)
                    if not np.isfinite(eff[idx_item, new_k]):
                        ok = False
                        break
                    new_a[item] = new_k

                if not ok:
                    continue

                cost = total_cost(new_a)
                if cost < current - 1e-12:
                    assign = new_a
                    current = cost
                    improved = True
                    break

            if improved:
                break

        passes += 1

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S, dtype=np.float64)
    c_np = np.asarray(inst.c, dtype=np.float64)
    b_np = np.asarray(inst.b, dtype=np.float64)
    lam_np = np.asarray(inst.lam, dtype=np.float64)

    K = S_np.shape[0]
    I = S_np.shape[1]

    preferred_rate = _safe_preferred_rate(artifact, K, I)
    eff = _build_effective_costs(
        items,
        j,
        S_np,
        c_np,
        b_np,
        preferred_rate,
        lam_np,
        inst.order_types,
        t,
        T,
        K,
    )

    box_vec = [float(b_np[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 200:
        return _assign_exact(items, eff, box_vec, K)

    return _assign_greedy(items, eff, box_vec, K)