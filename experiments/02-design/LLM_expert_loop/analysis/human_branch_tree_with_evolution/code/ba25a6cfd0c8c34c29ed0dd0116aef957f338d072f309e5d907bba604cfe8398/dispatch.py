# DISPATCH_STRATEGY: Order-level assignment minimizing variable cost plus an
# inventory-coverage penalty derived from preferred_rate plus per-order box fees.
# The artifact's preferred_rate[k,i] is converted to a Lagrangian-style penalty:
# target_remaining = preferred_rate[k,i] * remaining_periods. If current stock is
# below target_remaining, the item is scarce and assigning it to real facility k
# is charged a penalty proportional to the shortage fraction times a cap derived
# from c and b. The assignment problem includes per-order box fees (exact DP for
# K <= 12, greedy + local search otherwise).


def _get_rate(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    pref = data.get("preferred_rate")
    if pref is None:
        return None
    try:
        rate = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None
    if rate.shape != (K, I):
        return None
    if not np.all(np.isfinite(rate)):
        return None
    return np.clip(rate, 0.0, None)


def _compute_lam(rate, S, R, inst):
    """Convert artifact target rates into approximate marginal inventory penalties."""
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)
    if rate is None or K <= 1:
        return lam

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    min_real = np.min(c[1:, :, :], axis=0)
    gap = np.maximum(0.0, c[0, :, :] - min_real)
    max_gap = float(np.max(gap)) if gap.size else 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_gap + max_box, 1e-6)

    target_remaining = rate[1:, :] * max(int(R), 1)
    stock = S[1:, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        frac = 1.0 - stock / np.maximum(target_remaining, 1e-12)
    frac = np.clip(frac, 0.0, 0.999999)

    valid = (stock > 1e-9) & (target_remaining > stock)
    lam[1:, :] = np.where(valid, shadow_cap * frac, 0.0)
    return lam


def _build_cost_matrix(items, j, S, rate, R, inst):
    K = S.shape[0]
    n = len(items)
    cost = np.full((K, n), np.inf, dtype=np.float64)
    lam = _compute_lam(rate, S, R, inst)

    for idx, item in enumerate(items):
        for k in range(K):
            if k > 0 and S[k, item] <= 1e-9:
                continue
            val = float(inst.c[k, item, j])
            if k > 0:
                val += lam[k, item]
            cost[k, idx] = val
    return cost, lam


def _assign_dp(cost, box, items):
    K, n = cost.shape
    limit = 1 << K
    dp = {0: 0.0}
    parent = {}

    for idx in range(n):
        ndp = {}
        for used_mask, cur_val in dp.items():
            for k in range(K):
                val = cost[k, idx]
                if not np.isfinite(val):
                    continue
                add_box = 0.0 if (used_mask >> k) & 1 else box[k]
                nv = cur_val + val + add_box
                nm = used_mask | (1 << k)
                if nm not in ndp or nv < ndp[nm]:
                    ndp[nm] = nv
                    parent[(idx, nm)] = (used_mask, k)
        dp = ndp

    if not dp:
        return {item: 0 for item in items}

    best_mask = min(dp, key=dp.get)
    mask = best_mask
    assign = {}
    for idx in range(n - 1, -1, -1):
        prev_mask, k = parent[(idx, mask)]
        assign[items[idx]] = int(k)
        mask = prev_mask
    return assign


def _assign_ls(cost, box, items, rng):
    K, n = cost.shape
    if n == 0:
        return {}

    assign = [0] * n
    used = {0}

    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = cost[k, idx]
            if not np.isfinite(val):
                continue
            val += 0.0 if k in used else box[k]
            if val < best_val - 1e-12 or (
                abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_val = val
                best_k = k
        assign[idx] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        u = set(a)
        total = sum(box[k] for k in u)
        for idx, k in enumerate(a):
            total += cost[k, idx]
        return total

    current = total_cost(assign)
    passes = 0

    while passes < 10:
        improved = False

        for idx in range(n):
            old_k = assign[idx]
            for k in range(K):
                if k == old_k:
                    continue
                if not np.isfinite(cost[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
                new_cost = total_cost(new_assign)
                if new_cost < current - 1e-12:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            passes += 1
            continue

        for old_k in sorted(set(assign)):
            indices = [idx for idx, k in enumerate(assign) if k == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                feasible = True
                for idx in indices:
                    if not np.isfinite(cost[new_k, idx]):
                        feasible = False
                        break
                    new_assign[idx] = new_k
                if not feasible:
                    continue
                new_cost = total_cost(new_assign)
                if new_cost < current - 1e-12:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break
        passes += 1

    return {items[idx]: int(assign[idx]) for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    if not items:
        return {}

    rate = _get_rate(artifact, K, I)
    R = max(int(T - t), 1)

    cost_matrix, _ = _build_cost_matrix(items, j, S_arr, rate, R, inst)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        alloc = _assign_dp(cost_matrix, box, items)
    else:
        alloc = _assign_ls(cost_matrix, box, items, rng)

    final = {}
    for item in items:
        k = alloc.get(item, 0)
        if not isinstance(k, int):
            k = int(k)
        if k < 0 or k >= K:
            k = 0
        if k > 0 and S_arr[k, item] <= 1e-9:
            k = 0
        final[item] = k

    return final