# DISPATCH_STRATEGY: Lagrangian target-rate valuation plus order-level box-fee optimization.
# preferred_rate[k,i] is the expected per-period target for real facility k and item i.
# We reconstruct a capacity shadow price from the same global shadow cap used by presolve:
#     C = max_{i,j}(c[0,i,j]-min_{k>0} c[k,i,j]) + max_{k,j} b[k,j].
# For each real facility-item with stock, the deterministic marginal value is
#     raw = min(item_replacement_cap, C * max(0, 1 - S[k,i] / (rate * H))),
# where H = max(T-t-1,0) is future periods. item_replacement_cap is the maximum
# fallback cost premium for that facility-item plus the global max box fee, so a
# unit is never valued above what a replacement would cost.
# A normal-tail stockout-probability hazard is also computed from the same
# target-rate process and the max of the two penalties is used. Assignment then
# minimizes current variable costs + penalties + per-used-facility box fees with
# exact subset DP for K<=12 and greedy/local search for larger K.
def _extract_preferred_rate(artifact, K, I):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    pr = data.get("preferred_rate")
    if pr is None or not isinstance(pr, (np.ndarray, list, tuple)):
        return None
    try:
        pr = np.array(pr, dtype=np.float64, copy=True)
    except (ValueError, TypeError):
        return None
    if pr.ndim != 2 or pr.shape[0] != K or pr.shape[1] != I:
        return None
    if not np.all(np.isfinite(pr)):
        return None
    pr[0, :] = 0.0
    return pr


def _compute_dynamic_penalties(inst, S, items, j, t, T, preferred_rate):
    K = int(inst.n_facilities)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    Sf = np.asarray(S, dtype=np.float64)
    S0f = np.asarray(inst.S, dtype=np.float64)

    H = max(T - t - 1, 0)

    # Same global shadow cap used by presolve.
    if K > 1:
        min_real = np.min(c[1:, :, :], axis=0)  # (I, J)
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    penalties = {}

    for i in items:
        pen_i = {}
        for k in range(1, K):
            if Sf[k, i] <= 1e-9:
                continue

            r = preferred_rate[k, i]
            if r <= 0.0 or H <= 0:
                pen_i[k] = 0.0
                continue

            s = Sf[k, i]
            s0 = S0f[k, i]

            # Per facility-item replacement cap, independent of the current
            # region, because the stock protects future orders from all regions.
            gap_max = float(np.max(np.maximum(0.0, c[0, i, :] - c[k, i, :])))
            item_cap = max(gap_max + max_box, 1e-6)
            if item_cap <= 1e-6:
                pen_i[k] = 0.0
                continue

            remaining_target = r * H
            if remaining_target <= 1e-12:
                pen_i[k] = 0.0
                continue

            raw = shadow_cap * max(0.0, 1.0 - s / remaining_target)
            if raw > item_cap:
                raw = item_cap

            price0 = shadow_cap * max(0.0, 1.0 - s0 / max(r * T, 1e-12))
            if price0 > item_cap:
                price0 = item_cap

            penalty = raw

            if price0 > 1e-9:
                mu0 = r * T
                muc = remaining_target

                p0 = 0.5 * math.erfc(
                    (s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12))
                )
                pc = 0.0
                if muc > 0.0:
                    pc = 0.5 * math.erfc(
                        (s - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12))
                    )

                if p0 > 1e-6:
                    hazard = price0 * pc / p0
                    if hazard < 0.0:
                        hazard = 0.0
                    elif hazard > item_cap:
                        hazard = item_cap
                    if hazard > penalty:
                        penalty = hazard

            pen_i[k] = penalty

        penalties[i] = pen_i

    return penalties


def _solve_exact(items, feasible, base_cost, box):
    K = len(box)
    size = 1 << K
    inf = float("inf")

    dp = [inf] * size
    dp[0] = 0.0

    for idx, item in enumerate(items):
        new = [inf] * size
        feas = feasible[idx]
        for mask in range(size):
            val = dp[mask]
            if val >= inf:
                continue
            for k in feas:
                nm = mask | (1 << k)
                add = base_cost[idx][k]
                if not (mask & (1 << k)):
                    add += box[k]
                cand = val + add
                if cand < new[nm]:
                    new[nm] = cand
        dp = new

    best_mask = 0
    best_cost = dp[0]
    for mask in range(1, size):
        if dp[mask] < best_cost - 1e-12:
            best_cost = dp[mask]
            best_mask = mask

    if best_cost >= inf:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = inf
        for k in feasible[idx]:
            if best_mask & (1 << k):
                val = base_cost[idx][k]
                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
        assign[item] = best_k

    return assign


def _solve_heuristic(items, feasible, base_cost, box):
    K = len(box)
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_c = float("inf")
        for k in feasible[idx]:
            val = base_cost[idx][k] + (0.0 if k in used else box[k])
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = 0.0
        for k in used_facs:
            total += box[k]
        for idx, item in enumerate(items):
            total += base_cost[idx][a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
            for k in feasible[idx]:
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
            affected = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            if not affected:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(new_k not in feasible[idx] for idx in affected):
                    continue
                new_assign = assign.copy()
                for idx in affected:
                    new_assign[items[idx]] = new_k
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

    K = int(inst.n_facilities)
    I = int(S.shape[1])

    preferred = _extract_preferred_rate(artifact, K, I)
    if preferred is None:
        preferred = np.zeros((K, I), dtype=np.float64)

    penalties = _compute_dynamic_penalties(inst, S, items, j, t, T, preferred)

    feasible = []
    base_cost = []

    for idx, item in enumerate(items):
        row = [float("inf")] * K
        feas = [0]
        row[0] = float(inst.c[0, item, j])

        for k in range(1, K):
            if S[k, item] > 1e-9:
                pen = penalties.get(item, {}).get(k, 0.0)
                row[k] = float(inst.c[k, item, j]) + pen
                feas.append(k)

        feasible.append(feas)
        base_cost.append(row)

    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        assign = _solve_exact(items, feasible, base_cost, box)
    else:
        assign = _solve_heuristic(items, feasible, base_cost, box)

    for idx, item in enumerate(items):
        if item not in assign or assign[item] not in feasible[idx]:
            assign[item] = 0

    return assign