# DISPATCH_STRATEGY: Order-level assignment minimizing variable and box costs,
# with a stock-protection penalty derived from the artifact's preferred_rate
# targets. For each real facility-item, the target remaining use is
# preferred_rate[k,i] * (T-t). If current stock is below that target, using one
# unit is penalized by shadow_cap * (1 - S/target), which approximates the fluid
# Lagrangian shadow price. The assignment is solved by exhaustive subset search
# when the candidate facility set is small, and by greedy add/remove local
# search otherwise. Facility 0 is always available and is not stock-penalized.


def _get_artifact_settings(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None, False

    rate = data.get("preferred_rate")
    cap = data.get("shadow_cap")

    cap_ok = isinstance(cap, (int, float, np.floating, np.integer)) and np.isfinite(cap) and cap > 0

    if not isinstance(rate, np.ndarray):
        return None, cap if cap_ok else None, False
    if rate.shape != (K, I):
        return None, cap if cap_ok else None, False

    rate = np.asarray(rate, dtype=np.float64)
    if not np.all(np.isfinite(rate)):
        return None, cap if cap_ok else None, False

    rate = np.clip(rate, 0.0, None)
    return rate, cap if cap_ok else None, True


def _default_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.shape[0] > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return float(max(max_var_gap + max_box, 1e-6))


def _compute_penalties(rate, S, R, cap, items):
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if rate is None:
        return penalty

    cap = float(cap)
    for k in range(1, K):
        for i in items:
            target = float(rate[k, i]) * R
            stock = float(S[k, i])
            if target > 1e-8 and stock > 0.0 and stock < target:
                penalty[k, i] = cap * (1.0 - stock / target)

    return penalty


def _eval_subset(U, items, j, item_cost, b):
    total = 0.0
    used = set()
    assign = {}

    for idx, item in enumerate(items):
        best_k = -1
        best_v = float("inf")

        for k in U:
            v = float(item_cost[k, idx])
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k

        if best_k < 0 or best_v >= float("inf"):
            return float("inf"), {}

        total += best_v
        used.add(best_k)
        assign[item] = int(best_k)

    for k in used:
        total += float(b[k, j])

    return total, assign


def _search_assignment(candidates, items, j, item_cost, b):
    m = len(candidates)

    # Exact subset search for small candidate facility sets.
    if m <= 12:
        best_cost = float("inf")
        best_assign = {}

        for mask in range(1, 1 << m):
            U = set()
            for idx, k in enumerate(candidates):
                if mask & (1 << idx):
                    U.add(k)

            cost, assign = _eval_subset(U, items, j, item_cost, b)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

        return best_assign

    # Greedy add/remove local search for larger candidate facility sets.
    U = {0}
    cost, assign = _eval_subset(U, items, j, item_cost, b)

    changed = True
    while changed:
        changed = False

        # Add best facility while any addition improves effective cost.
        while True:
            best_add = None
            best_add_cost = cost
            best_add_assign = assign

            for k in candidates:
                if k in U:
                    continue
                cand = set(U)
                cand.add(k)
                c2, a2 = _eval_subset(cand, items, j, item_cost, b)
                if c2 < best_add_cost - 1e-12:
                    best_add = k
                    best_add_cost = c2
                    best_add_assign = a2

            if best_add is None:
                break

            U.add(best_add)
            cost = best_add_cost
            assign = best_add_assign
            changed = True

        # Remove best facility while any removal improves effective cost.
        while True:
            if len(U) <= 1:
                break

            best_rem = None
            best_rem_cost = cost
            best_rem_assign = assign

            for k in list(U):
                if len(U) <= 1:
                    break

                cand = set(U)
                cand.remove(k)
                c2, a2 = _eval_subset(cand, items, j, item_cost, b)
                if c2 < best_rem_cost - 1e-12:
                    best_rem = k
                    best_rem_cost = c2
                    best_rem_assign = a2

            if best_rem is None:
                break

            U.remove(best_rem)
            cost = best_rem_cost
            assign = best_rem_assign
            changed = True

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    rate, cap, valid = _get_artifact_settings(artifact, K, I)
    R = max(1, int(T) - int(t))

    penalty = np.zeros((K, I), dtype=np.float64)
    if valid:
        if cap is None:
            cap = _default_shadow_cap(inst)
        penalty = _compute_penalties(rate, S_arr, R, cap, items)

    n = len(items)
    item_cost = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        item_cost[0, idx] = float(c[0, item, j])

    for k in range(1, K):
        for idx, item in enumerate(items):
            if S_arr[k, item] > 0:
                item_cost[k, idx] = float(c[k, item, j]) + float(penalty[k, item])

    candidates = [0]
    for k in range(1, K):
        if any(S_arr[k, item] > 0 for item in items):
            candidates.append(k)

    allocation = _search_assignment(candidates, items, j, item_cost, b)

    if not allocation:
        allocation = {item: 0 for item in items}

    return allocation