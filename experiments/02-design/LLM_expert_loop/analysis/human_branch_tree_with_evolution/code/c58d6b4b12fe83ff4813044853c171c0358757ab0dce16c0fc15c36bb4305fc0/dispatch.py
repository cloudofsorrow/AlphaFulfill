# DISPATCH_STRATEGY: Use the fixed presolve's preferred_rate as a per-period target for each
# real facility/item.  The opportunity cost of using a real unit is a linear scarcity penalty
# equal to the global shadow cap times the shortfall of current stock relative to the remaining
# target, where remaining target is preferred_rate * (the number of future periods after the
# current arrival).  The order is then assigned exactly when the facility set is small enough,
# otherwise via a stronger candidate set and, if necessary, a multi-start greedy local-search
# assignment.  The assignment explicitly minimizes variable cost + scarcity penalty + per-order
# facility box fees.

def _global_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        min_real = np.min(c[1:], axis=0)
        max_gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        max_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_gap + max_box, 1e-6)


def _solve_assignment_exact(cost_matrix, box_fees, items, rng=None):
    K = cost_matrix.shape[0]
    n = len(items)
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_fees[k]

    best_assign = None
    best_cost = float("inf")

    for mask in range(1, limit):
        if box_sum[mask] >= best_cost:
            continue

        total = box_sum[mask]
        assign = {}
        feasible = True

        for idx, item in enumerate(items):
            best_k = -1
            best_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = cost_matrix[k, idx]

                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
                m -= lsb

            if best_k < 0 or not np.isfinite(best_c):
                feasible = False
                break

            total += best_c
            if total >= best_cost:
                feasible = False
                break

            assign[item] = best_k

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_assign = assign

    if best_assign is None:
        return {item: 0 for item in items}
    return best_assign


def _solve_assignment_greedy(cost_matrix, box_fees, items, rng=None):
    K = cost_matrix.shape[0]
    n = len(items)
    item_to_idx = {item: idx for idx, item in enumerate(items)}

    def total_cost(assign):
        used = set()
        total = 0.0
        for idx, item in enumerate(items):
            k = assign[item]
            used.add(k)
            total += cost_matrix[k, idx]
        for k in used:
            total += box_fees[k]
        return total

    def build(order_items):
        assign = {}
        used = set()
        for item in order_items:
            idx = item_to_idx[item]
            best_k = 0
            best_c = float("inf")
            for k in range(K):
                val = cost_matrix[k, idx]
                if not np.isfinite(val):
                    continue
                cand = val + (0.0 if k in used else box_fees[k])
                if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = cand
                    best_k = k
            assign[item] = best_k
            used.add(best_k)
        return assign

    def improve(assign):
        current = total_cost(assign)
        improved = True
        passes = 0

        while improved and passes < 8:
            improved = False
            passes += 1

            # Single-item moves.
            for idx, item in enumerate(items):
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    if not np.isfinite(cost_matrix[k, idx]):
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

            # Move every item currently using one facility to another facility.
            used_facs = set(assign.values())
            for old_k in used_facs:
                items_old = [item for item in items if assign[item] == old_k]
                if not items_old:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    ok = True
                    for item in items_old:
                        idx = item_to_idx[item]
                        if not np.isfinite(cost_matrix[new_k, idx]):
                            ok = False
                            break
                    if not ok:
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

        return assign, current

    best_assign = None
    best_cost = float("inf")

    orders = [list(items)]
    if rng is not None:
        for _ in range(3):
            perm = list(items)
            rng.shuffle(perm)
            orders.append(perm)

    for order_items in orders:
        assign = build(order_items)
        assign, cost = improve(assign)

        all0 = {item: 0 for item in items}
        cost0 = total_cost(all0)
        if cost0 < cost - 1e-12:
            assign = all0
            cost = cost0

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign if best_assign is not None else {item: 0 for item in items}


def _solve_assignment(cost_matrix, box_fees, items, rng=None):
    K = cost_matrix.shape[0]
    n = len(items)

    if K <= 12:
        return _solve_assignment_exact(cost_matrix, box_fees, items, rng)

    candidates = [0]

    # Per item: best facilities by adjusted item cost and by item cost + box.
    for idx in range(n):
        vals = []
        for k in range(1, K):
            v = cost_matrix[k, idx]
            if np.isfinite(v):
                vals.append((float(v), k))
        vals.sort(key=lambda x: x[0])

        for _, k in vals[:4]:
            if k not in candidates:
                candidates.append(k)

        vals2 = sorted((float(v) + float(box_fees[k]), k) for v, k in vals)
        for _, k in vals2[:4]:
            if k not in candidates:
                candidates.append(k)

    # Also include facilities that are attractive if all items were assigned to them.
    global_scores = []
    for k in range(1, K):
        total = float(box_fees[k])
        ok = True
        for idx in range(n):
            v = cost_matrix[k, idx]
            if not np.isfinite(v):
                ok = False
                break
            total += float(v)
        if ok:
            global_scores.append((total, k))
    global_scores.sort(key=lambda x: x[0])

    for _, k in global_scores[:6]:
        if k not in candidates:
            candidates.append(k)

    # If too many candidates, keep the best 12 using a combination of total finite cost
    # and individual usefulness.
    if len(candidates) > 12:
        scored = []
        for k in candidates:
            s = float(box_fees[k])
            finite = 0
            for idx in range(n):
                v = cost_matrix[k, idx]
                if np.isfinite(v):
                    s += float(v)
                    finite += 1
                else:
                    s += 1e9
            scored.append((s, -finite, k))
        scored.sort(key=lambda x: (x[0], x[1]))
        candidates = [0] + [k for _, _, k in scored if k != 0][:11]

    if len(candidates) <= 12:
        candidates = sorted(candidates)
        sub_cost = np.full((len(candidates), n), np.inf, dtype=np.float64)
        for row, k in enumerate(candidates):
            for col in range(n):
                sub_cost[row, col] = cost_matrix[k, col]
        sub_box = [box_fees[k] for k in candidates]
        sub_assign = _solve_assignment_exact(sub_cost, sub_box, items, rng)
        return {item: candidates[sub_assign[item]] for item in items}

    return _solve_assignment_greedy(cost_matrix, box_fees, items, rng)


def _build_cost_matrix(c, j, items, S, pref, remaining_periods, shadow_cap):
    K = S.shape[0]
    n = len(items)
    cost = np.full((K, n), np.inf, dtype=np.float64)

    for k in range(K):
        for idx, item in enumerate(items):
            var = float(c[k, item, j])
            if not np.isfinite(var):
                cost[k, idx] = np.inf
                continue

            if k == 0:
                cost[k, idx] = var
                continue

            stock = float(S[k, item])
            if not np.isfinite(stock) or stock <= 0:
                continue

            penalty = 0.0
            if pref is not None and remaining_periods > 0:
                r = float(pref[k, item])
                if np.isfinite(r) and r > 0.0:
                    target = r * remaining_periods
                    if target > 1e-12:
                        coverage = stock / target
                        if coverage < 1.0:
                            penalty = shadow_cap * (1.0 - coverage)
                            if penalty > shadow_cap:
                                penalty = shadow_cap
                            if penalty < 0.0:
                                penalty = 0.0

            cost[k, idx] = var + penalty

    return cost


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    c = np.asarray(inst.c)
    b = np.asarray(inst.b)

    K = S.shape[0]
    I = S.shape[1]

    pref = None
    ad = artifact_data(artifact, default=None)
    if isinstance(ad, dict):
        raw = ad.get("preferred_rate")
        if raw is not None:
            arr = np.asarray(raw)
            if arr.ndim == 2 and arr.shape[0] == K and arr.shape[1] == I:
                try:
                    pref = np.nan_to_num(
                        arr.astype(np.float64, copy=False),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                except (TypeError, ValueError):
                    pref = None

    shadow_cap = _global_shadow_cap(inst)

    # This dispatch is called on an already-observed arrival at period t.  The inventory
    # used by the current order affects future periods t+1, ..., T-1 only.
    future_periods = max(0, int(T) - int(t) - 1)

    cost_matrix = _build_cost_matrix(c, j, items, S, pref, future_periods, shadow_cap)
    box_fees = [float(b[k, j]) for k in range(K)]

    allocation = _solve_assignment(cost_matrix, box_fees, items, rng)

    for item in items:
        if item not in allocation:
            allocation[item] = 0

    return allocation