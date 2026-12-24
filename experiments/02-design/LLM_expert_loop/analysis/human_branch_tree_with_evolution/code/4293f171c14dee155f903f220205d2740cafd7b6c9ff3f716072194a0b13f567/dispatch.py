# DISPATCH_STRATEGY:
# Use the presolve artifact's preferred_rate[k, i] as an expected per-period target
# for future usage of facility k for item i. For the remaining future periods after
# the current order, compute future_need = preferred_rate[k, i] * max(0, T-t-1).
# Using a real facility now reduces its stock by one, so we penalize assignments that
# leave stock below future_need. The penalty is scaled by the artifact shadow_cap and
# the size of the projected shortage. We then solve an order-level assignment problem
# including per-order box fees, either exactly for small numbers of facilities or by
# greedy/local search otherwise. The artifact is therefore the primary signal for
# scarcity, while immediate item costs and box fees are handled order-level.

def _load_preferred_rate(artifact, K, I):
    """Return a validated preferred_rate array and shadow_cap from the artifact."""
    pref = np.zeros((K, I), dtype=np.float64)
    shadow = 0.0

    raw = artifact_data(artifact, {})
    if isinstance(raw, dict):
        shadow_candidate = raw.get("shadow_cap", 0.0)
        try:
            shadow = float(shadow_candidate)
        except (TypeError, ValueError):
            shadow = 0.0
        if not np.isfinite(shadow) or shadow < 0.0:
            shadow = 0.0

        pref_candidate = raw.get("preferred_rate")
        if pref_candidate is not None:
            pref_arr = np.asarray(pref_candidate, dtype=np.float64)
            if pref_arr.shape == (K, I):
                pref = np.nan_to_num(pref_arr, nan=0.0, posinf=0.0, neginf=0.0)
                pref = np.clip(pref, 0.0, None)

    # Facility 0 is the fallback and should never be assigned a real target rate.
    pref[0, :] = 0.0
    return pref, shadow


def _build_adjusted_costs(inst, S, order_items, j, pref, shadow, t, T):
    """Build item-facility costs including a future-shortage penalty."""
    K = S.shape[0]
    n = len(order_items)
    adj = np.full((n, K), np.inf, dtype=np.float64)
    future_periods = max(0, T - t - 1)

    for idx, item in enumerate(order_items):
        for k in range(K):
            # Real facilities with no stock are not available; fallback always is.
            if k != 0 and S[k, item] <= 0:
                continue

            val = float(inst.c[k, item, j])

            if k > 0 and shadow > 0.0:
                target_future = float(pref[k, item]) * future_periods
                stock_after = float(S[k, item]) - 1.0
                shortage = max(0.0, target_future - stock_after)
                if shortage > 0.0:
                    denom = max(1.0, target_future)
                    risk = min(1.0, shortage / denom)
                    val += shadow * risk

            adj[idx, k] = val

    return adj


def _solve_exact(inst, S, j, order_items, adj):
    """Exact subset enumeration over facilities for small K."""
    K = S.shape[0]
    n = len(order_items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = np.zeros(limit, dtype=np.float64)
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(inst.b[k, j])

    best_mask = 1
    best_total = np.inf

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = float(box_sum[mask])
        if total >= best_total:
            continue

        feasible = True
        for idx in range(n):
            best_val = np.inf
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                val = adj[idx, k]
                if val < best_val:
                    best_val = val
                mm ^= lsb

            if not np.isfinite(best_val):
                feasible = False
                break

            total += best_val
            if total >= best_total:
                feasible = False
                break

        if feasible and total < best_total - 1e-12:
            best_total = total
            best_mask = mask

    # Recover an assignment using the chosen subset of facilities.
    assignment = {}
    for idx, item in enumerate(order_items):
        best_k = 0
        best_val = np.inf
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            if k == 0 or S[k, item] > 0:
                val = adj[idx, k]
                if val < best_val - 1e-12 or (
                    abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_val = val
                    best_k = k
            mm ^= lsb
        assignment[item] = best_k

    return assignment


def _solve_greedy(inst, S, j, order_items, adj):
    """Greedy order-level assignment with local improvements for larger K."""
    K = S.shape[0]
    n = len(order_items)
    box = [float(inst.b[k, j]) for k in range(K)]

    assignment = {}
    used = set()

    # Greedy initial construction with box-fee awareness.
    for idx, item in enumerate(order_items):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            if k != 0 and S[k, item] <= 0:
                continue
            val = float(adj[idx, k]) + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (
                val <= best_cost + 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = val
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    def total_cost(assign):
        used_set = set(assign.values())
        total = sum(box[k] for k in used_set)
        for idx, item in enumerate(order_items):
            total += float(adj[idx, assign[item]])
        return total

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        # Single-item moves.
        for idx, item in enumerate(order_items):
            old = assignment[item]
            for k in range(K):
                if k == old:
                    continue
                if k != 0 and S[k, item] <= 0:
                    continue
                new_assign = assignment.copy()
                new_assign[item] = k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assignment = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge moves: move all items currently assigned to one facility to another.
        used_facs = set(assignment.values())
        for old_k in used_facs:
            items_old = [item for item in order_items if assignment[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue

                can_move = True
                for it in items_old:
                    if new_k != 0 and S[new_k, it] <= 0:
                        can_move = False
                        break
                if not can_move:
                    continue

                new_assign = assignment.copy()
                for it in items_old:
                    new_assign[it] = new_k

                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assignment = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for order type q to region j."""
    K = S.shape[0]
    I = S.shape[1]
    order_items = list(inst.order_types[q])

    if not order_items:
        return {}

    pref, shadow = _load_preferred_rate(artifact, K, I)
    adj = _build_adjusted_costs(inst, S, order_items, j, pref, shadow, t, T)

    if K <= 12:
        allocation = _solve_exact(inst, S, j, order_items, adj)
    else:
        allocation = _solve_greedy(inst, S, j, order_items, adj)

    return {int(item): int(k) for item, k in allocation.items()}