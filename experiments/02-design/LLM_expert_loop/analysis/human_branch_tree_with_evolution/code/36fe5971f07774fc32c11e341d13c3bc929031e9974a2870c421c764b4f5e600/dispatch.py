# DISPATCH_STRATEGY: Decode the stored preferred_rate with the stored shadow_cap into
# (1) facility-level target scarcity penalties and (2) an item-level scarcity floor based
# on total remaining expected item demand vs total real stock. This keeps the Artifact
# contract while preventing free depletion of the last aggregate stock of a scarce item.
# Then solve an order-level assignment minimizing variable cost + scarcity penalty + per-used
# facility box fee. Tie-breaking prefers higher remaining stock for real facilities to
# preserve scarce supply.

import numpy as np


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
    """Sensible artifact-free fallback: no facility-specific targets, valid shadow cap."""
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


def _compute_demand_and_penalties(inst, S, pref_rate, shadow_cap, T_rem):
    """
    Compute item-level future-demand probability, facility target penalties, and an
    item-level aggregate-scarcity floor.  Facility 0 has zero penalty.
    """
    K, I = S.shape
    pen = np.zeros((K, I), dtype=np.float64)

    # Per-period probability that an ordered item appears in an order type.
    # Since periods are independent and at most one order arrives, summing per order-type
    # probabilities is the Bernoulli probability for that item in a period.
    item_p = np.zeros(I, dtype=np.float64)
    lam = np.asarray(inst.lam, dtype=np.float64)
    for q, items in enumerate(inst.order_types):
        prob_q = float(np.sum(lam[q]))
        if prob_q <= 0.0:
            continue
        for it in items:
            item_p[int(it)] += prob_q

    # Facility-level target scarcity penalty from the Artifact: lambda = shadow_cap * (1 - S/expected).
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                s = S[k, i]
                if s <= 0.0:
                    pen[k, i] = np.inf
                    continue
                expected = pref_rate[k, i] * T_rem
                if expected > 1e-12 and s < expected:
                    short = 1.0 - s / expected
                    pen[k, i] = shadow_cap * float(np.clip(short, 0.0, 1.0))

    # Item-level aggregate-scarcity floor: if total real stock of an item is below its
    # remaining expected demand, any use of that item's stock has opportunity cost.
    total_real_stock = np.sum(S[1:, :], axis=0)
    expected_item_demand = item_p * T_rem
    scarce_items = (total_real_stock > 0.0) & (expected_item_demand > 1e-12) & (total_real_stock < expected_item_demand)

    if np.any(scarce_items):
        item_floor = np.zeros(I, dtype=np.float64)
        shortage = 1.0 - total_real_stock[scarce_items] / expected_item_demand[scarce_items]
        item_floor[scarce_items] = shadow_cap * np.clip(shortage, 0.0, 1.0)

        for k in range(1, K):
            for i in range(I):
                if S[k, i] > 0.0 and item_floor[i] > pen[k, i]:
                    pen[k, i] = item_floor[i]

    return pen


def _order_exact(c, b, items, j, pen, S):
    """Exact subset DP over facilities for small K, with stock-aware tie-breaking."""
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

        if feasible:
            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and popcount[mask] < popcount[best_mask]
            ):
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

            better = False
            if v < best_v - 1e-12:
                better = True
            elif v <= best_v + 1e-12:
                if best_k == 0 and k > 0:
                    better = True
                elif k > 0 and best_k > 0:
                    if S[k, item] > S[best_k, item] + 1e-12:
                        better = True
                    elif S[best_k, item] > S[k, item] + 1e-12:
                        better = False
                    else:
                        better = k < best_k
                elif k == 0 and best_k > 0:
                    better = False
                elif best_k == 0 and k == 0:
                    better = k < best_k

            if better:
                best_v = v
                best_k = k
            m ^= lsb

        assign[int(item)] = int(best_k)

    return assign


def _order_greedy(c, b, items, j, pen, S):
    """Box-aware greedy assignment with local search and stock-aware tie-breaking."""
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

    for idx, item in enumerate(items):
        best_k = 0
        best_val = np.inf
        for k in range(K):
            val = item_cost[idx, k]
            if k not in used:
                val += box[k]

            better = False
            if val < best_val - 1e-12:
                better = True
            elif val <= best_val + 1e-12:
                if best_k == 0 and k > 0:
                    better = True
                elif k > 0 and best_k > 0:
                    if S[k, item] > S[best_k, item] + 1e-12:
                        better = True
                    elif S[best_k, item] > S[k, item] + 1e-12:
                        better = False
                    else:
                        better = k < best_k
                elif k == 0 and best_k > 0:
                    better = False
                elif best_k == 0 and k == 0:
                    better = k < best_k

            if better:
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

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref_rate, shadow_cap = _extract_artifact(artifact, K, I)
    if pref_rate is None or shadow_cap is None:
        pref_rate, shadow_cap = _fallback_guidance(inst, K, I)

    T_rem = max(1, int(T) - int(t))
    pen = _compute_demand_and_penalties(inst, S_arr, pref_rate, shadow_cap, T_rem)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if K <= 12:
        allocation = _order_exact(c, b, items, j, pen, S_arr)
    else:
        allocation = _order_greedy(c, b, items, j, pen, S_arr)

    # Safety: never return an infeasible real-facility assignment.
    for item in items:
        k = int(allocation.get(item, 0))
        if k < 0 or k >= K or (k > 0 and S_arr[k, item] <= 0.0):
            allocation[item] = 0
        else:
            allocation[item] = k

    return allocation