# DISPATCH_STRATEGY: Use the presolve artifact's preferred_rate and shadow_cap to reconstruct
# per-unit scarcity penalties for real facility-item stock over the remaining future after the
# current arriving order. For each real facility k and item i, the future target is
# preferred_rate[k,i] * (T - t - 1), capped by the actual expected future demand for that item.
# If current stock is below target, add shadow_cap * min(0.999999, 1 - stock/target) to the
# item's variable cost. Then choose a complete order-level assignment minimizing variable plus
# scarcity costs plus the per-order box fee for every used facility, so consolidation incentives
# are preserved. Facility 0 remains an always-available fallback.

import numpy as np


def _load_artifact(artifact, K, I, items):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None

    pr_raw = data.get("preferred_rate")
    sc_raw = data.get("shadow_cap")
    if pr_raw is None or sc_raw is None:
        return None, None

    try:
        pr = np.asarray(pr_raw, dtype=np.float64)
    except Exception:
        return None, None

    if pr.shape != (K, I):
        return None, None

    if K > 1 and items:
        rel = pr[1:, items]
        if not np.all(np.isfinite(rel)) or np.any(rel < 0.0):
            return None, None

    try:
        sc = float(sc_raw)
    except Exception:
        return None, None

    if not np.isfinite(sc) or sc <= 0.0:
        return None, None

    return pr, sc


def _future_item_demand(inst, items, R):
    """Expected future arrivals for each current item over R future periods."""
    if R <= 0:
        return np.zeros(len(items), dtype=np.float64)

    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    item_index = {item: idx for idx, item in enumerate(items)}
    dem = np.zeros(len(items), dtype=np.float64)

    for q2 in range(len(inst.order_types)):
        for item in inst.order_types[q2]:
            idx = item_index.get(item)
            if idx is None:
                continue
            for j2 in range(J):
                dem[idx] += lam[q2, j2]

    dem *= R
    return dem


def _exact_assignment(items, unit_cost, box):
    K = unit_cost.shape[0]
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best_unit = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                v = unit_cost[k, idx]
                if v < best_unit:
                    best_unit = v
                m ^= lsb

            if best_unit >= float("inf"):
                feasible = False
                break

            total += best_unit
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            v = unit_cost[k, idx]
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
            m ^= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(items, unit_cost, box):
    K = unit_cost.shape[0]
    n = len(items)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = -1
        best_val = float("inf")
        for k in range(K):
            v = unit_cost[k, idx]
            if v >= float("inf"):
                continue
            add = 0.0 if k in used else box[k]
            cand = v + add
            if cand < best_val - 1e-12 or (cand <= best_val + 1e-12 and k > 0 and (best_k < 0 or best_k == 0)):
                best_val = cand
                best_k = k

        if best_k < 0:
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    def _cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += unit_cost[a[item], idx]
        return total

    current = _cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if unit_cost[k, idx] >= float("inf"):
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _cost(new_assign)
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
            idxs = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            if not idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue

                possible = True
                for idx in idxs:
                    if unit_cost[new_k, idx] >= float("inf"):
                        possible = False
                        break
                if not possible:
                    continue

                new_assign = assign.copy()
                for idx in idxs:
                    new_assign[items[idx]] = new_k

                cost = _cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def _choose_assignment(items, unit_cost, box):
    if unit_cost.shape[0] <= 12:
        return _exact_assignment(items, unit_cost, box)
    return _greedy_assignment(items, unit_cost, box)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S, dtype=np.float64)
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    K = int(inst.n_facilities)
    I = S_np.shape[1]
    n = len(items)

    box = [float(b_arr[k, j]) for k in range(K)]

    preferred_rate, shadow_cap = _load_artifact(artifact, K, I, items)

    # Future periods after the current arriving order is consumed.
    R = float(max(0.0, T - t - 1))

    if preferred_rate is not None and R > 0:
        dem_future = _future_item_demand(inst, items, R)
    else:
        dem_future = np.zeros(n, dtype=np.float64)

    unit_cost = np.full((K, n), np.inf, dtype=np.float64)

    # Facility 0 is always available with no stock restriction.
    for idx, item in enumerate(items):
        unit_cost[0, idx] = float(c_arr[0, item, j])

    if preferred_rate is not None:
        for k in range(1, K):
            for idx, item in enumerate(items):
                stock = S_np[k, item]
                if stock <= 0:
                    continue

                target = preferred_rate[k, item] * R
                if target > dem_future[idx]:
                    target = dem_future[idx]

                if target > 1e-12:
                    frac = 1.0 - stock / target
                    if frac > 0.0:
                        if frac > 0.999999:
                            frac = 0.999999
                        lam = shadow_cap * frac
                    else:
                        lam = 0.0
                else:
                    lam = 0.0

                unit_cost[k, idx] = float(c_arr[k, item, j]) + lam
    else:
        # Robust fallback: immediate cost only, respecting current availability.
        for k in range(1, K):
            for idx, item in enumerate(items):
                if S_np[k, item] > 0:
                    unit_cost[k, idx] = float(c_arr[k, item, j])

    allocation = _choose_assignment(items, unit_cost, box)

    # Safety: never return a real facility where the local current inventory is exhausted.
    available = S_np.copy()
    for idx, item in enumerate(items):
        k = allocation.get(item, 0)
        if k > 0 and available[k, item] <= 0:
            k = 0
            allocation[item] = 0
        if k > 0:
            available[k, item] -= 1

    return allocation