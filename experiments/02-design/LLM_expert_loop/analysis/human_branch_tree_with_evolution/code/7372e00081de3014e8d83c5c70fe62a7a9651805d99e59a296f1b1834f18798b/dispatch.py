# DISPATCH_STRATEGY: Use the presolve Artifact's preferred_rate and shadow_cap as a future-inventory
# opportunity-cost signal. For each real facility k and item i, compute remaining future periods as
# R = max(0, T - t - 1), so the already-observed current arrival is excluded. If current stock is below
# the remaining target preferred_rate[k, i] * R, assigning item i to k carries a future shortage penalty.
# The order-level optimizer then chooses facilities to minimize adjusted item costs plus per-facility box fees.

import numpy as np


INF = float("inf")


def _get_artifact_guidance(artifact, K, I):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if not isinstance(pref, (np.ndarray, list, tuple)):
        return None

    pref_arr = np.asarray(pref, dtype=np.float64)
    if pref_arr.shape != (K, I):
        return None
    if not np.isfinite(pref_arr).all():
        return None
    if float(np.min(pref_arr)) < 0.0:
        return None

    sc = data.get("shadow_cap")
    if not np.isscalar(sc):
        return None
    shadow_cap = float(sc)
    if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        return None

    offset = data.get("future_horizon_offset", 1)
    if not np.isscalar(offset):
        offset = 1
    offset = int(offset)
    if offset < 0:
        offset = 0

    return {
        "preferred_rate": pref_arr,
        "shadow_cap": shadow_cap,
        "offset": offset,
    }


def _build_adjusted_costs(items, j, S, inst, future):
    K = S.shape[0]
    c = inst.c
    box = [float(inst.b[k, j]) for k in range(K)]

    adj = []
    for item in items:
        row = []
        for k in range(K):
            cost = float(c[k, item, j])
            if not np.isfinite(cost):
                row.append(INF)
                continue

            if k > 0:
                if float(S[k, item]) <= 1e-9:
                    row.append(INF)
                    continue
                fv = float(future[k, item])
                if np.isfinite(fv):
                    cost += fv
            row.append(cost)
        adj.append(row)

    return adj, box


def _solve_exact_order_assignment(items, adj, box):
    K = len(box)
    n = len(items)
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = INF

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for p in range(n):
            mm = mask
            minc = INF
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                val = adj[p][k]
                if val < minc:
                    minc = val
                mm ^= lsb

            if minc >= INF:
                feasible = False
                break

            total += minc
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    assign = {}
    if best_mask == 0:
        for item in items:
            assign[item] = 0
        return assign

    for p, item in enumerate(items):
        mm = best_mask
        best_k = 0
        best_c = INF
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            val = adj[p][k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            mm ^= lsb
        assign[item] = best_k

    return assign


def _solve_greedy_order_assignment(items, adj, box):
    K = len(box)
    n = len(items)

    assign = {}
    used = set()

    for p, item in enumerate(items):
        best_k = 0
        best_cost = INF
        for k in range(K):
            val = adj[p][k]
            if val >= INF:
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        u = set(a.values())
        total = 0.0
        for k in u:
            total += box[k]
        for p, item in enumerate(items):
            total += adj[p][a[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        # single-item move
        for p, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # try moving all items currently assigned to one used facility to another facility
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    K = int(S.shape[0])
    I = int(S.shape[1])

    items = list(inst.order_types[q])

    guidance = _get_artifact_guidance(artifact, K, I)

    if guidance is None:
        future = np.zeros((K, I), dtype=np.float64)
    else:
        preferred_rate = guidance["preferred_rate"]
        shadow_cap = guidance["shadow_cap"]

        # Future periods after the current observed arrival.
        remaining_periods = max(0, int(T) - int(t) - 1)

        Sf = np.asarray(S, dtype=np.float64)
        future = np.zeros((K, I), dtype=np.float64)

        if remaining_periods > 0:
            target_rem = preferred_rate * float(remaining_periods)
            safe_target = np.where(target_rem > 1e-12, target_rem, 1.0)

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = Sf / safe_target

            ratio = np.where(target_rem > 1e-12, ratio, 1.0)
            value = shadow_cap * (1.0 - ratio)

            value = np.where(
                (Sf > 1e-9) & (target_rem > 1e-12) & (ratio < 1.0),
                value,
                0.0,
            )
            value = np.clip(value, 0.0, shadow_cap)
            future[1:, :] = value[1:, :]

    adj, box = _build_adjusted_costs(items, j, S, inst, future)

    if K <= 12:
        allocation = _solve_exact_order_assignment(items, adj, box)
    else:
        allocation = _solve_greedy_order_assignment(items, adj, box)

    return {int(item): int(k) for item, k in allocation.items()}