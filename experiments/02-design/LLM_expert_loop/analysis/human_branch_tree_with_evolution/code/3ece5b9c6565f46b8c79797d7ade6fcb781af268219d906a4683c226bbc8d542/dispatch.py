# DISPATCH_STRATEGY:
# Decode the presolve artifact into a per-unit scarcity penalty for every real
# facility/item. The penalty is
#     shadow_cap[k,i] * max(0, 1 - S[k,i] / max(preferred_rate[k,i] * (T-t), eps))
# so the initial penalty reconstructs the presolve shadow price using the
# artifact's own cap. If only one period remains (or fewer), no future stock
# is needed and the penalty is zero. The adjusted per-item costs are then used
# in an order-level assignment that optimizes both variable costs and per-order
# box costs. Small instances use exact subset DP; larger instances use a greedy
# local-search assignment. If the artifact is absent or malformed, the policy
# falls back to immediate order-level cost optimization.

import numpy as np


def _decode_penalties(pref, cap, S_arr, t, T):
    """Return (K, I) penalty matrix decoded from the artifact.

    pref and cap are the raw artifact arrays. Facility 0 is never penalized.
    """
    K, I = S_arr.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    if pref is None or cap is None:
        return penalties

    pref = np.asarray(pref, dtype=np.float64)
    cap = np.asarray(cap, dtype=np.float64)

    if pref.shape != (K, I) or cap.shape != (K, I):
        return penalties

    pref = np.maximum(np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    cap = np.maximum(np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    remaining = max(0, T - t)

    # If this is the final possible arrival period, there is no future demand
    # after the current order, so inventory has no remaining scarcity value.
    if remaining <= 1:
        return penalties

    target = pref * float(remaining)
    eps = 1e-12
    safe_target = np.maximum(target, eps)

    frac = np.clip(S_arr / safe_target, 0.0, 1.0)
    penalties = cap * (1.0 - frac)

    penalties = np.clip(penalties, 0.0, cap)
    penalties[target <= eps] = 0.0
    penalties[cap <= 0.0] = 0.0
    penalties[0, :] = 0.0

    return penalties


def _build_adjusted_cost(c, b, j, items, S_arr, penalties):
    """Build adjusted item costs and facility box costs for one order."""
    K = S_arr.shape[0]
    n = len(items)

    adj = np.full((K, n), np.inf, dtype=np.float64)
    box = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0 or S_arr[k, item] > 0:
                adj[k, idx] = float(c[k, item, j]) + float(penalties[k, item])

    return adj, box


def _assignment_exact(adj, box, items):
    """Exact facility-set assignment by subset DP. Assumes K is small."""
    K, n = adj.shape
    limit = 1 << K

    box_sum = np.zeros(limit, dtype=np.float64)
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_costs = []
    for idx in range(n):
        arr = np.full(limit, np.inf, dtype=np.float64)
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = adj[k, idx]
            arr[mask] = arr[prev] if arr[prev] < v else v
        item_costs.append(arr)

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if not np.isfinite(v):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost:
            best_cost = total
            best_mask = mask

    assignment = {}
    choose_mask = best_mask if best_mask != 0 else (1 << 0)

    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = choose_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            v = adj[k, idx]
            if np.isfinite(v) and (
                v < best_c - 1e-12
                or (abs(v - best_c) <= 1e-12 and k > 0 and best_k == 0)
            ):
                best_c = v
                best_k = k
            m ^= lsb
        assignment[item] = best_k

    return assignment


def _assignment_greedy(adj, box, items):
    """Greedy order-level assignment with local search for larger K."""
    K, n = adj.shape
    item_to_idx = {item: idx for idx, item in enumerate(items)}

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            v = adj[k, idx]
            if not np.isfinite(v):
                continue
            total = v + (0.0 if k in used else box[k])
            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = total
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for item in items:
            total += adj[a[item], item_to_idx[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Single-item move.
        for item in items:
            idx = item_to_idx[item]
            old = assign[item]
            for k in range(K):
                if k == old or not np.isfinite(adj[k, idx]):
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

        # Move all items of one used facility to another used/unused facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            moved_items = [item for item in items if assign[item] == old_k]
            if not moved_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for item in moved_items:
                    if not np.isfinite(adj[new_k, item_to_idx[item]]):
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for item in moved_items:
                    new_assign[item] = new_k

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
    items = [int(i) for i in inst.order_types[q]]

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    data = artifact_data(artifact, default=None)

    pref = None
    cap = None
    if isinstance(data, dict):
        pref = data.get("preferred_rate")
        cap = data.get("shadow_cap")

    penalties = _decode_penalties(pref, cap, S_arr, t, T)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    adj, box = _build_adjusted_cost(c, b, j, items, S_arr, penalties)

    # Exact subset DP is fast enough for small facility counts.
    if K <= 13:
        return _assignment_exact(adj, box, items)
    return _assignment_greedy(adj, box, items)