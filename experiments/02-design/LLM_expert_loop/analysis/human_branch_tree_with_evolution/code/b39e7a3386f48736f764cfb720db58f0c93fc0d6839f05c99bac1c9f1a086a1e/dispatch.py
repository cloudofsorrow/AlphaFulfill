# DISPATCH_STRATEGY:
# Use the presolve Artifact's preferred_rate as an expected per-period target rate
# for each real facility/item.  For the current order, compute the remaining
# future demand target as preferred_rate * max(T-t-1,0).  If current stock is
# below that target, add a scarcity penalty proportional to the shortfall,
# scaled by the artifact's shadow_cap.  Then make an order-level assignment
# minimizing variable cost + scarcity penalty + per-order box fees.  The
# assignment is solved exactly for small facility sets and by greedy+local
# search otherwise.  Facility 0 is never penalized and is always available.

import numpy as np


def _fallback_shadow(inst):
    """Reconstruct a plausible shadow cap from instance costs if the artifact is unusable."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    if c.ndim == 3 and c.shape[0] > 1:
        min_real = np.min(c[1:], axis=0)
        gap = float(np.max(np.maximum(0.0, c[0] - min_real)))
    else:
        gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    return max(gap + max_box, 1e-6)


def _load_artifact_signal(artifact, K, I, inst):
    """Validate and extract (preferred_rate, shadow_cap) from the artifact."""
    if artifact is None:
        return None, 0.0

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None, 0.0

    pref = data.get("preferred_rate")
    if pref is None or isinstance(pref, (str, bytes)):
        return None, 0.0

    try:
        arr = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None, 0.0

    if arr.shape != (K, I):
        return None, 0.0

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        shadow = float(data.get("shadow_cap"))
    except Exception:
        shadow = 0.0

    if shadow <= 0:
        shadow = _fallback_shadow(inst)

    return arr, shadow


def _compute_penalty(pref, shadow, S, future_periods, items):
    """Return a (K, len(items)) penalty array for using scarce real inventory."""
    K = S.shape[0]
    n = len(items)
    pen = np.zeros((K, n), dtype=np.float64)

    if pref is None or shadow <= 0 or future_periods <= 0:
        return pen

    for idx, item in enumerate(items):
        item = int(item)
        for k in range(1, K):
            rate = float(pref[k, item])
            target = rate * future_periods
            if target <= 1e-12:
                continue
            stock = float(S[k, item])
            if stock <= 1e-9:
                continue
            coverage = stock / target
            if coverage < 1.0:
                pen[k, idx] = shadow * (1.0 - coverage)

    return pen


def _assign_order(items, j, S, penalty, inst):
    """Order-level assignment with variable costs, scarcity penalties, and box fees."""
    c = inst.c
    b = inst.b
    K = S.shape[0]
    n = len(items)
    INF = 1e30

    item_cost = [[INF] * n for _ in range(K)]
    for idx, item in enumerate(items):
        item = int(item)
        item_cost[0][idx] = float(c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 0:
                item_cost[k][idx] = float(c[k, item, j]) + float(penalty[k, idx])

    box = [float(b[k, j]) for k in range(K)]

    # Exact subset assignment for small K.  Box fees make realistic order sizes
    # tractable here; larger instances use greedy local search.
    if K <= 12 and n * (1 << K) <= 120000:
        limit = 1 << K
        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + box[k]

        item_best = []
        for idx in range(n):
            arr = [INF] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                v = item_cost[k][idx]
                pv = arr[prev]
                arr[mask] = v if v < pv else pv
            item_best.append(arr)

        best_mask = 0
        best_cost = INF
        for mask in range(1, limit):
            if bin(mask).count("1") > n:
                continue
            total = box_sum[mask]
            if total >= best_cost:
                continue

            feasible = True
            for arr in item_best:
                v = arr[mask]
                if v >= INF:
                    feasible = False
                    break
                total += v
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask

        if best_mask == 0:
            return {int(item): 0 for item in items}

        assign = {}
        for idx, item in enumerate(items):
            best_k = 0
            best_v = INF
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                v = item_cost[k][idx]
                if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                    best_v = v
                    best_k = k
                m -= lsb
            assign[int(item)] = best_k
        return assign

    # Greedy + local search fallback for larger K / many items.
    def _total_cost(assign):
        used = set(assign.values())
        total = 0.0
        for idx, k in assign.items():
            total += item_cost[k][idx]
        for k in used:
            total += box[k]
        return total

    assign = {}
    used = set()
    for idx in range(n):
        best_k = 0
        best_v = INF
        for k in range(K):
            v = item_cost[k][idx] + (0.0 if k in used else box[k])
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    current = _total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 12:
        improved = False
        passes += 1

        # Single-item moves.
        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                cand = assign.copy()
                cand[idx] = k
                cost = _total_cost(cand)
                if cost < current - 1e-12:
                    assign = cand
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from one facility to another.
        used_facs = set(assign.values())
        for old_k in used_facs:
            inds = [idx for idx, k in assign.items() if k == old_k]
            if not inds:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                cand = assign.copy()
                for idx in inds:
                    cand[idx] = new_k
                cost = _total_cost(cand)
                if cost < current - 1e-12:
                    assign = cand
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {int(items[idx]): k for idx, k in assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item-to-facility allocation for order type q to region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape
    pref, shadow = _load_artifact_signal(artifact, K, I, inst)

    # Current order has already arrived.  Future periods are t+1 ... T-1.
    future_periods = max(T - t - 1, 0)

    penalty = _compute_penalty(pref, shadow, S, future_periods, items)

    return _assign_order(items, j, S, penalty, inst)