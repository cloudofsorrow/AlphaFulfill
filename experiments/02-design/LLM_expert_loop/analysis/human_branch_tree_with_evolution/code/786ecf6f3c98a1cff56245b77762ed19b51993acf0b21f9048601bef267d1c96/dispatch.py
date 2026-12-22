# DISPATCH_STRATEGY:
# Use the presolve artifact's preferred_rate and shadow_cap as the primary signal.
# For each real facility/item, decode a stockout penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * (T - t - 1)))
# and add it to the immediate variable cost c[k,i,j]. Facility 0 is the unlimited
# fallback and receives no stockout penalty. Then make an order-level assignment
# minimizing sum of adjusted item costs plus the per-order box fee for every used
# facility. For small K (<= 12) enumerate facility subsets exactly; otherwise use
# a greedy plus local-search fixed-charge assignment. The artifact is the only
# source of future-scarcity guidance; if it is missing/corrupt, we fall back to
# immediate costs with no decoded penalty.

import numpy as np


def _artifact_plan(artifact, K, I, t, T):
    """Return (rate, shadow_cap, future_periods) from the artifact, or (None, 0.0, F)."""
    future_periods = max(0, int(T - t - 1))

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        data = None

    rate = None
    shadow = 0.0

    if isinstance(data, dict):
        try:
            raw_rate = np.asarray(data.get("preferred_rate"), dtype=np.float64)
            raw_shadow = data.get("shadow_cap", 0.0)
            shadow = float(raw_shadow)

            if raw_rate.shape == (K, I) and np.isfinite(shadow) and shadow > 0:
                rate = np.nan_to_num(raw_rate, nan=0.0, posinf=0.0, neginf=0.0)
                rate = np.maximum(rate, 0.0)
            else:
                rate = None
                shadow = 0.0
        except Exception:
            rate = None
            shadow = 0.0

    return rate, shadow, future_periods


def _compute_adjusted_costs(inst, q, j, S, rate, shadow, future_periods):
    """Build adjusted per-item costs including decoded stockout penalties."""
    items = [int(x) for x in inst.order_types[q]]
    c = inst.c
    b = inst.b
    K = S.shape[0]
    n = len(items)

    A = np.full((n, K), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        # Fallback facility has unlimited stock, no future shadow penalty.
        A[idx, 0] = float(c[0, item, j])

        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0:
                continue

            penalty = 0.0
            if rate is not None and future_periods > 0:
                r = rate[k, item]
                if r > 0.0:
                    target = r * future_periods
                    if target > 0.0:
                        penalty = shadow * max(0.0, 1.0 - float(stock) / target)

            A[idx, k] = float(c[k, item, j]) + penalty

    box = [float(b[k, j]) for k in range(K)]
    return items, A, box


def _assign_order(items, A, box, K):
    """Fixed-charge assignment of items to facilities, using box fees."""
    n = len(items)
    if n == 0:
        return {}

    # Exact enumeration for small facility counts.
    if K <= 12:
        limit = 1 << K
        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + box[k]

        best_mask = 0
        best_cost = np.inf

        for mask in range(1, limit):
            if mask.bit_count() > n:
                continue

            total = box_sum[mask]
            if total >= best_cost:
                continue

            feasible = True
            for idx in range(n):
                minv = np.inf
                m = mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    v = A[idx, k]
                    if v < minv:
                        minv = v
                    m ^= lsb

                if not np.isfinite(minv):
                    feasible = False
                    break

                total += minv
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost - 1e-12:
                best_cost = total
                best_mask = mask

        if best_mask != 0:
            assign = {}
            for idx, item in enumerate(items):
                best_k = 0
                best_v = np.inf
                m = best_mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    v = A[idx, k]
                    if v < best_v - 1e-12:
                        best_v = v
                        best_k = k
                    m ^= lsb
                assign[item] = int(best_k)
            return assign

    # Greedy start: assign scarce items first.
    assign = {}
    used = set()
    item_order = sorted(range(n), key=lambda idx: int(np.sum(np.isfinite(A[idx, :]))))

    for idx in item_order:
        item = items[idx]
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            if not np.isfinite(A[idx, k]):
                continue
            cost = A[idx, k] + (0.0 if k in used else box[k])
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += A[idx, a[item]]
        return total

    current = total_cost(assign)

    # Local search: item moves and facility-merge moves.
    improved = True
    passes = 0
    while improved and passes < 20:
        improved = False
        passes += 1

        # Try moving one item at a time.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old or not np.isfinite(A[idx, k]):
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

        # Try moving every item currently assigned to one facility to another.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_indices = [idx for idx, item in enumerate(items) if assign[item] == old_k]
            if not old_indices:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not all(np.isfinite(A[idx, new_k]) for idx in old_indices):
                    continue

                new_assign = assign.copy()
                for idx in old_indices:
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
    K = S.shape[0]
    I = S.shape[1]

    rate, shadow, future_periods = _artifact_plan(artifact, K, I, t, T)
    items, A, box = _compute_adjusted_costs(inst, q, j, S, rate, shadow, future_periods)
    allocation = _assign_order(items, A, box, K)

    return allocation