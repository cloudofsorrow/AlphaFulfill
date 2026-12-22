# DISPATCH_STRATEGY:
# Use the presolve artifact's preferred_rate and shadow_cap as the primary future-scarcity signal.
# For each real facility/item we decode the future target usage as rate[k,i] * (T - t - 1).
# Because inventory is consumed in discrete units, we charge the integrated decoded shortage penalty
# over the unit [S-1, S] instead of evaluating only at the pre-use stock. This keeps the artifact's
# penalty model but avoids underpricing the unit that crosses the target threshold.
# Then we solve the order-level fixed-charge assignment: choose a set of facilities, pay each used
# facility's per-order box fee once, and assign every item to the cheapest facility in that set.
# For K <= 12 enumeration is exact; for larger K we use greedy + local search.

import numpy as np


def _artifact_plan(artifact, K, I, t, T):
    """Return cleaned (rate, shadow_cap, future_periods) from the artifact."""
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
                # A per-period target rate cannot exceed one arrival per period.
                rate = np.minimum(rate, 1.0)
            else:
                rate = None
                shadow = 0.0
        except Exception:
            rate = None
            shadow = 0.0

    return rate, shadow, future_periods


def _unit_penalty(stock, target, shadow):
    """Integrated decoded penalty for consuming one discrete unit from stock.

    The artifact decodes a shadow price at stock level s as
        p(s) = shadow * max(0, 1 - s / target).
    Consuming one unit moves stock from S to S-1, so we charge the average
    shortage price over the interval [S-1, S].
    """
    if stock <= 0 or target <= 0.0:
        return 0.0

    lo = max(0.0, float(stock) - 1.0)
    hi = float(stock)

    if lo >= target:
        return 0.0

    if hi <= target:
        # Average of p(z) over [lo, hi] when target is above hi.
        return shadow * max(0.0, 1.0 - 0.5 * (lo + hi) / target)

    # lo < target < hi: only the part of the interval below target contributes.
    return shadow * ((target - lo) * (target - lo)) / (2.0 * target)


def _compute_adjusted_costs(inst, q, j, S, rate, shadow, future_periods):
    """Build per-item adjusted costs including future scarcity penalties."""
    items = [int(x) for x in inst.order_types[q]]
    c = inst.c
    b = inst.b
    K = S.shape[0]
    n = len(items)

    A = np.full((n, K), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        # Facility 0 is fallback: unlimited, no future scarcity penalty.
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
                        penalty = _unit_penalty(float(stock), float(target), shadow)

            A[idx, k] = float(c[k, item, j]) + penalty

    box = [float(b[k, j]) for k in range(K)]
    return items, A, box


def _assign_order(items, A, box, K):
    """Fixed-charge order-level assignment of items to facilities."""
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
                    elif v <= best_v + 1e-12 and k > 0 and best_k == 0:
                        best_k = k
                    m ^= lsb
                assign[item] = int(best_k)
            return assign

    # Greedy start for larger K: assign items with fewer feasible facilities first.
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
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        # Try moving one item.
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

        # Try merging all items currently assigned to one facility into another.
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

    # Safety net: never rely on repair for exhausted real stock.
    for item in items:
        k = allocation.get(item, 0)
        if k != 0 and S[k, item] <= 0:
            allocation[item] = 0

    return allocation