# DISPATCH_STRATEGY: Use the fixed presolve Artifact's preferred_rate and shadow_cap to
# derive per-item scarcity penalties for real facilities:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, T - t - 1). If there are no future periods, or the
# artifact is absent/corrupt, the penalty is zero. The current order is then assigned by
# an order-level fixed-charge facility-location DP for small orders, or by a box-aware
# greedy/local-search for larger orders, minimizing immediate variable cost + box fees
# + scarcity penalty. The Artifact is the primary guidance signal.
import numpy as np


def _safe_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap) from the fixed Artifact if usable."""
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    cap_raw = data.get("shadow_cap")
    if pref_raw is None or cap_raw is None:
        return None, None

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        cap = float(np.asarray(cap_raw, dtype=np.float64).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None, None

    if pref.ndim != 2 or pref.shape[0] < K or pref.shape[1] < I:
        return None, None

    pref = pref[:K, :I]
    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)

    if not np.isfinite(cap) or cap < 0.0:
        cap = 0.0

    return pref, cap


def _exact_assign(items, j, S, c, b, K, penalty):
    """Exact fixed-charge assignment for small orders via subset DP."""
    n = len(items)
    if n == 0:
        return {}

    N = 1 << n
    best_cost = np.full(N, np.inf, dtype=np.float64)
    best_k = np.full(N, -1, dtype=np.int32)

    # Cost of assigning every subset entirely to one facility, including that
    # facility's box fee once.
    for k in range(K):
        allowed_mask = 0
        if k == 0:
            allowed_mask = N - 1
        else:
            for i, item in enumerate(items):
                if S[k, item] > 0:
                    allowed_mask |= (1 << i)
        if allowed_mask == 0:
            continue

        sub_cost = np.full(N, np.inf, dtype=np.float64)
        sub_cost[0] = 0.0

        for mask in range(1, N):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            prev = mask ^ lsb

            if sub_cost[prev] < np.inf and (allowed_mask & lsb) != 0:
                item = items[idx]
                add = c[k, item, j]
                if k > 0:
                    add += penalty[k, item]
                sub_cost[mask] = sub_cost[prev] + add

        for mask in range(1, N):
            if sub_cost[mask] < np.inf:
                total = b[k, j] + sub_cost[mask]
                if total < best_cost[mask] - 1e-12:
                    best_cost[mask] = total
                    best_k[mask] = k

    # Set partition DP: dp[mask] = min cost to cover mask.
    dp = np.full(N, np.inf, dtype=np.float64)
    dp[0] = 0.0

    for mask in range(1, N):
        sub = mask
        best = np.inf
        while sub:
            rest = mask ^ sub
            if best_cost[sub] < np.inf and dp[rest] < np.inf:
                val = best_cost[sub] + dp[rest]
                if val < best:
                    best = val
            sub = (sub - 1) & mask
        dp[mask] = best

    # Reconstruct the assignment.
    assignment = {}
    mask = N - 1

    if not np.isfinite(dp[mask]):
        return {item: 0 for item in items}

    while mask:
        sub = mask
        best_val = np.inf
        chosen = -1

        while sub:
            rest = mask ^ sub
            if best_cost[sub] < np.inf and dp[rest] < np.inf:
                val = best_cost[sub] + dp[rest]
                if val < best_val - 1e-12:
                    best_val = val
                    chosen = sub
            sub = (sub - 1) & mask

        if chosen < 0:
            mm = mask
            while mm:
                lsb = mm & -mm
                idx = lsb.bit_length() - 1
                assignment[items[idx]] = 0
                mm ^= lsb
            break

        k = int(best_k[chosen])
        mm = chosen
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            assignment[items[idx]] = k
            mm ^= lsb

        mask ^= chosen

    return assignment


def _greedy_assign(items, j, S, c, b, K, penalty):
    """Box-aware greedy/local search for larger orders."""
    def total_cost(assign):
        used = set(assign.values())
        cost = sum(b[k, j] for k in used)
        for item, k in assign.items():
            cost += c[k, item, j]
            if k > 0:
                cost += penalty[k, item]
        return cost

    # Initial per-item choice, including opening the facility.
    assign = {}
    for item in items:
        best_k = 0
        best_val = c[0, item, j] + b[0, j]
        for k in range(1, K):
            if S[k, item] <= 0:
                continue
            val = c[k, item, j] + penalty[k, item] + b[k, j]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        assign[item] = best_k

    cur = total_cost(assign)
    improved = True

    while improved:
        improved = False

        # Single-item moves.
        for item in items:
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if k > 0 and S[k, item] <= 0:
                    continue

                new_assign = assign.copy()
                new_assign[item] = k
                cost = total_cost(new_assign)
                if cost < cur - 1e-12:
                    assign = new_assign
                    cur = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from a used facility to another facility, which may
        # reduce the number of box fees.
        used_facs = set(assign.values())
        for source in list(used_facs):
            source_items = [it for it, k in assign.items() if k == source]
            if not source_items:
                continue

            for target in range(K):
                if target == source:
                    continue

                feasible = True
                if target > 0:
                    for it in source_items:
                        if S[target, it] <= 0:
                            feasible = False
                            break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for it in source_items:
                    new_assign[it] = target

                cost = total_cost(new_assign)
                if cost < cur - 1e-12:
                    assign = new_assign
                    cur = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow_cap = _safe_artifact(artifact, K, I)

    penalty = np.zeros((K, I), dtype=np.float64)
    future_periods = max(0, int(T) - int(t) - 1)

    if pref is not None and shadow_cap > 0.0 and future_periods > 0 and K > 1:
        pref_real = pref[1:, :]
        S_real = np.maximum(S_arr[1:, :], 0.0)
        target = pref_real * future_periods

        positive = target > 1e-12
        ratio = np.zeros_like(pref_real)
        ratio[positive] = S_real[positive] / target[positive]

        shortage = np.zeros_like(pref_real)
        shortage[positive] = np.clip(1.0 - ratio[positive], 0.0, None)
        penalty[1:, :] = shadow_cap * shortage

    if len(items) <= 13:
        allocation = _exact_assign(items, j, S_arr, c, b, K, penalty)
    else:
        allocation = _greedy_assign(items, j, S_arr, c, b, K, penalty)

    # Ensure a complete mapping.
    for item in items:
        k = allocation.get(item, 0)
        if not isinstance(k, (int, np.integer)):
            k = 0
        allocation[item] = int(k)

    return allocation