# DISPATCH_STRATEGY:
# The artifact preferred_rate is per-period expected target usage for each real
# facility-item pair.  For each arriving order we decode a scarcity penalty:
#     penalty = shadow_cap * max(0, 1 - S / (preferred_rate * max(0, T-t-1)))
# for real pairs.  This is zero when stock covers the remaining target.
#
# Assignment is then solved exactly as a fixed-charge facility location problem
# over the order items by set-partition DP: every partition of order items into
# groups is considered, and each group is assigned to its cheapest feasible
# facility (including fallback) paying that facility's box fee once.  This is
# exact for any number of facilities and independent of K in state count.
# Missing/corrupt artifact uses the same exact DP with zero penalties, i.e.
# myopic exact box-fee-aware assignment.  No greedy/local-search heuristic is used.

import numpy as np


def _load_artifact(inst, artifact, K, I):
    """Return (preferred_rate, shadow_cap).  Zero/empty if artifact is bad."""
    zero = np.zeros((K, I), dtype=np.float64)
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zero, 0.0

    if not isinstance(data, dict):
        return zero, 0.0

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return zero, 0.0

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        return pref, shadow_cap
    except Exception:
        return zero, 0.0


def _decode_penalties(S, pref, shadow_cap, t, T):
    """Decode preferred_rate into unit scarcity penalties for real facilities."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0, int(T) - int(t) - 1)
    if future_periods <= 0 or shadow_cap <= 0.0:
        return penalties

    target = pref * future_periods
    denom = np.maximum(target, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        shortage = np.maximum(0.0, 1.0 - S / denom)

    shortage = np.nan_to_num(shortage, nan=0.0, posinf=0.0, neginf=0.0)
    shortage = np.where(target > 1e-9, shortage, 0.0)

    penalties = shadow_cap * shortage
    penalties[0, :] = 0.0
    penalties = np.clip(penalties, 0.0, shadow_cap)
    return penalties


def _exact_partition_assign(items, j, S, c, b, penalties, K):
    """Exact fixed-charge assignment by set-partition DP over order items."""
    m = len(items)
    if m == 0:
        return {}

    full = (1 << m) - 1

    bit_to_p = {1 << p: p for p in range(m)}

    # Precompute per-facility item costs and feasibility masks.
    k_cost = [[0.0] * m for _ in range(K)]
    feas_mask = []

    for k in range(K):
        mask = 0
        for p, i in enumerate(items):
            val = float(c[k, i, j])
            if k > 0:
                val += float(penalties[k, i])
                if S[k, i] > 0.5:
                    mask |= 1 << p
            else:
                mask |= 1 << p
            k_cost[k][p] = val
        if k == 0:
            mask = full
        feas_mask.append(mask)

    b0 = float(b[0, j])

    # group_cost[mask] = cheapest facility cost for that group of items.
    group_cost = [np.inf] * (1 << m)
    group_fac = [0] * (1 << m)

    for mask in range(1, 1 << m):
        # Fallback facility.
        best_val = 0.0
        temp = mask
        while temp:
            lsb = temp & -temp
            p = bit_to_p[lsb]
            best_val += k_cost[0][p]
            temp ^= lsb
        best_val += b0
        best_k = 0

        # Try each real facility that has stock for every item in this group.
        for k in range(1, K):
            if (mask & ~feas_mask[k]) != 0:
                continue

            val = 0.0
            temp = mask
            while temp:
                lsb = temp & -temp
                p = bit_to_p[lsb]
                val += k_cost[k][p]
                temp ^= lsb

            val += float(b[k, j])

            if val < best_val - 1e-12 or (
                val <= best_val + 1e-12 and k > 0 and best_k == 0
            ):
                best_val = val
                best_k = k

        group_cost[mask] = best_val
        group_fac[mask] = best_k

    # DP over partitions of the item set.
    dp = [np.inf] * (1 << m)
    choice = [0] * (1 << m)
    dp[0] = 0.0

    for mask in range(1, 1 << m):
        lsb = mask & -mask
        rest = mask ^ lsb
        sub = rest

        best_val = np.inf
        best_group = 0

        while True:
            group = lsb | sub
            rem = mask ^ group
            val = group_cost[group] + dp[rem]

            if val < best_val - 1e-12:
                best_val = val
                best_group = group

            if sub == 0:
                break
            sub = (sub - 1) & rest

        dp[mask] = best_val
        choice[mask] = best_group

    # Reconstruct assignment from DP choices.
    assignment = {}
    mask = full

    while mask:
        g = choice[mask]
        if g == 0:
            # Should never be reached for a non-empty mask.
            g = mask & -mask

        k = int(group_fac[g])

        temp = g
        while temp:
            lsb = temp & -temp
            p = bit_to_p[lsb]
            assignment[int(items[p])] = k
            temp ^= lsb

        mask ^= g

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow_cap = _load_artifact(inst, artifact, K, I)
    penalties = _decode_penalties(S_arr, pref, shadow_cap, t, T)

    return _exact_partition_assign(items, j, S_arr, c, b, penalties, K)