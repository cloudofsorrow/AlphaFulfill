# DISPATCH_STRATEGY: Use the presolve LP shadow-rate artifact to compute per-unit
# scarcity penalties for using real inventory. For the current order, solve an
# order-level assignment exactly (variable cost + per-used-facility box fee +
# scarcity penalty) via set-partition DP when tractable, otherwise use a
# multi-start local-search fallback. If the artifact is invalid, penalties are
# zero and the policy reduces to exact immediate-cost assignment.

import numpy as np

_INF = 1e30
_EXACT_MAX_TRANSITIONS = 3_000_000


def _inverse_permutation(ids, n):
    """Return inverse mapping from canonical index to position in ids, or None."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    try:
        arr = np.asarray(ids).reshape(-1)
    except Exception:
        return None
    if arr.shape != (n,):
        return None
    try:
        if not np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int64)
        else:
            arr = arr.astype(np.int64)
    except Exception:
        return None
    if arr.min() < 0 or arr.max() >= n:
        return None
    canon = np.arange(n, dtype=np.int64)
    if np.array_equal(arr, canon):
        return canon
    if np.array_equal(np.sort(arr), canon):
        inv = np.empty(n, dtype=np.int64)
        inv[arr] = canon
        return inv
    return None


def _artifact_penalties(inst, S, artifact, t, T):
    """Decode preferred_rate into per-unit real-inventory scarcity penalties."""
    K, I = S.shape
    zero = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return zero

    try:
        pref_raw = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        shadow_cap = float(data.get("shadow_cap", 0.0))
        rate_horizon = int(data.get("rate_horizon", max(0, int(T) - 1)))
    except Exception:
        return zero

    if pref_raw.ndim != 2 or pref_raw.shape[0] != K or pref_raw.shape[1] != I:
        return zero
    if not np.isfinite(shadow_cap) or shadow_cap < 0:
        return zero

    item_order = np.arange(I, dtype=np.int64)
    if data.get("item_ids") is not None:
        item_order = _inverse_permutation(data.get("item_ids"), I)
        if item_order is None:
            return zero

    fac_order = np.arange(K, dtype=np.int64)
    if data.get("facility_ids") is not None:
        fac_order = _inverse_permutation(data.get("facility_ids"), K)
        if fac_order is None:
            return zero

    try:
        pref = pref_raw[fac_order, :]
        pref = pref[:, item_order]
        pref = np.array(pref, dtype=np.float64, copy=True)
    except Exception:
        return zero

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)
    pref[0, :] = 0.0

    # Presolve convention: rate_horizon = max(0, T-1), so this is exactly
    # T - t - 1 except clipped at zero at the final period.
    remaining = max(0, min(rate_horizon - t, T - t - 1))
    if remaining <= 0:
        return zero

    denom = pref * remaining
    ratio = np.ones_like(S, dtype=np.float64)
    np.divide(S, denom, out=ratio, where=denom > 1e-12)
    short = np.maximum(0.0, 1.0 - ratio)
    pen = np.clip(shadow_cap * short, 0.0, shadow_cap)
    pen[0, :] = 0.0
    return np.asarray(pen, dtype=np.float64)


def _exact_assignment(items, v, fix, m, K, facility_indices):
    """Exact set-partition DP over facilities. Returns item->facility dict."""
    full = (1 << m) - 1
    dp = np.full(1 << m, _INF, dtype=np.float64)
    dp[0] = 0.0
    parents = [None] * K

    for k in range(K):
        vk = v[k]
        if np.all(vk >= _INF / 2):
            parents[k] = None
            continue

        cost_sub = np.zeros(1 << m, dtype=np.float64)
        for mask in range(1, 1 << m):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            val = cost_sub[mask ^ lsb] + vk[idx]
            cost_sub[mask] = min(val, _INF)

        fac_cost = cost_sub + fix[k]
        fac_cost[0] = _INF  # using the facility requires at least one item

        old_dp = dp
        new_dp = old_dp.copy()
        parent = np.full(1 << m, -1, dtype=np.int32)

        for mask in range(1, 1 << m):
            best = old_dp[mask]
            best_prev = mask
            sub = mask
            while sub:
                prev_mask = mask ^ sub
                cand = old_dp[prev_mask] + fac_cost[sub]
                if cand < best - 1e-12:
                    best = cand
                    best_prev = prev_mask
                sub = (sub - 1) & mask
            parent[mask] = best_prev
            if best < old_dp[mask]:
                new_dp[mask] = best

        dp = new_dp
        parents[k] = parent

    if not np.isfinite(dp[full]) or dp[full] >= _INF / 2:
        return None

    allocation = {}
    mask = full
    for k in range(K - 1, -1, -1):
        par = parents[k]
        if par is None:
            continue
        prev = int(par[mask])
        if prev >= 0 and prev != mask:
            sub = mask ^ prev
            while sub:
                lsb = sub & -sub
                idx = lsb.bit_length() - 1
                allocation[items[idx]] = int(facility_indices[k])
                sub ^= lsb
            mask = prev

    # Repair any reconstruction gap with the fallback facility.
    if mask != 0 or len(allocation) != m:
        for idx, item in enumerate(items):
            if item not in allocation:
                allocation[item] = 0

    return allocation


def _fallback_assignment(items, v, fix, m, K):
    """Multi-start local search for larger order types."""
    def greedy_start(order):
        assign = []
        used = {}
        for i in order:
            best_k = 0
            best_cost = _INF
            for k in range(K):
                if v[k, i] >= _INF / 2:
                    continue
                inc = v[k, i]
                if used.get(k, 0) == 0:
                    inc += fix[k]
                if inc < best_cost - 1e-12:
                    best_cost = inc
                    best_k = k
            assign.append(best_k)
            used[best_k] = used.get(best_k, 0) + 1
        return assign

    def improve(assign):
        assign = list(assign)
        used = {}
        for k in assign:
            used[k] = used.get(k, 0) + 1

        while True:
            moved = False
            for i in range(m):
                old = assign[i]
                old_removal = fix[old] if used.get(old, 0) == 1 else 0.0
                best_k = old
                best_delta = 0.0

                for k in range(K):
                    if k == old or v[k, i] >= _INF / 2:
                        continue
                    delta = v[k, i] - v[old, i]
                    delta += old_removal
                    if used.get(k, 0) == 0:
                        delta += fix[k]
                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_k = k

                if best_k != old:
                    used[old] -= 1
                    if used[old] == 0:
                        del used[old]
                    used[best_k] = used.get(best_k, 0) + 1
                    assign[i] = best_k
                    moved = True
                    break

            if not moved:
                break

        return assign

    seeds = []
    seeds.append([0] * m)

    cheapest = []
    for i in range(m):
        best = 0
        best_v = v[0, i]
        for k in range(1, K):
            if v[k, i] < best_v - 1e-12:
                best_v = v[k, i]
                best = k
        cheapest.append(best)
    seeds.append(cheapest)

    seeds.append(greedy_start(range(m)))
    seeds.append(greedy_start(reversed(range(m))))

    best_assign = None
    best_cost = _INF
    for seed in seeds:
        assign = improve(seed)
        used = set(assign)
        cost = sum(fix[k] for k in used) + sum(v[assign[i], i] for i in range(m))
        if cost < best_cost:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        best_assign = [0] * m

    return {items[i]: int(best_assign[i]) for i in range(m)}


def _solve_order_assignment(inst, S, items, j, penalties):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]
    m = len(items)

    if m == 0:
        return {}

    v = np.full((K, m), _INF, dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            val = c[k, item, j]
            if not np.isfinite(val):
                continue
            if k > 0:
                if S[k, item] <= 0:
                    continue
                val += penalties[k, item]
            v[k, idx] = val

    fix = np.asarray(b[:, j], dtype=np.float64).copy()
    fix = np.where(np.isfinite(fix), fix, _INF)

    # Dominance filtering for the exact DP: if facility l is no worse than k
    # for every item and has no larger box fee, k is never needed.
    feasible = [k for k in range(K) if np.any(v[k] < _INF / 2)]
    cand_indices = []
    for k in feasible:
        dominated = False
        for l in feasible:
            if l == k:
                continue
            if fix[l] <= fix[k] + 1e-12 and np.all(v[l] <= v[k] + 1e-12):
                dominated = True
                break
        if not dominated:
            cand_indices.append(k)

    if not cand_indices:
        cand_indices = [0] if 0 in feasible else feasible[:1]

    K_exact = len(cand_indices)
    transitions_est = K_exact * (3 ** m)

    if m <= 20 and transitions_est <= _EXACT_MAX_TRANSITIONS:
        v_f = v[cand_indices, :]
        fix_f = fix[cand_indices]
        alloc = _exact_assignment(items, v_f, fix_f, m, K_exact, cand_indices)
        if alloc is not None and len(alloc) == m:
            return alloc

    return _fallback_assignment(items, v, fix, m, K)


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=np.float64)
    items = [int(x) for x in inst.order_types[q]]
    penalties = _artifact_penalties(inst, S_arr, artifact, t, T)
    return _solve_order_assignment(inst, S_arr, items, j, penalties)