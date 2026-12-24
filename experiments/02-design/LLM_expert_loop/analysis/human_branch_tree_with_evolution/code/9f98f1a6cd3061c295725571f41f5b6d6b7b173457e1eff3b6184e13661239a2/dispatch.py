# DISPATCH_STRATEGY: Extract the presolve artifact robustly. If valid, decode
# preferred_rate into per-unit real-inventory penalties from expected remaining
# demand: penalty = shadow_cap * max(0, 1 - stock / (rate * future_periods)).
# Choose a complete order assignment minimizing variable costs plus those
# penalties plus the exact per-used-facility box fee. Small orders use an exact
# subset DP; larger orders use greedy/local-search with the same cost model.
# Corrupt or missing artifact falls back to the same assignment policy with
# zero penalties.

import numpy as np


def _safe_float_scalar(value):
    """Return a finite float from a scalar-like value, or None."""
    try:
        if isinstance(value, (bool, str, bytes, list, tuple, dict)):
            return None
        if isinstance(value, np.ndarray):
            if value.size != 1:
                return None
            value = value.reshape(-1)[0]
        val = float(value)
    except Exception:
        return None
    if not np.isfinite(val):
        return None
    return val


def _extract_artifact_data(artifact, K, I, T):
    """Robustly extract preferred_rate, shadow_cap, and rate_horizon.

    Returns (None, None, None) if the artifact is missing or malformed so the
    dispatcher can use the unpenalized form of the same assignment policy.
    """
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None, None

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
    except Exception:
        return None, None, None

    if pref.shape != (K, I):
        return None, None, None
    if not np.all(np.isfinite(pref)):
        return None, None, None

    shadow = _safe_float_scalar(data.get("shadow_cap"))
    if shadow is None or shadow <= 0.0:
        return None, None, None

    horizon_f = _safe_float_scalar(data.get("rate_horizon"))
    if horizon_f is None or horizon_f < 1.0 or horizon_f > max(1, int(T)):
        return None, None, None

    horizon_i = int(round(horizon_f))
    if abs(horizon_f - horizon_i) > 1e-9:
        return None, None, None

    return pref, shadow, horizon_i


def _decode_penalties(pref, shadow, horizon, S, t, T):
    """Turn preferred per-period target rates into real-inventory penalties."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    future = max(0, min(int(horizon), int(T) - 1) - int(t))
    if future <= 0:
        return penalty

    stock = np.asarray(S, dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            rate = float(pref[k, i])
            s = float(stock[k, i])
            if rate <= 0.0 or s <= 0.0:
                continue
            expected = rate * future
            if expected > s:
                penalty[k, i] = shadow * (1.0 - s / expected)

    return np.clip(penalty, 0.0, shadow)


def _exact_assign(items, candidates, var, fixed):
    """Exact subset DP for small orders with per-used-facility fixed charges."""
    m = len(items)
    N = 1 << m
    inf = 1e100

    cost_by_k = []
    for k in candidates:
        costs = np.full(N, inf, dtype=np.float64)
        costs[0] = 0.0
        fk = float(fixed[k])
        for mask in range(1, N):
            total = fk
            ok = True
            mm = mask
            while mm:
                lsb = mm & -mm
                idx = lsb.bit_length() - 1
                v = float(var[k, idx])
                if not np.isfinite(v):
                    ok = False
                    break
                total += v
                mm ^= lsb
            if ok:
                costs[mask] = total
        cost_by_k.append(costs)

    dp = [inf] * N
    dp[0] = 0.0
    choice = [None] * N

    for idx_k, k in enumerate(candidates):
        costs = cost_by_k[idx_k]
        new_dp = dp[:]
        new_choice = choice[:]
        for mask in range(1, N):
            sub = mask
            while sub:
                prev = mask ^ sub
                val = dp[prev] + costs[sub]
                if val < new_dp[mask] - 1e-12:
                    new_dp[mask] = val
                    new_choice[mask] = (prev, int(k))
                sub = (sub - 1) & mask
        dp, choice = new_dp, new_choice

    if not np.isfinite(dp[-1]):
        return None

    assignment = {}
    mask = N - 1
    while mask:
        entry = choice[mask]
        if entry is None:
            return None
        prev, k = entry
        sub = mask ^ prev
        mm = sub
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            assignment[items[idx]] = int(k)
            mm ^= lsb
        mask = prev

    return assignment


def _greedy_local_assign(items, var, fixed):
    """Fallback for larger orders: per-item greedy start plus single-item moves."""
    m = len(items)
    assignment = {}

    for idx, item in enumerate(items):
        best_k = 0
        best_v = np.inf
        for k in range(var.shape[0]):
            v = float(var[k, idx])
            if np.isfinite(v) and v < best_v - 1e-12:
                best_k = k
                best_v = v
        assignment[item] = int(best_k)

    max_loops = 100 + 4 * m * var.shape[0]
    loops = 0

    while loops < max_loops:
        loops += 1
        improved = False
        old_used = set(assignment.values())

        for idx, item in enumerate(items):
            old_k = assignment[item]
            old_count = sum(1 for v in assignment.values() if v == old_k)
            old_v = float(var[old_k, idx])

            for k in range(var.shape[0]):
                if k == old_k:
                    continue
                new_v = float(var[k, idx])
                if not np.isfinite(new_v):
                    continue

                delta = new_v - old_v
                if k not in old_used:
                    delta += float(fixed[k])
                if old_count == 1:
                    delta -= float(fixed[old_k])

                if delta < -1e-12:
                    assignment[item] = int(k)
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    pref, shadow, horizon = _extract_artifact_data(artifact, K, I, T)
    if pref is None or shadow is None or horizon is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        penalty = _decode_penalties(pref, shadow, horizon, S_arr, t, T)

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    idxs = [int(i) for i in items]
    m = len(idxs)

    var = c_arr[:, idxs, j].copy() + penalty[:, idxs]

    for k in range(1, K):
        for idx_i, item in enumerate(idxs):
            if S_arr[k, item] <= 1e-12:
                var[k, idx_i] = np.inf

    for idx_i in range(m):
        if not np.isfinite(var[0, idx_i]):
            var[0, idx_i] = 1e30

    fixed = np.asarray(b_arr[:, j], dtype=np.float64)

    candidates = [0]
    for k in range(1, K):
        if np.any(np.isfinite(var[k])):
            candidates.append(int(k))

    if m <= 10:
        alloc = _exact_assign(idxs, candidates, var, fixed)
    else:
        alloc = None

    if alloc is None:
        alloc = _greedy_local_assign(idxs, var, fixed)

    out = {}
    for idx_i, item in enumerate(idxs):
        k = alloc.get(item)
        if k is None or not np.isfinite(var[k, idx_i]):
            k = 0
        out[item] = int(k)

    return out