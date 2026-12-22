# DISPATCH_STRATEGY:
# Decode the presolve Artifact's preferred per-period rates into marginal future
# penalties for real facility-item pairs:
#   future_periods = max(0, T - t - 1)
#   target_horizon = min(future_periods, artifact.rate_horizon)
#   penalty[k,i] = local_cap[k,i] * max(0, 1 - S[k,i] / (preferred_rate[k,i] * target_horizon))
# Then choose an order-level allocation by minimizing current variable cost
# plus these future penalties, while respecting per-order box fees. Small orders
# use exact fixed-charge subset DP; larger orders use bounded local search.
import numpy as np


def _load_artifact(artifact, K, I):
    """Return (preferred_rate (K,I), rate_horizon or None)."""
    rate = np.zeros((K, I), dtype=np.float64)
    horizon = None

    if artifact is None:
        return rate, horizon

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return rate, horizon

    pref_raw = data.get("preferred_rate")
    if pref_raw is None:
        return rate, horizon

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
    except Exception:
        return rate, horizon

    if pref.ndim != 2:
        return rate, horizon

    try:
        horizon_raw = data.get("rate_horizon")
        if horizon_raw is not None:
            horizon = int(horizon_raw)
    except Exception:
        horizon = None

    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    # Positional fallback if identifiers are missing.
    if item_ids is None or facility_ids is None:
        rr = min(K, pref.shape[0])
        cc = min(I, pref.shape[1])
        rate[:rr, :cc] = pref[:rr, :cc]
        return rate, horizon

    try:
        iids = np.asarray(item_ids, dtype=np.int64).ravel()
        fids = np.asarray(facility_ids, dtype=np.int64).ravel()
    except Exception:
        rr = min(K, pref.shape[0])
        cc = min(I, pref.shape[1])
        rate[:rr, :cc] = pref[:rr, :cc]
        return rate, horizon

    if fids.size != pref.shape[0] or iids.size != pref.shape[1]:
        rr = min(K, pref.shape[0])
        cc = min(I, pref.shape[1])
        rate[:rr, :cc] = pref[:rr, :cc]
        return rate, horizon

    # Map through explicit schema identifiers.
    for a, fac in enumerate(fids):
        if fac < 0 or fac >= K:
            continue
        for b, item in enumerate(iids):
            if item < 0 or item >= I:
                continue
            rate[fac, item] = pref[a, b]

    return rate, horizon


def _compute_local_caps(c, b, items, K):
    """Decode the same local opportunity-cost cap used by presolve."""
    m = len(items)
    caps = np.zeros((K, m), dtype=np.float64)
    if K <= 1 or m == 0:
        return caps

    for k in range(1, K):
        gap = c[0, items, :] - c[k, items, :] + np.maximum(
            0.0, b[0:1, :] - b[k:k + 1, :]
        )
        caps[k, :] = np.max(gap, axis=1)
        caps[k, :] = np.maximum(caps[k, :], 1e-6)

    return caps


def _solve_exact(items, adj, b, S, K, j):
    """Exact order-level fixed-charge assignment for small orders."""
    m = len(items)
    full = (1 << m) - 1
    INF = 1e100

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = {}

    for k in range(1, K):
        avail = 0
        for p, item in enumerate(items):
            if S[k, item] > 0.5:
                avail |= (1 << p)
        if avail == 0:
            continue

        cost_sub = [0.0] * (1 << m)
        for mask in range(1, 1 << m):
            lsb = mask & -mask
            p = lsb.bit_length() - 1
            cost_sub[mask] = cost_sub[mask ^ lsb] + adj[k, p]

        new_dp = dp[:]
        choice = {}

        for mask in range(1 << m):
            base = dp[mask]
            if base >= INF:
                continue
            ok = avail & mask
            if ok == 0:
                continue

            sub = ok
            while sub:
                val = base + b[k, j] + cost_sub[sub]
                nm = mask ^ sub
                if val < new_dp[nm] - 1e-12:
                    new_dp[nm] = val
                    choice[nm] = (mask, sub)
                sub = (sub - 1) & ok

        dp = new_dp
        choices[k] = choice

    best_cost = INF
    best_mask = full

    for mask in range(1 << m):
        base = dp[mask]
        if base >= INF:
            continue

        val = base
        rem = mask
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            val += adj[0, p]
            rem ^= lsb
        if mask:
            val += b[0, j]

        if val < best_cost - 1e-12:
            best_cost = val
            best_mask = mask

    allocation = {items[p]: 0 for p in range(m)}
    mask = best_mask

    for k in range(K - 1, 0, -1):
        if k in choices and mask in choices[k]:
            prev, sub = choices[k][mask]
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                allocation[items[p]] = k
                ss ^= lsb
            mask = prev

    return allocation


def _solve_greedy(items, adj, b, S, K, j):
    """Bounded local search for larger orders."""
    m = len(items)
    assign = [0] * m
    counts = {0: m}

    def allowed(pos, k):
        return k == 0 or S[k, items[pos]] > 0.5

    for _ in range(8):
        improved = False

        # Single-item improving moves.
        for pos in range(m):
            old = assign[pos]
            for new in range(K):
                if new == old or not allowed(pos, new):
                    continue

                delta = adj[new, pos] - adj[old, pos]
                if counts.get(old, 0) == 1:
                    delta -= b[old, j]
                if counts.get(new, 0) == 0:
                    delta += b[new, j]

                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] <= 0:
                        counts.pop(old, None)
                    counts[new] = counts.get(new, 0) + 1
                    assign[pos] = new
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility group moves, including moving the full fallback group.
        used_facilities = sorted([k for k, cnt in counts.items() if cnt > 0])
        for old_k in used_facilities:
            positions = [pos for pos, k in enumerate(assign) if k == old_k]
            if not positions:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not allowed(pos, new_k) for pos in positions):
                    continue

                delta = 0.0
                for pos in positions:
                    delta += adj[new_k, pos] - adj[old_k, pos]

                delta -= b[old_k, j]
                if counts.get(new_k, 0) == 0:
                    delta += b[new_k, j]

                if delta < -1e-12:
                    for pos in positions:
                        assign[pos] = new_k
                    counts[old_k] -= len(positions)
                    if counts[old_k] <= 0:
                        counts.pop(old_k, None)
                    counts[new_k] = counts.get(new_k, 0) + len(positions)
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    return {items[pos]: assign[pos] for pos in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = S.shape[1]

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    preferred_rate, art_horizon = _load_artifact(artifact, K, I)

    future_periods = max(0, T - t - 1)
    if art_horizon is not None and art_horizon > 0:
        target_horizon = min(future_periods, art_horizon)
    else:
        target_horizon = future_periods

    caps = _compute_local_caps(c, b, items, K)

    m = len(items)
    adj = np.full((K, m), 1e100, dtype=np.float64)

    for pos, item in enumerate(items):
        adj[0, pos] = c[0, item, j]

        for k in range(1, K):
            if S[k, item] <= 0.5:
                continue

            target = preferred_rate[k, item] * target_horizon
            penalty = 0.0

            if target > 1e-12 and preferred_rate[k, item] > 1e-12:
                ratio = float(S[k, item]) / target
                if ratio < 1.0:
                    penalty = caps[k, pos] * (1.0 - ratio)

            adj[k, pos] = c[k, item, j] + penalty

    # Small orders use exact fixed-charge subset DP; larger orders use local search.
    if m <= 10 and K * (3 ** m) <= 300_000:
        return _solve_exact(items, adj, b, S, K, j)

    return _solve_greedy(items, adj, b, S, K, j)