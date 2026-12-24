# DISPATCH_STRATEGY: The artifact's preferred_rate and shadow_cap are decoded into a
# per-real-item scarcity penalty. For each order we solve an order-level facility
# assignment problem with variable cost + box fees + scarcity penalty. The fixed-charge
# assignment DP is used only when all relevant real facilities are included and the
# work budget is met; otherwise an artifact-guided local-search heuristic is used over
# a bounded candidate set. Fallback is handled robustly when the artifact is absent or
# malformed by using zero penalties.

import numpy as np

INF = float("inf")


def _load_artifact(artifact, K, I, T):
    """Return preferred_rate, shadow_cap, horizon.

    On any malformed artifact, returns a zero preferred_rate so the policy
    falls back to a myopic order-level optimization without crashing.
    """
    horizon = max(1, int(T) - 1)
    zero = np.zeros((K, I), dtype=np.float64)

    try:
        data = artifact_data(artifact, None)
    except Exception:
        return zero, 0.0, horizon

    if not isinstance(data, dict):
        return zero, 0.0, horizon

    pref = data.get("preferred_rate")
    if pref is None:
        return zero, 0.0, horizon

    try:
        pref = np.asarray(pref, dtype=np.float64)
        if pref.ndim == 2 and pref.shape == (I, K) and pref.shape != (K, I):
            pref = pref.T
        if pref.shape != (K, I):
            return zero, 0.0, horizon
        if not np.all(np.isfinite(pref)):
            pref = zero.copy()
        pref = np.maximum(pref, 0.0)

        shadow = data.get("shadow_cap", 0.0)
        try:
            shadow = float(shadow)
        except Exception:
            shadow = 0.0
        if not np.isfinite(shadow) or shadow < 0.0:
            shadow = 0.0

        horizon_raw = data.get("rate_horizon", horizon)
        try:
            horizon_raw = int(horizon_raw)
        except Exception:
            horizon_raw = horizon
        if horizon_raw <= 0:
            horizon_raw = horizon

        return pref, shadow, horizon_raw
    except Exception:
        return zero, 0.0, horizon


def _compute_penalty(pref, shadow, horizon, S, t, T):
    """Decode preferred_rate into a scarcity penalty matrix."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)
    if shadow <= 0.0:
        return penalty

    future = float(min(int(horizon), int(T) - 1) - int(t))
    if future <= 0.0:
        return penalty

    denom = pref * future
    valid = denom > 1e-12
    denom_safe = np.where(valid, denom, 1.0)
    short = np.maximum(0.0, 1.0 - np.asarray(S, dtype=np.float64) / denom_safe)
    penalty = np.where(valid, shadow * short, 0.0)
    penalty[0, :] = 0.0
    penalty[~np.isfinite(penalty)] = 0.0
    return penalty


def _assignment_cost(assign, items, j, c, b, S, penalty):
    """Cost of a complete order assignment including box fees and penalty."""
    used = set()
    total = 0.0
    for it in items:
        k = int(assign[it])
        if k != 0:
            if k < 0 or k >= S.shape[0] or S[k, it] <= 1e-12:
                return INF
            total += float(c[k, it, j]) + float(penalty[k, it])
        else:
            total += float(c[0, it, j])
        used.add(k)

    for k in used:
        total += float(b[k, j])
    return total


def _solve_exact_dp(items, candidates, j, c, b, S, penalty):
    """Exact fixed-charge assignment DP over the supplied candidates.

    This is exact only when the candidate list includes all relevant real
    facilities plus facility 0. No relevant-facility truncation is done here.
    """
    n = len(items)
    full = (1 << n) - 1

    best_fac_cost = np.full(1 << n, INF, dtype=np.float64)
    best_fac_k = np.zeros(1 << n, dtype=np.int32)

    for k in candidates:
        k = int(k)
        box = float(b[k, j])
        vals = np.empty(n, dtype=np.float64)

        for idx, it in enumerate(items):
            if k == 0:
                vals[idx] = float(c[0, it, j])
            else:
                if S[k, it] <= 1e-12:
                    vals[idx] = INF
                else:
                    vals[idx] = float(c[k, it, j]) + float(penalty[k, it])

        fac_cost = np.full(1 << n, INF, dtype=np.float64)
        fac_cost[0] = 0.0
        for mask in range(1, 1 << n):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            prev = mask ^ lsb
            if fac_cost[prev] < INF and vals[idx] < INF:
                fac_cost[mask] = fac_cost[prev] + vals[idx]

        for mask in range(1, 1 << n):
            if fac_cost[mask] < INF:
                total = fac_cost[mask] + box
                if total < best_fac_cost[mask]:
                    best_fac_cost[mask] = total
                    best_fac_k[mask] = k

    dp = np.full(1 << n, INF, dtype=np.float64)
    parent = np.zeros(1 << n, dtype=np.int32)
    dp[0] = 0.0

    for mask in range(1, 1 << n):
        sub = mask
        best = INF
        best_sub = 0
        while sub:
            if best_fac_cost[sub] < INF and dp[mask ^ sub] < INF:
                val = dp[mask ^ sub] + best_fac_cost[sub]
                if val < best:
                    best = val
                    best_sub = sub
            sub = (sub - 1) & mask
        dp[mask] = best
        parent[mask] = best_sub

    if dp[full] >= INF:
        return {it: 0 for it in items}

    assign = {}
    mask = full
    while mask:
        sub = int(parent[mask])
        if sub == 0:
            for idx in range(n):
                if mask & (1 << idx):
                    assign[items[idx]] = 0
            break
        k = int(best_fac_k[sub])
        for idx in range(n):
            if sub & (1 << idx):
                assign[items[idx]] = k
        mask ^= sub

    return assign


def _solve_heuristic(items, relevant, j, c, b, S, penalty, rng, max_candidates=100):
    """Bounded artifact-guided heuristic for larger order/candidate cases."""
    n = len(items)

    if len(relevant) <= max_candidates:
        selected = list(relevant)
    else:
        scored = []
        for k in relevant:
            cover = 0
            total = 0.0
            min_item = INF
            full_total = 0.0
            full_ok = True

            for it in items:
                if S[k, it] > 1e-12:
                    val = float(c[k, it, j]) + float(penalty[k, it])
                    cover += 1
                    total += val
                    if val < min_item:
                        min_item = val
                    full_total += val
                else:
                    full_ok = False

            if cover == 0:
                continue

            avg = total / cover
            min_sc = min_item + float(b[k, j])
            full_sc = full_total + float(b[k, j]) if full_ok else INF
            scored.append((min_sc, full_sc, avg, -cover, int(k)))

        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        selected = [x[4] for x in scored[:max_candidates]]

    candidates = [0] + list(selected)

    def cost(assign):
        return _assignment_cost(assign, items, j, c, b, S, penalty)

    best_assign = {it: 0 for it in items}
    best_cost = cost(best_assign)

    # Initial candidate: use one real facility for all items it can serve.
    for k in candidates[1:]:
        assign = {}
        for it in items:
            assign[it] = k if S[k, it] > 1e-12 else 0
        cst = cost(assign)
        if cst < best_cost - 1e-12:
            best_assign = assign
            best_cost = cst

    # Initial candidate: individually cheapest facility per item.
    assign = {}
    for it in items:
        best_k = 0
        best_sc = float(c[0, it, j])
        for k in candidates[1:]:
            if S[k, it] > 1e-12:
                sc = float(c[k, it, j]) + float(penalty[k, it])
                if sc < best_sc - 1e-12:
                    best_sc = sc
                    best_k = int(k)
        assign[it] = best_k
    cst = cost(assign)
    if cst < best_cost - 1e-12:
        best_assign = assign
        best_cost = cst

    # Local search: single-item moves and whole-facility block moves.
    improved = True
    passes = 0
    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves.
        for it in items:
            old = best_assign[it]
            for k in candidates:
                if k == old:
                    continue
                if k > 0 and S[k, it] <= 1e-12:
                    continue
                new_assign = dict(best_assign)
                new_assign[it] = k
                cst = cost(new_assign)
                if cst < best_cost - 1e-12:
                    best_assign = new_assign
                    best_cost = cst
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility block moves.
        used = set(best_assign.values())
        for old_k in used:
            old_items = [it for it, k in best_assign.items() if k == old_k]
            if not old_items:
                continue
            for new_k in candidates:
                if new_k == old_k:
                    continue
                if new_k > 0 and any(S[new_k, it] <= 1e-12 for it in old_items):
                    continue
                new_assign = dict(best_assign)
                for it in old_items:
                    new_assign[it] = new_k
                cst = cost(new_assign)
                if cst < best_cost - 1e-12:
                    best_assign = new_assign
                    best_cost = cst
                    improved = True
                    break
            if improved:
                break

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = int(S.shape[0])
    I = int(S.shape[1])

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow, horizon = _load_artifact(artifact, K, I, T)
    penalty = _compute_penalty(pref, shadow, horizon, S, t, T)

    relevant = [k for k in range(1, K) if any(S[k, it] > 1e-12 for it in items)]
    n = len(items)

    # Use exact DP only when every relevant real facility can be included and
    # the computation is bounded. Otherwise use the explicit heuristic.
    work = len(relevant) * (1 << n) + (3 ** n)
    if n <= 12 and work <= 600000:
        assign = _solve_exact_dp(items, [0] + relevant, j, c, b, S, penalty)
    else:
        assign = _solve_heuristic(items, relevant, j, c, b, S, penalty, rng, 100)

    # Final safety: complete coverage and no infeasible real-facility assignment.
    out = {}
    for it in items:
        k = assign.get(it, 0)
        try:
            k = int(k)
        except Exception:
            k = 0
        if k < 0 or k >= K:
            k = 0
        if k > 0 and S[k, it] <= 1e-12:
            k = 0
        out[it] = k

    return out