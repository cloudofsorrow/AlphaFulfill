# DISPATCH_STRATEGY:
# Decode the presolve Artifact into per-unit future scarcity penalties:
# penalty_k_i = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods)).
# If preferred_rate * future_periods is zero, the future target usage is zero, so
# the penalty is zero rather than shadow_cap. Then choose an order-level assignment
# minimizing current variable cost + per-used-facility box fees + encoded future
# inventory penalties. Small orders are solved exactly via subset DP over the order
# items; larger orders use a local search. The policy never mutates S.

import numpy as np

INF = 1e100


def _get_artifact_data(artifact):
    """Return artifact data dict, if present and well-formed."""
    if artifact is None:
        return None

    data = None
    # Use the dispatch helper when available; fall back to the dataclass field
    # only if the helper is not injected in the current environment.
    try:
        data = artifact_data(artifact, None)
    except NameError:
        data = getattr(artifact, "data", None)

    if not isinstance(data, dict):
        return None
    return data


def _compute_penalties(S, preferred_rate, shadow_cap, rate_horizon, t, T):
    """Compute future scarcity penalties for consuming real inventory.

    The dispatch decoder mirrors the fixed presolve encoder:
        future_periods = max(0, min(rate_horizon, T - 1) - t)
    A real pair with no future target usage (rate * future_periods <= 0)
    receives zero penalty, not shadow_cap.
    """
    K, I = S.shape
    pen = np.zeros((K, I), dtype=np.float64)

    if preferred_rate is None:
        return pen

    try:
        pref = np.asarray(preferred_rate, dtype=np.float64)
    except Exception:
        return pen

    if pref.shape != (K, I):
        if pref.shape == (I, K):
            pref = pref.T
        else:
            return pen

    try:
        cap = float(shadow_cap)
    except Exception:
        return pen

    if cap <= 0.0:
        return pen

    try:
        h = int(rate_horizon)
    except Exception:
        h = max(1, int(T) - 1)

    if h <= 0:
        h = max(1, int(T) - 1)

    future = max(0, min(h, int(T) - 1) - int(t))
    if future <= 0:
        return pen

    for k in range(1, K):
        for i in range(I):
            rate = pref[k, i]
            if not np.isfinite(rate) or rate <= 0.0:
                continue

            target = rate * future
            if target <= 0.0:
                continue

            stock = float(S[k, i])
            if stock <= 0.0:
                pen[k, i] = cap
            else:
                ratio = stock / target
                if ratio < 1.0:
                    pen[k, i] = min(cap, cap * (1.0 - ratio))
    return pen


def _select_candidate_facilities(items, S, c, b, j, penalty, max_real=48):
    """Build a bounded list of useful candidate facilities for the current order."""
    candidates = [0]
    real = []
    K = S.shape[0]

    for k in range(1, K):
        if any(S[k, item] > 1e-12 for item in items):
            real.append(k)

    if not real:
        return candidates

    if len(real) <= max_real:
        return candidates + real

    # If there are many real facilities, keep the most promising ones.
    b0 = float(b[0, j])
    scored = []
    for k in real:
        score = 0.0
        all_available = True
        any_available = False

        for item in items:
            if S[k, item] > 1e-12:
                any_available = True
                saving = float(c[0, item, j]) - (
                    float(c[k, item, j]) + float(penalty[k, item])
                )
                if saving > 0.0:
                    score += saving
            else:
                all_available = False

        if any_available and all_available:
            score += b0 - float(b[k, j])

        scored.append((score, k))

    scored.sort(key=lambda x: x[0], reverse=True)
    candidates += [k for _, k in scored[:max_real]]
    return candidates


def _assignment_cost(assign, items, S, c, b, j, penalty):
    """Exact ordered cost for an assignment under c, b, and future penalties."""
    used = set()
    total = 0.0

    for item in items:
        k = assign[item]
        if k > 0 and S[k, item] <= 1e-12:
            return INF

        total += float(c[k, item, j])
        if k > 0:
            total += float(penalty[k, item])
        used.add(k)

    for k in used:
        total += float(b[k, j])

    return total


def _solve_order_assignment(items, S, c, b, j, penalty):
    """Choose a complete order-level assignment.

    For small item counts this uses exact subset DP over partitions:
    each block in the partition is served by one facility, paying its box fee
    once. For larger orders it uses a bounded local search seeded with sensible
    order-level assignments.
    """
    n = len(items)
    full_mask = (1 << n) - 1
    candidates = _select_candidate_facilities(items, S, c, b, j, penalty)
    L = len(candidates)

    # Effective per-item costs, with box fees handled separately per facility.
    e = np.full((L, n), INF, dtype=np.float64)
    for kk, k in enumerate(candidates):
        for idx, item in enumerate(items):
            if k == 0:
                e[kk, idx] = float(c[k, item, j])
            else:
                if S[k, item] > 1e-12:
                    e[kk, idx] = float(c[k, item, j]) + float(penalty[k, item])

    if n <= 12:
        # Exact subset DP.
        single_cost = np.full(1 << n, INF, dtype=np.float64)
        single_fac = np.zeros(1 << n, dtype=np.int32)
        fac_cost = np.full(1 << n, INF, dtype=np.float64)

        for kk, k in enumerate(candidates):
            box = float(b[k, j])
            fac_cost.fill(INF)
            fac_cost[0] = box

            for mask in range(1, 1 << n):
                lsb = mask & -mask
                idx = (lsb.bit_length() - 1)
                prev = mask ^ lsb

                if fac_cost[prev] < INF and e[kk, idx] < INF:
                    val = fac_cost[prev] + e[kk, idx]
                else:
                    val = INF

                fac_cost[mask] = val
                if val < single_cost[mask]:
                    single_cost[mask] = val
                    single_fac[mask] = kk

        dp = np.full(1 << n, INF, dtype=np.float64)
        parent = np.zeros(1 << n, dtype=np.int32)
        dp[0] = 0.0

        for mask in range(1, 1 << n):
            sub = mask
            best = INF
            while sub:
                if single_cost[sub] < INF:
                    val = dp[mask ^ sub] + single_cost[sub]
                    if val < best:
                        best = val
                        parent[mask] = sub
                sub = (sub - 1) & mask
            dp[mask] = best

        assign = {}
        mask = full_mask
        safety = 0
        while mask:
            block = int(parent[mask])
            if block == 0 or safety > n + 1:
                for idx in range(n):
                    if mask & (1 << idx):
                        assign[items[idx]] = 0
                break

            k = int(candidates[int(single_fac[block])])
            for idx in range(n):
                if block & (1 << idx):
                    assign[items[idx]] = k
            mask ^= block
            safety += 1

        return assign

    # Larger-order heuristic: start from a small set of good order-level
    # assignments, then improve with item moves and whole-facility block moves.
    seeds = []

    fb_assign = {item: 0 for item in items}
    seeds.append(fb_assign)

    for k in candidates:
        if k == 0:
            continue
        a = {}
        for item in items:
            if S[k, item] > 1e-12:
                a[item] = k
            else:
                a[item] = 0
        seeds.append(a)

    def cost(a):
        return _assignment_cost(a, items, S, c, b, j, penalty)

    assign = min(seeds, key=cost)
    best_cost = cost(assign)

    improved = True
    passes = 0
    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves.
        for item in items:
            old = assign[item]
            for k in candidates:
                if k == old:
                    continue
                if k > 0 and S[k, item] <= 1e-12:
                    continue

                new_assign = assign.copy()
                new_assign[item] = k
                new_cost = cost(new_assign)

                if new_cost < best_cost - 1e-10:
                    assign = new_assign
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility block moves.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_items = [item for item, k in assign.items() if k == old_k]
            for new_k in candidates:
                if new_k == old_k:
                    continue
                if new_k > 0 and any(S[new_k, item] <= 1e-12 for item in old_items):
                    continue

                new_assign = assign.copy()
                for item in old_items:
                    new_assign[item] = new_k

                new_cost = cost(new_assign)
                if new_cost < best_cost - 1e-10:
                    assign = new_assign
                    best_cost = new_cost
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

    data = _get_artifact_data(artifact)
    if data is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        preferred_rate = data.get("preferred_rate")
        shadow_cap = data.get("shadow_cap", 0.0)
        rate_horizon = data.get("rate_horizon", max(1, int(T) - 1))
        penalty = _compute_penalties(
            S_arr, preferred_rate, shadow_cap, rate_horizon, t, T
        )

    allocation = _solve_order_assignment(
        items, S_arr, inst.c, inst.b, j, penalty
    )

    complete = {}
    for item in items:
        k = allocation.get(item, 0)
        if k < 0 or k >= K:
            k = 0
        complete[int(item)] = int(k)

    return complete