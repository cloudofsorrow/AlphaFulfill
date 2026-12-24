# DISPATCH_STRATEGY:
# Decode the presolve artifact into per-facility-item linear scarcity penalties:
#   penalty = shadow * max(0, 1 - S/(rate * future_periods))
# with future_periods = max(0, T - t - 1). For t >= T-1, future_periods is
# strictly 0, so real-facility scarcity penalties vanish.
# The adjusted item shipping cost is c[k,i,j] + penalty. Then make an
# order-level decision minimizing adjusted variable cost plus the per-order
# box fee for each used facility. Small orders are solved exactly via a
# bitmask DP over all feasible facilities and box fees; larger orders use a
# bounded greedy open/close facility heuristic. If the artifact is missing or
# corrupted, the same order-level optimizer runs with zero penalties.

import numpy as np

_INF = 1e100


def _load_artifact(artifact, inst):
    """Safely load and validate the penalty_params artifact."""
    if artifact is None:
        return None

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    pen = data.get("penalty_params")
    raw_rate_horizon = data.get("rate_horizon", int(inst.T))

    try:
        pen = np.asarray(pen, dtype=np.float32)
        rate_horizon = int(raw_rate_horizon)
    except (TypeError, ValueError):
        return None

    K, I = inst.n_facilities, inst.S.shape[1]
    if pen.ndim != 3 or pen.shape != (K, I, 2):
        return None

    pen = np.nan_to_num(pen, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if rate_horizon <= 0:
        rate_horizon = int(inst.T)

    return pen, rate_horizon


def _build_order_data(inst, S, items, j, t, T, pen, rate_horizon):
    """Build adjusted per-item facility costs and the new box-fee vector."""
    m = len(items)
    K = inst.n_facilities

    future_periods = max(0, int(T) - int(t) - 1)
    future_periods = min(future_periods, int(rate_horizon))

    # Include only facility 0 and real facilities that can serve at least one item.
    facilities = [0]
    for k in range(1, K):
        if any(float(S[k, item]) > 0.0 for item in items):
            facilities.append(k)

    K_sel = len(facilities)
    adj = np.full((K_sel, m), _INF, dtype=np.float64)

    for a, k in enumerate(facilities):
        for idx, item in enumerate(items):
            if k > 0 and float(S[k, item]) <= 0.0:
                continue

            val = float(inst.c[k, item, j])

            if k > 0 and future_periods > 0:
                rate = max(0.0, float(pen[k, item, 0]))
                shadow = max(0.0, float(pen[k, item, 1]))
                if rate > 0.0 and shadow > 0.0:
                    target = rate * future_periods
                    stock = float(S[k, item])
                    if target > 0.0 and stock < target:
                        val += shadow * (1.0 - stock / target)

            adj[a, idx] = val

    b_sel = np.array([float(inst.b[k, j]) for k in facilities], dtype=np.float64)
    return facilities, adj, b_sel


def _solve_exact_order(facilities, adj, b_sel, items, S):
    """Exact order-level DP over facilities with full box-fee accounting."""
    m = len(items)
    if m == 0:
        return {}

    full = (1 << m) - 1
    K_sel = len(facilities)

    dp = np.full(1 << m, _INF, dtype=np.float64)
    dp[0] = 0.0
    choices = []

    for a in range(K_sel):
        actual = facilities[a]

        sub_cost = np.zeros(1 << m, dtype=np.float64)
        feasible = np.ones(1 << m, dtype=bool)

        for mask in range(1, 1 << m):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev = mask ^ lsb
            sub_cost[mask] = sub_cost[prev] + adj[a, i]

            if actual != 0 and float(S[actual, items[i]]) <= 0.0:
                feasible[mask] = False
            else:
                feasible[mask] = feasible[prev]

        b_k = float(b_sel[a])
        new_dp = dp.copy()
        choice = np.full(1 << m, -1, dtype=np.int32)

        finite_masks = np.flatnonzero(dp < _INF * 0.5)
        for mask_int in finite_masks:
            mask = int(mask_int)
            rem = full ^ mask
            sub = rem
            while sub:
                if feasible[sub]:
                    out = mask | sub
                    val = dp[mask] + b_k + sub_cost[sub]
                    if val < new_dp[out]:
                        new_dp[out] = val
                        choice[out] = sub
                sub = (sub - 1) & rem

        dp = new_dp
        choices.append(choice)

    if not np.isfinite(dp[full]):
        return {items[i]: 0 for i in range(m)}

    mask = full
    alloc = {items[i]: 0 for i in range(m)}

    for a in reversed(range(K_sel)):
        sub = int(choices[a][mask])
        if sub >= 0:
            s = sub
            while s:
                lsb = s & -s
                i = lsb.bit_length() - 1
                alloc[items[i]] = facilities[a]
                s ^= lsb
            mask ^= sub

    return alloc


def _solve_large_order(facilities, adj, b_sel, items):
    """Greedy fixed-charge facility opening/closing heuristic for large orders."""
    m = len(items)
    K_sel = len(facilities)

    open_set = {0}
    fixed_cost = float(b_sel[0])
    best_val = adj[0].copy()

    # Greedy opening: add the facility with largest net variable-cost saving.
    while True:
        best_a = None
        best_net = 0.0

        for a in range(1, K_sel):
            if a in open_set:
                continue

            red = 0.0
            row = adj[a]
            for idx in range(m):
                delta = best_val[idx] - row[idx]
                if delta > 0.0:
                    red += delta

            net = red - float(b_sel[a])
            if net > best_net + 1e-12:
                best_net = net
                best_a = a

        if best_a is None:
            break

        open_set.add(best_a)
        fixed_cost += float(b_sel[best_a])
        row = adj[best_a]
        for idx in range(m):
            if row[idx] < best_val[idx] - 1e-12:
                best_val[idx] = row[idx]

    current_cost = fixed_cost + float(best_val.sum())

    # Closing pass: remove facilities whose fixed box fee is no longer justified.
    improved = True
    while improved:
        improved = False
        for a in list(open_set):
            if a == 0:
                continue

            trial_fixed = fixed_cost - float(b_sel[a])
            trial_best_val = np.full(m, _INF, dtype=np.float64)

            for o in open_set:
                if o == a:
                    continue
                row = adj[o]
                for idx in range(m):
                    if row[idx] < trial_best_val[idx]:
                        trial_best_val[idx] = row[idx]

            trial_cost = trial_fixed + float(trial_best_val.sum())
            if trial_cost < current_cost - 1e-9:
                open_set.remove(a)
                fixed_cost = trial_fixed
                best_val = trial_best_val
                current_cost = trial_cost
                improved = True
                break

    # Final assignment among remaining open facilities.
    alloc = {}
    for idx, item in enumerate(items):
        best_a = 0
        best_v = adj[0, idx]
        for a in open_set:
            val = adj[a, idx]
            if val < best_v:
                best_v = val
                best_a = a
        alloc[item] = facilities[best_a]

    return alloc


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for arriving order (q, j)."""
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    loaded = _load_artifact(artifact, inst)

    if loaded is None:
        K, I = S.shape
        pen = np.zeros((K, I, 2), dtype=np.float32)
        rate_horizon = int(inst.T)
    else:
        pen, rate_horizon = loaded

    facilities, adj, b_sel = _build_order_data(
        inst, S, items, j, t, T, pen, rate_horizon
    )

    m = len(items)
    K_sel = len(facilities)

    # Exact DP when its work is bounded; otherwise use the greedy heuristic.
    use_exact = False
    if m <= 14:
        ops = K_sel * (3 ** m)
        use_exact = ops <= 20_000_000

    if use_exact:
        return _solve_exact_order(facilities, adj, b_sel, items, S)

    return _solve_large_order(facilities, adj, b_sel, items)