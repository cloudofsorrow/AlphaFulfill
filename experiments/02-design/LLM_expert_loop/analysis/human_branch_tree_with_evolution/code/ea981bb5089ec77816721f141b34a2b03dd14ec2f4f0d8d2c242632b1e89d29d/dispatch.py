# DISPATCH_STRATEGY:
# Decode the presolve artifact exactly in the stored convention:
#   remaining = max(1, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# Add that penalty to real-facility item costs, form full order-level costs
# (item variable cost + per-order box fee for each used facility), and choose
# an order-level assignment. Small orders are solved exactly by subset DP over
# the order items; larger orders use a greedy assignment followed by local
# order-level improvement moves. The same order-level cost model is used for
# both paths.

import numpy as np

_EXACT_MAX_ITEMS = 10


def _compute_var_costs(inst, q, j, S, t, T, pref, shadow_cap, rate_horizon):
    """Build item-level effective variable costs for an order.

    Returns var_cost shape (K, m) and box vector shape (K,).
    Facility 0 is the fallback and never receives an artifact penalty.
    Real facilities with no current stock for an item are infeasible for that item.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    Sf = np.asarray(S, dtype=np.float64)
    items = list(inst.order_types[q])
    K = Sf.shape[0]
    m = len(items)

    var_cost = np.full((K, m), np.inf, dtype=np.float64)
    box = np.asarray(b[:, j], dtype=np.float64)

    # Fallback facility: always available.
    for pos, item in enumerate(items):
        var_cost[0, pos] = c[0, item, j]

    # Real facilities: start with base variable cost when stock is available.
    for k in range(1, K):
        for pos, item in enumerate(items):
            if Sf[k, item] <= 0.5:
                continue
            var_cost[k, pos] = c[k, item, j]

    # Apply the artifact scarcity penalty on top of real-facility base costs.
    if pref is not None and K > 1:
        pref_arr = np.asarray(pref, dtype=np.float64)
        if pref_arr.shape == (K, Sf.shape[1]):
            remaining = max(1, int(rate_horizon) - int(t))
            for k in range(1, K):
                for pos, item in enumerate(items):
                    if Sf[k, item] <= 0.5:
                        continue
                    p = float(pref_arr[k, item])
                    if p > 1e-12:
                        need = p * remaining
                        if need > 1e-12 and Sf[k, item] < need:
                            penalty = float(shadow_cap) * (1.0 - Sf[k, item] / need)
                            var_cost[k, pos] += max(0.0, penalty)

    return var_cost, box


def _assignment_cost(assign, var_cost, box):
    """Total order-level cost for a list assignment of positions."""
    total = 0.0
    used = set()
    for pos, k in enumerate(assign):
        total += var_cost[k, pos]
        used.add(int(k))
    for k in used:
        total += box[k]
    return total


def _exact_order_assignment(var_cost, box):
    """Exact set-partition DP over items for small orders.

    Returns a list of facility indices, one per item position, or None.
    """
    K, m = var_cost.shape
    if m == 0:
        return []

    full = (1 << m) - 1
    INF = 1e100

    active_ks = [k for k in range(K) if np.any(np.isfinite(var_cost[k]))]
    if not active_ks:
        return None

    dp = np.full(1 << m, INF, dtype=np.float64)
    dp[0] = 0.0
    parent = [None] * (1 << m)

    for k in active_ks:
        cost_k = np.full(1 << m, INF, dtype=np.float64)
        cost_k[0] = 0.0

        # Cost for this facility to serve exactly subset sub.
        for sub in range(1, 1 << m):
            total = float(box[k])
            ok = True
            mm = sub
            while mm:
                bit = mm & -mm
                pos = bit.bit_length() - 1
                v = var_cost[k, pos]
                if not np.isfinite(v):
                    ok = False
                    break
                total += v
                mm &= mm - 1
            if ok:
                cost_k[sub] = total

        new_dp = dp.copy()
        for mask in range(1 << m):
            if dp[mask] >= INF / 2:
                continue
            avail = full ^ mask
            sub = avail
            while sub:
                if cost_k[sub] < INF / 2:
                    nm = mask | sub
                    val = dp[mask] + cost_k[sub]
                    if val < new_dp[nm] - 1e-12:
                        new_dp[nm] = val
                        parent[nm] = (mask, int(k), sub)
                sub = (sub - 1) & avail
        dp = new_dp

    if dp[full] >= INF / 2:
        return None

    assign = [-1] * m
    mask = full
    while mask != 0:
        entry = parent[mask]
        if entry is None:
            # Should not happen for a finite DP state, but repair defensively.
            break
        prev, k, sub = entry
        mm = sub
        while mm:
            bit = mm & -mm
            pos = bit.bit_length() - 1
            assign[pos] = k
            mm &= mm - 1
        mask = prev

    # Defensive repair: any unresolved item goes to fallback.
    for pos in range(m):
        if assign[pos] < 0:
            assign[pos] = 0

    return assign


def _greedy_local_assignment(var_cost, box):
    """Greedy fixed-charge assignment followed by order-level local search."""
    K, m = var_cost.shape
    used = set()
    assign = [-1] * m

    for pos in range(m):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            v = var_cost[k, pos]
            if not np.isfinite(v):
                continue
            extra = box[k] if k not in used else 0.0
            cost = v + extra
            if (
                cost < best_cost - 1e-12
                or (abs(cost - best_cost) <= 1e-12 and k > 0 and best_k == 0)
            ):
                best_cost = cost
                best_k = k
        assign[pos] = int(best_k)
        used.add(int(best_k))

    current_cost = _assignment_cost(assign, var_cost, box)
    improved = True
    passes = 0

    while improved and passes < 6:
        improved = False
        passes += 1

        # Move one item to another facility.
        for pos in range(m):
            old_k = assign[pos]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not np.isfinite(var_cost[new_k, pos]):
                    continue
                new_assign = assign.copy()
                new_assign[pos] = new_k
                new_cost = _assignment_cost(new_assign, var_cost, box)
                if new_cost < current_cost - 1e-12:
                    assign = new_assign
                    current_cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items currently served by one facility to another facility.
        used_facs = set(assign)
        for old_k in list(used_facs):
            old_positions = [p for p, k in enumerate(assign) if k == old_k]
            if not old_positions:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not all(np.isfinite(var_cost[new_k, p]) for p in old_positions):
                    continue
                new_assign = assign.copy()
                for p in old_positions:
                    new_assign[p] = new_k
                new_cost = _assignment_cost(new_assign, var_cost, box)
                if new_cost < current_cost - 1e-12:
                    assign = new_assign
                    current_cost = new_cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item -> facility allocation for order q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape

    # Extract and validate artifact fields. True presolve artifact uses
    # canonical item_ids and facility_ids, so we validate that before use.
    data = artifact_data(artifact, None)
    pref = None
    shadow_cap = 0.0
    rate_horizon = max(1, int(T) - 1)

    if isinstance(data, dict):
        try:
            pref_raw = data.get("preferred_rate")
            if pref_raw is not None:
                arr = np.asarray(pref_raw, dtype=np.float64)
                if arr.shape == (K, I):
                    ok = True

                    item_ids = data.get("item_ids")
                    facility_ids = data.get("facility_ids")

                    if item_ids is not None:
                        ids = np.asarray(item_ids).ravel()
                        if ids.shape[0] != I or not np.array_equal(ids, np.arange(I)):
                            ok = False

                    if facility_ids is not None:
                        ids = np.asarray(facility_ids).ravel()
                        if ids.shape[0] != K or not np.array_equal(ids, np.arange(K)):
                            ok = False

                    if ok:
                        pref = arr
                        sh = data.get("shadow_cap")
                        if sh is not None and np.isfinite(float(sh)):
                            shadow_cap = float(sh)
                        rh = data.get("rate_horizon")
                        if rh is not None:
                            rate_horizon = max(1, int(rh))
        except Exception:
            # Corrupted artifact: dispatch continues with an artifact-free
            # cost model rather than failing the order.
            pref = None

    var_cost, box = _compute_var_costs(
        inst, q, j, S, t, T, pref, shadow_cap, rate_horizon
    )

    m = len(items)
    if m <= _EXACT_MAX_ITEMS:
        exact = _exact_order_assignment(var_cost, box)
        if exact is not None:
            allocation = {}
            for pos, k in enumerate(exact):
                allocation[items[pos]] = int(k)
            return allocation

    greedy = _greedy_local_assignment(var_cost, box)
    allocation = {}
    for pos, k in enumerate(greedy):
        allocation[items[pos]] = int(k)
    return allocation