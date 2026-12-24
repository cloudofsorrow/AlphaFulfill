# DISPATCH_STRATEGY:
# Decode the presolve artifact exactly in the stored convention:
#   future = max(0, min(rate_horizon - t, T - t - 1))
# When future == 0, no real-facility scarcity penalty is applied.
# For future > 0:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# Effective item costs are base variable cost plus that penalty. Then an
# order-level assignment including per-order box fees is chosen. Small orders
# use exact set-partition DP; larger orders use randomized greedy + local
# search, seeded by rng, while keeping the same order-level cost model.

import numpy as np

_EXACT_MAX_ITEMS = 13
_EXACT_OPS_LIMIT = 8_000_000


def _future_periods(rate_horizon, t, T):
    """Return future demand periods after the current order, using stored horizon.

    Fixed presolve encodes rate_horizon = T - 1. Therefore future periods after
    dispatching the current order are exactly T - t - 1, and never negative.
    """
    if T is None or int(T) <= 1:
        return 0
    t_int = int(t)
    T_int = int(T)
    if t_int >= T_int:
        return 0

    rh_int = int(rate_horizon)
    return max(0, min(rh_int - t_int, T_int - t_int - 1))


def _compute_var_costs(inst, q, j, S, t, T, pref, shadow_cap, rate_horizon):
    """Build item-level effective variable costs for an order.

    Returns:
      var_cost: (K, m) float64 array. Real facilities with no stock for an item
                are infeasible for that item. Facility 0 is always available.
      box: (K,) float64 vector of per-order fixed charges for region j.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    Sf = np.asarray(S, dtype=np.float64)
    items = list(inst.order_types[q])
    K = Sf.shape[0]
    m = len(items)

    var_cost = np.full((K, m), np.inf, dtype=np.float64)
    box = np.asarray(b[:, j], dtype=np.float64)

    # Fallback facility is always available.
    for pos, item in enumerate(items):
        var_cost[0, pos] = c[0, item, j]

    # Real facilities: available only when current live stock is positive.
    for k in range(1, K):
        for pos, item in enumerate(items):
            if Sf[k, item] <= 0.0:
                continue
            var_cost[k, pos] = c[k, item, j]

    # Apply the artifact scarcity penalty only for strictly positive future
    # periods. This implements the exact future-period convention.
    future = _future_periods(rate_horizon, t, T)

    if pref is not None and K > 1 and future > 0:
        pref_arr = np.asarray(pref, dtype=np.float64)
        if pref_arr.shape == (K, Sf.shape[1]):
            for k in range(1, K):
                for pos, item in enumerate(items):
                    if Sf[k, item] <= 0.0:
                        continue
                    p = float(pref_arr[k, item])
                    if p > 1e-12:
                        need = p * future
                        if need > 1e-12 and Sf[k, item] < need:
                            penalty = float(shadow_cap) * max(
                                0.0, 1.0 - Sf[k, item] / need
                            )
                            var_cost[k, pos] += penalty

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
        # Build cost_k[sub] = cost for this facility to serve exactly subset sub.
        cost_k = np.full(1 << m, INF, dtype=np.float64)
        cost_k[0] = 0.0
        for sub in range(1, 1 << m):
            prev = sub & (sub - 1)
            lsb = sub ^ prev
            pos = lsb.bit_length() - 1
            v = var_cost[k, pos]
            if np.isfinite(v) and cost_k[prev] < INF / 2:
                if prev == 0:
                    cost_k[sub] = v + box[k]
                else:
                    cost_k[sub] = cost_k[prev] + v

        new_dp = dp.copy()
        for mask in range(1 << m):
            base = dp[mask]
            if base >= INF / 2:
                continue

            avail = full ^ mask
            sub = avail
            while sub:
                ck = cost_k[sub]
                if ck < INF / 2:
                    nm = mask | sub
                    val = base + ck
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


def _greedy_local_assignment(var_cost, box, rng):
    """Greedy fixed-charge assignment plus local search, with random restarts."""
    K, m = var_cost.shape
    if m == 0:
        return []

    def greedy_assign(order_positions, fac_order):
        used = set()
        assign = [-1] * m
        for pos in order_positions:
            best_k = 0
            best_cost = np.inf
            for k in fac_order:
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
        return assign

    def local_search(assign):
        current = _assignment_cost(assign, var_cost, box)
        improved = True
        passes = 0

        while improved and passes < 8:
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
                    if new_cost < current - 1e-12:
                        assign = new_assign
                        current = new_cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            # Move all items currently served by one facility to another.
            used_facs = set(assign)
            for old_k in list(used_facs):
                old_positions = [p for p, k in enumerate(assign) if k == old_k]
                if not old_positions:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if not all(
                        np.isfinite(var_cost[new_k, p]) for p in old_positions
                    ):
                        continue
                    new_assign = assign.copy()
                    for p in old_positions:
                        new_assign[p] = new_k
                    new_cost = _assignment_cost(new_assign, var_cost, box)
                    if new_cost < current - 1e-12:
                        assign = new_assign
                        current = new_cost
                        improved = True
                        break
                if improved:
                    break

        return assign

    best_assign = None
    best_cost = np.inf

    # Number of random starts depends on order size. Deterministic first start.
    n_starts = 8 if m <= 20 else 4

    for start in range(n_starts):
        order = list(range(m))
        facs = list(range(K))

        if start > 0 and rng is not None:
            rng.shuffle(order)
            rng.shuffle(facs)

        cur = greedy_assign(order, facs)
        cur = local_search(cur)
        cost = _assignment_cost(cur, var_cost, box)

        if cost < best_cost - 1e-12:
            best_assign = cur
            best_cost = cost

    return best_assign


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
    rate_horizon = int(T) - 1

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
                            rate_horizon = int(rh)
        except Exception:
            # Corrupted artifact: continue with an artifact-free cost model
            # rather than failing the order.
            pref = None

    var_cost, box = _compute_var_costs(
        inst, q, j, S, t, T, pref, shadow_cap, rate_horizon
    )

    m = len(items)

    # Use exact DP only when bounded; otherwise randomized local search.
    exact_ops = K * (3 ** m)
    if m <= _EXACT_MAX_ITEMS and exact_ops <= _EXACT_OPS_LIMIT:
        exact = _exact_order_assignment(var_cost, box)
        if exact is not None:
            allocation = {}
            for pos, k in enumerate(exact):
                allocation[items[pos]] = int(k)
            return allocation

    greedy = _greedy_local_assignment(var_cost, box, rng)
    allocation = {}
    for pos, k in enumerate(greedy):
        allocation[items[pos]] = int(k)
    return allocation