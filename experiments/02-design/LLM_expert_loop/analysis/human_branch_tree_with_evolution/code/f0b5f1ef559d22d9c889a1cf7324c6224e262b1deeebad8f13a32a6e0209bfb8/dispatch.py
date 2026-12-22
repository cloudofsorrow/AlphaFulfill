# DISPATCH_STRATEGY:
# Decode the presolve artifact exactly in the stored convention:
#   remaining = max(1, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# Add that penalty to real-facility item costs and form full order-level costs
# (item variable cost + per-order box fee for each used facility).
#
# Assignment search is layered:
# 1. Small orders are solved exactly by item-subset DP.
# 2. For larger orders with a moderate number of facilities, solve exactly by
#    enumerating the set of facilities used and assigning each item to the
#    cheapest facility in that set.
# 3. Otherwise, use deterministic greedy construction, multi-start randomized
#    greedy construction, and local search with one-item moves, whole-facility
#    moves, and pair swaps.
#
# All paths use the same order-level cost model, so box fees are never counted
# as one-time activation costs.

import numpy as np

_EXACT_ITEM_MAX = 12
_ITEM_DP_OPS_LIMIT = 2_500_000
_SUBSET_OPS_LIMIT = 2_000_000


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
            break
        prev, k, sub = entry
        mm = sub
        while mm:
            bit = mm & -mm
            pos = bit.bit_length() - 1
            assign[pos] = k
            mm &= mm - 1
        mask = prev

    for pos in range(m):
        if assign[pos] < 0:
            assign[pos] = 0

    return assign


def _solve_order_assignment(var_cost, box, rng):
    """Choose an order-level assignment using the best available bounded solver."""
    K, m = var_cost.shape
    if m == 0:
        return []

    # 1) Exact DP over item subsets for small orders.
    if m <= _EXACT_ITEM_MAX:
        est = (3 ** m) * max(1, K)
        if est <= _ITEM_DP_OPS_LIMIT:
            exact = _exact_order_assignment(var_cost, box)
            if exact is not None:
                return exact

    # 2) Exact facility-subset enumeration for larger orders when K is small
    #    enough. For a fixed used-facility set, each item simply picks the
    #    cheapest feasible facility in that set.
    if K <= 16:
        est = (1 << K) * max(1, m) * max(1, K)
        if est <= _SUBSET_OPS_LIMIT:
            best_assign = None
            best_cost = np.inf

            for mask in range(1, 1 << K):
                assign = []
                total = 0.0
                feasible = True

                for pos in range(m):
                    best_k = -1
                    best_v = np.inf
                    mm = mask
                    while mm:
                        lb = mm & -mm
                        k = lb.bit_length() - 1
                        v = var_cost[k, pos]
                        if np.isfinite(v) and v < best_v:
                            best_v = v
                            best_k = k
                        mm &= mm - 1

                    if best_k < 0:
                        feasible = False
                        break

                    assign.append(best_k)
                    total += best_v

                if not feasible:
                    continue

                used = set(assign)
                total += sum(box[k] for k in used)

                if total < best_cost - 1e-12:
                    best_cost = total
                    best_assign = assign

            if best_assign is not None:
                return best_assign

    # 3) Multi-start local search for the remaining large/K cases.
    def _local_search(assign, var_cost, box):
        current_cost = _assignment_cost(assign, var_cost, box)
        max_passes = 5
        improved = True
        passes = 0

        while improved and passes < max_passes:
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

            # Move all items currently served by one facility to another.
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
            if improved:
                continue

            # Pair swaps for moderate-sized orders.
            if m <= 50:
                for p1 in range(m):
                    for p2 in range(p1 + 1, m):
                        if assign[p1] == assign[p2]:
                            continue
                        k1_new = assign[p2]
                        k2_new = assign[p1]
                        if not np.isfinite(var_cost[k1_new, p1]) or not np.isfinite(var_cost[k2_new, p2]):
                            continue
                        new_assign = assign.copy()
                        new_assign[p1], new_assign[p2] = new_assign[p2], new_assign[p1]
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

            break

        return assign

    def _greedy_initial():
        used = set()
        assign = [0] * m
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
        return assign

    def _random_initial():
        assign = [0] * m
        for pos in range(m):
            candidates = [k for k in range(K) if np.isfinite(var_cost[k, pos])]
            if not candidates:
                assign[pos] = 0
                continue
            candidates.sort(key=lambda k: float(var_cost[k, pos]))
            top_n = min(3, len(candidates))
            if top_n <= 1:
                assign[pos] = candidates[0]
            else:
                idx = int(rng.integers(0, top_n))
                assign[pos] = candidates[idx]
        return assign

    best_assign = _local_search(_greedy_initial(), var_cost, box)
    best_cost = _assignment_cost(best_assign, var_cost, box)

    if rng is not None:
        if m <= 20:
            n_random = 6
        elif m <= 40:
            n_random = 3
        else:
            n_random = 1

        for _ in range(n_random):
            cand = _local_search(_random_initial(), var_cost, box)
            cand_cost = _assignment_cost(cand, var_cost, box)
            if cand_cost < best_cost - 1e-12:
                best_assign = cand
                best_cost = cand_cost

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item -> facility allocation for order q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape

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
            pref = None

    var_cost, box = _compute_var_costs(
        inst, q, j, S, t, T, pref, shadow_cap, rate_horizon
    )

    assign = _solve_order_assignment(var_cost, box, rng)

    allocation = {}
    for pos, k in enumerate(assign):
        allocation[items[pos]] = int(k)
    return allocation