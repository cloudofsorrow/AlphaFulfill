# DISPATCH_STRATEGY:
# Decode the presolve artifact exactly in the stored horizon convention:
#   remaining = max(1, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# Add that penalty to real-facility item costs, form full order-level costs
# (item variable cost + per-order box fee for each used facility), and choose
# an order-level assignment. Small orders are solved exactly by subset DP over
# the order items; larger orders use multiple greedy/random starts followed by
# local order-level improvement moves. The same order-level cost model is used
# for both paths, with a tie-break that prefers assignments with lower total
# scarcity penalty when current order cost is equal.

import numpy as np

_EXACT_MAX_ITEMS = 10


def _compute_var_costs(inst, q, j, S, t, T, pref, shadow_cap, rate_horizon):
    """Build item-level effective variable costs for an order.

    Returns:
        var_cost: (K, m) float array, inf where a facility cannot serve an item.
        box:      (K,)   float array of per-order box fees for region j.
        penalty:  (K, m) float array of the scarcity penalty added to var_cost.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    Sf = np.asarray(S, dtype=np.float64)
    items = list(inst.order_types[q])
    K = Sf.shape[0]
    m = len(items)

    var_cost = np.full((K, m), np.inf, dtype=np.float64)
    box = np.asarray(b[:, j], dtype=np.float64)
    penalty = np.zeros((K, m), dtype=np.float64)

    # Fallback facility: always available and never receives an artifact penalty.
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
                            pen = float(shadow_cap) * (1.0 - Sf[k, item] / need)
                            if pen > 0.0:
                                var_cost[k, pos] = float(var_cost[k, pos]) + pen
                                penalty[k, pos] = pen

    return var_cost, box, penalty


def _exact_order_assignment(var_cost, box, penalty):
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
    dp_res = np.full(1 << m, INF, dtype=np.float64)
    dp[0] = 0.0
    dp_res[0] = 0.0
    parent = [None] * (1 << m)

    for k in active_ks:
        cost_k = np.full(1 << m, INF, dtype=np.float64)
        res_k = np.full(1 << m, INF, dtype=np.float64)
        cost_k[0] = 0.0
        res_k[0] = 0.0

        # Cost for this facility to serve exactly subset sub.
        for sub in range(1, 1 << m):
            total = float(box[k])
            total_res = 0.0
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
                total_res += penalty[k, pos]
                mm &= mm - 1
            if ok:
                cost_k[sub] = total
                res_k[sub] = total_res

        new_dp = dp.copy()
        new_dp_res = dp_res.copy()

        for mask in range(1 << m):
            if dp[mask] >= INF / 2:
                continue
            avail = full ^ mask
            sub = avail
            while sub:
                if cost_k[sub] < INF / 2:
                    nm = mask | sub
                    val = dp[mask] + cost_k[sub]
                    res = dp_res[mask] + res_k[sub]

                    if val < new_dp[nm] - 1e-9 or (
                        abs(val - new_dp[nm]) <= 1e-9
                        and res < new_dp_res[nm] - 1e-12
                    ):
                        new_dp[nm] = val
                        new_dp_res[nm] = res
                        parent[nm] = (mask, int(k), sub)
                sub = (sub - 1) & avail

        dp = new_dp
        dp_res = new_dp_res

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


def _large_order_assignment(var_cost, box, penalty, rng):
    """Improved order-level assignment for larger orders.

    Starts from several greedy/random configurations and improves each with
    single-item and whole-facility movements. Uses total penalty as a
    tie-break to conserve scarce real inventory when current cost is equal.
    """
    K, m = var_cost.shape

    def _cost_res(assign):
        total = 0.0
        used = set()
        total_res = 0.0
        for pos, k in enumerate(assign):
            total += var_cost[k, pos]
            total_res += penalty[k, pos]
            used.add(int(k))
        for k in used:
            total += box[k]
        return total, total_res

    def _improve(assign):
        current_cost, current_res = _cost_res(assign)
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
                    new_cost, new_res = _cost_res(new_assign)

                    if new_cost < current_cost - 1e-12 or (
                        abs(new_cost - current_cost) <= 1e-12
                        and new_res < current_res - 1e-12
                    ):
                        assign = new_assign
                        current_cost, current_res = new_cost, new_res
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
                    new_cost, new_res = _cost_res(new_assign)

                    if new_cost < current_cost - 1e-12 or (
                        abs(new_cost - current_cost) <= 1e-12
                        and new_res < current_res - 1e-12
                    ):
                        assign = new_assign
                        current_cost, current_res = new_cost, new_res
                        improved = True
                        break
                if improved:
                    break

        return assign, current_cost, current_res

    starts = []

    # Safe fallback-only allocation.
    starts.append([0] * m)

    # Forward and reverse greedy starts.
    for reverse_order in (False, True):
        used = set()
        assign = [0] * m
        pos_order = range(m - 1, -1, -1) if reverse_order else range(m)
        for pos in pos_order:
            best_k = 0
            best_cost = np.inf
            best_res = np.inf
            for k in range(K):
                if not np.isfinite(var_cost[k, pos]):
                    continue
                extra = box[k] if k not in used else 0.0
                val = var_cost[k, pos] + extra
                res = penalty[k, pos]
                if val < best_cost - 1e-12 or (
                    abs(val - best_cost) <= 1e-12 and res < best_res - 1e-12
                ):
                    best_cost = val
                    best_res = res
                    best_k = k
            assign[pos] = int(best_k)
            used.add(int(best_k))
        starts.append(assign)

    # Best single-facility allocations, up to three candidates.
    full_candidates = []
    for k in range(K):
        if all(np.isfinite(var_cost[k, p]) for p in range(m)):
            c, res = _cost_res([k] * m)
            full_candidates.append((c, res, k))
    full_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, k in full_candidates[:3]:
        starts.append([k] * m)

    # Random starts, safely using rng if available.
    if rng is not None:
        try:
            finite_ks = []
            for p in range(m):
                ks = [k for k in range(K) if np.isfinite(var_cost[k, p])]
                finite_ks.append(ks)

            for _ in range(4):
                assign = []
                for p in range(m):
                    ks = finite_ks[p]
                    if len(ks) == 1:
                        assign.append(int(ks[0]))
                    else:
                        assign.append(int(ks[rng.integers(0, len(ks))]))
                starts.append(assign)
        except Exception:
            pass

    best_assign = None
    best_cost = np.inf
    best_res = np.inf

    for assign in starts:
        assign, cost, res = _improve(assign)
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and res < best_res - 1e-12
        ):
            best_assign = assign
            best_cost = cost
            best_res = res

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item -> facility allocation for order q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape

    # Extract and validate artifact fields. True presolve artifact uses
    # canonical item_ids and facility_ids, so validate that before use.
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

    var_cost, box, penalty = _compute_var_costs(
        inst, q, j, S, t, T, pref, shadow_cap, rate_horizon
    )

    m = len(items)
    if m <= _EXACT_MAX_ITEMS:
        exact = _exact_order_assignment(var_cost, box, penalty)
        if exact is not None:
            allocation = {}
            for pos, k in enumerate(exact):
                allocation[items[pos]] = int(k)
            return allocation

    greedy = _large_order_assignment(var_cost, box, penalty, rng)
    allocation = {}
    for pos, k in enumerate(greedy):
        allocation[items[pos]] = int(k)
    return allocation