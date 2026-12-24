# DISPATCH_STRATEGY:
#
# The fixed presolve artifact stores preferred_rate, shadow_cap, and
# rate_horizon.  For the current order only, decode an opportunity-cost
# penalty for each real facility/item pair:
#
#   future = max(0, min(rate_horizon - t, T - t - 1))
#   target = preferred_rate[k, i] * future
#   penalty = shadow_cap * max(0, 1 - S[k, i] / target)   if future > 0
#   penalty = 0                                            if future == 0
#
# The penalty is computed only for items in the current order.  The current
# order is then solved as an order-level facility-opening problem with exact
# per-order box fees: each used facility pays its box fee once for this order.
#
# A greedy warm start plus branch-and-bound with a node cap is used.  If the
# artifact is missing or malformed, the method falls back to myopic current
# cost with zero inventory penalties.

import numpy as np


def _load_artifact_policy(inst, artifact, t, T):
    """Load preferred_rate, shadow_cap, and decoded future periods."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    preferred_rate = np.zeros((K, I), dtype=np.float64)
    shadow_cap = 0.0
    rate_horizon = max(1, int(T) - 1)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        future = max(0, min(rate_horizon - int(t), int(T) - int(t) - 1))
        return preferred_rate, shadow_cap, future

    raw_rate = data.get("preferred_rate", None)
    if raw_rate is not None:
        arr = np.asarray(raw_rate, dtype=np.float64)

        if arr.ndim == 2:
            if arr.shape == (K, I):
                pass
            elif arr.shape == (I, K) and I != K:
                arr = arr.T
            else:
                arr = np.zeros((K, I), dtype=np.float64)
        else:
            arr = np.zeros((K, I), dtype=np.float64)

        facility_ids = data.get("facility_ids", None)
        item_ids = data.get("item_ids", None)

        if arr.shape == (K, I) and (facility_ids is not None or item_ids is not None):
            try:
                fac_list = list(np.asarray(facility_ids).reshape(-1)) if facility_ids is not None else None
                item_list = list(np.asarray(item_ids).reshape(-1)) if item_ids is not None else None

                if (
                    fac_list is not None
                    and item_list is not None
                    and len(fac_list) == K
                    and len(item_list) == I
                ):
                    canonical_fac = all(int(f) == idx for idx, f in enumerate(fac_list))
                    canonical_item = all(int(f) == idx for idx, f in enumerate(item_list))

                    if not canonical_fac or not canonical_item:
                        mapped = np.zeros((K, I), dtype=np.float64)
                        for a, fid in enumerate(fac_list):
                            fi = int(fid)
                            if 0 <= fi < K:
                                for b, iid in enumerate(item_list):
                                    ii = int(iid)
                                    if 0 <= ii < I:
                                        mapped[fi, ii] = arr[a, b]
                        arr = mapped
            except Exception:
                pass

        preferred_rate = np.where(np.isfinite(arr), arr, 0.0)
        preferred_rate = np.clip(preferred_rate, 0.0, None)
        preferred_rate[0, :] = 0.0

    sh = data.get("shadow_cap", None)
    if sh is not None:
        try:
            shadow_cap = float(sh)
            if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
                shadow_cap = 0.0
        except Exception:
            shadow_cap = 0.0

    rh = data.get("rate_horizon", None)
    if rh is not None:
        try:
            cand = int(rh)
            if 0 < cand <= 100000000:
                rate_horizon = cand
        except Exception:
            pass

    # Exclude the current order.  If t == T-1, no future periods remain.
    future = max(0, min(rate_horizon - int(t), int(T) - int(t) - 1))
    return preferred_rate, float(shadow_cap), future


def _compute_future_penalty(S, preferred_rate, shadow_cap, future, items):
    """Compute scarcity penalties only for the current order's items."""
    K = S.shape[0]
    penalty = np.zeros((len(items), K), dtype=np.float64)

    if shadow_cap <= 0.0 or future <= 0:
        return penalty

    target_periods = float(future)

    for a, item in enumerate(items):
        for k in range(1, K):
            rate = float(preferred_rate[k, item])
            if rate <= 1e-12:
                continue

            target = rate * target_periods
            if target <= 1e-12:
                penalty[a, k] = shadow_cap
                continue

            ratio = float(S[k, item]) / target
            penalty[a, k] = min(shadow_cap, max(0.0, shadow_cap * (1.0 - ratio)))

    return penalty


def _greedy_assignment(items, assign_cost, open_cost, choices):
    """Generate several warm-start assignments and return the best one."""
    m = len(items)
    best_alloc = None
    best_cost = np.inf

    def _consider(alloc):
        nonlocal best_alloc, best_cost
        if len(alloc) != m:
            return

        used = set(alloc.values())
        cost = 0.0
        for a, item in enumerate(items):
            k = alloc[item]
            cost += assign_cost[a, k]
        for k in used:
            cost += open_cost[k]

        if cost < best_cost - 1e-12:
            best_cost = float(cost)
            best_alloc = {item: int(k) for item, k in alloc.items()}

    if m == 0:
        return {}, 0.0

    # Cheapest facility per item, ignoring box fees.
    alloc1 = {}
    for a, item in enumerate(items):
        k = min(choices[a], key=lambda kk: assign_cost[a, kk])
        alloc1[item] = k
    _consider(alloc1)

    # Cheapest facility per item including a per-item box overcharge.
    alloc2 = {}
    for a, item in enumerate(items):
        k = min(choices[a], key=lambda kk: assign_cost[a, kk] + open_cost[kk])
        alloc2[item] = k
    _consider(alloc2)

    # All items to a single common facility, when feasible.
    common = set(choices[0])
    for a in range(1, m):
        common = common.intersection(choices[a])
    for k in sorted(common):
        alloc = {items[a]: int(k) for a in range(m)}
        _consider(alloc)

    # Sequential incremental assignments with multiple orders.
    orderings = [
        list(range(m)),
        sorted(range(m), key=lambda a: len(choices[a])),
        sorted(range(m), key=lambda a: -len(choices[a])),
    ]

    for order in orderings:
        used = set()
        alloc = {}
        for a in order:
            best_k = choices[a][0]
            best_inc = np.inf
            for k in choices[a]:
                inc = assign_cost[a, k] + (open_cost[k] if k not in used else 0.0)
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k
            alloc[items[a]] = best_k
            used.add(best_k)
        _consider(alloc)

    return best_alloc, best_cost


def _branch_bound_assignment(items, assign_cost, open_cost, choices, initial_alloc, initial_cost):
    """Order-level branch-and-bound with a node budget."""
    m = len(items)
    if m == 0:
        return {}, 0.0

    order = sorted(range(m), key=lambda a: (len(choices[a]), a))

    min_assign = np.array([
        min(assign_cost[a, k] for k in choices[a])
        for a in range(m)
    ], dtype=np.float64)

    rem_min = np.zeros(m + 1, dtype=np.float64)
    for pos in range(m - 1, -1, -1):
        rem_min[pos] = rem_min[pos + 1] + min_assign[order[pos]]

    best_alloc = {item: int(k) for item, k in initial_alloc.items()}
    best_cost = float(initial_cost)

    MAX_NODES = 25000
    nodes = 0
    aborted = False
    partial = [0] * m

    def dfs(pos, used, current_cost):
        nonlocal nodes, best_alloc, best_cost, aborted

        if aborted:
            return

        nodes += 1
        if nodes > MAX_NODES:
            aborted = True
            return

        if pos == m:
            if current_cost < best_cost - 1e-12:
                best_cost = float(current_cost)
                best_alloc = {
                    items[order[p]]: int(partial[p])
                    for p in range(m)
                }
            return

        lb = current_cost + rem_min[pos]
        if lb >= best_cost - 1e-12:
            return

        a = order[pos]
        cand = []

        for k in choices[a]:
            inc = assign_cost[a, k] + (open_cost[k] if k not in used else 0.0)
            cand.append((inc, k))

        cand.sort(key=lambda x: x[0])

        for inc, k in cand:
            if aborted:
                return
            if current_cost + inc + rem_min[pos + 1] >= best_cost - 1e-12:
                continue

            partial[pos] = int(k)
            new_used = set(used)
            new_used.add(int(k))
            dfs(pos + 1, new_used, current_cost + inc)
            partial[pos] = 0

    dfs(0, set(), 0.0)
    return best_alloc, best_cost


def _order_assignment(q, j, S, inst, preferred_rate, shadow_cap, future):
    """Solve the current order-level assignment using the decoded artifact."""
    S = np.asarray(S, dtype=np.float64)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    K, I = S.shape
    items = list(inst.order_types[q])
    m = len(items)

    if m == 0:
        return {}

    penalty = _compute_future_penalty(S, preferred_rate, shadow_cap, future, items)

    assign_cost = np.full((m, K), np.inf, dtype=np.float64)
    choices = []

    for a, item in enumerate(items):
        # Facility 0 fallback: no inventory penalty.
        assign_cost[a, 0] = float(c[0, item, j])

        for k in range(1, K):
            if S[k, item] > 0:
                assign_cost[a, k] = float(c[k, item, j]) + float(penalty[a, k])

        opts = [int(k) for k in range(K) if np.isfinite(assign_cost[a, k])]
        if not opts:
            opts = [0]
        choices.append(opts)

    open_cost = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    initial_alloc, initial_cost = _greedy_assignment(
        items, assign_cost, open_cost, choices
    )

    alloc, _ = _branch_bound_assignment(
        items, assign_cost, open_cost, choices, initial_alloc, initial_cost
    )

    return alloc


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for arriving order (q, j)."""
    preferred_rate, shadow_cap, future = _load_artifact_policy(
        inst, artifact, t, T
    )

    alloc = _order_assignment(
        q, j, S, inst, preferred_rate, shadow_cap, future
    )

    # Final safety repair: ensure every item is assigned to a valid facility.
    items = list(inst.order_types[q])
    final_alloc = {}
    S_arr = np.asarray(S, dtype=np.float64)

    for item in items:
        k = alloc.get(item, 0)

        try:
            k = int(k)
        except Exception:
            k = 0

        if k < 0 or k >= inst.n_facilities:
            k = 0

        if k > 0 and S_arr[k, item] <= 0:
            k = 0

        final_alloc[item] = k

    return final_alloc