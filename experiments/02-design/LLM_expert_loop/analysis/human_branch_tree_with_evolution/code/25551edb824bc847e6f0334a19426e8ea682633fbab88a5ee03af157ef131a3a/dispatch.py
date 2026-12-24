# DISPATCH_STRATEGY:
# Decode the presolve Artifact into per-unit inventory scarcity penalties.
# For t >= T-1 there are no future periods left, so all scarcity penalties are
# strictly zero (per g011). For t < T-1, future_periods = T-t-1 and the
# penalty for real facility k/item i is:
#   shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# when preferred_rate[k,i] > 0 and S[k,i] > 0, else 0.
# Effective item cost = variable shipping cost + scarcity penalty. Then solve
# an order-level assignment including the per-order box fee for each used
# facility. The search starts from a greedy order-aware solution and refines it
# with a bounded branch-and-bound that treats the box fee exactly.
import numpy as np


def _coerce_artifact(inst, artifact):
    """Return (preferred_rate, shadow_cap) or (None, None) if malformed."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    shadow_raw = data.get("shadow_cap")
    if pref_raw is None or shadow_raw is None:
        return None, None

    try:
        pref = np.array(pref_raw, dtype=np.float64, copy=True)
        shadow_cap = float(shadow_raw)
    except (TypeError, ValueError):
        return None, None

    K, I = np.asarray(inst.S).shape
    if pref.shape != (K, I):
        return None, None
    if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        return None, None

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)
    return pref, shadow_cap


def _build_item_costs(inst, S, artifact, t, T, j):
    """Build effective item cost matrix and box fee vector for order region j."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    penalties = np.zeros((K, I), dtype=np.float64)

    pref, shadow_cap = _coerce_artifact(inst, artifact)
    future_periods = max(0, int(T) - int(t) - 1)

    if pref is not None and shadow_cap is not None and future_periods > 0:
        real_pref = pref[1:, :]
        real_S = S_arr[1:, :]
        target = real_pref * future_periods

        ratio = np.zeros_like(real_S)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(real_S, target, out=ratio, where=target > 1e-12)

        short = (real_S > 1e-12) & (target > 1e-12) & (ratio < 1.0)
        pen_real = np.zeros_like(real_S)
        pen_real[short] = shadow_cap * (1.0 - ratio[short])
        penalties[1:, :] = pen_real

    item_cost = c[:, :, j].copy()
    item_cost += penalties

    box_cost = b[:, j].copy()
    return item_cost, box_cost


def _solve_order_assignment(items, j, S, item_cost, box_cost):
    """Order-level assignment with per-used-facility box fee."""
    S_arr = np.asarray(S)
    K = item_cost.shape[0]
    m = len(items)
    if m == 0:
        return {}

    # Feasible candidates per item: fallback 0 plus real facilities with stock.
    cands = []
    for i in items:
        ks = [0]
        for k in range(1, K):
            if S_arr[k, i] > 0:
                ks.append(k)
        ks.sort(key=lambda k, i=i: (float(item_cost[k, i]), 0 if k > 0 else 1))
        cands.append(ks)

    def incremental_cost(k, i, used):
        return float(item_cost[k, i]) + (
            0.0 if k in used else float(box_cost[k])
        )

    def greedy(order):
        used = set()
        assign = {}
        cost = 0.0
        for idx in order:
            i = items[idx]
            best_k = 0
            best_inc = float("inf")
            for k in cands[idx]:
                k_int = int(k)
                inc = incremental_cost(k_int, i, used)
                if inc < best_inc - 1e-12 or (
                    abs(inc - best_inc) <= 1e-12 and best_k == 0 and k_int != 0
                ):
                    best_inc = inc
                    best_k = k_int
            assign[i] = best_k
            used.add(best_k)
            cost += best_inc
        return assign, cost

    # Try a few deterministic item orderings to seed the search well.
    orders = [list(range(m))]
    gaps = []
    for idx, ks in enumerate(cands):
        i = items[idx]
        vals = sorted(float(item_cost[int(k), i]) for k in ks)
        gaps.append(vals[1] - vals[0] if len(vals) > 1 else 0.0)

    if m > 1:
        orders.append(sorted(range(m), key=lambda idx: (len(cands[idx]), -gaps[idx])))
        orders.append(sorted(range(m), key=lambda idx: (len(cands[idx]), gaps[idx])))

    best_assign = None
    best_cost = float("inf")
    for order in orders:
        assign, cost = greedy(order)
        if cost < best_cost:
            best_cost = cost
            best_assign = assign

    # Lower bound for each remaining item, ignoring future box fees (nonnegative).
    min_costs = []
    for idx, ks in enumerate(cands):
        i = items[idx]
        min_costs.append(min(float(item_cost[int(k), i]) for k in ks))

    search_order = sorted(
        range(m),
        key=lambda idx: (len(cands[idx]), -gaps[idx]),
    )
    search_min = [min_costs[idx] for idx in search_order]
    suffix = [0.0] * (m + 1)
    for pos in range(m - 1, -1, -1):
        suffix[pos] = suffix[pos + 1] + search_min[pos]

    node_limit = 3000 if m <= 6 else 1200
    nodes = [0]

    def dfs(pos, used, cost, assign_so_far):
        nonlocal best_cost, best_assign

        if nodes[0] > node_limit:
            return
        nodes[0] += 1

        if pos == m:
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign_so_far.copy()
            return

        if cost + suffix[pos + 1] >= best_cost - 1e-12:
            return

        idx_search = search_order[pos]
        i = items[idx_search]

        for k in cands[idx_search]:
            k_int = int(k)
            inc = incremental_cost(k_int, i, used)
            new_cost = cost + inc

            if new_cost + suffix[pos + 1] >= best_cost - 1e-12:
                continue

            already = k_int in used
            if not already:
                used.add(k_int)

            assign_so_far[i] = k_int
            dfs(pos + 1, used, new_cost, assign_so_far)

            if not already:
                used.remove(k_int)

    try:
        dfs(0, set(), 0.0, {})
    except RecursionError:
        pass

    out = {}
    for i in items:
        out[int(i)] = int(best_assign.get(i, 0))
    return out


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    item_cost, box_cost = _build_item_costs(inst, S, artifact, t, T, j)
    return _solve_order_assignment(items, j, S, item_cost, box_cost)