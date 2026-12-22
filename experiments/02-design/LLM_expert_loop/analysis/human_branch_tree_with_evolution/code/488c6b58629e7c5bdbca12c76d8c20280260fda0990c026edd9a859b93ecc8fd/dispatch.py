# DISPATCH_STRATEGY:
# Use the presolve artifact as the primary forward-looking signal. For each real
# facility/item pair, compute the binomial-tail scarcity penalty exactly as
# prescribed by the artifact:
#     future = max(0, min(T - t - 1, artifact["rate_horizon"]))
#     penalty = value[k,i] * P(Binomial(future, base_rate[k,i]) >= S[k,i])
# Add this penalty to the current variable cost c[k,i,j]. Then solve an
# order-level facility-choice problem for the current order: item assignment
# costs are the adjusted variable costs and each used facility k pays the
# per-order box fee b[k,j]. For small K this is solved exactly by facility
# subset enumeration; for larger K it is solved by an order-level greedy
# add/drop local-search that still accounts for box fees and order structure.
# If the artifact is absent/corrupt, the same solver runs with zero scarcity
# penalties.

import numpy as np
from scipy.stats import binom


def _parse_artifact(artifact, K, I):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    base = data.get("base_rate")
    value = data.get("value")
    rate_horizon = data.get("rate_horizon")
    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if base is None or value is None:
        return None

    base = np.asarray(base, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)

    if base.ndim != 2 or value.ndim != 2 or base.shape != value.shape:
        return None
    row_count, col_count = base.shape
    if row_count == 0 or col_count == 0:
        return None

    # Explicit facility-id mapping.
    fac_map = None
    if facility_ids is not None:
        fids = np.asarray(facility_ids)
        if fids.ndim == 1 and fids.shape[0] == row_count:
            if np.array_equal(fids, np.arange(row_count)):
                fac_map = {int(i): int(i) for i in range(row_count)}
            else:
                fac_map = {int(fids[pos]): pos for pos in range(row_count)}

    if fac_map is None and row_count == K:
        fac_map = {k: k for k in range(K)}

    # Explicit item-id mapping.
    item_map = None
    if item_ids is not None:
        iids = np.asarray(item_ids)
        if iids.ndim == 1 and iids.shape[0] == col_count:
            if np.array_equal(iids, np.arange(col_count)):
                item_map = {int(i): int(i) for i in range(col_count)}
            else:
                item_map = {int(iids[pos]): pos for pos in range(col_count)}

    if item_map is None and col_count == I:
        item_map = {i: i for i in range(I)}

    if fac_map is None or item_map is None:
        return None

    try:
        rate_horizon = int(rate_horizon)
    except Exception:
        rate_horizon = 0
    if rate_horizon < 1:
        rate_horizon = 0

    return base, value, rate_horizon, fac_map, item_map


def _build_adj(inst, q, j, S_arr, future, art_tuple):
    items = list(inst.order_types[q])
    c = np.asarray(inst.c, dtype=np.float64)
    K, I = S_arr.shape
    m = len(items)

    adj = np.full((K, m), np.inf, dtype=np.float64)

    if art_tuple is not None:
        base, value, rate_horizon, fac_map, item_map = art_tuple
    else:
        base = None
        value = None
        fac_map = None
        item_map = None

    for p, item in enumerate(items):
        # Facility 0 is the fallback and always available.
        adj[0, p] = float(c[0, item, j])

        item_pos = None
        if item_map is not None:
            item_pos = item_map.get(int(item))

        for k in range(1, K):
            stock = int(S_arr[k, item])
            if stock <= 0:
                continue

            cost = float(c[k, item, j])

            if future > 0 and base is not None and item_pos is not None:
                fac_pos = None
                if fac_map is not None:
                    fac_pos = fac_map.get(int(k))

                if fac_pos is not None:
                    p_rate = float(base[fac_pos, item_pos])
                    if not np.isfinite(p_rate):
                        p_rate = 0.0
                    p_rate = min(1.0, max(0.0, p_rate))

                    val = float(value[fac_pos, item_pos])
                    if np.isfinite(val) and val > 0.0 and p_rate > 0.0:
                        tail = binom.sf(stock - 1, future, p_rate)
                        cost += val * float(tail)

            adj[k, p] = cost

    return adj


def _solve_exact_adj(items, adj, b_j):
    K = adj.shape[0]
    m = len(items)
    n_masks = 1 << K

    box_cost = np.zeros(n_masks, dtype=np.float64)
    for mask in range(1, n_masks):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        box_cost[mask] = box_cost[prev] + b_j[k]

    item_cost = np.zeros(n_masks, dtype=np.float64)
    INF = np.inf
    for p in range(m):
        min_cost = np.full(n_masks, INF, dtype=np.float64)
        for mask in range(1, n_masks):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev_val = min_cost[mask ^ lsb]
            val = adj[k, p]
            min_cost[mask] = val if val < prev_val else prev_val
        item_cost += min_cost

    total = box_cost + item_cost
    total[0] = INF
    best_mask = int(np.argmin(total))

    assign = []
    for p in range(m):
        best_k = 0
        best_c = INF
        mask = best_mask
        while mask:
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            val = adj[k, p]
            if val < best_c:
                best_c = val
                best_k = k
            mask ^= lsb
        assign.append(best_k)

    return assign


def _assignment_cost(assign, adj, b_j):
    m = len(assign)
    total = 0.0
    used = set(assign)
    for p in range(m):
        total += float(adj[assign[p], p])
    for k in used:
        total += float(b_j[k])
    return float(total), used


def _solve_greedy_adj(items, adj, b_j):
    K, m = adj.shape
    assign = [0] * m
    cost, used = _assignment_cost(assign, adj, b_j)

    improved = True
    while improved:
        improved = False

        # Try adding one real facility.
        best_add_cost = cost
        best_k = None
        best_new_assign = None

        for k in range(1, K):
            if k in used:
                continue

            new_assign = assign[:]
            changed = False
            for p in range(m):
                if adj[k, p] < adj[new_assign[p], p]:
                    new_assign[p] = k
                    changed = True

            if not changed:
                continue

            new_cost, new_used = _assignment_cost(new_assign, adj, b_j)
            if new_cost < best_add_cost - 1e-12:
                best_add_cost = new_cost
                best_k = k
                best_new_assign = new_assign

        if best_k is not None:
            assign = best_new_assign
            cost = best_add_cost
            used = set(assign)
            improved = True
            continue

        # Try removing one real facility.
        for k in list(used):
            if k == 0:
                continue

            new_assign = assign[:]
            for p in range(m):
                if new_assign[p] == k:
                    best_f = 0
                    best_c = adj[0, p]
                    for f in used:
                        if f == k:
                            continue
                        if adj[f, p] < best_c:
                            best_c = adj[f, p]
                            best_f = f
                    new_assign[p] = best_f

            new_cost, new_used = _assignment_cost(new_assign, adj, b_j)
            if new_cost < cost - 1e-12:
                assign = new_assign
                cost = new_cost
                used = new_used
                improved = True
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S)
    K, I = S_arr.shape

    items = list(inst.order_types[q])
    if len(items) == 0:
        return {}

    art_tuple = _parse_artifact(artifact, K, I)

    if art_tuple is not None:
        _, _, rate_horizon, _, _ = art_tuple
        future = max(0, min(int(T) - int(t) - 1, int(rate_horizon)))
    else:
        future = max(0, int(T) - int(t) - 1)

    adj = _build_adj(inst, q, j, S_arr, future, art_tuple)

    b = np.asarray(inst.b, dtype=np.float64)
    b_j = b[:, j].copy()

    if K <= 14:
        assign = _solve_exact_adj(items, adj, b_j)
    else:
        assign = _solve_greedy_adj(items, adj, b_j)

    return {int(items[p]): int(assign[p]) for p in range(len(items))}