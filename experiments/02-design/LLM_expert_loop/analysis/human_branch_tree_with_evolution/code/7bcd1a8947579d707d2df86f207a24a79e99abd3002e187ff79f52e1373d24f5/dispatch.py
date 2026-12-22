# DISPATCH_STRATEGY:
# For each arriving order, build adjusted item-to-facility costs that combine the actual
# variable shipping cost with an Artifact-derived inventory-scarcity penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * periods))
# where `periods` is the number of future periods after the current order is filled.
# The Artifact stores `preferred_rate` and `shadow_cap`; positive-rate pairs are scarce
# and discouraged, zero-rate pairs are treated as non-scarce.  We explicitly consume
# `rate_horizon` and map `item_ids`/`facility_ids` if present.  The assignment is
# order-level: it minimizes adjusted item costs plus the per-order box fee of every
# facility actually used.  If at most 12 real facilities can serve the order we enumerate
# all subsets exactly; otherwise a greedy open/add/drop local search is used.
#
# Key improvement over the previous dispatch:
#   * Future periods are allowed to be zero after the last order; then no scarcity penalty
#     is applied and real inventory is used freely for the current order.
#   * Artifact IDs and `rate_horizon` are consumed, making a true Artifact more useful
#     than shuffled/random data.

import numpy as np

INF = 1e100


def _safe_artifact_data(artifact, K, I, T):
    """Return normalized Artifact data with canonical (K,I) rates."""
    default_rate = np.zeros((K, I), dtype=np.float64)
    default_horizon = max(1, int(T) - 1)
    default = {
        "preferred_rate": default_rate.copy(),
        "shadow_cap": 0.0,
        "rate_horizon": default_horizon,
    }

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return default

    pref = default_rate.copy()
    pref_raw = data.get("preferred_rate", None)
    if pref_raw is not None:
        try:
            p = np.array(pref_raw, dtype=np.float64, copy=True)
        except Exception:
            p = default_rate.copy()

        # If the Artifact carries schema IDs, map them to simulator-canonical indices.
        item_ids = data.get("item_ids", None)
        facility_ids = data.get("facility_ids", None)
        if p.ndim == 2 and item_ids is not None and facility_ids is not None:
            try:
                item_ids_arr = np.array(item_ids, dtype=np.int64, copy=False).reshape(-1)
                facility_ids_arr = np.array(facility_ids, dtype=np.int64, copy=False).reshape(-1)
                if item_ids_arr.size == p.shape[1] and facility_ids_arr.size == p.shape[0]:
                    mapped = np.zeros((K, I), dtype=np.float64)
                    for r, kid in enumerate(facility_ids_arr):
                        kid = int(kid)
                        if kid < 0 or kid >= K:
                            continue
                        for c, iid in enumerate(item_ids_arr):
                            iid = int(iid)
                            if 0 <= iid < I:
                                mapped[kid, iid] = p[r, c]
                    p = mapped
            except Exception:
                pass

        if p.shape != (K, I):
            if p.size == K * I:
                p = p.reshape(K, I)
            else:
                p = default_rate.copy()

        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        p = np.maximum(p, 0.0)
        p[0, :] = 0.0
        pref = p

    try:
        shadow_cap = float(data.get("shadow_cap", 0.0))
    except Exception:
        shadow_cap = 0.0
    if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
        shadow_cap = 0.0

    try:
        rate_horizon = int(data.get("rate_horizon", default_horizon))
    except Exception:
        rate_horizon = default_horizon
    if rate_horizon <= 0:
        rate_horizon = default_horizon

    default["preferred_rate"] = pref
    default["shadow_cap"] = shadow_cap
    default["rate_horizon"] = rate_horizon
    return default


def _evaluate_subset(C, items, adj, b_j):
    """Evaluate allowing only facilities in C.

    For each item, choose the cheapest adjusted cost in C.  The box fee is then added for
    every facility actually used.  This is an efficient heuristic for one allowed set;
    exact subset enumeration handles the combinatorial fixed-charge part globally.
    """
    assign = {}
    used = set()
    total = 0.0

    for idx, item in enumerate(items):
        best_k = None
        best_a = INF
        best_alone = INF
        for k in sorted(C):
            a = adj[idx, k]
            if a >= INF * 0.5:
                continue
            alone = a + float(b_j[k])
            if (best_k is None) or (a < best_a - 1e-12) or (
                abs(a - best_a) <= 1e-12 and alone < best_alone - 1e-12
            ):
                best_k = k
                best_a = a
                best_alone = alone

        if best_k is None:
            return INF, None, None

        assign[item] = best_k
        used.add(best_k)
        total += best_a

    for k in used:
        total += float(b_j[k])

    return total, assign, used


def _exact_order_assignment(items, K, adj, b_j, real_ks):
    """Exact subset enumeration when the number of usable real facilities is small."""
    best_cost = INF
    best_assign = None
    M = len(real_ks)

    for mask in range(1 << M):
        R = set()
        for idx, k in enumerate(real_ks):
            if mask & (1 << idx):
                R.add(k)

        if R:
            cost, assign, used = _evaluate_subset(R, items, adj, b_j)
            if assign is not None and cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

        C = set(R)
        C.add(0)
        cost, assign, used = _evaluate_subset(C, items, adj, b_j)
        if assign is not None and cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign


def _greedy_order_assignment(items, K, adj, b_j):
    """Large-K heuristic: greedy add with later drop/removal passes."""
    C = {0}
    best_cost, best_assign, best_used = _evaluate_subset(C, items, adj, b_j)
    if best_assign is None:
        return {item: 0 for item in items}

    candidate_ks = [
        k
        for k in range(1, K)
        if any(adj[idx, k] < INF * 0.5 for idx in range(len(items)))
    ]
    max_opens = min(len(candidate_ks), len(items) + 1, 20)

    # Greedy add/drop loop.  Add facilities only while they improve cost and we have not
    # opened too many; then try dropping any facility that has become redundant.
    while True:
        # ----- add phase -----
        best_k = None
        best_new_cost = best_cost
        best_new_assign = best_assign
        best_new_used = best_used

        for k in candidate_ks:
            if k in C:
                continue
            cost, assign, used = _evaluate_subset(C | {k}, items, adj, b_j)
            if assign is not None and cost < best_new_cost - 1e-12:
                best_new_cost = cost
                best_new_assign = assign
                best_new_used = used
                best_k = k

        if best_k is not None and (len(C) - 1) < max_opens:
            C.add(best_k)
            best_cost = best_new_cost
            best_assign = best_new_assign
            best_used = best_new_used
            continue

        # ----- drop phase -----
        best_remove = None
        best_remove_cost = best_cost
        best_remove_assign = best_assign
        best_remove_used = best_used

        for k in list(C):
            if k == 0:
                continue
            cost, assign, used = _evaluate_subset(C - {k}, items, adj, b_j)
            if assign is not None and cost < best_remove_cost - 1e-12:
                best_remove_cost = cost
                best_remove_assign = assign
                best_remove_used = used
                best_remove = k

        if best_remove is not None:
            C.remove(best_remove)
            best_cost = best_remove_cost
            best_assign = best_remove_assign
            best_used = best_remove_used
            continue

        break

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    K = S.shape[0]
    I = S.shape[1]

    S_np = np.asarray(S, dtype=np.float64)
    c_np = np.asarray(inst.c, dtype=np.float64)
    b_np = np.asarray(inst.b, dtype=np.float64)

    if b_np.ndim == 2:
        b_j = b_np[:, j]
    else:
        b_j = b_np

    art = _safe_artifact_data(artifact, K, I, T)
    pref = art["preferred_rate"]
    shadow_cap = art["shadow_cap"]
    rate_horizon = int(art["rate_horizon"])

    # Future periods after the current order is filled.  Zero at the last order.
    future_periods = max(0, int(T) - int(t) - 1)

    # The Artifact's rate was calibrated over rate_horizon periods.  Do not extrapolate
    # beyond that horizon if a corrupted Artifact supplies a shorter horizon.
    periods_for_target = max(0, min(future_periods, rate_horizon))

    n_items = len(items)
    adj = np.full((n_items, K), INF, dtype=np.float64)

    for idx, item in enumerate(items):
        adj[idx, 0] = float(c_np[0, item, j])

        for k in range(1, K):
            stock = S_np[k, item]
            if stock <= 0:
                continue

            val = float(c_np[k, item, j])
            rate = pref[k, item]

            if (
                rate > 1e-12
                and shadow_cap > 1e-12
                and periods_for_target > 0
            ):
                target = rate * periods_for_target
                if target > 1e-12:
                    ratio = float(stock) / target
                    if ratio < 1.0:
                        val += shadow_cap * (1.0 - ratio)

            adj[idx, k] = val

    real_ks = [
        k
        for k in range(1, K)
        if any(adj[idx, k] < INF * 0.5 for idx in range(n_items))
    ]

    if len(real_ks) <= 12:
        allocation = _exact_order_assignment(items, K, adj, b_j, real_ks)
    else:
        allocation = _greedy_order_assignment(items, K, adj, b_j)

    if allocation is None:
        allocation = {item: 0 for item in items}

    result = {}
    for item in items:
        k = allocation.get(item, 0)
        if not isinstance(k, (int, np.integer)) or k < 0 or k >= K:
            k = 0
        if k > 0 and S_np[k, item] <= 0:
            k = 0
        result[item] = int(k)

    return result