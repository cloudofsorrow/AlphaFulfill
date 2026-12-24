# DISPATCH_STRATEGY:
# For the current order, compute adjusted item-to-facility costs that include variable shipping
# plus an Artifact-derived scarcity penalty for using real inventory:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# with preferred_rate <= 0 or missing treated as zero penalty. At the last decision period
# (t >= T-1) there are no future orders, so future_periods is set to 0 and all scarcity
# penalties are strictly zero. Then choose an order-level assignment minimizing the sum of
# adjusted item costs plus the per-order box fee for every facility actually used. If the
# number of real facilities with usable inventory is small (<= 12), enumerate all facility
# subsets exactly; otherwise use greedy facility opening followed by a facility-closing pass.
# The Artifact is the primary signal through the adjusted costs: positive preferred_rate /
# shadow_cap protect scarce facility-item inventory, while zero-rate pairs are treated as
# non-scarce and are not overprotected.

import numpy as np

INF = 1e100


def _safe_artifact_data(artifact, K, I, T):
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

    pref_raw = data.get("preferred_rate", None)
    pref = default_rate.copy()
    if pref_raw is not None:
        try:
            pref = np.array(pref_raw, dtype=np.float64, copy=True)
        except Exception:
            pref = default_rate.copy()
        if pref.shape != (K, I):
            if pref.size == K * I:
                pref = pref.reshape(K, I)
            else:
                pref = default_rate.copy()
        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.maximum(pref, 0.0)
        pref[0, :] = 0.0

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
    best_cost = INF
    best_assign = None
    M = len(real_ks)

    for mask in range(1 << M):
        R = set()
        for idx, k in enumerate(real_ks):
            if mask & (1 << idx):
                R.add(k)

        # Real facilities only, and real facilities plus fallback.
        for C in (R, (R | {0})):
            if not C:
                continue
            cost, assign, used = _evaluate_subset(C, items, adj, b_j)
            if assign is not None and cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

    return best_assign


def _greedy_order_assignment(items, K, adj, b_j):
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

    for _ in range(max_opens):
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

        if best_k is not None:
            C.add(best_k)
            best_cost = best_new_cost
            best_assign = best_new_assign
            best_used = best_new_used
        else:
            break

    # Facility-closing pass. A facility opened earlier may become unnecessary after
    # another facility is added, so try closing every opened real facility.
    improved = True
    while improved:
        improved = False
        best_close = None
        for k in list(C):
            if k == 0:
                continue
            C2 = C - {k}
            cost, assign, used = _evaluate_subset(C2, items, adj, b_j)
            if assign is not None and cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign
                best_used = used
                best_close = k
                improved = True

        if best_close is not None:
            C.remove(best_close)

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

    # Future periods after the current order is filled. At t >= T-1 there are no
    # future orders, so all real inventory scarcity penalties must be zero there.
    future_periods = max(0, int(T) - int(t) - 1)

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

            if rate > 1e-12 and shadow_cap > 1e-12 and future_periods > 0:
                target = rate * future_periods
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
    for idx, item in enumerate(items):
        k = allocation.get(item, 0)
        if not isinstance(k, (int, np.integer)) or k < 0 or k >= K:
            k = 0
        if k > 0 and S_np[k, item] <= 0:
            k = 0
        result[item] = int(k)

    return result