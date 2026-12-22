# DISPATCH_STRATEGY: Decode presolve artifact into per-item scarcity penalties:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# with future = max(1, rate_horizon - t) = T-t-1.
# Adjusted item cost = c[k,i,j] + penalty. Choose an order-level allocation
# minimizing adjusted item costs plus per-used-facility box fees b[k,j].
# Small orders (<=10 items, bounded K*2^m) are solved exactly by subset DP.
# Large orders use greedy construction from the best single- and two-facility
# splits, followed by single-item moves and pairwise facility repartitions.

import numpy as np

_INF = 1e18


def _fallback_shadow_cap(inst):
    """Upper bound on the value of one unit of real inventory.

    The worst-case fallback penalty must include the full fallback box fee b[0,j],
    never subtract the real facility box fee. This is the corrected cap formula.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]
    if K <= 1:
        return 1e-6

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0:1, :]

    saving = np.maximum(0.0, c0 - cr) + b0[:, None, :]
    return max(float(np.max(saving)), 1e-6)


def _decode_artifact(artifact, inst, t, T):
    K, I = inst.S.shape[0], inst.S.shape[1]
    default_pref = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return default_pref, _fallback_shadow_cap(inst), max(1, int(T) - int(t) - 1)

    # preferred_rate
    pref = data.get("preferred_rate")
    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        pref = default_pref.copy()

    if pref.shape != (K, I):
        pref = default_pref.copy()
    else:
        pref = pref.copy()

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)

    # Map item_ids if they are not canonical indices.
    item_ids = data.get("item_ids")
    if item_ids is not None:
        try:
            item_ids = np.asarray(item_ids)
            if item_ids.shape == (I,) and not np.array_equal(item_ids, np.arange(I, dtype=np.int64)):
                mapped = np.zeros_like(pref)
                for col, it in enumerate(item_ids):
                    it = int(it)
                    if 0 <= it < I:
                        mapped[:, it] = pref[:, col]
                pref = mapped
        except Exception:
            pass

    # Map facility_ids if they are not canonical indices.
    facility_ids = data.get("facility_ids")
    if facility_ids is not None:
        try:
            facility_ids = np.asarray(facility_ids)
            if facility_ids.shape == (K,) and not np.array_equal(facility_ids, np.arange(K, dtype=np.int64)):
                mapped = np.zeros_like(pref)
                for row, fk in enumerate(facility_ids):
                    fk = int(fk)
                    if 0 <= fk < K:
                        mapped[fk, :] = pref[row, :]
                pref = mapped
        except Exception:
            pass

    # Facility 0 has no physical inventory and no preferred rate.
    if K > 0:
        pref[0, :] = 0.0

    # shadow_cap
    shadow_cap = data.get("shadow_cap")
    try:
        shadow_cap = float(shadow_cap)
        if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
            shadow_cap = _fallback_shadow_cap(inst)
    except Exception:
        shadow_cap = _fallback_shadow_cap(inst)

    # rate_horizon: presolve encoded T-1, so future excludes current order.
    rate_horizon = data.get("rate_horizon")
    try:
        rate_horizon = int(rate_horizon)
        if rate_horizon < 1:
            rate_horizon = max(1, int(inst.T) - 1)
    except Exception:
        rate_horizon = max(1, int(inst.T) - 1)

    future = max(1, rate_horizon - int(t))
    return pref, shadow_cap, future


def _compute_adj_costs(items, j, S, c, b, preferred, shadow_cap, future):
    K = S.shape[0]
    m = len(items)
    adj = np.zeros((K, m), dtype=np.float64)

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                adj[k, idx] = float(c[0, item, j])
                continue

            stock = float(S[k, item])
            if stock <= 1e-12:
                adj[k, idx] = _INF
                continue

            target = float(preferred[k, item]) * future
            if target > 1e-12:
                ratio = stock / target
                penalty = shadow_cap * max(0.0, 1.0 - ratio)
            else:
                penalty = 0.0

            adj[k, idx] = float(c[k, item, j]) + penalty

    return adj


def _optimize_exact(items, j, c, b, adj):
    """Exact subset DP for small orders."""
    m = len(items)
    K = adj.shape[0]
    full = (1 << m) - 1

    best_single = np.full(full + 1, _INF, dtype=np.float64)
    best_fac = np.full(full + 1, -1, dtype=np.int32)

    for k in range(K):
        base = float(b[k, j])
        var = np.zeros(full + 1, dtype=np.float64)

        for mask in range(1, full + 1):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            var[mask] = var[mask ^ lsb] + adj[k, idx]
            val = base + var[mask]

            if val < best_single[mask]:
                best_single[mask] = val
                best_fac[mask] = k

    dp = np.full(full + 1, _INF, dtype=np.float64)
    sub_choice = np.zeros(full + 1, dtype=np.int32)
    fac_choice = np.full(full + 1, -1, dtype=np.int32)
    dp[0] = 0.0

    for mask in range(1, full + 1):
        dp[mask] = best_single[mask]
        sub_choice[mask] = mask
        fac_choice[mask] = best_fac[mask]

        sub = (mask - 1) & mask
        while sub:
            other = mask ^ sub
            if dp[other] < _INF and best_single[sub] < _INF:
                val = dp[other] + best_single[sub]
                if val < dp[mask] - 1e-12:
                    dp[mask] = val
                    sub_choice[mask] = sub
                    fac_choice[mask] = best_fac[sub]
            sub = (sub - 1) & mask

    allocation = {}
    mask = full
    while mask:
        sub = int(sub_choice[mask])
        k = int(fac_choice[mask])
        if k < 0 or k >= K:
            k = 0

        for idx in range(m):
            if (sub >> idx) & 1:
                allocation[items[idx]] = k

        mask ^= sub

    return allocation


def _greedy_order(items, j, c, b, adj):
    """Greedy + local search for larger orders.

    Local search uses single-item moves and pairwise repartitioning of all
    items currently assigned to two facilities. This is still order-level
    under the same adjusted-cost + per-used-facility box-fee objective.
    """
    m = len(items)
    K = adj.shape[0]
    pos = {item: idx for idx, item in enumerate(items)}

    def actual_cost(allocation):
        used = set()
        total = 0.0
        for item in items:
            k = allocation.get(item)
            if k is None:
                k = 0
            total += float(adj[k, pos[item]])
            used.add(k)
        for k in used:
            total += float(b[k, j])
        return total

    best_alloc = {item: 0 for item in items}
    best_cost = actual_cost(best_alloc)

    # Candidate: ship all items from a single facility.
    for k in range(K):
        if k != 0:
            feasible = True
            for idx in range(m):
                if adj[k, idx] >= _INF / 2:
                    feasible = False
                    break
            if not feasible:
                continue

        alloc = {items[idx]: k for idx in range(m)}
        cost = actual_cost(alloc)
        if cost < best_cost - 1e-12:
            best_alloc = alloc
            best_cost = cost

    # Candidate: best two-facility split over all items.
    for k1 in range(K):
        for k2 in range(k1 + 1, K):
            alloc = {}
            for idx, item in enumerate(items):
                if adj[k1, idx] <= adj[k2, idx]:
                    alloc[item] = k1
                else:
                    alloc[item] = k2
            cost = actual_cost(alloc)
            if cost < best_cost - 1e-12:
                best_alloc = alloc
                best_cost = cost

    # Local search: single-item moves and pairwise facility repartition.
    for _ in range(max(3, min(m, 10))):
        improved = False

        # Move one item at a time.
        for idx, item in enumerate(items):
            cur = best_alloc[item]
            for k in range(K):
                if k == cur:
                    continue
                if k != 0 and adj[k, idx] >= _INF / 2:
                    continue

                trial = dict(best_alloc)
                trial[item] = k
                cost = actual_cost(trial)
                if cost < best_cost - 1e-12:
                    best_alloc = trial
                    best_cost = cost
                    improved = True

        # Repartition all items currently assigned to either k1 or k2.
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                P = [idx for idx, item in enumerate(items) if best_alloc[item] in (k1, k2)]
                if not P:
                    continue

                trial = dict(best_alloc)
                for idx in P:
                    item = items[idx]
                    trial[item] = k1 if adj[k1, idx] <= adj[k2, idx] else k2

                cost = actual_cost(trial)
                if cost < best_cost - 1e-12:
                    best_alloc = trial
                    best_cost = cost
                    improved = True

        if not improved:
            break

    return best_alloc


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    preferred, shadow_cap, future = _decode_artifact(artifact, inst, t, T)
    adj = _compute_adj_costs(items, j, S_arr, c, b, preferred, shadow_cap, future)

    m = len(items)
    full = 1 << m
    if m <= 10 and K * full <= 300000:
        return _optimize_exact(items, j, c, b, adj)

    return _greedy_order(items, j, c, b, adj)