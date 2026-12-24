# DISPATCH_STRATEGY:
# Decode the fixed presolve Artifact into per-real-unit scarcity penalties:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, min(rate_horizon, T-t-1)).
# Then solve the current order as an order-level facility-assignment problem
# with variable item-facility costs c[k,i,j] + penalty[k,i] and per-used-facility
# box fees b[k,j]. Small orders (<=12 items) are solved exactly by subset-DP over
# order items; larger orders use a deterministic local-search greedy fallback.
# Artifact malformation is handled explicitly, with a cost-only fallback.

import numpy as np

INF = 1e100


def _default_shadow_cap(inst):
    """Safe, instance-derived cap used only if the artifact cap is missing/corrupt."""
    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)
    lam = np.asarray(inst.lam, dtype=float)
    K = c.shape[0]
    J = lam.shape[1]
    T = float(inst.T)

    cap = 1e-6
    if K <= 1:
        return cap

    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            if lam[q, j] * T < 0.05:
                continue
            b0 = float(b[0, j])
            for i in items:
                c0 = float(c[0, i, j])
                for k in range(1, K):
                    adv = c0 - float(c[k, i, j]) + b0
                    if adv > cap:
                        cap = adv
    return cap


def _load_artifact_rates(artifact, inst, S):
    """Return (preferred_rate, shadow_cap, rate_horizon) or (None, None, None)."""
    K, I = S.shape
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None, None

    pref_raw = data.get("preferred_rate")
    if pref_raw is None:
        return None, None, None

    preferred = None
    try:
        pref = np.asarray(pref_raw, dtype=np.float64)

        if pref.shape == (K, I):
            preferred = pref.copy()
        elif pref.size == K * I:
            preferred = pref.reshape(K, I).copy()
        else:
            item_ids = data.get("item_ids")
            facility_ids = data.get("facility_ids")
            if item_ids is not None and facility_ids is not None:
                iids = np.asarray(item_ids).reshape(-1)
                fids = np.asarray(facility_ids).reshape(-1)
                if pref.ndim == 2 and pref.shape[0] == fids.size and pref.shape[1] == iids.size:
                    full = np.zeros((K, I), dtype=np.float64)
                    for kk, fid in enumerate(fids):
                        f = int(fid)
                        if 0 <= f < K:
                            for ii, iid in enumerate(iids):
                                ii_int = int(iid)
                                if 0 <= ii_int < I:
                                    full[f, ii_int] = pref[kk, ii]
                    preferred = full
    except Exception:
        preferred = None

    if preferred is None or preferred.shape != (K, I):
        return None, None, None

    preferred = np.nan_to_num(preferred, nan=0.0, posinf=0.0, neginf=0.0)
    preferred = np.clip(preferred, 0.0, None)
    preferred[0, :] = 0.0

    shadow_cap = None
    try:
        cap_raw = data.get("shadow_cap")
        if cap_raw is not None:
            cap = float(np.asarray(cap_raw).reshape(-1)[0])
            if np.isfinite(cap) and cap > 0.0:
                shadow_cap = cap
    except Exception:
        pass

    if shadow_cap is None:
        shadow_cap = _default_shadow_cap(inst)

    rate_horizon = None
    try:
        rh_raw = data.get("rate_horizon")
        if rh_raw is not None:
            rh = int(np.asarray(rh_raw).reshape(-1)[0])
            if rh >= 1:
                rate_horizon = rh
    except Exception:
        pass

    if rate_horizon is None:
        rate_horizon = max(1, int(inst.T) - 1)

    return preferred, shadow_cap, rate_horizon


def _compute_penalties(preferred, shadow_cap, S, future_periods):
    """Decode the Artifact target rates into additive per-unit scarcity penalties."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if preferred is None or shadow_cap is None or future_periods <= 0:
        return penalty

    for k in range(1, K):
        for i in range(I):
            s = float(S[k, i])
            if s <= 1e-12:
                continue
            rate = float(preferred[k, i])
            if rate <= 1e-12:
                continue
            need = rate * future_periods
            if need <= 1e-12:
                continue
            ratio = s / need
            if ratio < 1.0:
                penalty[k, i] = float(shadow_cap) * (1.0 - ratio)

    return penalty


def _solve_order_exact(unit_costs, b_vec, m, K, items):
    """Exact order-level assignment via subset partition DP for small m."""
    size = 1 << m

    lsb_bit = [0] * size
    lsb_idx = [0] * size
    for mask in range(1, size):
        lb = mask & -mask
        lsb_bit[mask] = lb
        lsb_idx[mask] = lb.bit_length() - 1

    best_cost = [INF] * size
    best_fac = [-1] * size

    for k in range(K):
        row = unit_costs[k]
        row_cost = [0.0] * size

        for mask in range(1, size):
            idx = lsb_idx[mask]
            prev = mask ^ lsb_bit[mask]
            val = row[idx]
            prev_val = row_cost[prev]

            if val >= INF * 0.5 or prev_val >= INF * 0.5:
                row_cost[mask] = INF
            else:
                row_cost[mask] = prev_val + val

        bk = float(b_vec[k])
        for mask in range(1, size):
            if row_cost[mask] < INF * 0.5:
                total = row_cost[mask] + bk
                if total < best_cost[mask]:
                    best_cost[mask] = total
                    best_fac[mask] = k

    dp = [INF] * size
    dp[0] = 0.0
    parent = [None] * size

    for mask in range(1, size):
        best_val = INF
        best_sub = 0
        sub = mask

        while sub:
            bc = best_cost[sub]
            if bc < INF * 0.5:
                rest = mask ^ sub
                if dp[rest] < INF * 0.5:
                    val = bc + dp[rest]
                    if val < best_val:
                        best_val = val
                        best_sub = sub
            sub = (sub - 1) & mask

        dp[mask] = best_val
        if best_sub and best_fac[best_sub] >= 0:
            parent[mask] = (best_sub, best_fac[best_sub])
        else:
            parent[mask] = None

    assignment = {}
    mask = size - 1
    guard = 0

    while mask and guard <= m + 2:
        rec = parent[mask]
        if rec is None:
            sub = mask
            while sub:
                lb = sub & -sub
                idx = lb.bit_length() - 1
                assignment[items[idx]] = 0
                sub ^= lb
            break

        sub, fac = rec
        mm = sub
        while mm:
            lb = mm & -mm
            idx = lb.bit_length() - 1
            assignment[items[idx]] = int(fac)
            mm ^= lb

        mask ^= sub
        guard += 1

    for item in items:
        if item not in assignment:
            assignment[item] = 0

    return assignment


def _solve_order_greedy(unit_costs, b_vec, m, K, items):
    """Deterministic local-search assignment for larger orders."""
    assign = {}

    for col in range(m):
        best_k = 0
        best_val = INF
        for k in range(K):
            val = unit_costs[k, col]
            if val < INF * 0.5:
                val += b_vec[k]
                if val < best_val:
                    best_val = val
                    best_k = k
        assign[col] = int(best_k)

    def total_cost(a):
        total = 0.0
        used = set()
        for col, k in a.items():
            total += unit_costs[k, col]
            used.add(k)
        for k in used:
            total += b_vec[k]
        return total

    cur = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for col in range(m):
            old = assign[col]
            for k in range(K):
                if k == old:
                    continue
                if unit_costs[k, col] >= INF * 0.5:
                    continue

                new_assign = dict(assign)
                new_assign[col] = k
                new_cost = total_cost(new_assign)

                if new_cost < cur - 1e-12:
                    assign = new_assign
                    cur = new_cost
                    improved = True
                    break

    return {items[col]: assign[col] for col in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level assignment dict item->facility."""
    S_np = np.asarray(S, dtype=np.float64)
    K, I = S_np.shape
    if K == 0 or I == 0:
        return {}

    items = list(inst.order_types[q])
    m = len(items)
    if m == 0:
        return {}

    preferred, shadow_cap, rate_horizon = _load_artifact_rates(artifact, inst, S_np)

    if preferred is not None:
        future_periods = max(0, min(int(T) - int(t) - 1, int(rate_horizon)))
    else:
        future_periods = 0

    penalty = _compute_penalties(preferred, shadow_cap, S_np, future_periods)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    unit_costs = np.zeros((K, m), dtype=np.float64)

    for col, item in enumerate(items):
        for k in range(K):
            if k == 0:
                val = float(c[0, item, j])
            else:
                if S_np[k, item] <= 1e-12:
                    val = INF
                else:
                    val = float(c[k, item, j]) + penalty[k, item]

            if not np.isfinite(val) or val >= INF * 0.5:
                val = INF

            unit_costs[k, col] = val

    b_vec = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    if m <= 12:
        assignment = _solve_order_exact(unit_costs, b_vec, m, K, items)
    else:
        assignment = _solve_order_greedy(unit_costs, b_vec, m, K, items)

    return assignment