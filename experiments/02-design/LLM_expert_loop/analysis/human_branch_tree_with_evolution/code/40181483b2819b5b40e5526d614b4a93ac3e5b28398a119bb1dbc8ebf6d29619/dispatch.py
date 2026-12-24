# DISPATCH_STRATEGY: Treat the artifact's preferred_rate/shadow_cap as a future-scarcity penalty for each real facility-item unit. Add that penalty to variable shipping cost. Then choose an order-level facility assignment by exact DP (small orders) or local-search (large orders) minimizing sum of item variable+scarcity costs plus per-order facility box fees, while avoiding assignments to real facilities with zero available stock.

import numpy as np


def _get_artifact_data(artifact, default=None):
    if artifact is None:
        return default
    data = getattr(artifact, "data", None)
    if data is not None:
        return data
    if isinstance(artifact, dict):
        return artifact
    try:
        return artifact_data(artifact, default)
    except (NameError, TypeError):
        return default


def _load_rates(artifact, S):
    data = _get_artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    try:
        pref = data.get("preferred_rate")
        shadow = float(data.get("shadow_cap", 0.0))
        data.get("rate_horizon", 0)
    except Exception:
        return None

    if pref is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref.ndim != 2:
        return None

    K, I = S.shape
    if pref.shape == (K, I):
        rates = pref.copy()
    else:
        try:
            fid = np.asarray(data.get("facility_ids"), dtype=np.int64)
            iid = np.asarray(data.get("item_ids"), dtype=np.int64)
        except Exception:
            return None

        if fid.size != pref.shape[0] or iid.size != pref.shape[1]:
            return None

        rates = np.zeros((K, I), dtype=np.float64)
        for kk, f in enumerate(fid):
            f = int(f)
            if f < 0 or f >= K:
                continue
            for ii, it in enumerate(iid):
                it = int(it)
                if 0 <= it < I:
                    rates[f, it] = pref[kk, ii]

    rates = np.nan_to_num(rates, nan=0.0, posinf=1e9, neginf=0.0)
    rates = np.clip(rates, 0.0, 1e9)

    if not np.isfinite(shadow):
        shadow = 0.0
    shadow_cap = max(0.0, min(float(shadow), 1e12))

    return {"preferred_rate": rates, "shadow_cap": shadow_cap}


def _effective_costs(inst, S, rates_info, q, j, t, T):
    items = list(inst.order_types[q])
    if not items:
        return None

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    K, I = S.shape
    n = len(items)

    item_costs = np.full((n, K), np.inf, dtype=np.float64)
    box_fees = np.zeros(K, dtype=np.float64)

    for k in range(K):
        try:
            if b.ndim == 2 and j < b.shape[1]:
                bv = float(b[k, j])
            elif b.ndim == 1:
                bv = float(b[k])
            else:
                bv = 0.0
            if not np.isfinite(bv):
                bv = 0.0
            box_fees[k] = bv
        except Exception:
            box_fees[k] = 0.0

    future_periods = max(0, int(T) - int(t) - 1)
    preferred_rate = rates_info.get("preferred_rate") if rates_info else None
    shadow_cap = rates_info.get("shadow_cap", 0.0) if rates_info else 0.0

    for idx, item in enumerate(items):
        item_i = int(item)
        for k in range(K):
            try:
                var_cost = float(c[k, item_i, j])
            except Exception:
                var_cost = np.inf

            if not np.isfinite(var_cost):
                continue

            if k == 0:
                item_costs[idx, k] = var_cost
                continue

            stock = float(S[k, item_i])
            if stock <= 1e-9:
                continue

            if preferred_rate is not None and future_periods > 0:
                rate = float(preferred_rate[k, item_i])
                if np.isfinite(rate) and rate > 1e-9:
                    target = rate * future_periods
                    if target > 1e-12:
                        ratio = stock / target
                        pen = shadow_cap * max(0.0, 1.0 - ratio)
                        if pen > 0:
                            var_cost += min(pen, shadow_cap)

            item_costs[idx, k] = var_cost

    return item_costs, box_fees


def _exact_assignment(item_costs, box_fees):
    n = item_costs.shape[0]
    K = item_costs.shape[1]
    full = (1 << n) - 1
    INF = float("inf")

    best_sub = [INF] * (1 << n)
    best_fac = [-1] * (1 << n)

    for k in range(K):
        sub_cost = [INF] * (1 << n)
        sub_cost[0] = 0.0
        box_k = box_fees[k]

        for mask in range(1, full + 1):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev = mask ^ lsb

            prev_cost = sub_cost[prev]
            ic = item_costs[i, k]

            if np.isfinite(prev_cost) and np.isfinite(ic):
                add = ic
                if prev == 0:
                    add += box_k
                sub_cost[mask] = prev_cost + add

        for mask in range(1, full + 1):
            if sub_cost[mask] < best_sub[mask]:
                best_sub[mask] = sub_cost[mask]
                best_fac[mask] = k

    dp = [INF] * (1 << n)
    choice = [0] * (1 << n)
    dp[0] = 0.0

    for mask in range(1, full + 1):
        first = mask & -mask
        sub = mask
        best_val = INF
        best_sub_choice = 0

        while sub:
            if sub & first:
                rest = mask ^ sub
                if np.isfinite(best_sub[sub]) and np.isfinite(dp[rest]):
                    val = best_sub[sub] + dp[rest]
                    if val < best_val:
                        best_val = val
                        best_sub_choice = sub
            sub = (sub - 1) & mask

        dp[mask] = best_val
        choice[mask] = best_sub_choice

    if not np.isfinite(dp[full]):
        return None

    assign = {}
    mask = full
    while mask:
        sub = choice[mask]
        if sub == 0:
            break
        k = best_fac[sub]
        if k < 0:
            k = 0
        for i in range(n):
            if (sub >> i) & 1:
                assign[i] = int(k)
        mask ^= sub

    for i in range(n):
        if i not in assign:
            assign[i] = 0

    return assign


def _heuristic_assignment(item_costs, box_fees):
    n = item_costs.shape[0]
    K = item_costs.shape[1]
    INF = float("inf")

    def total(assign):
        used = set(assign.values())
        total_cost = sum(box_fees[k] for k in used)
        for i, k in assign.items():
            ic = item_costs[i, k]
            if not np.isfinite(ic):
                return INF
            total_cost += ic
        return total_cost

    def local_search(assign):
        cur = total(assign)
        improved = True
        passes = 0

        while improved and passes < 3:
            improved = False
            passes += 1

            # Single item moves.
            for i in range(n):
                old = assign[i]
                for k in range(K):
                    if k == old:
                        continue
                    if not np.isfinite(item_costs[i, k]):
                        continue
                    trial = assign.copy()
                    trial[i] = k
                    tc = total(trial)
                    if tc < cur - 1e-9:
                        assign = trial
                        cur = tc
                        improved = True

            # Merge entire facility into another facility.
            for old_k in list(set(assign.values())):
                old_items = [i for i, k in assign.items() if k == old_k]
                if not old_items:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if not all(np.isfinite(item_costs[i, new_k]) for i in old_items):
                        continue
                    trial = assign.copy()
                    for i in old_items:
                        trial[i] = new_k
                    tc = total(trial)
                    if tc < cur - 1e-9:
                        assign = trial
                        cur = tc
                        improved = True

        return assign

    starts = []

    # Start 1: sequential marginal assignment.
    a = {}
    used = set()
    for i in range(n):
        best_k = -1
        best_val = INF
        for k in range(K):
            ic = item_costs[i, k]
            if not np.isfinite(ic):
                continue
            val = ic + (box_fees[k] if k not in used else 0.0)
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        if best_k < 0:
            best_k = 0
        a[i] = best_k
        used.add(best_k)
    starts.append(a)

    # Start 2: independent per-item assignment.
    a = {}
    for i in range(n):
        best_k = -1
        best_val = INF
        for k in range(K):
            ic = item_costs[i, k]
            if not np.isfinite(ic):
                continue
            val = ic + box_fees[k]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        if best_k < 0:
            best_k = 0
        a[i] = best_k
    starts.append(a)

    best_assign = None
    best_cost = INF
    for a in starts:
        res = local_search(a)
        c = total(res)
        if c < best_cost:
            best_cost = c
            best_assign = res

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S)

    items = list(inst.order_types[q])
    if not items:
        return {}

    rates_info = _load_rates(artifact, S)
    costs = _effective_costs(inst, S, rates_info, q, j, t, T)
    if costs is None:
        return {}

    item_costs, box_fees = costs
    n = len(items)
    K = item_costs.shape[1]

    assign = None
    if n <= 12 and (1 << n) * K <= 2_000_000:
        assign = _exact_assignment(item_costs, box_fees)

    if assign is None:
        assign = _heuristic_assignment(item_costs, box_fees)

    allocation = {}
    for i in range(n):
        k = assign.get(i, 0)
        if not isinstance(k, (int, np.integer)):
            k = int(k)
        if k < 0 or k >= K:
            k = 0
        if k > 0:
            stock_i = float(S[k, int(items[i])])
            if stock_i <= 1e-9:
                k = 0
        allocation[int(items[i])] = int(k)

    return allocation