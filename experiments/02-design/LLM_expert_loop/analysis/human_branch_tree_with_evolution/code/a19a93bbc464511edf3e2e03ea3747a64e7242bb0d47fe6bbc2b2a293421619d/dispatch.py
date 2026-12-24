# DISPATCH_STRATEGY:
# Decode the artifact's target_rate as per-period protection levels. For each
# real facility-item pair, add a scarcity penalty:
#   target = target_rate[k, i] * future_periods
#   penalty = cap[k, i] * max(0, 1 - S[k, i] / target)
# where future_periods = max(0, min(T - t - 1, artifact.rate_horizon)) and
# cap[k, i] is the region-max fallback-to-real variable cost plus box-fee
# advantage. Then solve the current order exactly (small orders) or by
# facility-set local search (large orders), minimizing item variable cost plus
# internal scarcity penalties plus per-order box fees. Facility 0 is charged
# its box fee only if the order actually uses facility 0. If the artifact is
# missing or malformed, the same solver falls back to myopic order-level costs.

import numpy as np


def _id_positions(ids, n):
    if ids is not None:
        try:
            arr = np.asarray(ids)
        except (TypeError, ValueError):
            return {i: i for i in range(n)}

        if arr.ndim == 1 and arr.shape[0] == n:
            mapping = {}
            ok = True
            for pos, id_ in enumerate(arr):
                try:
                    key = int(id_)
                except (TypeError, ValueError):
                    ok = False
                    break
                mapping[key] = pos
            if ok and all(i in mapping for i in range(n)):
                return mapping

    return {i: i for i in range(n)}


def _extract_artifact(artifact, S, t, T):
    K, I = S.shape
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None

    tr = data.get("target_rate")
    if tr is None:
        return None

    try:
        arr = np.asarray(tr, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
        return None

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1e9)

    expected_horizon = max(1, int(T) - 1)
    try:
        rate_horizon = int(data.get("rate_horizon", expected_horizon))
    except (TypeError, ValueError):
        rate_horizon = expected_horizon

    if rate_horizon <= 0:
        rate_horizon = expected_horizon

    future_periods = max(0, min(int(T) - int(t) - 1, rate_horizon))

    item_col = _id_positions(data.get("item_ids"), I)
    fac_row = _id_positions(data.get("facility_ids"), K)

    return {
        "target_rate": arr,
        "item_col": item_col,
        "fac_row": fac_row,
        "future_periods": future_periods,
    }


def _make_current_order_costs(items, j, inst, S, art):
    K, I = S.shape
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    J = c.shape[2]
    INF = 1e100

    v0 = []
    v_real = {}
    b0_row = b[0, :]

    for p, item in enumerate(items):
        v0.append(float(c[0, item, j]))
        v_real[p] = {}
        c0_item = c[0, item, :]

        for k in range(1, K):
            base = float(c[k, item, j])

            if float(S[k, item]) <= 0.0:
                v_real[p][k] = INF
                continue

            penalty = 0.0
            if art is not None:
                row = art["fac_row"].get(k, k)
                col = art["item_col"].get(item, item)

                if 0 <= row < K and 0 <= col < I:
                    gap = c0_item - c[k, item, :] + np.maximum(0.0, b0_row - b[k, :])
                    cap = float(np.max(gap))

                    if not np.isfinite(cap):
                        cap = 0.0
                    elif cap < 1e-6:
                        cap = 1e-6

                    target = art["target_rate"][row, col] * art["future_periods"]
                    if target > 0.0:
                        penalty = cap * max(0.0, 1.0 - float(S[k, item]) / target)

            v_real[p][k] = base + penalty

    return v0, v_real


def _solve_item_dp(items, j, v0, v_real, b, K):
    m = len(items)
    if m == 0:
        return {}

    full = (1 << m) - 1
    INF = 1e100

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [None] * (K - 1)

    for kidx, k in enumerate(range(1, K)):
        new_dp = dp.copy()
        choice_k = {}

        sum_cost = [0.0] * (1 << m)
        for mask in range(1, full + 1):
            lsb = mask & -mask
            p = lsb.bit_length() - 1
            sum_cost[mask] = sum_cost[mask ^ lsb] + v_real[p][k]

        for mask in range(full + 1):
            base = dp[mask]
            if base >= INF:
                continue

            sub = mask
            while sub:
                val = base + float(b[k, j]) + sum_cost[sub]
                nmask = mask ^ sub

                if val < new_dp[nmask] - 1e-12:
                    new_dp[nmask] = val
                    choice_k[nmask] = (mask, sub)

                sub = (sub - 1) & mask

        dp = new_dp
        choices[kidx] = choice_k

    best_cost = INF
    best_mask = full
    best_fallback_count = m + 1

    for mask in range(full + 1):
        if dp[mask] >= INF:
            continue

        cost = dp[mask]
        rem = mask
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            cost += v0[p]
            rem ^= lsb

        fallback_count = mask.bit_count()
        if mask != 0:
            cost += float(b[0, j])

        if (cost < best_cost - 1e-12 or
                (abs(cost - best_cost) <= 1e-12 and fallback_count < best_fallback_count)):
            best_cost = cost
            best_mask = mask
            best_fallback_count = fallback_count

    assignment = [0] * m
    mask = best_mask

    for kidx in range(K - 2, -1, -1):
        choice = choices[kidx].get(mask)
        if choice is not None:
            prev, sub = choice
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                assignment[p] = kidx + 1
                ss ^= lsb
            mask = prev

    return {items[p]: assignment[p] for p in range(m)}


def _solve_facility_heuristic(items, j, v0, v_real, b, K):
    m = len(items)
    if m == 0:
        return {}

    def evaluate(F):
        available = set(F)
        available.add(0)

        assign = [0] * m
        used = set()
        total = 0.0

        for p in range(m):
            best_k = 0
            best_v = v0[p]

            for k in available:
                if k == 0:
                    continue
                v = v_real[p].get(k, 1e100)
                if v < best_v - 1e-12 or (abs(v - best_v) <= 1e-12 and best_k == 0):
                    best_v = v
                    best_k = k

            assign[p] = best_k
            used.add(best_k)

        total += sum(float(b[k, j]) for k in used)
        for p in range(m):
            total += v0[p] if assign[p] == 0 else v_real[p].get(assign[p], 1e100)

        return total, assign

    starts = [set()]
    for k in range(1, K):
        starts.append({k})
    if K <= 15:
        starts.append(set(range(1, K)))

    best_cost = 1e100
    best_assign = None

    for start in starts:
        F = set(start)
        cur_cost, cur_assign = evaluate(F)

        for _ in range(8):
            improved = False

            for k in range(1, K):
                if k in F:
                    continue
                cost, assign = evaluate(F | {k})
                if cost < cur_cost - 1e-12:
                    F.add(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            for k in list(F):
                cost, assign = evaluate(F - {k})
                if cost < cur_cost - 1e-12:
                    F.remove(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            for k in list(F):
                for l in range(1, K):
                    if l in F:
                        continue
                    cost, assign = evaluate((F - {k}) | {l})
                    if cost < cur_cost - 1e-12:
                        F = (F - {k}) | {l}
                        cur_cost = cost
                        cur_assign = assign
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        if cur_cost < best_cost - 1e-12:
            best_cost = cur_cost
            best_assign = cur_assign

    if best_assign is None:
        return {item: 0 for item in items}

    return {items[p]: best_assign[p] for p in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    art = _extract_artifact(artifact, S, t, T)
    v0, v_real = _make_current_order_costs(items, j, inst, S, art)

    K = S.shape[0]
    b = np.asarray(inst.b, dtype=np.float64)

    if len(items) <= 7:
        allocation = _solve_item_dp(items, j, v0, v_real, b, K)
    else:
        allocation = _solve_facility_heuristic(items, j, v0, v_real, b, K)

    for item in items:
        allocation.setdefault(item, 0)

    return allocation