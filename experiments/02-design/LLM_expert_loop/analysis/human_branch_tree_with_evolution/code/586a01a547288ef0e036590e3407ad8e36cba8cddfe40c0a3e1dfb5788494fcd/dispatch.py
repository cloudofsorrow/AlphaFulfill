# DISPATCH_STRATEGY: Use the fixed presolve Artifact as a per-period usage target.
# For each real facility-item pair, compute target = preferred_rate[k,i] * max(0,T-t-1)
# and add a scarcity penalty local_cap[k,i] * max(0, 1 - S[k,i]/target) to the
# item's variable cost. Then make an order-level assignment by exactly/approximately
# minimizing the current order cost, including per-facility per-order box fees.
import numpy as np


def _compute_local_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _extract_rates(artifact, K, I):
    if artifact is None:
        return None, None

    try:
        data = artifact_data(artifact, default=None)
    except AttributeError:
        return None, None

    if not isinstance(data, dict):
        return None, None

    try:
        rates_raw = data.get("preferred_rate")
        if rates_raw is None:
            return None, None

        rates = np.asarray(rates_raw, dtype=np.float64)
        if rates.ndim != 2 or rates.shape != (K, I):
            return None, None
        if not np.all(np.isfinite(rates)):
            return None, None
        if np.any(rates < 0.0):
            return None, None
        if not np.all(rates[0, :] == 0.0):
            return None, None

        item_ids_raw = data.get("item_ids")
        facility_ids_raw = data.get("facility_ids")
        rate_horizon_raw = data.get("rate_horizon")
        if item_ids_raw is None or facility_ids_raw is None or rate_horizon_raw is None:
            return None, None

        item_ids = np.asarray(item_ids_raw)
        facility_ids = np.asarray(facility_ids_raw)
        rate_horizon = int(rate_horizon_raw)

        if item_ids.shape != (I,) or facility_ids.shape != (K,):
            return None, None
        if not np.array_equal(item_ids, np.arange(I)):
            return None, None
        if not np.array_equal(facility_ids, np.arange(K)):
            return None, None
        if rate_horizon < 1:
            return None, None

        return rates, rate_horizon
    except (TypeError, ValueError, AttributeError):
        return None, None


def _solve_order(inst, q, j, Sarr, rates, rate_horizon, t, T):
    items = list(inst.order_types[q])
    m = len(items)
    if m == 0:
        return {}

    carr = np.asarray(inst.c, dtype=np.float64)
    barr = np.asarray(inst.b, dtype=np.float64)
    K, I, J = carr.shape

    item_idx = np.asarray(items, dtype=np.int64)
    INF = 1e100

    item_cost = np.empty((K, m), dtype=np.float64)
    item_cost[0] = carr[0, item_idx, j]

    if rates is not None:
        local_cap = _compute_local_cap(inst)
        future = max(0.0, float(T - t - 1))
        if rate_horizon is not None:
            future = min(future, float(rate_horizon))

        for k in range(1, K):
            item_cost[k] = carr[k, item_idx, j]
            st = Sarr[k, item_idx]
            avail = st > 1e-12

            targets = rates[k, item_idx] * future
            pos = targets > 1e-300
            denom = np.where(pos, targets, 1.0)
            ratio = np.where(pos, st / denom, 1.0)
            penalties = local_cap[k, item_idx] * np.maximum(0.0, 1.0 - ratio) * pos

            item_cost[k] += penalties
            item_cost[k][~avail] = INF
    else:
        for k in range(1, K):
            item_cost[k] = carr[k, item_idx, j]
            avail = Sarr[k, item_idx] > 1e-12
            item_cost[k][~avail] = INF

    box_fees = barr[:, j].copy()

    if m <= 10 and K * (3 ** m) <= 300000:
        assignment = _exact_assignment(m, K, item_cost, box_fees)
        if assignment is not None:
            return {items[p]: assignment[p] for p in range(m)}

    assignment = _local_search_assignment(m, K, item_cost, box_fees)
    return {items[p]: assignment[p] for p in range(m)}


def _exact_assignment(m, K, item_cost, box_fees):
    INF = 1e100
    full = (1 << m) - 1

    sub_costs = []
    for k in range(K):
        sc = np.zeros(1 << m, dtype=np.float64)
        for mask in range(1, 1 << m):
            lsb = mask & -mask
            p = lsb.bit_length() - 1
            sc[mask] = sc[mask ^ lsb] + item_cost[k, p]
        sub_costs.append(sc)

    dp = np.full(1 << m, INF, dtype=np.float64)
    dp[full] = 0.0
    choices = []

    for k in range(K):
        new_dp = dp.copy()
        ch = {}
        sc = sub_costs[k]
        box = float(box_fees[k])

        for mask in range(1 << m):
            base = dp[mask]
            if base >= INF:
                continue

            sub = mask
            while sub:
                val = base + sc[sub] + box
                new_mask = mask ^ sub
                if val < new_dp[new_mask] - 1e-12:
                    new_dp[new_mask] = val
                    ch[new_mask] = (mask, sub)
                sub = (sub - 1) & mask

        dp = new_dp
        choices.append(ch)

    if dp[0] >= INF:
        return None

    assignment = [0] * m
    mask = 0
    for k in range(K - 1, -1, -1):
        ch = choices[k]
        if mask in ch:
            old_mask, sub = ch[mask]
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                assignment[p] = k
                ss ^= lsb
            mask = old_mask

    return assignment


def _local_search_assignment(m, K, item_cost, box_fees):
    INF = 1e100

    assignment = [0] * m
    counts = {}

    for p in range(m):
        best_k = 0
        best_val = item_cost[0, p]
        for k in range(1, K):
            val = item_cost[k, p]
            if val < best_val - 1e-15:
                best_val = val
                best_k = k
        assignment[p] = best_k
        counts[best_k] = counts.get(best_k, 0) + 1

    def total_cost():
        used = set(assignment)
        cst = sum(item_cost[assignment[p], p] for p in range(m))
        for k in used:
            cst += float(box_fees[k])
        return cst

    for _ in range(25):
        improved = False

        # Single-item moves, accounting for opening/closing box fees.
        for p in range(m):
            old = assignment[p]
            for new in range(K):
                if new == old:
                    continue
                if item_cost[new, p] >= INF:
                    continue

                delta = float(item_cost[new, p]) - float(item_cost[old, p])
                if counts.get(old, 0) == 1:
                    delta -= float(box_fees[old])
                if counts.get(new, 0) == 0:
                    delta += float(box_fees[new])

                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] <= 0:
                        counts.pop(old, None)
                    counts[new] = counts.get(new, 0) + 1
                    assignment[p] = new
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Group moves: move every item currently assigned to one facility.
        used = [k for k, cnt in counts.items() if cnt > 0]
        for old in used:
            old_items = [p for p in range(m) if assignment[p] == old]
            if not old_items:
                continue

            for new in range(K):
                if new == old:
                    continue

                feasible = True
                delta = 0.0
                for p in old_items:
                    val = item_cost[new, p]
                    if val >= INF:
                        feasible = False
                        break
                    delta += float(val) - float(item_cost[old, p])

                if not feasible:
                    continue

                delta -= float(box_fees[old])
                if counts.get(new, 0) == 0:
                    delta += float(box_fees[new])

                if delta < -1e-12:
                    cnt_old = len(old_items)
                    for p in old_items:
                        assignment[p] = new
                    counts[old] -= cnt_old
                    if counts[old] <= 0:
                        counts.pop(old, None)
                    counts[new] = counts.get(new, 0) + cnt_old
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    if total_cost() >= INF:
        assignment = [0] * m

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    Sarr = np.asarray(S, dtype=np.float64)
    K, I = Sarr.shape

    rates, rate_horizon = _extract_rates(artifact, K, I)
    return _solve_order(inst, q, j, Sarr, rates, rate_horizon, t, T)