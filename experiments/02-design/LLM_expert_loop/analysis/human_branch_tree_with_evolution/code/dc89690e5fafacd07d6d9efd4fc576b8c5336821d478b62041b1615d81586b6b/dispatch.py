# DISPATCH_STRATEGY:
# Decode the presolve artifact into a per-unit scarcity penalty for each real
# facility-item: penalty = cap * max(0, 1 - S/(threshold_rate * remaining_periods)).
# For the current order, for each item and real facility with positive stock,
# candidate cost = c[k,i,j] + penalty[k,i].  Then choose an order-level
# assignment that also pays the per-order box fee b[k,j] once per used
# facility.  Small/medium orders are solved exactly with a used-facility-mask
# DP; otherwise a greedy + local-search heuristic is used.  The scarcity
# penalties are the primary control signal: they make scarce inventory more
# expensive so dispatch preserves it for future demand.

import numpy as np


def _extract_penalty_model(artifact, K, I, T):
    """Return (threshold, cap, rate_horizon) or None if artifact is unusable."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    curve = data.get("scarcity_curve")
    if curve is None:
        return None
    try:
        curve = np.asarray(curve, dtype=np.float64)
    except Exception:
        return None

    if curve.ndim != 3 or curve.shape[0] < 2:
        return None

    R_curve = curve.shape[1]
    I_curve = curve.shape[2]
    if R_curve != K - 1 or I_curve != I:
        return None

    try:
        rate_horizon = max(1, int(data.get("rate_horizon", T)))
    except Exception:
        rate_horizon = max(1, int(T))

    facility_ids = data.get("facility_ids")
    item_ids = data.get("item_ids")

    if facility_ids is None:
        facility_ids = np.arange(1, K, dtype=np.int64)
    else:
        facility_ids = np.asarray(facility_ids, dtype=np.int64)

    if item_ids is None:
        item_ids = np.arange(I, dtype=np.int64)
    else:
        item_ids = np.asarray(item_ids, dtype=np.int64)

    if facility_ids.shape[0] != R_curve or item_ids.shape[0] != I_curve:
        return None

    threshold = np.zeros((K, I), dtype=np.float64)
    cap = np.zeros((K, I), dtype=np.float64)

    facility_list = facility_ids.tolist()
    item_list = item_ids.tolist()

    for r in range(R_curve):
        k = int(facility_list[r])
        if k < 1 or k >= K:
            return None
        for ii in range(I_curve):
            it = int(item_list[ii])
            if it < 0 or it >= I:
                return None
            threshold[k, it] = float(curve[0, r, ii])
            cap[k, it] = float(curve[1, r, ii])

    threshold = np.nan_to_num(threshold, nan=0.0, posinf=0.0, neginf=0.0)
    cap = np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0)
    threshold = np.clip(threshold, 0.0, None)
    cap = np.clip(cap, 0.0, None)

    return threshold, cap, rate_horizon


def _compute_penalties(S, t, T, threshold, cap):
    """Return per-unit real-facility scarcity penalties for current live stock."""
    K, I = S.shape
    remaining = max(1, int(T) - int(t))
    penalties = np.zeros((K, I), dtype=np.float64)

    for k in range(1, K):
        for i in range(I):
            if S[k, i] <= 1e-9:
                continue

            thr = threshold[k, i]
            cp = cap[k, i]
            if cp <= 1e-12 or thr <= 1e-12:
                continue

            denom = thr * remaining
            if denom <= 1e-12:
                continue

            ratio = float(S[k, i]) / denom
            if ratio < 1.0:
                penalties[k, i] = cp * (1.0 - ratio)

    return penalties


def _dp_exact(items, costs, box, K):
    """Exact order-level assignment via DP over used-facility masks."""
    m = len(items)
    dp = {0: (0.0, tuple())}

    for i in range(m):
        ndp = {}
        for mask, (val, ass) in dp.items():
            for k in range(K):
                c = costs[i][k]
                if not np.isfinite(c):
                    continue

                nval = val + c
                if not (mask & (1 << k)):
                    nval += box[k]

                nmask = mask | (1 << k)
                if nmask not in ndp or nval < ndp[nmask][0] - 1e-12:
                    ndp[nmask] = (nval, ass + (k,))
        dp = ndp

    if not dp:
        return None

    best_mask = min(dp, key=lambda m: dp[m][0])
    ass = dp[best_mask][1]
    return {items[i]: int(ass[i]) for i in range(m)}


def _greedy_local(items, costs, box, K):
    """Fast heuristic for larger orders: greedy incremental assignment + local search."""
    assign = {}
    used = set()

    for i, item in enumerate(items):
        best_k = None
        best_inc = float("inf")
        for k in range(K):
            c = costs[i][k]
            if not np.isfinite(c):
                continue

            inc = c + (box[k] if k not in used else 0.0)
            if (best_k is None or inc < best_inc - 1e-12 or
                    (inc <= best_inc + 1e-12 and k > 0 and best_k == 0)):
                best_inc = inc
                best_k = k

        if best_k is None:
            best_k = 0

        assign[item] = best_k
        used.add(best_k)

    item_idx = {item: i for i, item in enumerate(items)}

    def total_cost(a):
        used_facilities = set(a.values())
        val = sum(box[k] for k in used_facilities)
        for it in items:
            val += costs[item_idx[it]][a[it]]
        return val

    cur = total_cost(assign)

    for _ in range(8):
        improved = False

        # Single-item reassignment.
        for i, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(costs[i][k]):
                    continue

                new = assign.copy()
                new[item] = k
                val = total_cost(new)
                if val < cur - 1e-12:
                    assign = new
                    cur = val
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge all items currently assigned to one facility onto another.
        for old_k in list(set(assign.values())):
            group = [it for it in items if assign[it] == old_k]
            if not group:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                ok = True
                for it in group:
                    if not np.isfinite(costs[item_idx[it]][new_k]):
                        ok = False
                        break
                if not ok:
                    continue

                new = assign.copy()
                for it in group:
                    new[it] = new_k

                val = total_cost(new)
                if val < cur - 1e-12:
                    assign = new
                    cur = val
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    K = S.shape[0]
    I = S.shape[1]

    items = list(inst.order_types[q])
    if not items:
        return {}

    model = _extract_penalty_model(artifact, K, I, T)
    if model is None:
        threshold = np.zeros((K, I), dtype=np.float64)
        cap = np.zeros((K, I), dtype=np.float64)
    else:
        threshold, cap, _ = model

    penalties = _compute_penalties(S, t, T, threshold, cap)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    costs = []
    for item in items:
        row = []
        for k in range(K):
            if k == 0:
                row.append(float(c[0, item, j]))
            else:
                if S[k, item] <= 1e-9:
                    row.append(np.inf)
                else:
                    row.append(float(c[k, item, j]) + float(penalties[k, item]))
        costs.append(row)

    box = [float(b[k, j]) for k in range(K)]

    m = len(items)
    if ((m <= 10 and K <= 18) or
            (m <= 14 and K <= 12) or
            (m <= 20 and K <= 8)):
        allocation = _dp_exact(items, costs, box, K)
        if allocation is None:
            allocation = _greedy_local(items, costs, box, K)
    else:
        allocation = _greedy_local(items, costs, box, K)

    return allocation