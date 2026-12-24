# DISPATCH_STRATEGY: Decode the presolve artifact into per-unit scarcity penalties for
# (facility, item) pairs:
#     penalty = shadow_cap * max(0, 1 - S/(preferred_rate * future_periods))
# with zero penalty when no future periods remain. The adjusted per-item costs plus
# per-order box fees are then minimized. Small orders are solved exactly with a
# subset-partition DP. Larger orders are solved by enumerating facility subsets of size
# up to 4 (occasionally 5), which is very effective because the per-order box fee keeps
# the optimal number of used facilities small. The true artifact is the primary signal:
# it changes real-facility adjusted costs according to inventory scarcity.

import math
import numpy as np
from itertools import combinations


def _decode_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap, rate_horizon) or None if unusable."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    try:
        preferred = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        cap = float(data.get("shadow_cap"))
        horizon = int(data.get("rate_horizon"))
        item_ids = np.asarray(data.get("item_ids"), dtype=np.int32)
        facility_ids = np.asarray(data.get("facility_ids"), dtype=np.int32)
    except Exception:
        return None

    if preferred.shape != (K, I):
        return None
    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return None
    if not np.isfinite(cap) or cap <= 0:
        return None

    preferred = np.nan_to_num(preferred, nan=0.0, posinf=0.0, neginf=0.0)
    preferred = np.clip(preferred, 0.0, None)
    preferred[0, :] = 0.0
    return preferred, cap, max(1, horizon)


def _compute_adj_matrix(inst, S, items, j, t, T, artifact):
    """Item-to-facility costs adjusted by decoded scarcity penalties."""
    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)
    adj = np.full((K, m), np.inf, dtype=np.float64)

    c = np.asarray(inst.c, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    decoded = _decode_artifact(artifact, K, I)

    future_periods = max(0, int(T) - int(t) - 1)

    for idx, item in enumerate(items):
        adj[0, idx] = float(c[0, item, j])

    if decoded is not None:
        preferred, cap, _ = decoded
        for idx, item in enumerate(items):
            for k in range(1, K):
                stock = float(S_arr[k, item])
                if stock <= 0:
                    continue

                p = 0.0
                pr = float(preferred[k, item])
                if pr > 1e-12 and future_periods > 0:
                    denom = pr * float(future_periods)
                    if denom > 1e-12:
                        ratio = stock / denom
                        if ratio < 1.0:
                            p = cap * (1.0 - ratio)
                adj[k, idx] = float(c[k, item, j]) + p
    else:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S_arr[k, item]) > 0:
                    adj[k, idx] = float(c[k, item, j])

    return adj


def _exact_assignment(adj, box, K, m):
    """Exact set-partition DP for small orders."""
    size = 1 << m
    one_cost = [float("inf")] * size
    one_fac = [-1] * size
    one_cost[0] = 0.0

    for k in range(K):
        adj_k = adj[k]
        box_k = float(box[k])

        sum_adj = [0.0] * size
        any_finite = False
        for mask in range(1, size):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            prev = sum_adj[mask ^ lsb]
            val = float(adj_k[idx])
            if math.isinf(prev) or math.isinf(val):
                sum_adj[mask] = float("inf")
            else:
                sum_adj[mask] = prev + val
                any_finite = True

        if not any_finite:
            continue

        for mask in range(1, size):
            s = sum_adj[mask]
            if not math.isinf(s):
                cand = s + box_k
                if cand < one_cost[mask] - 1e-12:
                    one_cost[mask] = cand
                    one_fac[mask] = k

    dp = [float("inf")] * size
    dp[0] = 0.0
    arg_sub = [0] * size

    for mask in range(1, size):
        sub = mask
        best_val = float("inf")
        best_sub = 0
        while sub:
            rem = mask ^ sub
            if one_cost[sub] < float("inf") and (rem == 0 or dp[rem] < float("inf")):
                val = dp[rem] + one_cost[sub]
                if val < best_val - 1e-12:
                    best_val = val
                    best_sub = sub
            sub = (sub - 1) & mask
        dp[mask] = best_val
        arg_sub[mask] = best_sub

    assign = [-1] * m
    mask = size - 1
    while mask:
        sub = arg_sub[mask]
        if sub <= 0 or one_fac[sub] < 0:
            for idx in range(m):
                if (mask >> idx) & 1:
                    assign[idx] = 0
            break
        k = one_fac[sub]
        for idx in range(m):
            if (sub >> idx) & 1:
                assign[idx] = k
        mask ^= sub

    return assign


def _facility_subset_search(adj, box, K, m):
    """Enumerate promising real-facility subsets. Fallback 0 is always available."""
    real_fac = set()
    for k in range(1, K):
        for idx in range(m):
            if math.isfinite(float(adj[k, idx])):
                real_fac.add(k)
                break

    if not real_fac:
        return [0] * m

    MAX_REAL = 28
    if len(real_fac) > MAX_REAL:
        best_per_item = []
        must_keep = set()
        per_item_top = set()

        for idx in range(m):
            finite = []
            for k in range(1, K):
                val = float(adj[k, idx])
                if math.isfinite(val):
                    finite.append((val, float(box[k]), k))
            finite.sort(key=lambda x: (x[0], x[1], x[2]))
            if finite:
                best_per_item.append(finite[0][2])
                must_keep.add(finite[0][2])
                for _, _, k in finite[:3]:
                    per_item_top.add(k)
            else:
                best_per_item.append(None)

        glob = []
        for k in real_fac:
            total = float(box[k])
            ok = True
            for idx in range(m):
                val = float(adj[k, idx])
                if math.isfinite(val):
                    total += val
                else:
                    ok = False
                    break
            if ok:
                glob.append((total, k))
        glob.sort(key=lambda x: (x[0], x[1]))

        cand = set(must_keep)
        if len(cand) > MAX_REAL:
            top1_counts = {}
            for k in best_per_item:
                if k is not None:
                    top1_counts[k] = top1_counts.get(k, 0) + 1
            glob_total = {k: total for total, k in glob}

            def score_k(k):
                return (-top1_counts.get(k, 0), glob_total.get(k, float("inf")), k)

            cand_list = sorted(cand, key=score_k)
            cand = set(cand_list[:MAX_REAL])
        else:
            for _, k in glob:
                if len(cand) >= MAX_REAL:
                    break
                cand.add(k)
            for k in per_item_top:
                if len(cand) >= MAX_REAL:
                    break
                cand.add(k)
            for _, k in glob:
                if len(cand) >= MAX_REAL:
                    break
                cand.add(k)
    else:
        cand = set(real_fac)

    cand = sorted(cand)
    if not cand:
        return [0] * m

    # Baseline: ship every item from fallback facility 0.
    best_assign = [0] * m
    best_cost = 0.0
    for idx in range(m):
        best_cost += float(adj[0, idx])
    best_cost += float(box[0])

    max_used = 4
    if len(cand) <= 16 and m <= 40:
        max_used = 5
    if m > 120:
        max_used = 3
    max_used = min(max_used, m, len(cand))

    # Evaluate all nonempty real-facility subsets up to max_used.
    for r in range(1, max_used + 1):
        for subset in combinations(cand, r):
            assign = [0] * m
            cost = 0.0
            zero_used = False

            for idx in range(m):
                best_val = float(adj[0, idx])
                best_k = 0

                for k in subset:
                    val = float(adj[k, idx])
                    if not math.isfinite(val):
                        continue
                    if val < best_val - 1e-12:
                        best_val = val
                        best_k = k
                    elif val <= best_val + 1e-12 and k > 0 and best_k == 0:
                        best_val = val
                        best_k = k

                assign[idx] = best_k
                cost += best_val
                if best_k == 0:
                    zero_used = True

            for k in subset:
                cost += float(box[k])
            if zero_used:
                cost += float(box[0])

            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)

    adj = _compute_adj_matrix(inst, S, items, j, t, T, artifact)
    box = np.asarray(inst.b, dtype=np.float64)[:, j]

    if m <= 14:
        assign_idx = _exact_assignment(adj, box, K, m)
    else:
        assign_idx = _facility_subset_search(adj, box, K, m)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation