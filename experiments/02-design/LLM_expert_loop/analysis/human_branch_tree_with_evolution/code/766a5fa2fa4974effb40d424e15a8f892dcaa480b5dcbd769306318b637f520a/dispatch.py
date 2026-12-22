# DISPATCH_STRATEGY: Use the presolve artifact to derive a per-unit scarcity penalty for
# real facility-item inventory. The penalty is decoded with the stored shadow_cap as
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, T - t - 1), i.e. periods after the current arrival.
# Then choose a complete order-level assignment minimizing variable costs plus the
# per-facility box fee. For small orders we solve the exact partition DP; otherwise we
# use a bounded multi-start local search. All assignments are constrained by live stock S.

import math
import numpy as np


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
    """Adjusted item-to-facility costs including decoded scarcity penalties."""
    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)
    adj = np.full((K, m), np.inf, dtype=np.float64)

    c = np.asarray(inst.c, dtype=np.float64)
    decoded = _decode_artifact(artifact, K, I)

    # Facility 0 is always available.
    for idx, item in enumerate(items):
        adj[0, idx] = float(c[0, item, j])

    future_periods = max(0, int(T) - int(t) - 1)

    if decoded is not None:
        preferred, cap, _ = decoded
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S[k, item]) <= 0:
                    continue
                p = 0.0
                pr = float(preferred[k, item])
                if pr > 1e-12 and future_periods > 0:
                    denom = pr * float(future_periods)
                    p = cap * max(0.0, 1.0 - float(S[k, item]) / denom)
                    p = min(max(p, 0.0), cap)
                adj[k, idx] = float(c[k, item, j]) + p
    else:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S[k, item]) > 0:
                    adj[k, idx] = float(c[k, item, j])

    return adj


def _exact_assignment(adj, box, K, m):
    """Exact set-partition DP over items. Fast for m <= 12 and bounded K."""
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


def _heuristic_assignment(adj, box, K, m, rng):
    """Bounded local search for larger orders."""
    finite_candidates = []
    for idx in range(m):
        cand = [k for k in range(K) if math.isfinite(float(adj[k, idx]))]
        cand.sort(key=lambda k: (float(adj[k, idx]), float(box[k])))
        top = cand if len(cand) <= 15 else cand[:15]
        if 0 not in top:
            top.insert(0, 0)
        if not top:
            top = [0]
        finite_candidates.append(top)

    merge_candidates = set([0])
    for cand in finite_candidates:
        merge_candidates.update(cand)

    fac_scores = []
    for k in range(K):
        s = float(box[k])
        cnt = 0
        for idx in range(m):
            if math.isfinite(float(adj[k, idx])):
                s += float(adj[k, idx])
                cnt += 1
        if cnt:
            fac_scores.append((s, k))
    fac_scores.sort()
    for _, k in fac_scores[:10]:
        merge_candidates.add(k)
    merge_candidates = list(merge_candidates)

    def cost(assign):
        used = set(assign)
        total = sum(float(box[k]) for k in used)
        for idx, k in enumerate(assign):
            total += float(adj[k, idx])
        return total

    def local(assign):
        cur = assign[:]
        cur_cost = cost(cur)
        improved = True
        it = 0
        while improved and it < 30:
            improved = False
            it += 1

            # Single item moves
            for idx in range(m):
                old = cur[idx]
                for k in finite_candidates[idx]:
                    if k == old:
                        continue
                    trial = cur[:]
                    trial[idx] = k
                    c = cost(trial)
                    if c < cur_cost - 1e-12:
                        cur = trial
                        cur_cost = c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Move all items of one facility to another facility
            used = set(cur)
            for old_f in list(used):
                old_items = [idx for idx, k in enumerate(cur) if k == old_f]
                if not old_items:
                    continue
                for new_f in merge_candidates:
                    if new_f == old_f:
                        continue
                    if any(math.isinf(float(adj[new_f, idx])) for idx in old_items):
                        continue
                    trial = cur[:]
                    for idx in old_items:
                        trial[idx] = new_f
                    c = cost(trial)
                    if c < cur_cost - 1e-12:
                        cur = trial
                        cur_cost = c
                        improved = True
                        break
                if improved:
                    break

        return cur, cur_cost

    starts = []

    all_zero = [0] * m
    starts.append(all_zero)

    ind = []
    for idx in range(m):
        ind.append(min(finite_candidates[idx], key=lambda k: float(adj[k, idx])))
    starts.append(ind)

    for _, k in fac_scores[:5]:
        arr = [0] * m
        for idx in range(m):
            if math.isfinite(float(adj[k, idx])):
                arr[idx] = k
        starts.append(arr)

    best_assign = all_zero
    best_cost = cost(best_assign)
    for start in starts:
        a, c = local(start)
        if c < best_cost - 1e-12:
            best_assign = a
            best_cost = c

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

    size = 1 << m
    use_exact = m <= 12 and size * K <= 1_500_000

    if use_exact:
        assign_idx = _exact_assignment(adj, box, K, m)
    else:
        assign_idx = _heuristic_assignment(adj, box, K, m, rng)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation