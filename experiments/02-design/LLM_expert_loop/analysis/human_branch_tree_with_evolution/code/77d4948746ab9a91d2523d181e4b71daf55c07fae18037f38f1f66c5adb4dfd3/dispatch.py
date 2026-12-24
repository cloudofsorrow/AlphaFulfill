# DISPATCH_STRATEGY:
# The artifact provides preferred per-period real facility-item rates and a calibrated shadow cap.
# Dispatch constructs an order-level fixed-charge assignment problem:
#   adjusted item cost = c[k,i,j] + scarcity_penalty
#   scarcity_penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(1, T-t)))
# plus b[k,j] for every facility used by the order.
# For small-to-moderate orders an exact set-partition DP over all facilities and item masks is used.
# For large cases, a bounded heuristic seeds with top facilities and improves by local search.
# Box fees are included in all comparisons, and facility 0 remains the fallback.

import numpy as np

INF = np.inf
EXACT_MIN_OPS = 2_500_000
L_ITEM = 10
L_GROUP = 20
MAX_PASSES = 3


def _safe_float(value, default=0.0):
    try:
        x = float(value)
    except Exception:
        return default
    if not np.isfinite(x):
        return default
    return x


def _load_artifact(inst, artifact, t, T):
    K, I = inst.S.shape
    future_periods = max(1, int(T) - int(t))

    payload = artifact_data(artifact, None)
    if not isinstance(payload, dict):
        return None, 0.0, future_periods

    pref = None
    raw = payload.get("preferred_rate")
    if raw is not None:
        try:
            arr = np.array(raw, dtype=np.float64)
            if arr.size == K * I:
                arr = arr.reshape(K, I)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                arr = np.clip(arr, 0.0, None)
                pref = arr
        except Exception:
            pref = None

    if pref is None:
        return None, 0.0, future_periods

    cap = _safe_float(payload.get("shadow_cap", 0.0), 0.0)
    cap = max(0.0, cap)

    # Optional reindexing if IDs are valid but not the default arange.
    try:
        item_ids = payload.get("item_ids")
        if item_ids is not None:
            iids = np.array(item_ids, dtype=np.int64).ravel()
            if iids.size == I and not np.array_equal(iids, np.arange(I)):
                mapping = {}
                for col, gid in enumerate(iids):
                    if 0 <= int(gid) < I:
                        mapping[int(gid)] = col
                if len(mapping) == I:
                    pref = pref[:, [mapping[i] for i in range(I)]]
    except Exception:
        pass

    try:
        fac_ids = payload.get("facility_ids")
        if fac_ids is not None:
            fids = np.array(fac_ids, dtype=np.int64).ravel()
            if fids.size == K and not np.array_equal(fids, np.arange(K)):
                mapping = {}
                for row, gid in enumerate(fids):
                    if 0 <= int(gid) < K:
                        mapping[int(gid)] = row
                if len(mapping) == K:
                    pref = pref[[mapping[k] for k in range(K)], :]
    except Exception:
        pass

    # Bound the shadow cap by a safe static upper bound to protect against corrupted artifacts.
    try:
        c_arr = np.asarray(inst.c, dtype=np.float64)
        b_arr = np.asarray(inst.b, dtype=np.float64)
        if K > 1 and c_arr.ndim == 3 and b_arr.ndim == 2:
            c0 = c_arr[0:1, :, :]
            cr = c_arr[1:, :, :]
            b0 = b_arr[0, :]
            saving = np.maximum(0.0, c0 - cr) + np.maximum(0.0, b0)[None, None, :]
            upper = float(np.max(saving))
            if np.isfinite(upper):
                upper = max(upper, 1e-6)
                cap = min(cap, upper)
    except Exception:
        pass

    if K > 0:
        pref[0, :] = 0.0

    return pref, cap, future_periods


def _build_cost_and_box(inst, q, j, S, pref, shadow_cap, future_periods):
    K, I = S.shape
    items = list(inst.order_types[q])
    Q = len(items)

    b_vec = np.zeros(K, dtype=np.float64)
    for k in range(K):
        try:
            bv = float(inst.b[k, j])
            if not np.isfinite(bv):
                bv = 0.0 if k == 0 else 1e12
        except Exception:
            bv = 0.0 if k == 0 else 1e12
        b_vec[k] = bv

    cost_adj = np.full((K, Q), INF, dtype=np.float64)

    for local, item in enumerate(items):
        for k in range(K):
            try:
                cv = float(inst.c[k, item, j])
            except Exception:
                continue
            if not np.isfinite(cv):
                continue

            if k == 0:
                cost_adj[k, local] = cv
            else:
                if S[k, item] <= 1e-9:
                    continue

                rate = 0.0
                if pref is not None:
                    try:
                        rate = float(pref[k, item])
                    except Exception:
                        rate = 0.0

                pen = 0.0
                if shadow_cap > 0.0 and rate > 1e-12 and future_periods > 0:
                    denom = rate * future_periods
                    ratio = float(S[k, item]) / denom if denom > 1e-12 else 0.0
                    val = 1.0 - ratio
                    if val > 0.0:
                        pen = shadow_cap * val
                        if not np.isfinite(pen):
                            pen = shadow_cap

                total = cv + pen
                if np.isfinite(total):
                    cost_adj[k, local] = total

    return items, cost_adj, b_vec


def _solve_exact(cost_adj, b_vec, K, Q):
    n = 1 << Q

    best_one = np.full(n, INF, dtype=np.float64)
    best_fac = np.zeros(n, dtype=np.int32)
    subset_sums = np.empty(n, dtype=np.float64)

    for k in range(K):
        bf = b_vec[k]
        if not np.isfinite(bf):
            continue

        row = cost_adj[k]
        if not np.any(np.isfinite(row)):
            continue

        subset_sums[0] = 0.0
        for mask in range(1, n):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev_val = subset_sums[mask ^ lsb]
            cval = row[i]

            if np.isfinite(prev_val) and np.isfinite(cval):
                total = prev_val + cval
                subset_sums[mask] = total
                total_box = total + bf
                if total_box < best_one[mask]:
                    best_one[mask] = total_box
                    best_fac[mask] = k
            else:
                subset_sums[mask] = INF

    dp = np.full(n, INF, dtype=np.float64)
    dp[0] = 0.0
    sub_parent = np.zeros(n, dtype=np.int32)

    for mask in range(1, n):
        first = mask & -mask

        if best_one[mask] < dp[mask]:
            dp[mask] = best_one[mask]
            sub_parent[mask] = mask

        sub = mask
        while sub:
            if (sub & first) and sub != mask:
                rest = mask ^ sub
                if dp[rest] < INF and best_one[sub] < INF:
                    val = dp[rest] + best_one[sub]
                    if val < dp[mask] - 1e-12:
                        dp[mask] = val
                        sub_parent[mask] = sub
            sub = (sub - 1) & mask

    assign = [0] * Q

    def rec(mask):
        if mask == 0:
            return
        sub = int(sub_parent[mask])
        if sub == 0:
            return
        fac = int(best_fac[sub])
        sm = sub
        while sm:
            lsb = sm & -sm
            i = lsb.bit_length() - 1
            assign[i] = fac
            sm ^= lsb
        rec(mask ^ sub)

    if np.isfinite(dp[n - 1]):
        rec(n - 1)
    else:
        assign = [0] * Q

    return assign


def _solve_heuristic(cost_adj, b_vec, K, Q):
    # Facility scoring for grouping all items together.
    all_finite = np.all(np.isfinite(cost_adj), axis=1)
    sum_cost = np.sum(np.where(np.isfinite(cost_adj), cost_adj, 0.0), axis=1)
    group_score = np.where(all_finite, sum_cost + b_vec, INF)

    top_group = []
    if np.any(np.isfinite(group_score)):
        Lg = min(L_GROUP, K)
        if Lg > 0:
            part = np.argpartition(group_score, min(Lg, K) - 1)[:Lg]
            top_group = [int(k) for k in part if np.isfinite(group_score[k])]
            top_group = sorted(top_group, key=lambda k: group_score[k])[:L_GROUP]

    candidate_sets = []
    for i in range(Q):
        cands = [0]
        col = cost_adj[:, i]
        finite = np.isfinite(col)

        if np.any(finite):
            finite_idx = np.flatnonzero(finite)
            Li = min(L_ITEM, len(finite_idx))
            if Li > 0:
                if len(finite_idx) > Li:
                    part = finite_idx[np.argpartition(col[finite_idx], Li - 1)[:Li]]
                    part = sorted(part, key=lambda k: col[k])[:Li]
                else:
                    part = sorted(finite_idx, key=lambda k: col[k])[:Li]
                for k in part:
                    cands.append(int(k))

        for k in top_group:
            if np.isfinite(cost_adj[k, i]) and k not in cands:
                cands.append(k)

        if not cands:
            cands = [0]
        candidate_sets.append(cands)

    def heuristic_cost(assign):
        used = set()
        total = 0.0
        for i, k in enumerate(assign):
            cv = cost_adj[k, i]
            if not np.isfinite(cv):
                return INF
            total += cv
            used.add(k)
        for k in used:
            bf = b_vec[k]
            if not np.isfinite(bf):
                return INF
            total += bf
        return total

    seeds = []
    seeds.append([0] * Q)

    for k in top_group:
        if all_finite[k]:
            seeds.append([k] * Q)

    # Amortized and unamortized per-item seeds.
    for mode in (0, 1):
        assign = []
        for i in range(Q):
            col = cost_adj[:, i]
            finite = np.isfinite(col)
            if mode == 0:
                pseudo = np.where(finite, col + b_vec / max(1, Q), INF)
            else:
                pseudo = np.where(finite, col, INF)
            if np.any(finite):
                assign.append(int(np.argmin(pseudo)))
            else:
                assign.append(0)
        seeds.append(assign)

    best_assign = None
    best_cost = INF

    for seed in seeds:
        current = list(seed)
        current_cost = heuristic_cost(current)
        if not np.isfinite(current_cost):
            continue

        for _ in range(MAX_PASSES):
            improved = False
            for i in range(Q):
                old = current[i]
                cands_i = list(candidate_sets[i])
                for k in current:
                    if k not in cands_i and np.isfinite(cost_adj[k, i]):
                        cands_i.append(k)

                for k in cands_i:
                    if k == old:
                        continue
                    cand = current.copy()
                    cand[i] = k
                    cand_cost = heuristic_cost(cand)
                    if cand_cost < current_cost - 1e-12:
                        current = cand
                        current_cost = cand_cost
                        improved = True
                        break

                if improved:
                    break

            if not improved:
                break

        if current_cost < best_cost:
            best_cost = current_cost
            best_assign = current

    if best_assign is None:
        best_assign = [0] * Q

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape

    pref, shadow_cap, future_periods = _load_artifact(inst, artifact, t, T)
    items, cost_adj, b_vec = _build_cost_and_box(
        inst, q, j, S, pref, shadow_cap, future_periods
    )

    Q = len(items)

    # Facility 0 must always be a feasible fallback.
    for i in range(Q):
        if not np.isfinite(cost_adj[0, i]):
            cost_adj[0, i] = 0.0

    exact_ops = None
    if Q <= 14:
        exact_ops = K * (1 << Q) + (3 ** Q)

    if exact_ops is not None and exact_ops <= EXACT_MIN_OPS:
        local = _solve_exact(cost_adj, b_vec, K, Q)
    else:
        local = _solve_heuristic(cost_adj, b_vec, K, Q)

    allocation = {}
    for i, item in enumerate(items):
        k = int(local[i]) if i < len(local) else 0
        if k < 0 or k >= K:
            k = 0
        if k > 0 and S[k, item] <= 0:
            k = 0
        allocation[item] = k

    return allocation