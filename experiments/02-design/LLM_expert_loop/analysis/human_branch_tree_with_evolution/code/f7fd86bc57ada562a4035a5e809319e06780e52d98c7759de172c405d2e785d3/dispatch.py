# DISPATCH_STRATEGY: Decode the presolve artifact into per-unit scarcity penalties for
# (facility, item) pairs. The raw penalty uses the same shadow_cap/rate/horizon scale as
# the fixed presolve, but is capped by the cost of replacing one unit from fallback so the
# artifact never over-conserves. For small orders use exact subset-partition DP; for medium
# orders use an exact MILP when scipy is available; otherwise use a bounded multi-start local
# search with facility-merge and split neighborhoods. Assignment always includes variable
# costs plus the per-order box fee.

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
        item_ids = np.asarray(data.get("item_ids"))
        facility_ids = np.asarray(data.get("facility_ids"))
    except Exception:
        return None

    if preferred.shape != (K, I):
        return None
    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return None
    # The fixed presolve stores canonical index arrays. Reject shuffled/mismatched schemas.
    if not np.array_equal(item_ids, np.arange(I)) or not np.array_equal(facility_ids, np.arange(K)):
        return None
    if not math.isfinite(cap) or cap <= 0:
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
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    decoded = _decode_artifact(artifact, K, I)

    fallback_c = np.array([float(c[0, item, j]) for item in items], dtype=np.float64)
    b0 = float(b[0, j])

    future_periods = int(T) - int(t) - 1
    if future_periods < 0:
        future_periods = 0

    for idx, item in enumerate(items):
        adj[0, idx] = fallback_c[idx]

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

                # Never pay more to save a unit than it would cost to replace it
                # from the unlimited fallback facility for one future item.
                local_cap = max(0.0, fallback_c[idx] + b0 - float(c[k, item, j]))
                if p > local_cap:
                    p = local_cap

                adj[k, idx] = float(c[k, item, j]) + p
    else:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S_arr[k, item]) > 0:
                    adj[k, idx] = float(c[k, item, j])

    return adj


def _exact_assignment(adj, box, K, m):
    """Exact set-partition DP over items. Used only for small orders."""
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


def _milp_assignment(adj, box, K, m):
    """Exact MILP assignment for medium-size orders when scipy is available."""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import coo_matrix
    except Exception:
        return None

    n_y = K
    n_x = K * m
    n_vars = n_y + n_x
    big = 1e9

    c_obj = np.empty(n_vars, dtype=np.float64)
    for k in range(K):
        v = float(box[k])
        c_obj[k] = v if math.isfinite(v) else big
    for idx in range(m):
        base = n_y + idx * K
        for k in range(K):
            v = float(adj[k, idx])
            c_obj[base + k] = v if math.isfinite(v) else big

    eq_rows = []
    eq_cols = []
    eq_data = []
    for idx in range(m):
        for k in range(K):
            eq_rows.append(idx)
            eq_cols.append(n_y + idx * K + k)
            eq_data.append(1.0)
    A_eq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(m, n_vars)).tocsr()

    ub_rows = []
    ub_cols = []
    ub_data = []
    for idx in range(m):
        for k in range(K):
            row = idx * K + k
            ub_rows.append(row)
            ub_cols.append(n_y + idx * K + k)
            ub_data.append(1.0)
            ub_rows.append(row)
            ub_cols.append(k)
            ub_data.append(-1.0)
    A_ub = coo_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_x, n_vars)).tocsr()

    constraints = [
        LinearConstraint(A_eq, np.ones(m), np.ones(m)),
        LinearConstraint(A_ub, -np.inf, np.zeros(n_x)),
    ]
    bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))
    integrality = np.ones(n_vars, dtype=np.int32)

    try:
        res = milp(
            c=c_obj,
            constraints=constraints,
            bounds=bounds,
            integrality=integrality,
            options={"time_limit": 1.5, "mip_rel_gap": 0.0005},
        )
    except Exception:
        return None

    if res is None or res.x is None:
        return None
    if not np.all(np.isfinite(res.x)):
        return None

    assign = [0] * m
    for idx in range(m):
        base = n_y + idx * K
        vals = res.x[base:base + K]
        k_best = int(np.argmax(vals))
        if vals[k_best] < 0.5:
            k_best = 0
        assign[idx] = k_best
    return assign


def _heuristic_assignment(adj, box, K, m, rng):
    """Bounded multi-start local search for larger orders."""
    if K * m <= 12000:
        include_all = True
        top_n = K
    else:
        include_all = False
        top_n = max(25, min(60, 2000 // max(1, m)))

    finite_candidates = []
    for idx in range(m):
        scored = []
        for k in range(K):
            val = float(adj[k, idx])
            if math.isfinite(val):
                indiv = val + float(box[k])
                scored.append((indiv, val, float(box[k]), k))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        if include_all:
            chosen = [k for _, _, _, k in scored]
        else:
            chosen = [k for _, _, _, k in scored[:top_n]]
        if 0 not in chosen:
            chosen.insert(0, 0)
        finite_candidates.append(chosen)

    fac_score = []
    for k in range(K):
        s = float(box[k])
        cnt = 0
        for idx in range(m):
            v = float(adj[k, idx])
            if math.isfinite(v):
                s += v
                cnt += 1
        if cnt:
            fac_score.append((s, k))
    fac_score.sort()

    merge_candidates = {0}
    for cand in finite_candidates:
        merge_candidates.update(cand)
    for _, k in fac_score[:40]:
        merge_candidates.add(k)

    for idx in range(m):
        existing = set(finite_candidates[idx])
        for k in merge_candidates:
            if k not in existing and math.isfinite(float(adj[k, idx])):
                finite_candidates[idx].append(k)
        finite_candidates[idx].sort(
            key=lambda k: (float(adj[k, idx]) + float(box[k]), float(adj[k, idx]), float(box[k]), k)
        )

    merge_candidates = sorted(merge_candidates)

    def total_cost(assign):
        used = set()
        total = 0.0
        for idx, k in enumerate(assign):
            total += float(adj[k, idx])
            used.add(k)
        for k in used:
            total += float(box[k])
        return total

    def best_dest(idx, used, forbidden=None):
        best_k = forbidden if forbidden is not None else 0
        best_val = float("inf")
        for k in finite_candidates[idx]:
            if k == forbidden:
                continue
            val = float(adj[k, idx]) + (float(box[k]) if k not in used else 0.0)
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif val <= best_val + 1e-12 and k > 0 and best_k == 0:
                best_val = val
                best_k = k
        return best_k

    def greedy_start(order):
        used = set()
        arr = [0] * m
        for idx in order:
            k = best_dest(idx, used)
            arr[idx] = k
            used.add(k)
        return arr

    def local(assign):
        cur = assign[:]
        cur_cost = total_cost(cur)
        max_iter = 35 if m <= 24 else 20
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1

            # Single item moves.
            for idx in range(m):
                old = cur[idx]
                for k in finite_candidates[idx]:
                    if k == old:
                        continue
                    trial = cur[:]
                    trial[idx] = k
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur, cur_cost, improved = trial, c, True
                        break
                if improved:
                    break
            if improved:
                continue

            # Move all items of one facility to another single facility.
            used = set(cur)
            for old_f in list(used):
                old_items = [idx for idx, k in enumerate(cur) if k == old_f]
                if not old_items:
                    continue
                for new_f in merge_candidates:
                    if new_f == old_f:
                        continue
                    if any(not math.isfinite(float(adj[new_f, idx])) for idx in old_items):
                        continue
                    trial = cur[:]
                    for idx in old_items:
                        trial[idx] = new_f
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur, cur_cost, improved = trial, c, True
                        break
                if improved:
                    break
            if improved:
                continue

            # Split all items of one facility among their best alternatives.
            used = set(cur)
            for old_f in list(used):
                old_items = [idx for idx, k in enumerate(cur) if k == old_f]
                if not old_items:
                    continue
                new_used = set(used)
                new_used.discard(old_f)
                trial = cur[:]
                for idx in old_items:
                    dest = best_dest(idx, new_used, forbidden=old_f)
                    trial[idx] = dest
                    new_used.add(dest)
                c = total_cost(trial)
                if c < cur_cost - 1e-12:
                    cur, cur_cost, improved = trial, c, True
                    break
            if improved:
                continue

            # Pairwise swaps, useful when two facilities should exchange items.
            if m <= 40:
                for i in range(m):
                    for l in range(i + 1, m):
                        a1 = cur[i]
                        a2 = cur[l]
                        if a1 == a2:
                            continue
                        if not math.isfinite(float(adj[a2, i])) or not math.isfinite(float(adj[a1, l])):
                            continue
                        trial = cur[:]
                        trial[i] = a2
                        trial[l] = a1
                        c = total_cost(trial)
                        if c < cur_cost - 1e-12:
                            cur, cur_cost, improved = trial, c, True
                            break
                    if improved:
                        break

        return cur, cur_cost

    starts = []
    starts.append([0] * m)
    starts.append(greedy_start(range(m)))
    starts.append(greedy_start(reversed(range(m))))

    top_fac_count = 8 if m <= 30 else 5
    for _, k_fac in fac_score[:top_fac_count]:
        arr = [0] * m
        used = set()
        for idx in range(m):
            if math.isfinite(float(adj[k_fac, idx])):
                arr[idx] = k_fac
                used.add(k_fac)
            else:
                arr[idx] = best_dest(idx, used)
                used.add(arr[idx])
        starts.append(arr)

    if rng is not None:
        random_count = 6 if m <= 25 else 2
        for _ in range(random_count):
            order = list(range(m))
            rng.shuffle(order)
            starts.append(greedy_start(order))

    best_assign = [0] * m
    best_cost = total_cost(best_assign)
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
    use_exact = m <= 16 and size * K <= 2_000_000

    if use_exact:
        assign_idx = _exact_assignment(adj, box, K, m)
    else:
        assign_idx = None
        if m <= 40 and K * m <= 4000:
            assign_idx = _milp_assignment(adj, box, K, m)
        if assign_idx is None:
            assign_idx = _heuristic_assignment(adj, box, K, m, rng)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation