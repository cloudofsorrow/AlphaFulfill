# DISPATCH_STRATEGY: Decode the presolve artifact into per-unit scarcity penalties for
# (facility, item) pairs. Then solve the order-level assignment with both variable costs
# and per-facility box fees. Exact solving uses two complementary formulations:
#   1) set-partition DP over item subsets (small orders);
#   2) exhaustive enumeration over facility subsets (small/medium facility counts).
# Larger cases use a bounded multi-start local search, seeded with an exact solution on a
# promising restricted facility subset. The objective always includes variable cost,
# box fees, and decoded future scarcity penalties, respecting live inventory S.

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
    """Item-to-facility costs adjusted by decoded scarcity penalties."""
    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)
    adj = np.full((K, m), np.inf, dtype=np.float64)

    c = np.asarray(inst.c, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    decoded = _decode_artifact(artifact, K, I)

    for idx, item in enumerate(items):
        adj[0, idx] = float(c[0, item, j])

    future_periods = int(T) - int(t) - 1
    if future_periods < 0:
        future_periods = 0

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


def _exact_item_dp(adj, box, K, m):
    """Exact set-partition DP over item subsets."""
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
                elif abs(cand - one_cost[mask]) <= 1e-12 and k > 0 and one_fac[mask] == 0:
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

    assign = [0] * m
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


def _exact_facility_dp(adj, box, K, m, subset=None):
    """Exact assignment by enumerating facility subsets.

    For a fixed subset F of used facilities, each item independently uses the
    cheapest facility in F, and every facility in F pays its box fee once.
    """
    if subset is None:
        rows = list(range(K))
    else:
        rows = list(subset)

    r = len(rows)
    if r == 0:
        return [0] * m

    total_masks = 1 << r
    best_cost = float("inf")
    best_mask = 0
    best_count = 0

    for mask in range(1, total_masks):
        sel = []
        box_sum = 0.0
        for i, k in enumerate(rows):
            if mask & (1 << i):
                sel.append(k)
                box_sum += float(box[k])

        if not sel:
            continue

        total_var = 0.0
        feasible = True
        for idx in range(m):
            best_var = float("inf")
            for k in sel:
                v = float(adj[k, idx])
                if v < best_var:
                    best_var = v
            if math.isinf(best_var):
                feasible = False
                break
            total_var += best_var

        if not feasible:
            continue

        cost = total_var + box_sum
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and len(sel) < best_count
        ):
            best_cost = cost
            best_mask = mask
            best_count = len(sel)

    if best_mask == 0:
        return [0] * m

    sel = [rows[i] for i in range(r) if best_mask & (1 << i)]
    assign = []
    for idx in range(m):
        best_k = sel[0]
        best_v = float(adj[best_k, idx])
        for k in sel[1:]:
            v = float(adj[k, idx])
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
        assign.append(best_k)

    return assign


def _heuristic_assignment(adj, box, K, m, rng):
    """Bounded multi-start local search, seeded by a restricted exact subset DP."""
    if K * m <= 6000:
        include_all = True
        top_n = K
    else:
        include_all = False
        top_n = 20

    finite_candidates = []
    for idx in range(m):
        scored = []
        for k in range(K):
            val = float(adj[k, idx])
            if math.isfinite(val):
                scored.append((val, float(box[k]), k))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        if include_all:
            chosen = [k for _, _, k in scored]
        else:
            chosen = [k for _, _, k in scored[:top_n]]

        if 0 not in chosen:
            chosen.insert(0, 0)
        finite_candidates.append(chosen)

    fac_score = []
    for k in range(K):
        s = float(box[k])
        cnt = 0
        for idx in range(m):
            if math.isfinite(float(adj[k, idx])):
                s += float(adj[k, idx])
                cnt += 1
        if cnt:
            fac_score.append((s, k))
    fac_score.sort()

    merge_candidates = {0}
    for cand in finite_candidates:
        merge_candidates.update(cand)
    for _, k in fac_score[:20]:
        merge_candidates.add(k)

    for idx in range(m):
        existing = set(finite_candidates[idx])
        for k in merge_candidates:
            if k not in existing and math.isfinite(float(adj[k, idx])):
                finite_candidates[idx].append(k)
        finite_candidates[idx].sort(key=lambda k: (float(adj[k, idx]), float(box[k]), k))

    merge_candidates = sorted(merge_candidates)

    exact_subset = {0}
    for _, k in fac_score[:12]:
        exact_subset.add(k)
        if len(exact_subset) >= 12:
            break

    if len(exact_subset) < 12:
        for idx in range(m):
            if len(exact_subset) >= 12:
                break
            for k in finite_candidates[idx]:
                if k not in exact_subset:
                    exact_subset.add(k)
                    if len(exact_subset) >= 12:
                        break

    exact_start = None
    subset_size = len(exact_subset)
    if (
        subset_size >= 2
        and subset_size <= 12
        and (1 << subset_size) * m * subset_size <= 2_000_000
    ):
        exact_start = _exact_facility_dp(adj, box, K, m, subset=list(exact_subset))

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
        max_iter = 30 if m <= 24 else 18
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1

            for idx in range(m):
                old = cur[idx]
                for k in finite_candidates[idx]:
                    if k == old:
                        continue
                    trial = cur[:]
                    trial[idx] = k
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur = trial
                        cur_cost = c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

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
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur = trial
                        cur_cost = c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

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
                    cur = trial
                    cur_cost = c
                    improved = True
                    break

        return cur, cur_cost

    starts = []

    all_zero = [0] * m
    starts.append(all_zero)
    starts.append(greedy_start(range(m)))
    starts.append(greedy_start(reversed(range(m))))

    if exact_start is not None:
        starts.append(exact_start)

    top_fac_count = 6 if m <= 25 else 3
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
        random_count = 3 if m <= 25 else 1
        for _ in range(random_count):
            order = list(range(m))
            rng.shuffle(order)
            starts.append(greedy_start(order))

    best_assign = all_zero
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

    size_item = 1 << m
    use_item = m <= 16 and size_item * K <= 2_000_000

    use_fac = False
    if K <= 14:
        fac_est = (1 << K) * m * K
        use_fac = fac_est <= 2_000_000

    if use_item and use_fac:
        if (1 << K) * m * K < size_item * K:
            use_item = False

    if use_item:
        assign_idx = _exact_item_dp(adj, box, K, m)
    elif use_fac:
        assign_idx = _exact_facility_dp(adj, box, K, m)
    else:
        assign_idx = _heuristic_assignment(adj, box, K, m, rng)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation