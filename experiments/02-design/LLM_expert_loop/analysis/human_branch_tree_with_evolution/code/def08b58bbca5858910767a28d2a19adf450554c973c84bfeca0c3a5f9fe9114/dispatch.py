# DISPATCH_STRATEGY: Decode the presolve artifact into per-unit scarcity penalties for
# (facility, item) pairs: penalty = shadow_cap * max(0, 1 - S/(preferred_rate * future_periods)).
# If no future periods remain, the penalty is zero. Solve the order-level assignment exactly
# for small orders with subset-partition DP. For larger orders use a bounded facility-subset
# local search: choose a candidate facility set, evaluate it with a greedy order-level
# assignment that respects live stock and per-order box fees, and improve the facility set by
# add/drop/swap moves plus item-level local search.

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
    """Item-to-facility costs adjusted by the decoded scarcity penalties."""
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


def _solve_heuristic(adj, box, K, m, rng):
    """Facility-subset local search with greedy assignment for larger orders."""
    eps = 1e-12

    # Build a bounded candidate facility set U.
    U = {0}
    item_cands = []

    if K * m <= 6000:
        U.update(range(1, K))
    else:
        for idx in range(m):
            cand = []
            for k in range(1, K):
                val = float(adj[k, idx])
                if math.isfinite(val):
                    cand.append((val, float(box[k]), k))
            cand.sort(key=lambda x: (x[0], x[1], x[2]))
            chosen = [k for _, _, k in cand[:15]]
            item_cands.append(chosen)
            U.update(chosen)

        scores = []
        for k in range(1, K):
            s = float(box[k])
            ok = False
            for idx in range(m):
                val = float(adj[k, idx])
                if math.isfinite(val):
                    s += val
                    ok = True
                else:
                    s += float(adj[0, idx])
            if ok and math.isfinite(s):
                scores.append((s, k))
        scores.sort(key=lambda x: (x[0], x[1]))

        for _, k in scores[:40]:
            U.add(k)

        if len(U) > 140:
            newU = {0}
            for cand in item_cands:
                if len(newU) >= 120:
                    break
                if cand:
                    newU.add(cand[0])
            for _, k in scores:
                if len(newU) >= 140:
                    break
                newU.add(k)
            for cand in item_cands:
                for k in cand[:3]:
                    if len(newU) >= 140:
                        break
                    newU.add(k)
                if len(newU) >= 140:
                    break
            U = newU

    U = sorted(U)

    def total_cost(assign):
        used = set()
        total = 0.0
        for idx, k in enumerate(assign):
            total += float(adj[k, idx])
            used.add(k)
        for k in used:
            total += float(box[k])
        return total

    def greedy_from_subset(F, order):
        Fset = set(F)
        if 0 not in Fset:
            Fset.add(0)

        used = set()
        assign = [0] * m
        total = 0.0

        for idx in order:
            best_k = 0
            best_val = float("inf")
            for k in Fset:
                val = float(adj[k, idx])
                if math.isinf(val):
                    continue
                if k not in used:
                    val += float(box[k])
                if val < best_val - eps or (val <= best_val + eps and k > 0 and best_k == 0):
                    best_val = val
                    best_k = k

            if math.isinf(best_val):
                best_k = 0
                best_val = float(adj[0, idx]) + (float(box[0]) if 0 not in used else 0.0)

            assign[idx] = best_k
            total += float(adj[best_k, idx])
            if best_k not in used:
                used.add(best_k)
                total += float(box[best_k])

        return total, assign, used

    def eval_F(F):
        c1, a1, u1 = greedy_from_subset(F, range(m))
        c2, a2, u2 = greedy_from_subset(F, reversed(range(m)))
        if c2 < c1 - eps:
            return c2, a2, u2
        return c1, a1, u1

    def item_local(assign, Fset):
        cur = assign[:]
        cur_cost = total_cost(cur)
        max_iter = 20 if m <= 30 else 10

        for _ in range(max_iter):
            improved = False

            for idx in range(m):
                old = cur[idx]
                for k in Fset:
                    if k == old:
                        continue
                    if math.isinf(float(adj[k, idx])):
                        continue
                    trial = cur[:]
                    trial[idx] = k
                    c = total_cost(trial)
                    if c < cur_cost - eps:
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
                for new_f in Fset:
                    if new_f == old_f:
                        continue
                    if any(math.isinf(float(adj[new_f, idx])) for idx in old_items):
                        continue
                    trial = cur[:]
                    for idx in old_items:
                        trial[idx] = new_f
                    c = total_cost(trial)
                    if c < cur_cost - eps:
                        cur = trial
                        cur_cost = c
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue
            break

        return cur, cur_cost

    def local_search(F):
        Fset = set(F)
        Fset.add(0)
        cur_cost, cur_assign, _ = eval_F(Fset)

        for _ in range(30):
            improved = False

            # Add a facility.
            for k in U:
                if k in Fset:
                    continue
                trial = set(Fset)
                trial.add(k)
                c, a, _ = eval_F(trial)
                if c < cur_cost - eps:
                    Fset = trial
                    cur_cost = c
                    cur_assign = a
                    improved = True
                    break
            if improved:
                continue

            # Drop a facility.
            for k in list(Fset):
                if k == 0:
                    continue
                trial = set(Fset)
                trial.discard(k)
                c, a, _ = eval_F(trial)
                if c < cur_cost - eps:
                    Fset = trial
                    cur_cost = c
                    cur_assign = a
                    improved = True
                    break
            if improved:
                continue

            # Swap one used facility for one candidate facility.
            for k in list(Fset):
                if k == 0:
                    continue
                for l in U:
                    if l in Fset:
                        continue
                    trial = set(Fset)
                    trial.discard(k)
                    trial.add(l)
                    c, a, _ = eval_F(trial)
                    if c < cur_cost - eps:
                        Fset = trial
                        cur_cost = c
                        cur_assign = a
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        cur_assign, cur_cost = item_local(cur_assign, Fset)
        return cur_assign, cur_cost

    # Initial facility subsets.
    starts = []

    for order in (range(m), reversed(range(m))):
        _, _, used = greedy_from_subset(U, order)
        starts.append(used)

    starts.append({0})

    if rng is not None:
        random_count = 3 if m <= 30 else 1
        for _ in range(random_count):
            order = list(range(m))
            rng.shuffle(order)
            _, _, used = greedy_from_subset(U, order)
            starts.append(used)

    # Single-facility starts for globally promising facilities.
    single_scores = []
    for k in U:
        if k == 0:
            continue
        s = float(box[k])
        ok = False
        for idx in range(m):
            val = float(adj[k, idx])
            if math.isfinite(val):
                s += val
                ok = True
            else:
                s += float(adj[0, idx])
        if ok and math.isfinite(s):
            single_scores.append((s, k))
    single_scores.sort(key=lambda x: (x[0], x[1]))

    for _, k in single_scores[:6]:
        starts.append({0, k})

    best_assign = [0] * m
    best_cost = float("inf")
    for F in starts:
        a, c = local_search(F)
        if c < best_cost - eps:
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
        assign_idx = _solve_heuristic(adj, box, K, m, rng)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        elif k > 0 and float(S[k, item]) <= 1e-12:
            # Safety: never return an infeasible real assignment.
            k = 0
        allocation[item] = k

    return allocation