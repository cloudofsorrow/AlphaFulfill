# DISPATCH_STRATEGY:
# Use the fixed presolve artifact's preferred_rate and shadow_cap to compute
# an opportunity-cost penalty only for the items in the current order.
# Future periods are decoded with the stored rate_horizon and the interface t/T:
#   future = max(0, min(rate_horizon - t, T - t - 1))
# If future == 0 or T <= 1, all real-facility penalties are zero.
# Penalty for a real facility/item pair with positive stock is:
#   shadow_cap * max(0, 1 - S[k, i] / (preferred_rate[k, i] * future))
# The allocation minimizes variable cost + per-order box fees + penalties.
# For small active-facility sets the order is solved exactly by enumerating all
# used-facility subsets. For larger cases, greedy starts are improved by
# add/remove/swap local search over facility subsets.

import numpy as np


def _load_artifact_maps(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    cap = data.get("shadow_cap")
    rate_horizon = data.get("rate_horizon")
    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if pref is None or cap is None or rate_horizon is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
        if pref.shape != (K, I):
            return None
        if not np.all(np.isfinite(pref)):
            return None

        cap = float(cap)
        if not np.isfinite(cap) or cap < 0.0:
            return None

        rate_horizon = int(rate_horizon)
        if rate_horizon <= 0:
            return None

        item_ids = np.asarray(item_ids)
        facility_ids = np.asarray(facility_ids)
        if item_ids.shape != (I,) or facility_ids.shape != (K,):
            return None

        row_for_k = np.full(K, -1, dtype=np.int64)
        for idx, fid in enumerate(facility_ids):
            fid = int(fid)
            if 0 <= fid < K:
                row_for_k[fid] = idx

        col_for_i = np.full(I, -1, dtype=np.int64)
        for idx, iid in enumerate(item_ids):
            iid = int(iid)
            if 0 <= iid < I:
                col_for_i[iid] = idx

        return pref, cap, rate_horizon, row_for_k, col_for_i
    except Exception:
        return None


def _compute_future(t, T, rate_horizon):
    if T <= 1:
        return 0
    future = min(int(rate_horizon) - int(t), int(T) - int(t) - 1)
    return max(0, future)


def _compute_penalty_matrix(order_items, S, pref, cap, future, row_for_k, col_for_i):
    K, I = S.shape
    m = len(order_items)
    pen = np.zeros((K, m), dtype=np.float64)

    if pref is None or future <= 0 or cap <= 0:
        return pen

    for pos, i in enumerate(order_items):
        if i < 0 or i >= len(col_for_i):
            continue
        col = int(col_for_i[i])
        if col < 0:
            continue

        for k in range(1, K):
            if S[k, i] <= 1e-12:
                continue

            row = int(row_for_k[k])
            if row < 0:
                continue

            rate = float(pref[row, col])
            if not np.isfinite(rate) or rate <= 1e-12:
                continue

            target = float(rate * future)
            if target <= 1e-12:
                continue

            shortage = 1.0 - float(S[k, i]) / target
            if shortage > 0.0:
                pen[k, pos] = float(cap * shortage)

    return pen


def _choose_assignment(order_items, S, c, b, j, pen, rng):
    K = S.shape[0]
    m = len(order_items)
    if m == 0:
        return []

    fallback_cost = []
    real_cost = [[np.inf] * K for _ in range(m)]
    active_set = set()

    for pos, i in enumerate(order_items):
        fallback_cost.append(float(c[0, i, j]))
        for k in range(1, K):
            if S[k, i] > 1e-12:
                rc = float(c[k, i, j]) + float(pen[k, pos])
                real_cost[pos][k] = rc
                active_set.add(k)

    active = sorted(active_set)
    bj_real = [float(b[k, j]) for k in range(K)]
    b0 = float(b[0, j])

    def eval_subset(F):
        F = list(F)
        best_real = [np.inf] * m
        best_k = [-1] * m

        for k in F:
            for pos in range(m):
                rc = real_cost[pos][k]
                if rc < best_real[pos] - 1e-12:
                    best_real[pos] = rc
                    best_k[pos] = k

        real_box = sum(bj_real[k] for k in F)

        if all(bk != -1 for bk in best_k):
            cost_nf = sum(best_real) + real_box
            assign_nf = list(best_k)
        else:
            cost_nf = np.inf
            assign_nf = [0] * m

        var_sum = 0.0
        uses_fallback = False
        assign_f = []

        for pos in range(m):
            c0 = fallback_cost[pos]
            bk = best_k[pos]
            if bk != -1 and best_real[pos] < c0 - 1e-12:
                var_sum += best_real[pos]
                assign_f.append(bk)
            else:
                var_sum += c0
                assign_f.append(0)
                uses_fallback = True

        cost_f = var_sum + real_box + (b0 if uses_fallback else 0.0)

        if cost_nf <= cost_f + 1e-12:
            return cost_nf, assign_nf
        return cost_f, assign_f

    # Exact subset enumeration when the active facility set is small enough.
    if len(active) <= 15:
        best_cost = np.inf
        best_assign = [0] * m

        for bits in range(1 << len(active)):
            F = [active[i] for i in range(len(active)) if (bits >> i) & 1]
            cost, assign = eval_subset(F)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

        return best_assign

    # For larger cases, reduce the search set to the most promising facilities.
    search_active = active
    if len(search_active) > 30:
        top_set = set()
        for pos in range(m):
            cand = []
            for k in search_active:
                rc = real_cost[pos][k]
                if np.isfinite(rc):
                    cand.append((rc, k))
            cand.sort(key=lambda x: x[0])
            for _, k in cand[:10]:
                top_set.add(k)
        search_active = sorted(top_set)

    def greedy_subset(perm):
        used = set()
        assign = [0] * m

        for pos in perm:
            c0 = fallback_cost[pos]
            best_k = 0
            best_inc = c0 + (b0 if 0 not in used else 0.0)

            for k in search_active:
                rc = real_cost[pos][k]
                if not np.isfinite(rc):
                    continue
                inc = rc
                if k not in used:
                    inc += bj_real[k]
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k

            assign[pos] = int(best_k)
            used.add(best_k)

        return assign, used

    def improve(start_F):
        F = set(start_F)
        cost, assign = eval_subset(F)

        while True:
            improved = False
            best_trial_cost = cost
            best_trial_F = F
            best_trial_assign = assign

            # Add one facility.
            for k in search_active:
                if k in F:
                    continue
                trial_F = F | {k}
                c, a = eval_subset(trial_F)
                if c < best_trial_cost - 1e-12:
                    best_trial_cost = c
                    best_trial_F = trial_F
                    best_trial_assign = a

            # Remove one facility.
            for k in F:
                trial_F = F - {k}
                c, a = eval_subset(trial_F)
                if c < best_trial_cost - 1e-12:
                    best_trial_cost = c
                    best_trial_F = trial_F
                    best_trial_assign = a

            # Try swaps only if no simpler move improved.
            if abs(best_trial_cost - cost) <= 1e-12:
                for k_rem in list(F):
                    for k_add in search_active:
                        if k_add in F:
                            continue
                        trial_F = (F - {k_rem}) | {k_add}
                        c, a = eval_subset(trial_F)
                        if c < best_trial_cost - 1e-12:
                            best_trial_cost = c
                            best_trial_F = trial_F
                            best_trial_assign = a

            if best_trial_cost < cost - 1e-12:
                F = best_trial_F
                cost = best_trial_cost
                assign = best_trial_assign
                improved = True
            else:
                break

        return cost, assign

    # Build initial facility subsets.
    starts = [[ ]]

    single_scores = []
    for k in search_active:
        cost, _ = eval_subset([k])
        single_scores.append((cost, k))
    single_scores.sort(key=lambda x: x[0])
    for cost, k in single_scores[:5]:
        starts.append([k])

    item_scores = []
    for pos, i in enumerate(order_items):
        c0 = fallback_cost[pos]
        best_real = np.inf
        for k in search_active:
            rc = real_cost[pos][k]
            if np.isfinite(rc) and rc < best_real:
                best_real = rc
        if not np.isfinite(best_real):
            best_real = c0
        item_scores.append((pos, c0, best_real, c0 - best_real))

    perms = [
        list(range(m)),
        list(range(m - 1, -1, -1)),
        [p for p, _, _, _ in sorted(item_scores, key=lambda x: -x[3])],
        [p for p, _, _, _ in sorted(item_scores, key=lambda x: x[2])],
    ]

    for _ in range(3):
        perm = list(range(m))
        rng.shuffle(perm)
        perms.append(perm)

    for perm in perms:
        _, used = greedy_subset(perm)
        starts.append(list(used))

    if len(search_active) <= 25:
        starts.append(search_active)

    unique_starts = {}
    for F in starts:
        key = frozenset(F)
        if key not in unique_starts:
            unique_starts[key] = F

    best_cost = np.inf
    best_assign = [0] * m
    for F in unique_starts.values():
        cost, assign = improve(F)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    K, I = S.shape
    order_items = list(inst.order_types[q])
    if not order_items:
        return {}

    loaded = _load_artifact_maps(artifact, K, I)

    if loaded is None:
        pref = None
        cap = 0.0
        future = 0
        row_for_k = np.full(K, -1, dtype=np.int64)
        col_for_i = np.full(I, -1, dtype=np.int64)
    else:
        pref, cap, rate_horizon, row_for_k, col_for_i = loaded
        future = _compute_future(t, T, rate_horizon)

    pen = _compute_penalty_matrix(order_items, S, pref, cap, future, row_for_k, col_for_i)

    assignment = _choose_assignment(order_items, S, inst.c, inst.b, j, pen, rng)

    return {int(item): int(k) for item, k in zip(order_items, assignment)}