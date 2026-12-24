# DISPATCH_STRATEGY:
# Use the fixed presolve artifact's preferred_rate and shadow_cap to compute an
# opportunity-cost penalty for the current order's items. Future periods are
# decoded consistently with the stored rate_horizon:
#   future = max(0, min(rate_horizon - t, T - t - 1))
# For real facility/item pairs with positive stock, the penalty is:
#   shadow_cap * max(0, 1 - S[k, i] / (preferred_rate[k, i] * future))
# The allocation then minimizes true order cost:
#   sum_i c[k, i, j] + sum_{used facilities k} b[k, j]
# (fallback pays c[0,i,j] and b[0,j] if used) plus the real-side penalties.
# For small orders we solve the fixed-charge facility assignment exactly by DP
# over item subsets. For medium active-facility cases we enumerate used-facility
# subsets exactly. For large active-facility cases we use greedy construction
# plus single-item-move local search, with box fees charged only for facilities
# that actually ship at least one item.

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

    INF = 1e100

    fallback_cost = [float(c[0, i, j]) for i in order_items]
    real_cost = [[INF] * K for _ in range(m)]
    active_set = set()

    for pos, i in enumerate(order_items):
        fallback_cost[pos] = float(c[0, i, j])
        for k in range(1, K):
            if S[k, i] > 1e-12:
                rc = float(c[k, i, j]) + float(pen[k, pos])
                real_cost[pos][k] = rc
                active_set.add(k)

    active = sorted(active_set)
    b0 = float(b[0, j])
    bj_real = [float(b[k, j]) for k in range(K)]

    def solve_dp_exact():
        fac_list = []
        fac_list.append((0, b0, fallback_cost))

        for k in active:
            var = [real_cost[pos][k] for pos in range(m)]
            if any(v < INF / 2 for v in var):
                fac_list.append((k, bj_real[k], var))

        N = 1 << m
        full = N - 1
        dp = [INF] * N
        dp[0] = 0.0
        parent = [(-1, -1, 0)] * N

        for fidx, (fac, bfac, var) in enumerate(fac_list):
            sub_cost = [INF] * N
            sub_cost[0] = 0.0
            for sub in range(1, N):
                lsb = sub & -sub
                pos = lsb.bit_length() - 1
                prev = sub ^ lsb
                if sub_cost[prev] >= INF / 2 or var[pos] >= INF / 2:
                    sub_cost[sub] = INF
                else:
                    sub_cost[sub] = sub_cost[prev] + var[pos]

            old_dp = dp
            new_dp = dp[:]
            for mask in range(N):
                base = old_dp[mask]
                if base >= INF / 2:
                    continue
                remaining = full ^ mask
                sub = remaining
                while sub:
                    sc = sub_cost[sub]
                    if sc < INF / 2:
                        nm = mask | sub
                        cand = base + bfac + sc
                        if cand < new_dp[nm] - 1e-12:
                            new_dp[nm] = cand
                            parent[nm] = (mask, fidx, sub)
                    sub = (sub - 1) & remaining
            dp = new_dp

        if dp[full] >= INF / 2:
            return None

        assign = [0] * m
        mask = full
        while mask:
            prev, fidx, sub = parent[mask]
            fac, _, _ = fac_list[fidx]
            s = sub
            while s:
                lsb = s & -s
                pos = lsb.bit_length() - 1
                assign[pos] = int(fac)
                s ^= lsb
            mask = prev
        return assign

    # Exact fixed-charge DP for small orders. It captures per-order box fees
    # exactly and is bounded by O(num_active * 3^m).
    if m <= 11 and len(active) <= 30:
        dp_assign = solve_dp_exact()
        if dp_assign is not None:
            return dp_assign

    def compute_cost(assign):
        used = set(assign)
        total = 0.0
        for pos, k in enumerate(assign):
            if k == 0:
                total += fallback_cost[pos]
            else:
                total += real_cost[pos][k]
        for k in used:
            if k == 0:
                total += b0
            else:
                total += bj_real[k]
        return total

    def greedy(perm, allowed):
        used = set()
        assign = [0] * m
        for pos in perm:
            c0 = fallback_cost[pos]
            best_k = 0
            best_inc = c0 + (b0 if 0 not in used else 0.0)

            for k in allowed:
                rc = real_cost[pos][k]
                if rc < INF / 2:
                    inc = rc + (bj_real[k] if k not in used else 0.0)
                    if inc < best_inc - 1e-12:
                        best_inc = inc
                        best_k = k

            assign[pos] = int(best_k)
            used.add(best_k)
        return assign

    # Enumerate all used-real-facility subsets when that is still cheap.
    if len(active) <= 15:
        L = len(active)
        best_cost = INF
        best_assign = [0] * m

        for bits in range(1 << L):
            U = [active[i] for i in range(L) if (bits >> i) & 1]
            real_box = sum(bj_real[k] for k in U)

            # Option 1: no fallback, every item must be assigned to a real facility in U.
            var_sum = 0.0
            assign_nf = [0] * m
            possible = True
            for pos in range(m):
                best_k = -1
                best_rc = INF
                for k in U:
                    rc = real_cost[pos][k]
                    if rc < best_rc - 1e-12:
                        best_rc = rc
                        best_k = k
                if best_k == -1:
                    possible = False
                    break
                var_sum += best_rc
                assign_nf[pos] = best_k

            if possible:
                cost_nf = var_sum + real_box
                if cost_nf < best_cost - 1e-12:
                    best_cost = cost_nf
                    best_assign = assign_nf

            # Option 2: fallback may be used; pay b0 if at least one item uses it.
            var_sum = 0.0
            assign_f = [0] * m
            uses_fallback = False
            for pos in range(m):
                best_k = -1
                best_rc = fallback_cost[pos]
                for k in U:
                    rc = real_cost[pos][k]
                    if rc < best_rc - 1e-12:
                        best_rc = rc
                        best_k = k
                if best_k != -1:
                    var_sum += best_rc
                    assign_f[pos] = best_k
                else:
                    var_sum += fallback_cost[pos]
                    uses_fallback = True

            cost_f = var_sum + real_box + (b0 if uses_fallback else 0.0)
            if cost_f < best_cost - 1e-12:
                best_cost = cost_f
                best_assign = assign_f

        return best_assign

    # Large active set: build a focused candidate set, greedily heap several
    # good starts, then improve with exact single-item-move local search.
    search_active = active
    if len(search_active) > 30:
        top = set()
        for pos in range(m):
            cand = []
            for k in search_active:
                rc = real_cost[pos][k]
                if rc < INF / 2:
                    cand.append((rc, k))
            cand.sort(key=lambda x: x[0])
            for _, k in cand[:8]:
                top.add(k)
        search_active = sorted(top)

    def local_search(assign, allowed):
        candidates = [0] + list(allowed)
        current = list(assign)
        cur_cost = compute_cost(current)

        improved = True
        while improved:
            improved = False
            for pos in range(m):
                old = current[pos]
                best_move_cost = cur_cost
                best_k = old

                for k in candidates:
                    if k == old:
                        continue
                    if k != 0 and real_cost[pos][k] >= INF / 2:
                        continue

                    nxt = current.copy()
                    nxt[pos] = k
                    c2 = compute_cost(nxt)

                    if c2 < best_move_cost - 1e-12:
                        best_move_cost = c2
                        best_k = k

                if best_k != old:
                    current[pos] = best_k
                    cur_cost = best_move_cost
                    improved = True

        return current, cur_cost

    perms = [list(range(m)), list(range(m - 1, -1, -1))]

    stats = []
    for pos in range(m):
        c0 = fallback_cost[pos]
        best_real = min((real_cost[pos][k] for k in search_active), default=INF)
        if best_real >= INF / 2:
            best_real = c0
        stats.append((pos, c0, best_real, c0 - best_real))

    perms.append([p for p, _, _, _ in sorted(stats, key=lambda x: -x[3])])
    perms.append([p for p, _, _, _ in sorted(stats, key=lambda x: x[2])])

    for _ in range(2):
        perm = list(range(m))
        rng.shuffle(perm)
        perms.append(perm)

    starts = []
    seen = set()
    for perm in perms:
        assign = greedy(perm, search_active)
        key = tuple(assign)
        if key in seen:
            continue
        seen.add(key)
        starts.append((compute_cost(assign), assign))

    fb_assign = [0] * m
    starts.append((compute_cost(fb_assign), fb_assign))

    single_scores = []
    for k in search_active:
        assign = greedy(list(range(m)), [k])
        single_scores.append((compute_cost(assign), assign))
    single_scores.sort(key=lambda x: x[0])
    for cost, assign in single_scores[:3]:
        starts.append((cost, assign))

    starts.sort(key=lambda x: x[0])
    best_cost = INF
    best_assign = fb_assign

    for _, start_assign in starts[:4]:
        loc_assign, loc_cost = local_search(start_assign, search_active)
        if loc_cost < best_cost - 1e-12:
            best_cost = loc_cost
            best_assign = loc_assign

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