# DISPATCH_STRATEGY: Artifact preferred_rate rows for real facilities are converted to
# per-unit scarcity penalties using the fixed decode formula
# local_cap*(1 - S/(rate*future)). Those penalties are added to real-facility variable
# costs for the current order. The order-level assignment is then solved exactly when
# bounded: either by facility-subset DP for small K, or by item-subset DP for small
# order size. For larger problems a facility-set local-search heuristic is used.
# The true Artifact drives which real items are scarce and therefore expensive.

import numpy as np


def _load_penalties(inst, S, artifact, t, T, items):
    """Decode the fixed LP-shadow-rate artifact into per-unit penalty dict."""
    if artifact is None:
        return {}, False

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return {}, False

    pr_raw = data.get("preferred_rate")
    if pr_raw is None:
        return {}, False

    try:
        pr = np.asarray(pr_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return {}, False

    try:
        S_arr = np.asarray(S, dtype=np.float64)
    except (TypeError, ValueError):
        return {}, False

    K, I = S_arr.shape
    if pr.shape != (K, I) or not np.all(np.isfinite(pr)):
        return {}, False
    if np.any(pr < 0.0):
        return {}, False

    # Validate/map optional schema identifiers.
    item_map = {}
    facility_map = {}
    try:
        item_ids = data.get("item_ids")
        if item_ids is not None:
            i_arr = np.asarray(item_ids).reshape(-1)
            if i_arr.shape[0] != I:
                return {}, False
            i_list = [int(x) for x in i_arr]
            if len(set(i_list)) != I:
                return {}, False
            item_map = {iid: idx for idx, iid in enumerate(i_list)}
        else:
            item_map = {i: i for i in range(I)}

        facility_ids = data.get("facility_ids")
        if facility_ids is not None:
            f_arr = np.asarray(facility_ids).reshape(-1)
            if f_arr.shape[0] != K:
                return {}, False
            f_list = [int(x) for x in f_arr]
            if len(set(f_list)) != K:
                return {}, False
            facility_map = {fid: idx for idx, fid in enumerate(f_list)}
        else:
            facility_map = {k: k for k in range(K)}
    except (TypeError, ValueError):
        return {}, False

    for item in items:
        if item not in item_map:
            return {}, False
    for k in range(K):
        if k not in facility_map:
            return {}, False

    rh_raw = data.get("rate_horizon")
    expected_rh = max(1, int(T) - 1)
    if rh_raw is None:
        return {}, False
    try:
        rh = int(rh_raw)
    except (TypeError, ValueError):
        return {}, False
    if rh != expected_rh:
        return {}, False

    future = max(0, int(T) - int(t) - 1)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    penalty = {}
    for item in items:
        col = item_map[item]
        for k in range(1, K):
            row = facility_map[k]

            # Fixed local opportunity-cost cap from presolve.
            gap = c[0, item, :] - c[k, item, :] + np.maximum(
                0.0, b[0, :] - b[k, :]
            )
            cap = max(1e-6, float(np.max(gap)))

            target = pr[row, col] * future
            if target <= 1e-12:
                p = 0.0
            else:
                p = cap * max(0.0, 1.0 - S_arr[k, item] / target)

            penalty[(k, item)] = float(min(cap, max(0.0, p)))

    return penalty, True


def _build_costs(inst, S, j, items, penalty):
    """Build adjusted per-item costs and facility box fees for current order."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = int(inst.n_facilities)

    v0 = [float(c[0, item, j]) for item in items]
    v_real = []

    for item in items:
        row = {}
        for k in range(1, K):
            if S[k, item] > 1e-12:
                row[k] = float(c[k, item, j]) + float(penalty.get((k, item), 0.0))
        v_real.append(row)

    box = [float(b[k, j]) for k in range(K)]
    return v0, v_real, box


def _solve_exact_item(items, v0, v_real, box):
    """Exact order-level assignment by facility-by-facility subset DP."""
    m = len(items)
    K = len(box)
    full = (1 << m) - 1

    avail_mask = [0] * K
    for k in range(1, K):
        mask = 0
        for p in range(m):
            if k in v_real[p]:
                mask |= (1 << p)
        avail_mask[k] = mask

    INF = 1e100
    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [None] * K

    for k in range(1, K):
        new_dp = dp.copy()
        choice_k = {}
        ok_full = avail_mask[k]

        if ok_full:
            for mask in range(1 << m):
                base = dp[mask]
                if base >= INF:
                    continue

                ok = ok_full & mask
                if ok == 0:
                    continue

                sub = ok
                while sub:
                    item_cost = 0.0
                    ss = sub
                    while ss:
                        lsb = ss & -ss
                        p = lsb.bit_length() - 1
                        item_cost += v_real[p][k]
                        ss ^= lsb

                    new_mask = mask ^ sub
                    val = base + box[k] + item_cost

                    if val < new_dp[new_mask] - 1e-12:
                        new_dp[new_mask] = val
                        choice_k[new_mask] = (mask, sub)

                    sub = (sub - 1) & ok

        dp = new_dp
        choices[k] = choice_k

    best_cost = INF
    best_mask = full

    # Prefer fewer fallback items on ties by scanning masks in increasing order.
    for mask in range(1 << m):
        if dp[mask] >= INF:
            continue

        cost = dp[mask]
        rem = mask
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            cost += v0[p]
            rem ^= lsb

        if mask:
            cost += box[0]

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_mask = mask

    assignment = [0] * m

    rem = best_mask
    while rem:
        lsb = rem & -rem
        p = lsb.bit_length() - 1
        assignment[p] = 0
        rem ^= lsb

    mask = best_mask
    for k in range(K - 1, 0, -1):
        choice = choices[k].get(mask)
        if choice is not None:
            prev, sub = choice
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                assignment[p] = k
                ss ^= lsb
            mask = prev

    return {items[p]: assignment[p] for p in range(m)}


def _solve_exact_facility(items, v0, v_real, box):
    """Exact DP over the set of used facilities.

    For a fixed used-facility set, assigning each item independently to the
    cheapest available used facility is optimal.  This DP processes one item
    at a time and keeps the best cost for every used-facility bitmask.
    """
    m = len(items)
    K = len(box)
    N = 1 << K
    INF = 1e100

    dp = [INF] * N
    dp[0] = 0.0
    reach = [0]
    parents = []

    for p in range(m):
        new_dp = [INF] * N
        new_reach = set()
        parent_idx = {}

        for used in reach:
            base = dp[used]

            # Real facilities first, so equal-cost ties prefer real inventory
            # over fallback.
            for k, v in v_real[p].items():
                bit = 1 << k
                add = v + (box[k] if not (used & bit) else 0.0)
                nused = used | bit
                val = base + add

                if val < new_dp[nused] - 1e-12:
                    if new_dp[nused] >= INF:
                        new_reach.add(nused)
                    new_dp[nused] = val
                    parent_idx[nused] = (used, k)

            # Fallback facility 0.
            bit0 = 1
            add = v0[p] + (box[0] if not (used & bit0) else 0.0)
            nused = used | bit0
            val = base + add

            if val < new_dp[nused] - 1e-12:
                if new_dp[nused] >= INF:
                    new_reach.add(nused)
                new_dp[nused] = val
                parent_idx[nused] = (used, 0)

        dp = new_dp
        parents.append(parent_idx)
        reach = list(new_reach)

    best_used = min(reach, key=lambda u: dp[u])
    assignment = [0] * m
    cur = best_used

    for p in reversed(range(m)):
        old_used, k = parents[p][cur]
        assignment[p] = k
        cur = old_used

    return {items[p]: assignment[p] for p in range(m)}


def _solve_facility_heuristic(items, v0, v_real, box):
    """Facility-set local search for large orders or many facilities.

    The order-level assignment problem is viewed as selecting a set of
    facilities to use; each item is then assigned to the cheapest available
    selected facility.  This captures box-fee consolidation better than
    item-by-item local search.
    """
    m = len(items)
    K = len(box)
    INF = 1e100

    available = [0]
    for k in range(1, K):
        if any(k in v_real[p] for p in range(m)):
            available.append(k)

    starts = [{0}]
    for k in available[1:]:
        starts.append({0, k})

    if K <= 20:
        starts.append(set(available))

    best_cost = INF
    best_assign = None

    for start in starts:
        F = set(start)

        def evaluate(F):
            assign = [0] * m
            used_actual = {0}
            total = 0.0

            for p in range(m):
                best_k = 0
                best_v = v0[p]

                for k in F:
                    if k == 0 or k not in v_real[p]:
                        continue
                    v = v_real[p][k]
                    if v < best_v - 1e-12:
                        best_v = v
                        best_k = k
                    elif abs(v - best_v) <= 1e-12 and best_k == 0 and k != 0:
                        # On ties prefer a real facility over fallback.
                        best_v = v
                        best_k = k

                assign[p] = best_k
                used_actual.add(best_k)

            total += sum(box[k] for k in used_actual)
            for p in range(m):
                if assign[p] == 0:
                    total += v0[p]
                else:
                    total += v_real[p][assign[p]]

            return total, assign

        cur_cost, cur_assign = evaluate(F)

        for _ in range(10):
            improved = False

            # Add a facility.
            for k in range(1, K):
                if k in F:
                    continue
                cost, assign = evaluate(F | {k})
                if cost < cur_cost - 1e-12:
                    F.add(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            # Remove a facility.
            for k in list(F):
                if k == 0:
                    continue
                cost, assign = evaluate(F - {k})
                if cost < cur_cost - 1e-12:
                    F.remove(k)
                    cur_cost = cost
                    cur_assign = assign
                    improved = True
                    break

            if improved:
                continue

            # Swap a used facility with an unused one.
            for k in list(F):
                if k == 0:
                    continue
                for l in range(1, K):
                    if l in F:
                        continue
                    cost, assign = evaluate((F - {k}) | {l})
                    if cost < cur_cost - 1e-12:
                        F = (F - {k}) | {l}
                        cur_cost = cost
                        cur_assign = assign
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        if cur_cost < best_cost - 1e-12:
            best_cost = cur_cost
            best_assign = cur_assign

    if best_assign is None:
        return {item: 0 for item in items}

    return {items[p]: best_assign[p] for p in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    penalty, valid = _load_penalties(inst, S, artifact, t, T, items)
    if not valid:
        penalty = {}

    v0, v_real, box = _build_costs(inst, S, j, items, penalty)

    K = len(box)
    if K == 1:
        return {item: 0 for item in items}

    m = len(items)
    INF = 1e100

    # Decide which exact solver, if any, is bounded enough.
    ops_item = K * (3 ** m) if m <= 14 else INF
    ops_fac = (m * K * (1 << K)) if K <= 18 else INF

    if ops_item <= 5_000_000 and ops_item <= ops_fac:
        return _solve_exact_item(items, v0, v_real, box)

    if ops_fac <= 2_500_000:
        return _solve_exact_facility(items, v0, v_real, box)

    return _solve_facility_heuristic(items, v0, v_real, box)