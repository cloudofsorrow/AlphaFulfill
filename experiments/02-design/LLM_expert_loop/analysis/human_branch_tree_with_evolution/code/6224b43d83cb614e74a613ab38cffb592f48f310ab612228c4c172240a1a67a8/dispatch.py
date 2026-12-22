# DISPATCH_STRATEGY: Decode the artifact preferred_rate into per-unit scarcity penalties using the fixed
# local_cap formula: local_cap*(1 - S/(rate*future)). Add those penalties to real-facility variable costs.
# Then solve the current order-level facility-location problem minimizing adjusted item costs plus per-order
# facility box fees. If the estimated exact workload is small, solve exactly by enumerating used-facility
# subsets (especially fast when K is small) or by item-subset DP (especially fast when the order is small).
# Otherwise use a bounded multi-start local-search heuristic. The artifact is the primary signal because its
# penalties determine real-facility adjusted costs.
import numpy as np


def _load_penalties(inst, S, artifact, t, T, items):
    """Return a dict {(facility, item): penalty} decoded from the fixed artifact."""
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
        S_arr = np.asarray(S, dtype=np.float64)
    except (TypeError, ValueError):
        return {}, False

    K, I = S_arr.shape
    if pr.shape != (K, I) or not np.all(np.isfinite(pr)):
        return {}, False
    if np.any(pr < 0.0):
        return {}, False

    # Map schema identifiers; the fixed presolve uses identity arrays, but validate anyway.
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
    if rh_raw is not None:
        try:
            rh = int(rh_raw)
        except (TypeError, ValueError):
            return {}, False
        if rh != expected_rh:
            return {}, False

    future = max(0, int(T) - int(t) - 1)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    # Vectorised local opportunity-cost cap for real facilities.
    if K > 1:
        gap = c[0] - c[1:] + np.maximum(0.0, b[0:1, :] - b[1:, :])[:, None, :]
        local_cap = np.max(gap, axis=2)  # shape (K-1, I)
        local_cap = np.maximum(local_cap, 1e-6)
    else:
        local_cap = np.zeros((0, I), dtype=np.float64)

    penalty = {}
    for item in items:
        col = item_map[item]
        for k in range(1, K):
            row = facility_map[k]
            target = pr[row, col] * future
            if target <= 1e-12:
                p = 0.0
            else:
                cap = float(local_cap[k - 1, item])
                p = cap * max(0.0, 1.0 - S_arr[k, item] / target)
            penalty[(k, item)] = float(min(cap, max(0.0, p)))

    return penalty, True


def _build_costs(inst, S, j, items, penalty):
    """Build adjusted per-item costs and facility box fees for the current order."""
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


def _solve_exact_facility_subset(items, v0, v_real, box):
    """Exact order-level solution by enumerating used-facility subsets."""
    m = len(items)
    K = len(box)
    N = 1 << K
    INF = 1e100

    item_costs = []
    for p in range(m):
        row = [INF] * K
        row[0] = v0[p]
        for k, val in v_real[p].items():
            row[k] = val
        item_costs.append(row)

    box_sum = [0.0] * N
    for mask in range(1, N):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    total_cost = [0.0] * N
    for p in range(m):
        row = item_costs[p]
        item_best = [INF] * N
        item_best[0] = INF
        for mask in range(1, N):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            pb = item_best[prev]
            rk = row[k]
            item_best[mask] = rk if rk < pb else pb
        for mask in range(1, N):
            total_cost[mask] += item_best[mask]

    best_mask = 1
    best_cost = INF
    for mask in range(1, N):
        if total_cost[mask] >= INF * 0.5:
            continue
        cost = total_cost[mask] + box_sum[mask]
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_mask = mask

    assignment = {}
    for p, item in enumerate(items):
        best_k = 0
        best_c = INF
        for k in range(K):
            if (best_mask >> k) & 1:
                ck = item_costs[p][k]
                # On a tie, prefer a real facility over fallback.
                if ck < best_c - 1e-12 or (ck <= best_c + 1e-12 and k != 0 and best_k == 0):
                    best_c = ck
                    best_k = k
        assignment[item] = best_k

    return assignment


def _solve_exact_item_dp(items, v0, v_real, box):
    """Exact facility-by-facility item-subset DP for small orders."""
    m = len(items)
    K = len(box)
    full = (1 << m) - 1
    INF = 1e100

    avail_mask = [0] * K
    for k in range(1, K):
        mask = 0
        for p in range(m):
            if k in v_real[p]:
                mask |= (1 << p)
        avail_mask[k] = mask

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [{} for _ in range(K)]

    for k in range(1, K):
        new_dp = dp[:]
        choice = {}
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
                        choice[new_mask] = (mask, sub)

                    sub = (sub - 1) & ok

        dp = new_dp
        choices[k] = choice

    best_cost = INF
    best_mask = full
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


def _solve_greedy_fallback(items, v0, v_real, box):
    """Bounded multi-start local search for large order sizes."""
    m = len(items)
    K = len(box)

    def var_cost(p, k):
        return v0[p] if k == 0 else v_real[p][k]

    def total_cost(assign):
        used = set(assign)
        cost = sum(box[k] for k in used)
        for p, k in enumerate(assign):
            cost += var_cost(p, k)
        return cost

    def improve(assign):
        counts = {}
        for k in assign:
            counts[k] = counts.get(k, 0) + 1

        improved = True
        passes = 0
        while improved and passes < 8:
            improved = False
            passes += 1

            # Single-item improving moves.
            for p in range(m):
                old = assign[p]
                candidates = {0}
                candidates.update(v_real[p].keys())

                for new in candidates:
                    if new == old:
                        continue

                    delta = var_cost(p, new) - var_cost(p, old)
                    if counts.get(old, 0) == 1:
                        delta -= box[old]
                    if counts.get(new, 0) == 0:
                        delta += box[new]

                    if delta < -1e-12:
                        counts[old] -= 1
                        if counts[old] <= 0:
                            counts.pop(old, None)
                        counts[new] = counts.get(new, 0) + 1
                        assign[p] = new
                        improved = True
                        break

                if improved:
                    break

            if improved:
                continue

            # Move every item currently using one real facility together.
            used_real = [k for k, cnt in counts.items() if k != 0 and cnt > 0]
            for old_k in used_real:
                old_items = [p for p in range(m) if assign[p] == old_k]
                if not old_items:
                    continue

                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    ok = True
                    for p in old_items:
                        if new_k != 0 and new_k not in v_real[p]:
                            ok = False
                            break
                    if not ok:
                        continue

                    delta = 0.0
                    for p in old_items:
                        delta += var_cost(p, new_k) - var_cost(p, old_k)

                    delta -= box[old_k]
                    if counts.get(new_k, 0) == 0:
                        delta += box[new_k]

                    if delta < -1e-12:
                        for p in old_items:
                            assign[p] = new_k
                        counts[old_k] -= len(old_items)
                        if counts[old_k] <= 0:
                            counts.pop(old_k, None)
                        counts[new_k] = counts.get(new_k, 0) + len(old_items)
                        improved = True
                        break

                if improved:
                    break

        return assign

    best_assign = [0] * m
    best_cost = total_cost(best_assign)

    candidates = [best_assign[:]]

    for k in range(1, K):
        # Candidate: all items to k if k stocks every item.
        all_assign = [0] * m
        all_ok = True
        for p in range(m):
            if k in v_real[p]:
                all_assign[p] = k
            else:
                all_ok = False
        if all_ok:
            candidates.append(all_assign)

        # Candidate: assign to k any item that is individually cheaper than fallback.
        cheap_assign = [0] * m
        for p in range(m):
            if k in v_real[p] and var_cost(p, k) < var_cost(p, 0) - 1e-12:
                cheap_assign[p] = k
        candidates.append(cheap_assign)

    # Candidate: each item to its individually cheapest available facility, ignoring box.
    ind_assign = [0] * m
    for p in range(m):
        best_k = 0
        best_c = var_cost(p, 0)
        for k in v_real[p]:
            ck = var_cost(p, k)
            if ck < best_c - 1e-12:
                best_c = ck
                best_k = k
        ind_assign[p] = best_k
    candidates.append(ind_assign)

    for cand in candidates:
        assign = improve(cand[:])
        cost = total_cost(assign)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign[:]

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
    m = len(items)

    # Choose the cheapest exact method when its estimated workload is bounded.
    MAX_EXACT_OPS = 2_000_000

    item_ops = K * (3 ** m) if m <= 12 else None
    facility_ops = (1 << K) * m

    if facility_ops <= MAX_EXACT_OPS and (item_ops is None or facility_ops <= item_ops):
        return _solve_exact_facility_subset(items, v0, v_real, box)

    if item_ops is not None and item_ops <= MAX_EXACT_OPS:
        return _solve_exact_item_dp(items, v0, v_real, box)

    if facility_ops <= MAX_EXACT_OPS:
        return _solve_exact_facility_subset(items, v0, v_real, box)

    return _solve_greedy_fallback(items, v0, v_real, box)