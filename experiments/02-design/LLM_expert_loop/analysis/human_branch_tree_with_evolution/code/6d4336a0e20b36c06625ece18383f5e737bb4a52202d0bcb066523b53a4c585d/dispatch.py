# DISPATCH_STRATEGY: Artifact preferred_rate rows for real facilities are converted to
# per-unit scarcity penalties using the fixed decode formula
# local_cap*(1 - S/(rate*future)). Those penalties are added to real-facility variable
# costs for the current order, so scarce facility-item pairs look expensive. The dispatch
# then makes an order-level decision minimizing adjusted item costs plus per-facility box
# fees. Small orders use exact subset DP; larger orders use a bounded local-search
# facility-assignment heuristic. If the artifact is missing/corrupt, the same solver runs
# with zero penalties as an explicit fallback.

import numpy as np


def _load_penalties(inst, S, artifact, t, T, items):
    """Decode the fixed LP-shadow-rate artifact into per-unit penalty dict.

    Returns (penalty, valid). If artifact is missing or inconsistent, returns
    an empty dict and valid=False. The dispatch then uses the same order-level
    solver with no penalties.
    """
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

    # Validate/map schema identifiers.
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

    # Every current item and every real facility must be present in the id maps.
    for item in items:
        if item not in item_map:
            return {}, False
    for k in range(K):
        if k not in facility_map:
            return {}, False

    # Consume the stored rate_horizon field and verify it matches the fixed
    # convention used by presolve.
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


def _solve_exact(items, v0, v_real, box):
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

    # Items still unassigned to real facilities use fallback.
    rem = best_mask
    while rem:
        lsb = rem & -rem
        p = lsb.bit_length() - 1
        assignment[p] = 0
        rem ^= lsb

    # Reconstruct real assignments backward through facilities.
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


def _solve_greedy(items, v0, v_real, box):
    """Bounded local-search assignment for larger orders."""
    m = len(items)
    K = len(box)

    assign = [0] * m
    counts = {0: m}

    def var_cost(p, k):
        if k == 0:
            return v0[p]
        return v_real[p][k]

    # Local search with single-item moves and all-items-from-one-facility moves.
    for _ in range(5):
        improved = False

        # Single-item improving moves.
        for p in range(m):
            old = assign[p]
            candidates = [0] + list(v_real[p].keys())

            for new in candidates:
                if new == old:
                    continue

                delta = var_cost(p, new) - var_cost(p, old)

                # Remove box if old facility becomes empty.
                if old == 0:
                    if counts.get(0, 0) == 1:
                        delta -= box[0]
                else:
                    if counts.get(old, 0) == 1:
                        delta -= box[old]

                # Add box if new facility was empty.
                if new == 0:
                    if counts.get(0, 0) == 0:
                        delta += box[0]
                else:
                    if counts.get(new, 0) == 0:
                        delta += box[new]

                if delta < -1e-12:
                    counts[old] = counts.get(old, 0) - 1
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

        # Try moving every item currently assigned to one real facility to the
        # same new facility. This captures savings that require eliminating a
        # facility's box fee entirely.
        used_real = sorted([k for k, cnt in counts.items() if k != 0 and cnt > 0])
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
                    old_var = v_real[p][old_k]
                    new_var = v0[p] if new_k == 0 else v_real[p][new_k]
                    delta += new_var - old_var

                # All items move away from old_k, so its box fee disappears.
                delta -= box[old_k]

                if new_k == 0:
                    if counts.get(0, 0) == 0:
                        delta += box[0]
                else:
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

        if not improved:
            break

    return {items[p]: assign[p] for p in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    penalty, valid = _load_penalties(inst, S, artifact, t, T, items)
    if not valid:
        penalty = {}

    v0, v_real, box = _build_costs(inst, S, j, items, penalty)

    m = len(items)
    K = len(box)

    # Exact DP is very strong for small order sizes. Use it only when bounded.
    if m <= 12 and K * (3 ** m) <= 5_000_000:
        return _solve_exact(items, v0, v_real, box)
    else:
        return _solve_greedy(items, v0, v_real, box)