# DISPATCH_STRATEGY: The artifact's preferred_rate is decoded into per-unit scarcity
# penalties using the fixed presolve formula:
#   local_cap = max_j(c[0,i,j] - c[k,i,j] + max(0, b[0,j]-b[k,j]))
#   future = max(0, T - t - 1)
#   penalty = local_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# Penalties are added to real-facility variable costs. Dispatch then makes an
# order-level decision by minimizing adjusted variable costs plus per-facility box
# fees. For bounded real-facility counts we enumerate all facility subsets exactly;
# otherwise we use a multi-start local search over facility assignments.

import numpy as np


def _load_penalties(inst, S, artifact, t, T, items):
    """Decode the fixed LP-shadow-rate artifact into a penalty dict.

    Returns (penalty, valid).  If the artifact is missing or inconsistent,
    return an empty dict and valid=False so dispatch can fall back to a
    zero-penalty order-level solver.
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

    # Respect explicit schema ids when present.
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

    # Consume the stored rate_horizon field and match the fixed convention.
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
    """Build per-item fallback costs, available real costs, and box fees."""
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


def _solve_exact_subset(items, v0, v_real, box):
    """Exact order-level assignment by enumerating facility subsets.

    Once a set of real facilities is chosen, item assignments are independent,
    so the optimal assignment for that set is obtained by sending each item to
    its cheapest available facility in the set.  Fallback is considered as an
    optional additional facility.  This is exact for the current adjusted cost.
    """
    m = len(items)
    K = len(box)
    R = K - 1

    if R == 0:
        return {items[p]: 0 for p in range(m)}

    # Candidate real options for each item: (bit, adjusted_cost, facility)
    real_options = []
    for p in range(m):
        real_options.append(
            [(1 << (k - 1), float(cv), int(k)) for k, cv in v_real[p].items()]
        )

    best_cost = sum(v0) + box[0]
    best_assign = [0] * m

    for mask in range(1, 1 << R):
        # -------- scenario 1: fallback not used --------
        cost_no = 0.0
        assign_no = [0] * m
        feasible = True

        for p in range(m):
            best_c = 1e100
            best_k = -1
            for bit, cv, k in real_options[p]:
                if (mask & bit) and cv < best_c:
                    best_c = cv
                    best_k = k

            if best_k < 0:
                feasible = False
                break

            cost_no += best_c
            assign_no[p] = best_k

        if feasible:
            used = set(assign_no)
            total_no = cost_no + sum(box[k] for k in used)
            if total_no < best_cost - 1e-12:
                best_cost = total_no
                best_assign = assign_no

        # -------- scenario 2: fallback is allowed --------
        cost_fb = 0.0
        assign_fb = [0] * m

        for p in range(m):
            best_c = v0[p]
            best_k = 0

            for bit, cv, k in real_options[p]:
                if (mask & bit) and cv < best_c:
                    best_c = cv
                    best_k = k

            cost_fb += best_c
            assign_fb[p] = best_k

        used = set(assign_fb)
        total_fb = cost_fb + sum(box[k] for k in used)
        if total_fb < best_cost - 1e-12:
            best_cost = total_fb
            best_assign = assign_fb

    return {items[p]: best_assign[p] for p in range(m)}


def _solve_greedy(items, v0, v_real, box):
    """Multi-start local search for large facility sets.

    Starts from fallback-only, each single real facility, and a greedy
    per-item cheapest start.  Then applies single-item moves and
    all-items-from-one-facility moves until no improving move is found.
    """
    m = len(items)
    K = len(box)

    def var_cost(p, k):
        if k == 0:
            return v0[p]
        return v_real[p][k]

    def total_cost(assign):
        used = set(assign)
        cost = 0.0
        for p, k in enumerate(assign):
            cost += var_cost(p, k)
        for k in used:
            cost += box[k]
        return cost

    starts = [[0] * m]

    for k in range(1, K):
        ok = True
        for p in range(m):
            if k not in v_real[p]:
                ok = False
                break
        if ok:
            starts.append([k] * m)

    greedy = []
    for p in range(m):
        best_k = 0
        best_c = v0[p]
        for k, cv in v_real[p].items():
            if cv < best_c - 1e-12:
                best_c = cv
                best_k = k
        greedy.append(best_k)
    starts.append(greedy)

    best_assign = None
    best_cost = 1e100

    for start in starts:
        assign = start[:]
        cost = total_cost(assign)

        for _ in range(8):
            improved = False

            # Single-item improving moves.
            for p in range(m):
                old = assign[p]
                candidates = [0] + list(v_real[p].keys())

                for new in candidates:
                    if new == old:
                        continue

                    new_assign = assign[:]
                    new_assign[p] = new
                    new_cost = total_cost(new_assign)

                    if new_cost < cost - 1e-12:
                        assign = new_assign
                        cost = new_cost
                        improved = True
                        break

                if improved:
                    break

            if improved:
                continue

            # Move every item currently assigned to one facility to the same
            # new facility.  This captures savings that require eliminating a
            # facility's box fee entirely.
            used = set(assign)
            for old_k in sorted(used):
                old_items = [p for p in range(m) if assign[p] == old_k]
                if not old_items:
                    continue

                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    if new_k != 0:
                        ok = True
                        for p in old_items:
                            if new_k not in v_real[p]:
                                ok = False
                                break
                        if not ok:
                            continue

                    new_assign = assign[:]
                    for p in old_items:
                        new_assign[p] = new_k

                    new_cost = total_cost(new_assign)
                    if new_cost < cost - 1e-12:
                        assign = new_assign
                        cost = new_cost
                        improved = True
                        break

                if improved:
                    break

            if not improved:
                break

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return {items[p]: best_assign[p] for p in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    penalty, valid = _load_penalties(inst, S, artifact, t, T, items)
    if not valid:
        penalty = {}

    v0, v_real, box = _build_costs(inst, S, j, items, penalty)

    R = len(box) - 1
    if (1 << R) <= 65536:
        return _solve_exact_subset(items, v0, v_real, box)
    else:
        return _solve_greedy(items, v0, v_real, box)