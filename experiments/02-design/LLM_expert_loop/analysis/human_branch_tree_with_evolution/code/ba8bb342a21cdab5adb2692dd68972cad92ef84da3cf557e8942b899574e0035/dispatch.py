# DISPATCH_STRATEGY:
# Decode the presolve Artifact into per-unit future scarcity penalties:
# penalty_k_i = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods)).
# Then choose a complete order-level assignment minimizing current variable cost +
# per-used-facility box fees + encoded future inventory penalties.
# For small orders (<=12 items) we use exact subset DP over a bounded, explicitly
# selected candidate facility set. For larger orders we use greedy facility opening
# followed by best-improvement local search. Candidate truncation is explicit and
# only affects the search space when many relevant real facilities exist.

import numpy as np

INF = 1e100


def _get_artifact_data(artifact):
    """Return the artifact data dict if present and well-formed."""
    if artifact is None:
        return None

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    return data


def _compute_penalties(S, preferred_rate, shadow_cap, rate_horizon, t, T):
    """Compute per-unit future scarcity penalties for real inventory."""
    K, I = S.shape
    pen = np.zeros((K, I), dtype=np.float64)

    if preferred_rate is None:
        return pen

    try:
        pref = np.asarray(preferred_rate, dtype=np.float64)
    except Exception:
        return pen

    if pref.shape != (K, I):
        if pref.shape == (I, K):
            pref = pref.T
        else:
            return pen

    try:
        cap = float(shadow_cap)
    except Exception:
        return pen

    if cap <= 0.0:
        return pen

    try:
        h = int(rate_horizon)
    except Exception:
        h = max(1, int(T) - 1)

    if h <= 0:
        h = max(1, int(T) - 1)

    future = max(0, min(h, int(T) - 1) - int(t))
    if future <= 0:
        return pen

    pref_real = pref[1:, :]
    S_real = np.asarray(S[1:, :], dtype=np.float64)
    target = pref_real * future

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(target > 0.0, S_real / target, np.inf)

    pen_real = np.where(
        (target > 0.0) & (S_real > 0.0) & (ratio < 1.0),
        cap * (1.0 - ratio),
        0.0,
    )
    pen[1:, :] = np.clip(pen_real, 0.0, cap)
    return pen


def _select_candidate_facilities(items, S, c, b, j, penalty, max_real=80):
    """Build a bounded list of candidate facilities for the current order.

    When many real facilities can serve parts of the order, keep the most
    promising ones based on the immediate benefit they can provide relative to
    the fallback facility, including the per-used-facility box fee.
    """
    K = S.shape[0]
    candidates = [0]

    real = [k for k in range(1, K) if any(S[k, item] > 1e-12 for item in items)]
    if not real:
        return candidates

    if len(real) <= max_real:
        return candidates + real

    b0 = float(b[0, j])
    scored = []

    for k in real:
        pos_saving = 0.0
        total_saving = 0.0
        all_available = True
        any_positive = False

        for item in items:
            if S[k, item] > 1e-12:
                eff = float(c[k, item, j]) + float(penalty[k, item])
                c0 = float(c[0, item, j])
                delta = c0 - eff
                total_saving += delta
                if delta > 0.0:
                    pos_saving += delta
                    any_positive = True
            else:
                all_available = False

        partial_benefit = pos_saving - float(b[k, j]) if any_positive else 0.0
        full_benefit = (
            total_saving + b0 - float(b[k, j]) if all_available else -INF
        )
        benefit = max(0.0, partial_benefit, full_benefit)
        n_avail = sum(1 for item in items if S[k, item] > 1e-12)
        scored.append((benefit, n_avail, k))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    candidates += [k for _, _, k in scored[:max_real]]
    return candidates


def _assignment_cost(assign, items, S, c, b, j, penalty):
    """Exact cost of a complete assignment under c, b, and future penalties."""
    used = set()
    total = 0.0

    for item in items:
        k = assign.get(item)
        if k is None or k < 0 or k >= S.shape[0]:
            return INF

        if k > 0 and S[k, item] <= 1e-12:
            return INF

        total += float(c[k, item, j])
        if k > 0:
            total += float(penalty[k, item])
        used.add(k)

    for k in used:
        total += float(b[k, j])

    return total


def _solve_order_assignment(items, S, c, b, j, penalty):
    """Choose a complete order-level assignment.

    For at most 12 items, a subset-DP over the candidate facilities is exact
    over the selected candidate set. For larger orders, a greedy facility
    opening seed is refined with best-improvement local search.
    """
    n = len(items)
    full_mask = (1 << n) - 1
    candidates = _select_candidate_facilities(items, S, c, b, j, penalty)
    L = len(candidates)

    # effective per-item costs; box fees are added separately per used facility
    e = np.full((L, n), INF, dtype=np.float64)
    for kk, k in enumerate(candidates):
        for idx, item in enumerate(items):
            if k == 0:
                e[kk, idx] = float(c[k, item, j])
            elif S[k, item] > 1e-12:
                e[kk, idx] = float(c[k, item, j]) + float(penalty[k, item])

    # Exact subset DP for small orders.
    if n <= 12:
        single_cost = np.full(1 << n, INF, dtype=np.float64)
        single_fac = np.zeros(1 << n, dtype=np.int32)
        fac_cost = np.empty(1 << n, dtype=np.float64)

        for kk, k in enumerate(candidates):
            box = float(b[k, j])
            fac_cost.fill(INF)
            fac_cost[0] = box

            for mask in range(1, 1 << n):
                lsb = mask & -mask
                idx = lsb.bit_length() - 1
                prev = mask ^ lsb

                if fac_cost[prev] < INF and e[kk, idx] < INF:
                    val = fac_cost[prev] + e[kk, idx]
                else:
                    val = INF

                fac_cost[mask] = val
                if val < single_cost[mask]:
                    single_cost[mask] = val
                    single_fac[mask] = kk

        dp = np.full(1 << n, INF, dtype=np.float64)
        parent = np.zeros(1 << n, dtype=np.int32)
        dp[0] = 0.0

        for mask in range(1, 1 << n):
            sub = mask
            best = INF
            best_sub = 0

            while sub:
                if single_cost[sub] < INF:
                    val = dp[mask ^ sub] + single_cost[sub]
                    if val < best:
                        best = val
                        best_sub = sub
                sub = (sub - 1) & mask

            dp[mask] = best
            parent[mask] = best_sub

        assign = {}
        mask = full_mask
        safety = 0

        while mask:
            block = int(parent[mask])
            if block == 0 or safety > n + 1:
                for idx in range(n):
                    if mask & (1 << idx):
                        assign[items[idx]] = 0
                break

            kk = int(single_fac[block])
            k = int(candidates[kk])
            for idx in range(n):
                if block & (1 << idx):
                    assign[items[idx]] = k

            mask ^= block
            safety += 1

        return assign

    # Larger-order heuristic.
    def cost(a):
        return _assignment_cost(a, items, S, c, b, j, penalty)

    def assign_cheapest(open_list):
        a = {}
        for item in items:
            best_k = 0
            best_val = float(c[0, item, j])
            for k in open_list:
                if k > 0 and S[k, item] > 1e-12:
                    val = float(c[k, item, j]) + float(penalty[k, item])
                    if val < best_val - 1e-12:
                        best_k = k
                        best_val = val
            a[item] = best_k
        return a

    # Seeds: fallback only, each single real facility, and greedy facility opening.
    seeds = []
    seeds.append({item: 0 for item in items})

    for k in candidates:
        if k == 0:
            continue
        a = {}
        for item in items:
            a[item] = k if S[k, item] > 1e-12 else 0
        seeds.append(a)

    open_list = [0]
    a_greedy = assign_cheapest(open_list)
    best_open_cost = cost(a_greedy)

    while True:
        best_k = None
        best_a = None
        best_add_cost = best_open_cost

        for k in candidates:
            if k in open_list:
                continue
            new_open = open_list + [k]
            new_a = assign_cheapest(new_open)
            new_cost = cost(new_a)
            if new_cost < best_add_cost - 1e-12:
                best_add_cost = new_cost
                best_k = k
                best_a = new_a

        if best_k is None:
            break

        open_list.append(best_k)
        a_greedy = best_a
        best_open_cost = best_add_cost

    while True:
        drop_k = None
        for k in open_list:
            if k == 0:
                continue
            new_open = [x for x in open_list if x != k]
            new_a = assign_cheapest(new_open)
            new_cost = cost(new_a)
            if new_cost < best_open_cost - 1e-12:
                best_open_cost = new_cost
                a_greedy = new_a
                open_list = new_open
                drop_k = k
                break

        if drop_k is None:
            break

    seeds.append(a_greedy)

    def improve(a):
        a = a.copy()
        best_cost = cost(a)
        loops = 0

        while loops < 12:
            loops += 1
            improved = False

            # Best single-item move.
            best_a = a
            best_c = best_cost
            for item in items:
                old = a[item]
                for k in candidates:
                    if k == old:
                        continue
                    if k > 0 and S[k, item] <= 1e-12:
                        continue

                    new_a = a.copy()
                    new_a[item] = k
                    new_c = cost(new_a)
                    if new_c < best_c - 1e-12:
                        best_c = new_c
                        best_a = new_a

            if best_c < best_cost - 1e-12:
                a = best_a
                best_cost = best_c
                improved = True
                continue

            # Best whole-facility block move.
            used_facs = set(a.values())
            best_a = a
            best_c = best_cost
            for old_k in used_facs:
                old_items = [it for it, kk in a.items() if kk == old_k]
                for new_k in candidates:
                    if new_k == old_k:
                        continue
                    if new_k > 0 and any(S[new_k, it] <= 1e-12 for it in old_items):
                        continue

                    new_a = a.copy()
                    for it in old_items:
                        new_a[it] = new_k

                    new_c = cost(new_a)
                    if new_c < best_c - 1e-12:
                        best_c = new_c
                        best_a = new_a

            if best_c < best_cost - 1e-12:
                a = best_a
                best_cost = best_c
                improved = True
                continue

            # Pair swaps / moves to a common facility for moderate sizes.
            if n <= 20:
                best_a = a
                best_c = best_cost
                for idx1 in range(n):
                    for idx2 in range(idx1 + 1, n):
                        item1 = items[idx1]
                        item2 = items[idx2]
                        k1 = a[item1]
                        k2 = a[item2]
                        if k1 == k2:
                            continue

                        # Swap the two items' facilities.
                        if (k1 == 0 or S[k1, item2] > 1e-12) and (
                            k2 == 0 or S[k2, item1] > 1e-12
                        ):
                            new_a = a.copy()
                            new_a[item1] = k2
                            new_a[item2] = k1
                            new_c = cost(new_a)
                            if new_c < best_c - 1e-12:
                                best_c = new_c
                                best_a = new_a

                        # Move both items to a common facility.
                        for k in candidates:
                            if k == k1 and k == k2:
                                continue
                            if k > 0 and (
                                S[k, item1] <= 1e-12 or S[k, item2] <= 1e-12
                            ):
                                continue

                            new_a = a.copy()
                            new_a[item1] = k
                            new_a[item2] = k
                            new_c = cost(new_a)
                            if new_c < best_c - 1e-12:
                                best_c = new_c
                                best_a = new_a

                if best_c < best_cost - 1e-12:
                    a = best_a
                    best_cost = best_c
                    improved = True
                    continue

            if not improved:
                break

        return a

    seed_costs = [(cost(a), a) for a in seeds]
    seed_costs.sort(key=lambda x: x[0])
    best_assign = seed_costs[0][1]
    best_cost = seed_costs[0][0]

    for _, seed in seed_costs[:6]:
        improved = improve(seed)
        improved_cost = cost(improved)
        if improved_cost < best_cost - 1e-12:
            best_assign = improved
            best_cost = improved_cost

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    data = _get_artifact_data(artifact)
    if data is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        preferred_rate = data.get("preferred_rate")
        shadow_cap = data.get("shadow_cap", 0.0)
        rate_horizon = data.get("rate_horizon", max(1, int(T) - 1))
        penalty = _compute_penalties(
            S_arr, preferred_rate, shadow_cap, rate_horizon, t, T
        )

    allocation = _solve_order_assignment(
        items, S_arr, inst.c, inst.b, j, penalty
    )

    complete = {}
    for item in items:
        k = allocation.get(item, 0)
        if k < 0 or k >= K:
            k = 0
        complete[int(item)] = int(k)

    return complete