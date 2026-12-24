# DISPATCH_STRATEGY: Use the artifact's preferred_rate and shadow_cap to add a scarcity
# penalty to real-facility item costs. The penalty is
# shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * max(1, T-t))).
# Then solve an order-level fixed-charge assignment (box fee paid once per used facility)
# by exact subset DP for small orders or by local search for larger orders. The artifact
# is the primary signal through the penalty.

import numpy as np

INF = 1e100


def _decode_artifact(artifact, K, I, default_horizon):
    """Decode and validate the fixed presolve artifact.

    Returns:
        rates: (K, I) float array of non-negative preferred rates. Row 0 forced to 0.
        shadow: non-negative scalar shadow_cap.
        rate_horizon: positive int rate horizon from the artifact.
    """
    rates = np.zeros((K, I), dtype=np.float64)
    shadow = 0.0
    rate_horizon = max(1, int(default_horizon))

    data = artifact_data(artifact, None)
    if data is None or not isinstance(data, dict):
        return rates, shadow, rate_horizon

    raw = data.get("preferred_rate", None)
    if raw is not None:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
            mapped = False

            fac_raw = data.get("facility_ids", None)
            item_raw = data.get("item_ids", None)
            if fac_raw is not None and item_raw is not None:
                farr = np.asarray(fac_raw).reshape(-1)
                iarr = np.asarray(item_raw).reshape(-1)
                if farr.size == arr.shape[0] and iarr.size == arr.shape[1]:
                    for r in range(arr.shape[0]):
                        fid = int(farr[r]) if np.isfinite(farr[r]) else -1
                        if fid < 0 or fid >= K:
                            continue
                        for c in range(arr.shape[1]):
                            iid = int(iarr[c]) if np.isfinite(iarr[c]) else -1
                            if iid < 0 or iid >= I:
                                continue
                            val = arr[r, c]
                            if np.isfinite(val) and val >= 0.0:
                                rates[fid, iid] = float(val)
                    mapped = True

            if not mapped and arr.shape == (K, I):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                rates = np.clip(arr, 0.0, None).copy()

    sc_raw = data.get("shadow_cap", None)
    if sc_raw is not None:
        sc_arr = np.asarray(sc_raw, dtype=np.float64).reshape(-1)
        if sc_arr.size == 1 and np.isfinite(sc_arr[0]) and sc_arr[0] >= 0.0:
            shadow = float(sc_arr[0])

    rh_raw = data.get("rate_horizon", None)
    if rh_raw is not None:
        rh_arr = np.asarray(rh_raw).reshape(-1)
        if rh_arr.size == 1 and np.isfinite(rh_arr[0]) and rh_arr[0] > 0:
            rate_horizon = int(rh_arr[0])

    rates[0, :] = 0.0
    return rates, shadow, rate_horizon


def _scarcity_penalty(k, i, stock, rate, shadow, future_periods):
    """Decode the presolve rate into a real-facility scarcity penalty."""
    if k == 0 or future_periods <= 0.0 or shadow <= 1e-12 or rate <= 1e-12:
        return 0.0
    if stock <= 0.0:
        return 0.0

    target = rate * future_periods
    if target <= 1e-12:
        return 0.0

    ratio = stock / target
    if ratio >= 1.0:
        return 0.0

    return shadow * (1.0 - ratio)


def _solve_exact(items, item_cost, fixed, K):
    """Exact subset DP for small orders."""
    n = len(items)
    m = 1 << n
    full = m - 1

    dp = [INF] * m
    parent_mask = [-1] * m
    parent_k = [-1] * m
    dp[0] = 0.0

    for k in range(K):
        # Facility cost for every subset using facility k.
        fac = [INF] * m
        fac[0] = 0.0
        row = item_cost[k]

        for s in range(1, m):
            lsb = s & -s
            idx = lsb.bit_length() - 1
            prev = s ^ lsb
            if fac[prev] < INF / 2 and row[idx] < INF / 2:
                fac[s] = fac[prev] + row[idx]

        for s in range(1, m):
            if fac[s] < INF / 2:
                fac[s] += fixed[k]

        new_dp = dp[:]
        for mask in range(m):
            base = dp[mask]
            if base >= INF / 2:
                continue

            remaining = full ^ mask
            sub = remaining
            while sub:
                fc = fac[sub]
                if fc < INF / 2:
                    nm = mask | sub
                    val = base + fc
                    if val < new_dp[nm] - 1e-9:
                        new_dp[nm] = val
                        parent_mask[nm] = mask
                        parent_k[nm] = k
                sub = (sub - 1) & remaining

        dp = new_dp

    if dp[full] >= INF / 2:
        return {item: 0 for item in items}

    assignment = {}
    mask = full
    while mask:
        pm = parent_mask[mask]
        k = parent_k[mask]
        if pm < 0 or k < 0:
            s = mask
            while s:
                lsb = s & -s
                idx = lsb.bit_length() - 1
                assignment[items[idx]] = 0
                s ^= lsb
            break

        sub = mask ^ pm
        s = sub
        while s:
            lsb = s & -s
            idx = lsb.bit_length() - 1
            assignment[items[idx]] = k
            s ^= lsb
        mask = pm

    for idx, item in enumerate(items):
        if item not in assignment:
            assignment[item] = 0
    return assignment


def _solve_heuristic(items, item_cost, fixed, K, rng):
    """Order-level local search for larger orders."""
    n = len(items)

    def eval_assign(assign):
        used = [False] * K
        cost = 0.0
        for idx, item in enumerate(items):
            k = assign.get(item, 0)
            if k < 0 or k >= K:
                return INF
            c = item_cost[k][idx]
            if c >= INF / 2:
                return INF
            cost += c
            used[k] = True

        for k in range(K):
            if used[k]:
                cost += fixed[k]
        return cost

    def improve(assign):
        current = eval_assign(assign)
        improved = True
        iterations = 0

        while improved and iterations < 25:
            improved = False
            iterations += 1

            # Single-item moves.
            for idx, item in enumerate(items):
                old_k = assign[item]
                best_k = old_k
                best_cost = current

                for k in range(K):
                    if k == old_k:
                        continue
                    if item_cost[k][idx] >= INF / 2:
                        continue

                    new_assign = assign.copy()
                    new_assign[item] = k
                    val = eval_assign(new_assign)

                    if val < best_cost - 1e-9:
                        best_k = k
                        best_cost = val

                if best_k != old_k:
                    assign[item] = best_k
                    current = best_cost
                    improved = True

            if improved:
                continue

            # Move a beneficial subset from one facility to another.
            used_facs = set(assign[item] for item in items)
            for old_k in list(used_facs):
                source = [idx for idx, item in enumerate(items) if assign[item] == old_k]
                if not source:
                    continue

                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    target_used = any(assign[item] == new_k for item in items)
                    fixed_add = fixed[new_k] if not target_used else 0.0

                    best_change = 0.0
                    best_subset = None

                    # Case: move all items from old_k to new_k.
                    all_feasible = True
                    for idx in source:
                        if item_cost[new_k][idx] >= INF / 2:
                            all_feasible = False
                            break
                    if all_feasible:
                        sum_save = sum(
                            item_cost[old_k][idx] - item_cost[new_k][idx]
                            for idx in source
                        )
                        change = -sum_save + fixed_add - fixed[old_k]
                        if change < best_change - 1e-9:
                            best_change = change
                            best_subset = source[:]

                    # Case: move a positive-saving subset, but keep old_k open.
                    pos_subset = []
                    pos_save = 0.0
                    for idx in source:
                        if item_cost[new_k][idx] >= INF / 2:
                            continue
                        save = item_cost[old_k][idx] - item_cost[new_k][idx]
                        if save > 1e-12:
                            pos_subset.append(idx)
                            pos_save += save

                    if pos_subset:
                        change = -pos_save + fixed_add
                        if change < best_change - 1e-9:
                            best_change = change
                            best_subset = pos_subset[:]

                    if best_subset is not None and best_change < -1e-9:
                        new_assign = assign.copy()
                        for idx in best_subset:
                            new_assign[items[idx]] = new_k
                        val = eval_assign(new_assign)

                        if val < current - 1e-9:
                            assign = new_assign
                            current = val
                            improved = True
                            break

                if improved:
                    break

            if improved:
                continue

            # Pairwise swaps.
            for a in range(n):
                for b in range(a + 1, n):
                    ia = items[a]
                    ib = items[b]
                    ka = assign[ia]
                    kb = assign[ib]
                    if ka == kb:
                        continue
                    if item_cost[kb][a] >= INF / 2 or item_cost[ka][b] >= INF / 2:
                        continue

                    new_assign = assign.copy()
                    new_assign[ia] = kb
                    new_assign[ib] = ka
                    val = eval_assign(new_assign)

                    if val < current - 1e-9:
                        assign = new_assign
                        current = val
                        improved = True
                        break

                if improved:
                    break

        return assign, current

    candidates = []

    # Candidate: all fallback.
    a0 = {item: 0 for item in items}
    candidates.append(a0)

    # Candidate: independently cheapest adjusted item cost.
    a1 = {}
    for idx, item in enumerate(items):
        feasible = [k for k in range(K) if item_cost[k][idx] < INF / 2]
        a1[item] = min(feasible, key=lambda k: item_cost[k][idx]) if feasible else 0
    candidates.append(a1)

    best_assign = None
    best_cost = INF
    for cand in candidates:
        assign, cost = improve(cand.copy())
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_assign = assign.copy()

    if best_assign is None:
        return {item: 0 for item in items}
    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for arriving order (q, j)."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = S.shape[0]
    I = S.shape[1]

    rates, shadow, rate_horizon = _decode_artifact(artifact, K, I, int(T))
    future_periods = float(max(1, int(T) - int(t)))

    item_cost = []
    fixed = []
    for k in range(K):
        fixed.append(float(inst.b[k, j]))
        row = []

        for idx, item in enumerate(items):
            if k == 0:
                row.append(float(inst.c[0, item, j]))
            else:
                if float(S[k, item]) < 1.0:
                    row.append(INF)
                else:
                    pen = _scarcity_penalty(
                        k,
                        item,
                        float(S[k, item]),
                        float(rates[k, item]),
                        shadow,
                        future_periods,
                    )
                    row.append(float(inst.c[k, item, j]) + pen)

        item_cost.append(row)

    n = len(items)
    exact_ops = K * (3 ** n) if n <= 10 else float("inf")

    if exact_ops <= 1_500_000:
        assignment = _solve_exact(items, item_cost, fixed, K)
    else:
        assignment = _solve_heuristic(items, item_cost, fixed, K, rng)

    if assignment is None:
        assignment = {item: 0 for item in items}

    final = {}
    for item in items:
        k = int(assignment.get(item, 0))
        if k < 0 or k >= K:
            k = 0
        if k > 0 and float(S[k, item]) < 1.0:
            k = 0
        final[item] = k

    return final