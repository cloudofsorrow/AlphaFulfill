# DISPATCH_STRATEGY:
# Convert the fixed LP-shadow artifact's preferred_rate into a per-period inventory
# target for each real facility-item pair. For non-terminal periods the original
# scarcity penalty is used:
#     penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining_periods))
# At t >= T-1 all real scarcity penalties are set to zero, since no future orders
# remain. Then solve an order-level fixed-charge assignment problem. Small orders
# use exact subset DP over facilities; larger orders use a multi-start local-search
# heuristic with facility-closing moves, which consolidates boxes while respecting
# item-level feasibility and the per-order box fee.

import numpy as np

_INF = 1e100
_EXACT_MAX_ITEMS = 8


def _load_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap) or None if artifact is invalid."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    if "preferred_rate" not in data or "shadow_cap" not in data:
        return None

    cap_arr = np.asarray(data.get("shadow_cap"), dtype=np.float64).ravel()
    if cap_arr.size == 0:
        return None
    cap = float(cap_arr[0])
    if not np.isfinite(cap):
        return None
    cap = max(0.0, cap)

    rate = np.asarray(data.get("preferred_rate"), dtype=np.float64)
    if rate.ndim != 2:
        return None
    rate = np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)
    rate = np.maximum(rate, 0.0)

    # True artifact is (K, I); if not, try to map using id arrays.
    if rate.shape != (K, I):
        mapped = False
        if "item_ids" in data and "facility_ids" in data:
            item_ids = np.asarray(data.get("item_ids")).ravel()
            fac_ids = np.asarray(data.get("facility_ids")).ravel()
            if len(fac_ids) == rate.shape[0] and len(item_ids) == rate.shape[1]:
                full = np.zeros((K, I), dtype=np.float64)
                for a, f in enumerate(fac_ids):
                    if not (0 <= int(f) < K):
                        continue
                    for b, it in enumerate(item_ids):
                        if 0 <= int(it) < I:
                            full[int(f), int(it)] = rate[a, b]
                rate = full
                mapped = True
        if not mapped:
            if rate.shape[0] >= K and rate.shape[1] >= I:
                rate = rate[:K, :I].copy()
            else:
                return None

    # Fallback facility carries no scarcity penalty; force its rate to zero.
    if K > 0:
        rate[0, :] = 0.0
    return rate, cap


def _compute_item_costs(inst, q, j, S, art, t, T):
    """Build per-item facility costs and per-facility box costs for one order."""
    items = list(inst.order_types[q])
    n_items = len(items)
    K, I = S.shape
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    # Terminal period fix: no future orders, so zero scarcity penalty.
    if int(t) >= int(T) - 1:
        remaining_periods = 0
    else:
        remaining_periods = max(1, int(T) - int(t))

    item_costs = []
    for i in items:
        arr = np.full(K, _INF, dtype=np.float64)
        for k in range(K):
            base = float(c[k, i, j])

            if k > 0 and S[k, i] <= 0:
                continue

            penalty = 0.0
            if k > 0 and art is not None and remaining_periods > 0:
                rate, cap = art
                r = float(rate[k, i])
                if r > 0.0 and cap > 0.0:
                    target = r * remaining_periods
                    if target > 0.0:
                        ratio = float(S[k, i]) / target
                        penalty = cap * max(0.0, 1.0 - ratio)

            arr[k] = base + penalty
            if k > 0:
                # Tiny tie-break to use a real facility when costs are equal.
                arr[k] -= 1e-9

        item_costs.append(arr)

    box_costs = np.asarray([float(b[k, j]) for k in range(K)], dtype=np.float64)
    return item_costs, box_costs, items


def _solve_exact(item_costs, box_costs, K, n_items):
    """Exact subset-DP for small fixed-charge assignment."""
    if K > 60:
        candidates = {0}
        for i in range(n_items):
            vals = []
            for k in range(1, K):
                val = item_costs[i][k]
                if val < _INF / 2:
                    vals.append((val, k))
            vals.sort(key=lambda x: x[0])
            for _, k in vals[:12]:
                candidates.add(k)
        cand_list = sorted(candidates)
    else:
        cand_list = list(range(K))

    K2 = len(cand_list)
    remap_items = [[item_costs[i][k] for k in cand_list] for i in range(n_items)]
    remap_box = [box_costs[k] for k in cand_list]

    full = (1 << n_items) - 1
    bit_to_idx = {1 << i: i for i in range(n_items)}

    submasks = []
    for mask in range(full + 1):
        lst = []
        sub = mask
        while sub:
            lst.append(sub)
            sub = (sub - 1) & mask
        submasks.append(lst)

    dp = [_INF] * (full + 1)
    dp[0] = 0.0
    parent_fac = [-1] * (full + 1)
    parent_prev = [0] * (full + 1)
    parent_sub = [0] * (full + 1)

    for kk in range(K2):
        fac = [0.0] * (full + 1)
        for mask in range(1, full + 1):
            lsb = mask & -mask
            i = bit_to_idx[lsb]
            prev = mask ^ lsb
            val = remap_items[i][kk]
            if val >= _INF / 2 or fac[prev] >= _INF / 2:
                fac[mask] = _INF
            else:
                fac[mask] = fac[prev] + val
                if prev == 0:
                    fac[mask] += remap_box[kk]

        ndp = dp[:]
        nparent_fac = parent_fac[:]
        nparent_prev = parent_prev[:]
        nparent_sub = parent_sub[:]

        for mask in range(1, full + 1):
            best_val = ndp[mask]
            best_sub = -1

            for sub in submasks[mask]:
                if sub == 0:
                    continue
                prev = mask ^ sub
                if dp[prev] >= _INF / 2 or fac[sub] >= _INF / 2:
                    continue
                val = dp[prev] + fac[sub]
                if val < best_val - 1e-12:
                    best_val = val
                    best_sub = sub

            if best_sub != -1:
                ndp[mask] = best_val
                nparent_fac[mask] = kk
                nparent_sub[mask] = best_sub
                nparent_prev[mask] = mask ^ best_sub

        dp, parent_fac, parent_prev, parent_sub = (
            ndp,
            nparent_fac,
            nparent_prev,
            nparent_sub,
        )

    alloc = [-1] * n_items
    mask = full
    while mask != 0:
        kk = parent_fac[mask]
        if kk < 0:
            break
        sub = parent_sub[mask]
        for i in range(n_items):
            if sub & (1 << i):
                alloc[i] = cand_list[kk]
        mask = parent_prev[mask]

    for i in range(n_items):
        if alloc[i] < 0:
            alloc[i] = cand_list[0]
    return alloc


def _solve_heuristic(item_costs, box_costs, K, n_items):
    """Multi-start local-search fixed-charge heuristic for larger orders."""

    def total_cost(alloc):
        used = set(alloc)
        return sum(item_costs[i][alloc[i]] for i in range(n_items)) + sum(
            box_costs[k] for k in used
        )

    def improve(alloc):
        used = [0] * K
        for k in alloc:
            used[k] += 1

        current = total_cost(alloc)
        improved = True
        rounds = 0

        while improved and rounds < 15:
            improved = False
            rounds += 1

            best_delta = 0.0
            best_move = None

            # Best single-item reassignment.
            for i in range(n_items):
                old_k = alloc[i]
                old_val = item_costs[i][old_k]
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    new_val = item_costs[i][new_k]
                    if new_val >= _INF / 2:
                        continue

                    delta = new_val - old_val
                    if used[new_k] == 0:
                        delta += box_costs[new_k]
                    if used[old_k] == 1:
                        delta -= box_costs[old_k]

                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_move = ("single", i, old_k, new_k)

            # Best facility close/redistribution move.
            for old_k in range(K):
                if used[old_k] == 0:
                    continue
                items_old = [i for i, k in enumerate(alloc) if k == old_k]
                if not items_old:
                    continue

                proposal = alloc[:]
                prop_used = used[:]
                for i in items_old:
                    proposal[i] = -1
                    prop_used[old_k] -= 1

                feasible = True
                for i in items_old:
                    best_new_k = -1
                    best_new_val = _INF
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        val = item_costs[i][new_k]
                        if val >= _INF / 2:
                            continue
                        val += box_costs[new_k] if prop_used[new_k] == 0 else 0.0
                        if val < best_new_val - 1e-12:
                            best_new_val = val
                            best_new_k = new_k

                    if best_new_k < 0:
                        feasible = False
                        break

                    proposal[i] = best_new_k
                    prop_used[best_new_k] += 1

                if feasible:
                    proposal_cost = total_cost(proposal)
                    delta = proposal_cost - current
                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_move = ("close", proposal[:])

            if best_move is not None and best_delta < -1e-12:
                if best_move[0] == "single":
                    _, i, old_k, new_k = best_move
                    used[old_k] -= 1
                    used[new_k] += 1
                    alloc[i] = new_k
                else:
                    alloc = best_move[1][:]
                    used = [0] * K
                    for k in alloc:
                        used[k] += 1

                current += best_delta
                improved = True

        return alloc

    starts = []

    # All fallback.
    starts.append([0] * n_items)

    # Box-aware greedy.
    greedy_box = []
    used_box = [0] * K
    for i in range(n_items):
        best_k = 0
        best_val = _INF
        for k in range(K):
            val = item_costs[i][k]
            if val >= _INF / 2:
                continue
            val += box_costs[k] if used_box[k] == 0 else 0.0
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        if best_val >= _INF / 2:
            best_k = 0
        greedy_box.append(best_k)
        used_box[best_k] += 1
    starts.append(greedy_box)

    # Best single-facility assignment.
    best_single = None
    best_single_cost = _INF
    for k in range(K):
        cost = 0.0
        feasible = True
        for i in range(n_items):
            val = item_costs[i][k]
            if val >= _INF / 2:
                feasible = False
                break
            cost += val
        if feasible:
            cost += box_costs[k]
            if cost < best_single_cost - 1e-12:
                best_single_cost = cost
                best_single = [k] * n_items
    if best_single is not None:
        starts.append(best_single)

    # Per-item cheapest greedy.
    greedy_cheap = []
    for i in range(n_items):
        best_k = 0
        best_val = _INF
        for k in range(K):
            val = item_costs[i][k]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        if best_val >= _INF / 2:
            best_k = 0
        greedy_cheap.append(best_k)
    starts.append(greedy_cheap)

    best = None
    best_cost = _INF
    for s in starts:
        for i in range(n_items):
            if s[i] < 0 or s[i] >= K or item_costs[i][s[i]] >= _INF / 2:
                s[i] = 0
        improved = improve(s)
        cost = total_cost(improved)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best = improved

    for i in range(n_items):
        if best[i] < 0 or best[i] >= K or item_costs[i][best[i]] >= _INF / 2:
            best[i] = 0
    return best


def dispatch(q, j, S, rng, artifact, t, T):
    """Order-level allocation using LP-shadow artifact and fixed-charge assignment."""
    K, I = S.shape
    art = _load_artifact(artifact, K, I)
    item_costs, box_costs, items = _compute_item_costs(inst, q, j, S, art, t, T)

    n_items = len(items)
    if n_items == 0:
        return {}

    if n_items <= _EXACT_MAX_ITEMS:
        alloc = _solve_exact(item_costs, box_costs, K, n_items)
    else:
        alloc = _solve_heuristic(item_costs, box_costs, K, n_items)

    return {int(items[i]): int(alloc[i]) for i in range(n_items)}