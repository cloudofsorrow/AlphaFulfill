# DISPATCH_STRATEGY:
# Use the LP-shadow artifact's preferred_rate and shadow_cap to compute a scarcity
# penalty for each real facility-item pair:
#     penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining_periods))
# This penalty is added to the variable shipping cost before solving an order-level
# fixed-charge assignment problem that includes the per-order box fee. Small orders
# are solved exactly by subset-DP. Larger orders use a stronger multi-start local
# search than the previous dispatcher: greedy-with-box, best-single-facility, and
# item-cost-only starts, followed by best-improvement single-item moves, swaps, and
# whole-facility moves.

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

    remaining_periods = max(1, int(T) - int(t))

    item_costs = []
    for i in items:
        arr = np.full(K, _INF, dtype=np.float64)
        for k in range(K):
            base = float(c[k, i, j])

            if k > 0 and S[k, i] <= 0:
                continue

            penalty = 0.0
            if k > 0 and art is not None:
                rate, cap = art
                r = float(rate[k, i])
                if r > 0.0 and cap > 0.0:
                    target = r * remaining_periods
                    if target > 0.0:
                        ratio = float(S[k, i]) / target
                        penalty = cap * max(0.0, 1.0 - ratio)

            arr[k] = base + penalty
            if k > 0:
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

    def objective(alloc):
        used = set(alloc)
        total = 0.0
        for i, k in enumerate(alloc):
            total += item_costs[i][k]
        for k in used:
            total += box_costs[k]
        return total

    # Start 1: greedy with box fee.
    alloc = [0] * n_items
    used = [False] * K
    for i in range(n_items):
        best_k = 0
        best_val = _INF
        for k in range(K):
            val = item_costs[i][k]
            if val >= _INF / 2:
                continue
            extra = box_costs[k] if not used[k] else 0.0
            if val + extra < best_val - 1e-12:
                best_val = val + extra
                best_k = k
        alloc[i] = best_k
        used[best_k] = True

    best_alloc = alloc[:]
    best_cost = objective(best_alloc)

    # Start 2: best single facility for the whole order.
    for k in range(K):
        feasible = True
        val = box_costs[k]
        for i in range(n_items):
            if item_costs[i][k] >= _INF / 2:
                feasible = False
                break
            val += item_costs[i][k]
        if feasible and val < best_cost - 1e-12:
            best_alloc = [k] * n_items
            best_cost = val

    # Start 3: item-cost-only greedy.
    alloc2 = [0] * n_items
    for i in range(n_items):
        best_k = 0
        best_val = _INF
        for k in range(K):
            val = item_costs[i][k]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        alloc2[i] = best_k
    val2 = objective(alloc2)
    if val2 < best_cost - 1e-12:
        best_alloc = alloc2[:]
        best_cost = val2

    alloc = best_alloc[:]
    current = best_cost
    counts = [0] * K
    for k in alloc:
        counts[k] += 1

    improved = True
    iterations = 0

    while improved and iterations < 20:
        iterations += 1
        improved = False

        # Best single-item reassignment.
        best_delta = 0.0
        best_move = None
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
                if counts[new_k] == 0:
                    delta += box_costs[new_k]
                if counts[old_k] == 1:
                    delta -= box_costs[old_k]

                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_move = (i, old_k, new_k)

        if best_move is not None and best_delta < -1e-10:
            i, old_k, new_k = best_move
            counts[old_k] -= 1
            counts[new_k] += 1
            alloc[i] = new_k
            current += best_delta
            improved = True
            continue

        # Best swap of facilities between two items.
        best_delta = 0.0
        best_swap = None
        for i in range(n_items):
            a = alloc[i]
            for j in range(i + 1, n_items):
                b = alloc[j]
                if a == b:
                    continue
                if item_costs[i][b] >= _INF / 2 or item_costs[j][a] >= _INF / 2:
                    continue

                delta = (
                    item_costs[i][b]
                    - item_costs[i][a]
                    + item_costs[j][a]
                    - item_costs[j][b]
                )
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_swap = (i, j, a, b)

        if best_swap is not None and best_delta < -1e-10:
            i, j, a, b = best_swap
            alloc[i], alloc[j] = b, a
            current += best_delta
            improved = True
            continue

        # Move all items from one facility to another.
        best_delta = 0.0
        best_move_all = None
        for old_k in range(K):
            if counts[old_k] == 0:
                continue
            items_old = [i for i, k in enumerate(alloc) if k == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue
                feasible = True
                delta_items = 0.0

                for i in items_old:
                    new_val = item_costs[i][new_k]
                    if new_val >= _INF / 2:
                        feasible = False
                        break
                    delta_items += new_val - item_costs[i][old_k]

                if not feasible:
                    continue

                delta = delta_items
                if counts[new_k] == 0:
                    delta += box_costs[new_k]
                delta -= box_costs[old_k]

                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_move_all = (old_k, new_k, items_old)

        if best_move_all is not None and best_delta < -1e-10:
            old_k, new_k, items_old = best_move_all
            for i in items_old:
                alloc[i] = new_k
            counts[old_k] = 0
            counts[new_k] += len(items_old)
            current += best_delta
            improved = True
            continue

    for i in range(n_items):
        if alloc[i] < 0:
            alloc[i] = 0
    return alloc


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