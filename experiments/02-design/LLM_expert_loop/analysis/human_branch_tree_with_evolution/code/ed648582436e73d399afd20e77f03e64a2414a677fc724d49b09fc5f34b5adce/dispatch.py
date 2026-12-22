# DISPATCH_STRATEGY:
# Decode the fixed LP-shadow artifact into a per-period inventory target. The
# remaining future periods exclude the current order: future_periods =
# max(0, T - t - 1). A real facility-item shipment is priced as variable cost
# plus a decoded scarcity penalty:
#     penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# with penalty 0 when no future periods remain. For small orders an exact
# subset DP solves the fixed-charge assignment. For larger orders a multi-start
# local-search heuristic starts from consolidated as well as greedy assignments
# and improves by single-item, full-facility, and subset moves. Missing/malformed
# artifacts omit the scarcity penalty but still use the artifact path first.

import numpy as np

_INF = 1e100
_EXACT_MAX_ITEMS = 9


def _load_artifact(artifact, K, I, T):
    """Return (preferred_rate, shadow_cap, rate_horizon) or None if invalid."""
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
                valid = True
                for a, f in enumerate(fac_ids):
                    fi = int(f)
                    if not (0 <= fi < K):
                        valid = False
                        break
                    for b, it in enumerate(item_ids):
                        ii = int(it)
                        if not (0 <= ii < I):
                            valid = False
                            break
                        full[fi, ii] = rate[a, b]
                    if not valid:
                        break
                if valid:
                    rate = full
                    mapped = True
        if not mapped:
            if rate.shape[0] >= K and rate.shape[1] >= I:
                rate = rate[:K, :I].copy()
            else:
                return None

    if K > 0:
        rate[0, :] = 0.0

    rh_raw = data.get("rate_horizon")
    if rh_raw is None:
        rate_horizon = max(1, int(T))
    else:
        try:
            rate_horizon = int(rh_raw)
        except Exception:
            rate_horizon = max(1, int(T))
    if rate_horizon <= 0:
        rate_horizon = max(1, int(T))

    return rate, cap, rate_horizon


def _compute_item_costs(inst, q, j, S, art, t, T):
    """Build per-item facility costs and per-facility box costs for one order."""
    items = list(inst.order_types[q])
    n_items = len(items)
    K, I = S.shape
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    # Exclude the current order period: there are T-t-1 future arrival periods.
    future_periods = max(0, int(T) - int(t) - 1)

    if art is not None:
        rate, cap, rate_horizon = art
        if rate_horizon > 0:
            future_periods = max(0, min(future_periods, rate_horizon - 1))
    else:
        rate = None
        cap = 0.0

    item_costs = []
    for i in items:
        arr = np.full(K, _INF, dtype=np.float64)
        for k in range(K):
            base = float(c[k, i, j])

            if k > 0 and S[k, i] <= 0:
                continue

            penalty = 0.0
            if k > 0 and art is not None and future_periods > 0:
                r = float(rate[k, i])
                if r > 0.0 and cap > 0.0:
                    target = r * future_periods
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
    if K > 70:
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

        full_order = []
        for k in range(1, K):
            if all(item_costs[i][k] < _INF / 2 for i in range(n_items)):
                total = sum(item_costs[i][k] for i in range(n_items)) + box_costs[k]
                full_order.append((total, k))
        full_order.sort(key=lambda x: x[0])
        for _, k in full_order[:12]:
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
    """Multi-start local-search heuristic for larger fixed-charge assignment."""
    def total_cost(allocation):
        used_set = set(allocation)
        total = 0.0
        for i, k in enumerate(allocation):
            total += item_costs[i][k]
        for k in used_set:
            total += box_costs[k]
        return total

    def local_search(alloc, used, current):
        improved = True
        iterations = 0

        while improved and iterations < 30:
            iterations += 1
            improved = False

            # Single-item reassignments.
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

                    if delta < -1e-10:
                        used[old_k] -= 1
                        used[new_k] += 1
                        alloc[i] = new_k
                        current += delta
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            # Move all items from one facility to another single facility.
            for old_k in range(K):
                if used[old_k] == 0:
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
                    if used[new_k] == 0:
                        delta += box_costs[new_k]
                    delta -= box_costs[old_k]

                    if delta < -1e-10:
                        for i in items_old:
                            alloc[i] = new_k
                        used[old_k] = 0
                        used[new_k] += len(items_old)
                        current += delta
                        improved = True
                        break

                if improved:
                    break

            if improved:
                continue

            # Move a subset of items from one facility to another. This catches
            # cases where opening a second facility is only worthwhile for
            # several items together, not for the first item alone.
            for old_k in range(K):
                if used[old_k] <= 1:
                    continue
                items_old = [i for i, k in enumerate(alloc) if k == old_k]

                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    gains = []
                    delta_items = 0.0
                    for i in items_old:
                        new_val = item_costs[i][new_k]
                        if new_val >= _INF / 2:
                            continue
                        diff = new_val - item_costs[i][old_k]
                        if diff < -1e-12:
                            gains.append(i)
                            delta_items += diff

                    if not gains:
                        continue

                    delta = delta_items
                    if used[new_k] == 0:
                        delta += box_costs[new_k]
                    if len(gains) == len(items_old):
                        delta -= box_costs[old_k]

                    if delta < -1e-10:
                        for i in gains:
                            alloc[i] = new_k
                        used[new_k] += len(gains)
                        used[old_k] -= len(gains)
                        current += delta
                        improved = True
                        break

                if improved:
                    break

        return alloc, current

    # Candidate starting allocations: all items to one cheap feasible facility,
    # plus the independent greedy assignment.
    initial_allocations = []
    start_facs = [0]
    full_feasible = []

    for k in range(1, K):
        if all(item_costs[i][k] < _INF / 2 for i in range(n_items)):
            total = sum(item_costs[i][k] for i in range(n_items)) + box_costs[k]
            full_feasible.append((total, k))

    full_feasible.sort(key=lambda x: x[0])
    for _, k in full_feasible[:6]:
        if k not in start_facs:
            start_facs.append(k)

    for k in start_facs:
        alloc = [k] * n_items
        if all(item_costs[i][k] < _INF / 2 for i in range(n_items)):
            initial_allocations.append(alloc)

    greedy_alloc = []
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
        greedy_alloc.append(best_k)
    initial_allocations.append(greedy_alloc)

    best_alloc = None
    best_total = _INF

    for alloc0 in initial_allocations:
        used = [0] * K
        for k in alloc0:
            used[k] += 1
        cur = total_cost(alloc0)
        alloc, cur = local_search(alloc0, used, cur)
        if cur < best_total - 1e-12:
            best_total = cur
            best_alloc = alloc[:]

    if best_alloc is None:
        best_alloc = [0] * n_items

    return best_alloc


def dispatch(q, j, S, rng, artifact, t, T):
    """Order-level allocation using LP-shadow artifact and fixed-charge assignment."""
    K, I = S.shape
    art = _load_artifact(artifact, K, I, T)
    item_costs, box_costs, items = _compute_item_costs(inst, q, j, S, art, t, T)

    n_items = len(items)
    if n_items == 0:
        return {}

    if n_items <= _EXACT_MAX_ITEMS:
        alloc = _solve_exact(item_costs, box_costs, K, n_items)
    else:
        alloc = _solve_heuristic(item_costs, box_costs, K, n_items)

    return {int(items[i]): int(alloc[i]) for i in range(n_items)}