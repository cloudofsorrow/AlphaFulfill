# DISPATCH_STRATEGY:
#
# Decode the presolve artifact into per-unit scarcity penalties for each real
# facility/item exactly as:
#   penalty[k,i] = cap[k,i] * max(0, 1 - S[k,i] / (reference_rate[k,i] * max(1, T-t)))
#
# Then choose an order-level assignment minimizing:
#   sum_i (c[k,i,j] + penalty[k,i]) + sum_{k used} b[k,j]
#
# The assignment problem is a facility-location problem with fixed box fees.
# If the facility count is small enough, we solve it exactly by enumerating all
# used-facility subsets.  For an enumerated subset each item independently uses
# the cheapest feasible facility in the subset, so the subset cost is exact.
# For larger facility sets we use a bounded facility-level local search.
# The artifact penalties are the primary real-inventory guidance signal.
import numpy as np


def _decode_penalties(inst, S, t, T, artifact, items):
    K = int(inst.n_facilities)
    I = int(S.shape[1])
    penalties = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return penalties

    curve = data.get("scarcity_curve")
    if curve is None:
        return penalties

    try:
        arr = np.asarray(curve, dtype=np.float64)
    except (TypeError, ValueError):
        return penalties

    if arr.ndim != 3 or arr.shape[0] < 2:
        return penalties
    if arr.shape[1] != max(0, K - 1) or arr.shape[2] != I:
        return penalties

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    remaining_periods = max(1.0, float(int(T) - int(t)))
    stock = np.asarray(S, dtype=np.float64)
    rate = arr[0]
    cap = arr[1]

    for k in range(1, K):
        r = k - 1
        for i in items:
            rr = float(rate[r, i])
            cc = float(cap[r, i])
            if rr > 1e-9 and cc > 0.0:
                threshold = rr * remaining_periods
                if threshold > 1e-9:
                    ratio = float(stock[k, i]) / threshold
                    penalty = cc * min(1.0, max(0.0, 1.0 - ratio))
                    penalties[k, i] = penalty

    return penalties


def _exact_subset_assignment(inst, items, j, penalties, feasible):
    K = int(inst.n_facilities)
    m = len(items)

    if m == 0:
        return {}
    if K > 17 or (1 << K) * m > 500000:
        return None

    item_cost = np.full((m, K), np.inf, dtype=np.float64)
    for a, i in enumerate(items):
        for k in range(K):
            if k == 0 or feasible[k, i]:
                item_cost[a, k] = float(inst.c[k, i, j]) + float(penalties[k, i])

    box = [float(inst.b[k, j]) for k in range(K)]

    best_mask = 0
    best_val = np.inf

    for mask in range(1, 1 << K):
        if mask.bit_count() > m:
            continue

        total = 0.0
        mm = mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            total += box[k]
            mm ^= lsb

        for a in range(m):
            mv = np.inf
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                val = item_cost[a, k]
                if val < mv:
                    mv = val
                mm ^= lsb

            if not np.isfinite(mv):
                total = np.inf
                break

            total += mv
            if total >= best_val:
                total = np.inf
                break

        if total < best_val - 1e-12:
            best_val = total
            best_mask = mask

    if best_mask == 0:
        return None

    assign = {}
    for a, i in enumerate(items):
        best_k = 0
        best_c = np.inf
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            val = item_cost[a, k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            mm ^= lsb
        assign[i] = int(best_k)

    return assign


def _facility_local_search_assignment(inst, items, j, penalties, feasible):
    K = int(inst.n_facilities)
    m = len(items)

    if m == 0:
        return {}

    item_cost = np.full((m, K), np.inf, dtype=np.float64)
    for a, i in enumerate(items):
        for k in range(K):
            if k == 0 or feasible[k, i]:
                item_cost[a, k] = float(inst.c[k, i, j]) + float(penalties[k, i])

    box = [float(inst.b[k, j]) for k in range(K)]

    def eval_used(used):
        if not used:
            return np.inf

        total = 0.0
        for k in used:
            total += box[k]

        for a in range(m):
            mv = np.inf
            for k in used:
                val = item_cost[a, k]
                if val < mv:
                    mv = val
            if not np.isfinite(mv):
                return np.inf
            total += mv

        return total

    def assign_used(used):
        assign = {}
        for a, i in enumerate(items):
            best_k = 0
            best_c = np.inf
            for k in used:
                val = item_cost[a, k]
                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
            assign[i] = int(best_k)
        return assign

    best_assign = None
    best_total = np.inf

    starts = [{0}]
    if K <= 40:
        starts.append(set(range(K)))

    for used in starts:
        total = eval_used(used)

        improved = True
        while improved:
            improved = False

            if len(used) < K:
                best_add_k = None
                best_add_total = total
                for k in range(K):
                    if k in used:
                        continue
                    cand = used | {k}
                    cand_total = eval_used(cand)
                    if cand_total < best_add_total - 1e-12:
                        best_add_total = cand_total
                        best_add_k = k

                if best_add_k is not None:
                    used.add(best_add_k)
                    total = best_add_total
                    improved = True
                    continue

            if len(used) > 1:
                best_remove_k = None
                best_remove_total = total
                for k in used:
                    cand = used - {k}
                    cand_total = eval_used(cand)
                    if cand_total < best_remove_total - 1e-12:
                        best_remove_total = cand_total
                        best_remove_k = k

                if best_remove_k is not None:
                    used.remove(best_remove_k)
                    total = best_remove_total
                    improved = True

        if total < best_total - 1e-12:
            best_total = total
            best_assign = assign_used(used)

    if best_assign is None:
        best_assign = {i: 0 for i in items}

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    penalties = _decode_penalties(inst, S, t, T, artifact, items)
    feasible = np.asarray(S, dtype=np.float64) > 0

    assignment = _exact_subset_assignment(inst, items, j, penalties, feasible)
    if assignment is None:
        assignment = _facility_local_search_assignment(inst, items, j, penalties, feasible)

    # Guarantee a complete allocation even if artifact/assignment data is malformed.
    for i in items:
        if i not in assignment:
            assignment[i] = 0

    return {int(i): int(k) for i, k in assignment.items()}