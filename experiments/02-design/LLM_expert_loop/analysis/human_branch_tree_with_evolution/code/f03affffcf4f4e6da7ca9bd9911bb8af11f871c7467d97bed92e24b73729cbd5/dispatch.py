# DISPATCH_STRATEGY: Decode the fixed presolve artifact into a scarcity penalty:
# future = max(1, rate_horizon - t), penalty[k,i] = shadow_cap *
# max(0, 1 - S[k,i] / (preferred_rate[k,i] * future)), then add that penalty to
# the per-item shipping cost of real facility-item pairs. Select an order-level
# allocation by minimizing per-order cost including per-used-facility box fees.
# Exact subset enumeration is used when the number of candidate real facilities
# is small; otherwise a multi-start greedy plus local-search consolidation is used.
# Artifact ids are validated before use; missing/corrupt artifacts degrade to
# zero penalties while preserving box-fee-aware order allocation.

import numpy as np


def _decode_artifact(inst, artifact, T):
    """Return (preferred_rate, shadow_cap, rate_horizon) with validation."""
    K, I = inst.S.shape
    fallback_horizon = max(1, int(T) - 1)
    zeros = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return zeros, 0.0, fallback_horizon

    try:
        raw_pr = data.get("preferred_rate")
        if raw_pr is None:
            return zeros, 0.0, fallback_horizon

        pr = np.asarray(raw_pr, dtype=np.float64)
        if pr.shape != (K, I):
            if pr.size == K * I:
                pr = pr.reshape(K, I)
            else:
                return zeros, 0.0, fallback_horizon

        sc = float(data.get("shadow_cap", 0.0))
        rh = int(data.get("rate_horizon", fallback_horizon))

        if not np.all(np.isfinite(pr)) or not np.isfinite(sc) or sc < 0 or rh < 1:
            return zeros, 0.0, fallback_horizon

        item_ids = data.get("item_ids")
        if item_ids is not None:
            iid = np.asarray(item_ids)
            if iid.shape != (I,) or not np.array_equal(iid, np.arange(I, dtype=iid.dtype)):
                return zeros, 0.0, fallback_horizon

        facility_ids = data.get("facility_ids")
        if facility_ids is not None:
            fid = np.asarray(facility_ids)
            if fid.shape != (K,) or not np.array_equal(fid, np.arange(K, dtype=fid.dtype)):
                return zeros, 0.0, fallback_horizon

        pr = np.maximum(pr, 0.0)
        return pr, sc, rh
    except Exception:
        return zeros, 0.0, fallback_horizon


def _compute_penalty_matrix(S, preferred, shadow_cap, rate_horizon, t):
    """Decode preferred rates into per-unit scarcity penalties."""
    K, I = preferred.shape
    pen = np.zeros((K, I), dtype=np.float64)

    if shadow_cap <= 0:
        return pen

    future = max(1.0, float(rate_horizon - t))
    target = preferred * future

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(
            S,
            target,
            out=np.ones_like(preferred, dtype=np.float64),
            where=target > 1e-15,
        )
        shortage = np.maximum(0.0, 1.0 - ratio)

    pen = shadow_cap * shortage
    pen = np.clip(pen, 0.0, shadow_cap)
    pen = np.where(np.isfinite(pen), pen, 0.0)

    # Fallback facility has no inventory scarcity penalty.
    pen[0, :] = 0.0

    # A real pair with no stock cannot be used, so penalty is irrelevant there.
    pen[1:, :] = np.where(S[1:, :] <= 0.0, 0.0, pen[1:, :])
    return pen


def _total_cost(assign, items, a, b_vec):
    """Cost of one complete order assignment, including per-order box fees."""
    used = set()
    total = 0.0
    for item in items:
        k = assign[item]
        used.add(k)
        total += a[k, item]
    for k in used:
        total += b_vec[k]
    return total


def _greedy_from_order(items, item_order, a, b_vec, S):
    """Greedy assignment with incremental per-facility box fees."""
    K = S.shape[0]
    assign = {}
    used = set()

    for item in item_order:
        best_k = 0
        best_inc = a[0, item] + (b_vec[0] if 0 not in used else 0.0)

        for k in range(1, K):
            if S[k, item] <= 0:
                continue
            inc = a[k, item] + (b_vec[k] if k not in used else 0.0)
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k

        assign[item] = best_k
        used.add(best_k)

    return assign


def _solve_allocation(items, a, b_vec, S):
    """Solve the single-order facility-choice problem with box fees."""
    K, I = S.shape

    # Candidate real facilities: those with at least one positive stock for this order.
    cand = [k for k in range(1, K) if any(S[k, item] > 0 for item in items)]
    R = len(cand)

    def local_search(assign):
        current = dict(assign)
        current_cost = _total_cost(current, items, a, b_vec)
        improved = True

        while improved:
            improved = False

            # Single-item moves, including moving into or out of fallback.
            for item in items:
                old_k = current[item]
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if new_k != 0 and S[new_k, item] <= 0:
                        continue

                    cand_assign = dict(current)
                    cand_assign[item] = new_k
                    cand_cost = _total_cost(cand_assign, items, a, b_vec)

                    if cand_cost < current_cost - 1e-12:
                        current = cand_assign
                        current_cost = cand_cost
                        improved = True
                        break

                if improved:
                    break

            # If no single move helps, try closing one used real facility.
            if not improved:
                used_real = set(current[item] for item in items if current[item] != 0)

                for fac in sorted(used_real):
                    cand_assign = dict(current)

                    # Remove all items from this facility.
                    for item in items:
                        if cand_assign[item] == fac:
                            cand_assign[item] = 0

                    used_set = set(cand_assign[item] for item in items)

                    # Greedily reassign those items without using the closed facility.
                    for item in items:
                        if current[item] != fac:
                            continue

                        best_k = 0
                        best_inc = a[0, item] + (b_vec[0] if 0 not in used_set else 0.0)

                        for k in range(K):
                            if k == fac:
                                continue
                            if k != 0 and S[k, item] <= 0:
                                continue
                            inc = a[k, item] + (b_vec[k] if k not in used_set else 0.0)
                            if inc < best_inc - 1e-12:
                                best_inc = inc
                                best_k = k

                        cand_assign[item] = best_k
                        used_set.add(best_k)

                    cand_cost = _total_cost(cand_assign, items, a, b_vec)

                    if cand_cost < current_cost - 1e-12:
                        current = cand_assign
                        current_cost = cand_cost
                        improved = True
                        break

        return current

    # Exact enumeration over actual used facilities when R is small.
    # The set of used facilities is paid through b_vec, and then the cheapest
    # allowed facility is chosen for each item.
    if R <= 13:
        best = None

        for mask in range(1 << R):
            use_real = [cand[idx] for idx in range(R) if (mask >> idx) & 1]

            for use0 in (False, True):
                assign = {}
                feasible = True

                for item in items:
                    best_k = -1
                    best_c = 1e300

                    if use0:
                        best_c = a[0, item]
                        best_k = 0

                    for k in use_real:
                        if S[k, item] <= 0:
                            continue
                        c = a[k, item]
                        if c < best_c - 1e-12:
                            best_c = c
                            best_k = k

                    if best_k < 0:
                        feasible = False
                        break

                    assign[item] = best_k

                if not feasible:
                    continue

                box = sum(b_vec[k] for k in use_real) + (b_vec[0] if use0 else 0.0)
                total = sum(a[assign[item], item] for item in items) + box

                if best is None or total < best[0] - 1e-12:
                    best = (total, dict(assign))

        if best is not None:
            return best[1]

    # Heuristic for larger candidate sets: multi-start greedy + local improvement.
    score = {}
    for item in items:
        best_real = None
        for k in range(1, K):
            if S[k, item] <= 0:
                continue
            c = a[k, item] + b_vec[k]
            if best_real is None or c < best_real:
                best_real = c

        base0 = a[0, item] + b_vec[0]
        if best_real is None:
            score[item] = -1e300
        else:
            score[item] = base0 - best_real

    orderings = [list(items)]
    if len(items) > 1:
        orderings.append(sorted(items, key=lambda i: score.get(i, 0.0), reverse=True))
        orderings.append(sorted(items, key=lambda i: a[0, i], reverse=True))

    best = None
    for order in orderings:
        assign = _greedy_from_order(items, order, a, b_vec, S)
        assign = local_search(assign)
        total = _total_cost(assign, items, a, b_vec)

        if best is None or total < best[0] - 1e-12:
            best = (total, dict(assign))

    return best[1]


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(item) for item in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    preferred_rate, shadow_cap, rate_horizon = _decode_artifact(inst, artifact, T)

    pen = _compute_penalty_matrix(S_arr, preferred_rate, shadow_cap, rate_horizon, t)

    c = np.asarray(inst.c, dtype=np.float64)[:, :, j]
    b_vec = np.asarray(inst.b, dtype=np.float64)[:, j]

    # Adjusted per-item assignment cost. The scarcity penalty is applied only
    # to real facilities; facility 0 already has pen[0, :] == 0.
    a = c + pen

    return _solve_allocation(items, a, b_vec, S_arr)