# DISPATCH_STRATEGY:
# Decode the fixed presolve artifact's preferred_rate into per-item scarcity penalties:
#   local_cap[k,i] = max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j]))
#   future = max(0, T - t - 1)
#   target = preferred_rate[k,i] * future
#   penalty = local_cap[k,i] * max(0, 1 - S[k,i]/target), but only if target > 0.
# This penalty is added to real facility variable costs. The order-level assignment
# then minimizes the true fixed-charge cost:
#   sum_i (c[k,i,j]+penalty[k,i]) + sum_{used k} b[k,j].
# The heuristic uses several starts (per-item best, box-fee-shared per-item best,
# best single feasible facility) and a local search with both item moves and
# whole-facility moves, which is particularly useful for reducing box fees when
# a facility has only one assigned item.

import numpy as np


def _extract_preferred_rate(artifact, K, I, T):
    """Return a validated preferred_rate array, or None if artifact unusable."""
    if artifact is None:
        return None

    try:
        data = artifact_data(artifact, None)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
    except Exception:
        return None

    if pref.shape != (K, I):
        return None

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)

    # Validate schema identifiers when present. The fixed presolve uses canonical ids.
    item_ids = data.get("item_ids")
    if item_ids is not None:
        ids = np.asarray(item_ids)
        if ids.shape != (I,) or not np.array_equal(ids, np.arange(I)):
            return None

    facility_ids = data.get("facility_ids")
    if facility_ids is not None:
        ids = np.asarray(facility_ids)
        if ids.shape != (K,) or not np.array_equal(ids, np.arange(K)):
            return None

    rate_horizon = data.get("rate_horizon")
    if rate_horizon is not None:
        if int(rate_horizon) != max(1, int(T) - 1):
            return None

    # Fallback row must be zero in the true artifact.
    pref[0, :] = 0.0
    return pref


def _compute_local_cap(inst):
    """Per-item maximum saving from using a real facility instead of fallback."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if b.ndim == 1:
        b = b[:, None]
    if c.ndim == 2:
        c = c[:, :, None]

    K, I, J = c.shape
    cap = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return cap

    b0 = b[0:1, :]
    for k in range(1, K):
        bk = b[k:k + 1, :]
        gap = c[0] - c[k] + np.maximum(0.0, b0 - bk)
        cap[k, :] = np.max(gap, axis=1)

    # Match presolve's floor for real facilities.
    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    cap[0, :] = 0.0
    return cap


def _compute_penalty(preferred, stock, t, T, local_cap):
    """Decode preferred_rate into inventory scarcity penalties.

    Unlike the previous version, a preferred_rate of zero produces zero penalty
    instead of a full local_cap penalty.
    """
    stock = np.asarray(stock, dtype=np.float64)
    K, I = stock.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    future = int(T) - int(t) - 1
    if future <= 0:
        return penalty

    target = np.maximum(preferred * future, 0.0)

    # Only penalize when there is a meaningful decoded target.
    pos = target > 1e-12
    if not np.any(pos):
        return penalty

    ratio = np.zeros_like(target)
    ratio[pos] = stock[pos] / target[pos]

    raw = np.maximum(0.0, 1.0 - ratio)
    penalty = local_cap * raw
    penalty = np.minimum(penalty, local_cap)
    penalty[0, :] = 0.0
    return penalty


def _order_assignment(inst, items, j, S, penalty):
    """Choose an order-level assignment using fixed-charge local search."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    stock = np.asarray(S, dtype=np.float64)

    if b.ndim == 1:
        b = b[:, None]
    if c.ndim == 2:
        c = c[:, :, None]

    K, I = stock.shape
    m = len(items)
    b_j = np.asarray(b[:, j], dtype=np.float64).ravel()

    # item_cost[k, col] is the variable-plus-scarcity cost of sending this item
    # from facility k, or 1e30 if the real facility has no stock.
    item_cost = np.full((K, m), 1e30, dtype=np.float64)

    for col, item in enumerate(items):
        base = c[:, item, j] + penalty[:, item]
        feasible = np.ones(K, dtype=bool)
        feasible[1:] = stock[1:, item] > 0.0
        item_cost[feasible, col] = base[feasible]

    starts = []

    # Per-item best, ignoring fixed box fee.
    starts.append(np.argmin(item_cost, axis=0).astype(np.int64))

    # Per-item best with equal box-fee share.
    share_cost = item_cost + (b_j[:, None] / max(1, m))
    starts.append(np.argmin(share_cost, axis=0).astype(np.int64))

    # Best single feasible facility.
    best_single_cost = np.inf
    best_single = None
    for k in range(K):
        if np.all(item_cost[k, :] < 1e29):
            single_cost = float(np.sum(item_cost[k, :])) + float(b_j[k])
            if single_cost < best_single_cost - 1e-12:
                best_single_cost = single_cost
                best_single = np.full(m, k, dtype=np.int64)

    if best_single is not None:
        starts.append(best_single)

    def _local_search(assign_in):
        assign = np.array(assign_in, dtype=np.int64).copy()
        counts = np.bincount(assign, minlength=K).astype(np.int64)
        total = float(np.sum(item_cost[np.arange(m), assign])) + float(
            np.sum(b_j[counts > 0])
        )

        while True:
            improved = False

            # Item moves: reassign one item at a time.
            while True:
                item_improved = False
                for col in range(m):
                    a = int(assign[col])
                    for cand in range(K):
                        if cand == a:
                            continue
                        if item_cost[cand, col] >= 1e29:
                            continue

                        delta_item = item_cost[cand, col] - item_cost[a, col]
                        delta_box = 0.0

                        if counts[a] == 1:
                            delta_box -= b_j[a]
                        if counts[cand] == 0:
                            delta_box += b_j[cand]

                        if delta_item + delta_box < -1e-12:
                            counts[a] -= 1
                            counts[cand] += 1
                            assign[col] = cand
                            total += delta_item + delta_box
                            item_improved = True
                            improved = True

                if not item_improved:
                    break

            # Facility moves: merge/drop by moving all items currently assigned
            # to one facility to another facility. This helps close a lightly used
            # facility that item-wise moves would only close after several steps.
            used = np.flatnonzero(counts > 0)
            fac_improved = False

            for a in used:
                a = int(a)
                if counts[a] == 0:
                    continue

                items_at_a = [col for col in range(m) if int(assign[col]) == a]
                if not items_at_a:
                    continue

                for b in range(K):
                    if b == a:
                        continue

                    feasible = True
                    delta_item = 0.0
                    for col in items_at_a:
                        if item_cost[b, col] >= 1e29:
                            feasible = False
                            break
                        delta_item += item_cost[b, col] - item_cost[a, col]

                    if not feasible:
                        continue

                    n_a = int(counts[a])
                    delta_box = -b_j[a]
                    if counts[b] == 0:
                        delta_box += b_j[b]

                    if delta_item + delta_box < -1e-12:
                        for col in items_at_a:
                            assign[col] = b
                        counts[b] += n_a
                        counts[a] = 0
                        total += delta_item + delta_box
                        fac_improved = True
                        improved = True
                        break

                if fac_improved:
                    break

            if not improved:
                break

        return assign, total

    best_assign = None
    best_total = np.inf

    for start in starts:
        if start is None:
            continue
        assign, total = _local_search(start)
        if total < best_total:
            best_total = total
            best_assign = assign.copy()

    return {int(items[col]): int(best_assign[col]) for col in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    stock = np.asarray(S, dtype=np.float64)
    K, I = stock.shape

    preferred = _extract_preferred_rate(artifact, K, I, T)

    future = int(T) - int(t) - 1
    if preferred is None or future <= 0:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        local_cap = _compute_local_cap(inst)
        penalty = _compute_penalty(preferred, stock, t, T, local_cap)

    return _order_assignment(inst, items, j, stock, penalty)