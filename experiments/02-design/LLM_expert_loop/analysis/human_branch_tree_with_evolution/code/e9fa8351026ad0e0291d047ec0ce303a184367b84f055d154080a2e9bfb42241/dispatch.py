# DISPATCH_STRATEGY: Use the artifact's preferred_rate to compute per-unit future
# scarcity penalties for real facility-item pairs. For the current order, perform a
# bounded order-level local search over facility assignments. The objective is
# immediate variable cost + current-order box fee + future scarcity penalty from
# the artifact. If the artifact is missing/corrupt, penalties are zero and the
# search reduces to an immediate cost-only order-level assignment.
import numpy as np


def _read_artifact(inst, artifact):
    """Return (preferred_rate, rate_horizon) or (None, fallback_horizon)."""
    K = int(inst.n_facilities)
    S0 = np.asarray(inst.S, dtype=np.float64)
    I = int(S0.shape[1])
    fallback_horizon = max(1, int(inst.T) - 1)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, fallback_horizon

    pref_raw = data.get("preferred_rate")
    if pref_raw is None:
        return None, fallback_horizon

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None, fallback_horizon

    if pref.shape != (K, I):
        return None, fallback_horizon
    if not np.all(np.isfinite(pref)) or np.any(pref < 0):
        return None, fallback_horizon

    item_ids = data.get("item_ids")
    if item_ids is not None:
        try:
            ids = np.asarray(item_ids)
        except (TypeError, ValueError, OverflowError):
            return None, fallback_horizon
        if ids.shape != (I,) or not np.array_equal(ids, np.arange(I, dtype=ids.dtype)):
            return None, fallback_horizon

    facility_ids = data.get("facility_ids")
    if facility_ids is not None:
        try:
            fids = np.asarray(facility_ids)
        except (TypeError, ValueError, OverflowError):
            return None, fallback_horizon
        if fids.shape != (K,) or not np.array_equal(fids, np.arange(K, dtype=fids.dtype)):
            return None, fallback_horizon

    try:
        rate_horizon = max(1, int(data.get("rate_horizon", fallback_horizon)))
    except (TypeError, ValueError, OverflowError):
        rate_horizon = fallback_horizon

    return pref, rate_horizon


def _local_cap_matrix(inst, items):
    """local_cap[k,i] = max_j(c[0,i,j] - c[k,i,j] + b[0,j]), for real k."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, _ = c.shape
    cap = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return cap

    item_idx = np.asarray(items, dtype=np.int64)
    if item_idx.size == 0:
        return cap

    b0 = b[0:1, :]
    for k in range(1, K):
        gap = c[0, item_idx, :] - c[k, item_idx, :] + b0
        vals = np.max(gap, axis=1)
        for pos, item in enumerate(item_idx):
            cap[k, item] = max(float(vals[pos]), 1e-12)

    return cap


def _compute_penalties(items, S, pref, rate_horizon, t, T, local_cap):
    """Decode artifact target rates into per-unit future penalties."""
    K, I = pref.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    future = max(0, int(T) - int(t) - 1)
    if future <= 0:
        return penalty

    target_horizon = min(float(future), float(rate_horizon))
    if target_horizon <= 1e-12:
        return penalty

    for item in items:
        for k in range(1, K):
            rate = float(pref[k, item])
            if rate <= 1e-12:
                continue
            target = rate * target_horizon
            if target <= 1e-12:
                continue
            scarcity = max(0.0, 1.0 - float(S[k, item]) / target)
            penalty[k, item] = float(local_cap[k, item]) * scarcity

    return penalty


def _per_item_start(items, j, S, c, penalty, K):
    """Assign each item to its cheapest real facility ignoring box fees."""
    assign = {}
    for item in items:
        best_k = 0
        best_score = float(c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 0:
                score = float(c[k, item, j] + penalty[k, item])
                if score < best_score - 1e-12:
                    best_score = score
                    best_k = k
        assign[item] = int(best_k)
    return assign


def _local_search(assign, items, j, S, c, b, penalty, K):
    """Bounded order-level local search including per-order box fees."""
    counts = {}
    for k in assign.values():
        counts[k] = counts.get(k, 0) + 1

    for _ in range(10):
        improved = False

        # Single-item improving moves.
        for item in items:
            old = assign[item]
            for new in range(K):
                if new == old:
                    continue
                if new > 0 and S[new, item] <= 0:
                    continue

                delta = (c[new, item, j] + penalty[new, item]) - (
                    c[old, item, j] + penalty[old, item]
                )

                if counts.get(old, 0) == 1:
                    delta -= b[old, j]
                if counts.get(new, 0) == 0:
                    delta += b[new, j]

                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] <= 0:
                        del counts[old]
                    counts[new] = counts.get(new, 0) + 1
                    assign[item] = new
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility group moves to capture box-fee consolidation.
        for old_k in sorted(counts.keys()):
            positions = [it for it in items if assign[it] == old_k]
            if not positions:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if new_k > 0 and any(S[new_k, it] <= 0 for it in positions):
                    continue

                delta = 0.0
                for it in positions:
                    delta += (c[new_k, it, j] + penalty[new_k, it]) - (
                        c[old_k, it, j] + penalty[old_k, it]
                    )

                delta -= b[old_k, j]
                if counts.get(new_k, 0) == 0:
                    delta += b[new_k, j]

                if delta < -1e-12:
                    for it in positions:
                        assign[it] = new_k
                    counts[old_k] -= len(positions)
                    if counts[old_k] <= 0:
                        del counts[old_k]
                    counts[new_k] = counts.get(new_k, 0) + len(positions)
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = int(inst.n_facilities)

    pref, rate_horizon = _read_artifact(inst, artifact)
    if pref is None:
        penalty = np.zeros((K, S_arr.shape[1]), dtype=np.float64)
    else:
        local_cap = _local_cap_matrix(inst, items)
        penalty = _compute_penalties(items, S_arr, pref, rate_horizon, t, T, local_cap)

    starts = []
    starts.append({item: 0 for item in items})
    starts.append(_per_item_start(items, j, S_arr, c, penalty, K))

    best_assign = None
    best_cost = float("inf")

    for start in starts:
        assign = _local_search(start, items, j, S_arr, c, b, penalty, K)

        cost = 0.0
        used = set()
        for item in items:
            k = assign[item]
            cost += float(c[k, item, j])
            if k > 0:
                cost += float(penalty[k, item])
            used.add(k)
        for k in used:
            cost += float(b[k, j])

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        best_assign = {item: 0 for item in items}

    return best_assign