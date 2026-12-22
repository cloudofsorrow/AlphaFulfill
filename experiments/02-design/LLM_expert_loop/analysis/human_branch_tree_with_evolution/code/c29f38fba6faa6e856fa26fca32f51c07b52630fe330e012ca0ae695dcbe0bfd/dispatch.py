# DISPATCH_STRATEGY: Decode a per-unit scarcity penalty from the artifact's
# preferred_rate arrays as:
#   future_periods = max(0, rate_horizon - t - 1)
#   expected_use = preferred_rate[k,i] * future_periods
#   penalty[k,i] = shadow_cap * clip(1 - S[k,i] / expected_use, 0, 1)
# Then make an order-level assignment using variable cost plus this penalty and
# the correct per-order box fees. A greedy initial assignment is followed by
# bounded single-item and whole-facility local moves that account for box fees.
# If the artifact is missing or malformed, the policy falls back to zero
# scarcity penalties (myopic order-level cost minimization).

import numpy as np


def _load_artifact(inst, artifact):
    """Validate and load the fixed presolve artifact."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    K, I = inst.S.shape

    item_ids_raw = data.get("item_ids")
    facility_ids_raw = data.get("facility_ids")
    pref_raw = data.get("preferred_rate")
    if item_ids_raw is None or facility_ids_raw is None or pref_raw is None:
        return None

    item_ids = np.asarray(item_ids_raw, dtype=np.int32)
    facility_ids = np.asarray(facility_ids_raw, dtype=np.int32)

    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return None
    if not np.array_equal(item_ids, np.arange(I, dtype=np.int32)):
        return None
    if not np.array_equal(facility_ids, np.arange(K, dtype=np.int32)):
        return None

    pref = np.array(pref_raw, dtype=np.float64)
    if pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)) or np.any(pref < 0):
        return None

    try:
        shadow_cap = float(data.get("shadow_cap"))
        rate_horizon = int(data.get("rate_horizon"))
    except (TypeError, ValueError):
        return None

    if not np.isfinite(shadow_cap) or shadow_cap < 0.0 or rate_horizon < 0:
        return None

    pref[0, :] = 0.0
    return pref, shadow_cap, rate_horizon


def _decode_penalty(pref, shadow_cap, rate_horizon, S, t, K, I):
    """Decode preferred rates into per-unit real-inventory scarcity penalties."""
    penalty = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or shadow_cap <= 0.0:
        return penalty

    future_periods = max(0, rate_horizon - t - 1)
    if future_periods <= 0:
        return penalty

    H = float(future_periods)
    expected_use = pref[1:, :] * H
    stock = S[1:, :]

    cover = stock / np.maximum(expected_use, 1e-12)
    frac = np.clip(1.0 - cover, 0.0, 1.0)

    penalty[1:, :] = shadow_cap * frac
    return penalty


def _greedy_initial(items, j, S, c, b, penalty):
    """Greedy order-level assignment with box fees already included."""
    K = S.shape[0]
    allocation = {}
    used = set()

    ordering = []
    for i in items:
        vals = []
        for k in range(K):
            if k == 0 or S[k, i] > 0:
                v = float(c[k, i, j]) + float(penalty[k, i])
                vals.append((v, k))
        vals.sort(key=lambda x: (x[0], 0 if x[1] > 0 else 1))

        best = vals[0][0]
        second = vals[1][0] if len(vals) > 1 else best + float("inf")
        n_real = sum(1 for k in range(1, K) if S[k, i] > 0)
        ordering.append((-(second - best), n_real, best, i))

    ordering.sort()

    for _, _, _, i in ordering:
        best_k = 0
        best_delta = float("inf")

        for k in range(K):
            if not (k == 0 or S[k, i] > 0):
                continue

            delta = float(c[k, i, j]) + float(penalty[k, i])
            if k not in used:
                delta += float(b[k, j])

            if delta < best_delta - 1e-12:
                best_delta = delta
                best_k = k
            elif abs(delta - best_delta) <= 1e-12:
                if k > 0 and best_k == 0:
                    best_k = k
                elif k > 0 and best_k > 0:
                    left = float(c[k, i, j]) + float(penalty[k, i])
                    right = float(c[best_k, i, j]) + float(penalty[best_k, i])
                    if left < right - 1e-12:
                        best_k = k

        allocation[i] = int(best_k)
        used.add(int(best_k))

    return allocation


def _order_cost(allocation, items, j, c, b, penalty):
    """Exact per-order cost used by the local search."""
    used = set()
    total = 0.0

    for i in items:
        k = allocation[i]
        used.add(k)
        total += float(c[k, i, j]) + float(penalty[k, i])

    for k in used:
        total += float(b[k, j])

    return total


def _local_improve(allocation, items, j, S, c, b, penalty):
    """Bounded local search with single-item and whole-facility moves."""
    current = _order_cost(allocation, items, j, c, b, penalty)
    K = S.shape[0]
    improved = True
    passes = 0

    while improved and passes < 12:
        improved = False
        passes += 1

        # Moves of a single item.
        for i in items:
            old_k = allocation[i]

            for k in range(K):
                if k == old_k:
                    continue
                if k != 0 and S[k, i] <= 0:
                    continue

                new_allocation = allocation.copy()
                new_allocation[i] = k

                cost = _order_cost(new_allocation, items, j, c, b, penalty)
                if cost < current - 1e-12:
                    allocation = new_allocation
                    current = cost
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Moves of all items currently assigned to one facility to another.
        used_facs = list(set(allocation.values()))
        for old_k in used_facs:
            group = [i for i in items if allocation[i] == old_k]
            if not group:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for i in group:
                    if new_k != 0 and S[new_k, i] <= 0:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_allocation = allocation.copy()
                for i in group:
                    new_allocation[i] = new_k

                cost = _order_cost(new_allocation, items, j, c, b, penalty)
                if cost < current - 1e-12:
                    allocation = new_allocation
                    current = cost
                    improved = True
                    break

            if improved:
                break

    return allocation


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    K, I = inst.S.shape
    S_arr = np.asarray(S, dtype=np.float64)
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    guidance = _load_artifact(inst, artifact)
    if guidance is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        pref, shadow_cap, rate_horizon = guidance
        penalty = _decode_penalty(pref, shadow_cap, rate_horizon, S_arr, t, K, I)

    allocation = _greedy_initial(items, j, S_arr, c, b, penalty)
    allocation = _local_improve(allocation, items, j, S_arr, c, b, penalty)

    return {int(i): int(k) for i, k in allocation.items()}