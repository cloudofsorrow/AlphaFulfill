# DISPATCH_STRATEGY:
# Use the presolve artifact's preferred_rate as a capacity-aware expected
# per-period target for each real facility-item pair. For the remaining periods
# after the current arrival, _future_periods = max(0, T - t - 1). If current
# stock is below future_need = preferred_rate * _future_periods, add a scarcity
# penalty shadow_cap * (1 - stock / future_need), clipped to [0, shadow_cap].
# Otherwise penalty is zero. Then choose an order-level assignment minimizing
# variable costs, per-order box fees, and scarcity penalties. Small orders are
# solved exactly by bounded enumeration; larger orders use greedy + local search.
# Facility 0 is treated as fallback and never receives a scarcity penalty.

import numpy as np
from itertools import product


def _artifact_arrays(artifact, K, I):
    """Return preferred_rate and shadow_cap from artifact, with safe defaults."""
    preferred = np.zeros((K, I), dtype=np.float64)
    shadow_cap = 1.0

    data = artifact_data(artifact, default=None)
    if isinstance(data, dict):
        pr = data.get("preferred_rate")
        if pr is not None:
            arr = np.asarray(pr, dtype=np.float64)
            if arr.shape == (K, I):
                preferred = arr

        sc = data.get("shadow_cap")
        if sc is not None:
            try:
                val = float(np.asarray(sc).ravel()[0])
                if np.isfinite(val) and val > 0:
                    shadow_cap = float(val)
            except (TypeError, ValueError, IndexError):
                pass

    preferred = np.nan_to_num(preferred, nan=0.0, posinf=0.0, neginf=0.0)
    preferred[0, :] = 0.0
    return preferred, shadow_cap


def _scarcity_penalty(preferred, shadow_cap, S, future_periods):
    """Convert target rates into a per-unit scarcity penalty.

    future_need = preferred_rate * future_periods. If current stock is below
    future_need, one unit of inventory has positive opportunity value.
    """
    K, I = S.shape
    pen = np.zeros((K, I), dtype=np.float64)

    if future_periods <= 0 or shadow_cap <= 0:
        return pen

    stock = np.asarray(S, dtype=np.float64)
    rate = np.maximum(preferred, 0.0)
    future_need = rate * float(future_periods)

    # No positive future need means no scarcity penalty.
    safe_need = np.maximum(future_need, 1e-12)
    cover = stock / safe_need
    short = np.clip(1.0 - cover, 0.0, 1.0)
    pen = shadow_cap * short

    pen[(stock <= 1e-12) | (future_need <= 1e-12)] = 0.0
    pen[0, :] = 0.0
    return pen


def _order_cost(assign, items, j, c, b, penalty):
    """Modified order-level cost with variable, box, and scarcity terms."""
    used_facilities = set(assign.values())
    total = 0.0
    for item in items:
        k = int(assign[item])
        total += float(c[k, item, j])
        total += float(penalty[k, item])
    for k in used_facilities:
        total += float(b[k, j])
    return total


def _exact_assignment(items, candidate_lists, j, c, b, penalty):
    """Exhaustive enumeration if the candidate product is small enough."""
    total = 1
    for cand in candidate_lists:
        total *= len(cand)
        if total > 20000:
            return None

    best_assign = None
    best_cost = None
    best_fallback_count = None

    for combo in product(*candidate_lists):
        assign = {item: int(k) for item, k in zip(items, combo)}
        cost = _order_cost(assign, items, j, c, b, penalty)
        fb = sum(1 for k in assign.values() if k == 0)

        if (
            best_assign is None
            or cost < best_cost - 1e-10
            or (abs(cost - best_cost) <= 1e-10 and fb < best_fallback_count)
        ):
            best_assign = assign
            best_cost = cost
            best_fallback_count = fb

    return best_assign


def _improve_assignment(assign, items, candidate_lists, j, c, b, penalty, S, K):
    """Local search over single-item moves and whole-facility moves."""
    current = _order_cost(assign, items, j, c, b, penalty)

    improved = True
    while improved:
        improved = False

        # Single-item reassignment.
        for idx, item in enumerate(items):
            old = assign[item]
            for k in candidate_lists[idx]:
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                new_cost = _order_cost(new_assign, items, j, c, b, penalty)
                if new_cost < current - 1e-10:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Move all items assigned to one facility to another facility.
        used_facilities = set(assign.values())
        for old_k in used_facilities:
            old_items = [it for it, k in assign.items() if k == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for it in old_items:
                    if new_k > 0 and S[new_k, it] <= 1e-12:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for it in old_items:
                    new_assign[it] = new_k
                new_cost = _order_cost(new_assign, items, j, c, b, penalty)
                if new_cost < current - 1e-10:
                    assign = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    preferred, shadow_cap = _artifact_arrays(artifact, K, I)

    # Periods after the current arrival. On the final period this is zero,
    # so no scarcity penalty is applied when no future demand remains.
    _future_periods = max(0, int(T) - int(t) - 1)
    penalty = _scarcity_penalty(preferred, shadow_cap, S_arr, _future_periods)

    candidate_lists = []
    for item in items:
        cand = [0]
        for k in range(1, K):
            if S_arr[k, item] > 1e-12:
                cand.append(k)
        candidate_lists.append(cand)

    assign = _exact_assignment(items, candidate_lists, j, c, b, penalty)

    if assign is None:
        assign = {}
        used = set()

        # Greedy initial assignment, using incremental box fees.
        for idx, item in enumerate(items):
            best_k = 0
            best_cost = float("inf")
            for k in candidate_lists[idx]:
                cost = float(c[k, item, j]) + float(penalty[k, item])
                if k not in used:
                    cost += float(b[k, j])

                # On a tie, prefer a real facility over fallback.
                if cost < best_cost - 1e-12 or (
                    abs(cost - best_cost) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_k = k
                    best_cost = cost

            assign[item] = best_k
            used.add(best_k)

        assign = _improve_assignment(
            assign, items, candidate_lists, j, c, b, penalty, S_arr, K
        )

    return {int(item): int(k) for item, k in assign.items()}