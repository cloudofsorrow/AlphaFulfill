# DISPATCH_STRATEGY: Use presolve LP inventory values as marginal opportunity
# costs for consuming real inventory. At period t, scaled opportunity cost is
# alpha * inventory_value[k, i], where alpha = (value_horizon - t) / value_horizon.
# For the current order, build a bounded candidate set of real facilities using
# per-item best alternatives and order-level facility savings, then enumerate all
# subsets of candidates exactly to jointly optimize item assignment costs and
# per-order box fees.

import numpy as np


def _extract_artifact(artifact, K, I, T):
    """Return (inventory_value, value_horizon) from the artifact, safely."""
    inv = np.zeros((K, I), dtype=float)
    value_horizon = max(0, int(T) - 1)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return inv, value_horizon

    arr = data.get("inventory_value")
    if arr is not None:
        try:
            arr = np.asarray(arr, dtype=float)
            if arr.shape == (K, I) and np.all(np.isfinite(arr)):
                inv = np.clip(arr, 0.0, None)
            else:
                inv = np.zeros((K, I), dtype=float)
        except Exception:
            inv = np.zeros((K, I), dtype=float)

    try:
        vh = int(data.get("value_horizon", value_horizon))
        if vh >= 0:
            value_horizon = vh
    except Exception:
        pass

    inv[0, :] = 0.0
    return inv, value_horizon


def _base_cost(items, j, c, b):
    """Fallback-only cost for this order."""
    return sum(float(c[0, i, j]) for i in items) + float(b[0, j])


def _facility_score(k, items, j, S, c, b, inv, alpha, base):
    """Score a real facility by how much it can improve over fallback."""
    total_single = 0.0
    can_single = True
    total_both = 0.0
    used_both = False
    positive_saving = 0.0
    available_count = 0

    for i in items:
        e0 = float(c[0, i, j])
        if S[k, i] > 0.5:
            available_count += 1
            ek = float(c[k, i, j]) + alpha * float(inv[k, i])
            total_single += ek

            saving = e0 - ek
            if saving > 1e-12:
                positive_saving += saving
                used_both = True
                total_both += ek
            else:
                total_both += e0
        else:
            can_single = False
            total_single += e0
            total_both += e0

    best_cost = base

    # Option 1: use only facility k for all items (if it has all of them).
    if can_single:
        cost_k = total_single + float(b[k, j])
        if cost_k < best_cost - 1e-12:
            best_cost = cost_k

    # Option 2: use k together with fallback 0 for any items where k is cheaper.
    if used_both:
        cost_both = total_both + float(b[0, j]) + float(b[k, j])
        if cost_both < best_cost - 1e-12:
            best_cost = cost_both

    return base - best_cost, positive_saving, available_count


def _select_candidates(items, j, S, c, b, inv, alpha, max_candidates):
    """Select promising real facilities for exact subset enumeration."""
    K = S.shape[0]
    if K <= 1:
        return []

    max_candidates = min(K - 1, max_candidates)
    if max_candidates <= 0:
        return []

    base = _base_cost(items, j, c, b)

    # Give priority to the best real facility for each item. This keeps
    # facilities that may only pay off by avoiding fallback's box fee.
    best_per_item = set()
    for i in items:
        best_k = -1
        best_ek = float("inf")
        for k in range(1, K):
            if S[k, i] > 0.5:
                ek = float(c[k, i, j]) + alpha * float(inv[k, i])
                if ek < best_ek - 1e-12:
                    best_ek = ek
                    best_k = k
        if best_k >= 0:
            best_per_item.add(best_k)

    scored = []
    for k in range(1, K):
        if not any(S[k, i] > 0.5 for i in items):
            continue
        score, pos_saving, avail_count = _facility_score(
            k, items, j, S, c, b, inv, alpha, base
        )
        scored.append((score, pos_saving, avail_count, k))

    # Priority facilities first, then high score / positive item savings.
    scored.sort(
        key=lambda x: (x[3] not in best_per_item, -x[0], -x[1], -x[2])
    )

    return [k for _, _, _, k in scored[:max_candidates]]


def _evaluate_subset(open_facilities, items, j, S, c, b, inv, alpha):
    """Evaluate an exact assignment with the given open facilities."""
    assignment = {}
    total = 0.0

    for i in items:
        best_k = -1
        best_cost = float("inf")

        for k in open_facilities:
            if k == 0 or S[k, i] > 0.5:
                cost = float(c[k, i, j])
                if k != 0:
                    cost += alpha * float(inv[k, i])

                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_k = k
                elif abs(cost - best_cost) <= 1e-12 and best_k == 0 and k != 0:
                    # On ties prefer a real facility over the fictitious fallback.
                    best_k = k

        if best_k < 0:
            return float("inf"), None

        assignment[i] = int(best_k)
        total += best_cost

    # Every open facility pays its per-order box fee for this order.
    for k in open_facilities:
        total += float(b[k, j])

    return total, assignment


def dispatch(q, j, S, rng, artifact, t, T):
    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)
    S_arr = np.asarray(S, dtype=float)

    K, I = S_arr.shape
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    inv, value_horizon = _extract_artifact(artifact, K, I, T)

    if value_horizon > 0:
        alpha = max(0.0, float(value_horizon - t)) / float(value_horizon)
    else:
        alpha = 0.0

    max_real_candidates = min(K - 1, 14)
    real_candidates = _select_candidates(
        items, j, S_arr, c, b, inv, alpha, max_real_candidates
    )

    all_candidates = [0] + real_candidates

    best_total = float("inf")
    best_assignment = None

    for mask in range(1 << len(all_candidates)):
        selected = [
            all_candidates[i]
            for i in range(len(all_candidates))
            if (mask >> i) & 1
        ]
        if not selected:
            continue

        total, assignment = _evaluate_subset(
            selected, items, j, S_arr, c, b, inv, alpha
        )
        if total < best_total - 1e-12:
            best_total = total
            best_assignment = assignment

    if best_assignment is None:
        best_assignment = {i: 0 for i in items}

    return best_assignment