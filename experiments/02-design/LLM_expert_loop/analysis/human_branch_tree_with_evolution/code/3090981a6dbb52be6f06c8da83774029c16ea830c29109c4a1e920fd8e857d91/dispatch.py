# DISPATCH_STRATEGY: Use the presolve LP inventory values as marginal opportunity
# costs for consuming real inventory. At period t, scale the stored values by
# max(0, value_horizon - t) / value_horizon. For the current order, build
# effective item costs = variable cost + scaled inventory value, then evaluate
# assignments over the fallback facility and a small candidate set of real
# facilities selected by their best single-facility savings. Enumerate subsets of
# candidates exactly (bounded) and return the assignment with minimum effective
# item costs plus per-order box fees. Missing/corrupt artifacts fall back to
# cost-only decisions with zero inventory values.

import numpy as np


def _extract_artifact(artifact, K, I, T):
    """Return (inventory_value, value_horizon). Safe against malformed artifacts."""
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

    inv[0, :] = 0.0  # facility 0 never has an inventory opportunity cost
    return inv, value_horizon


def _evaluate_subset(selected_facilities, items, j, S, c, b, inv, alpha):
    """Assign items to the cheapest allowed facility in selected_facilities."""
    if not selected_facilities:
        return float("inf"), None

    assignment = {}
    total = 0.0
    used = set()

    for i in items:
        best_k = None
        best_cost = float("inf")

        for k in selected_facilities:
            # Real facilities must have available inventory for this item.
            if k == 0 or S[k, i] > 0.5:
                cost = float(c[k, i, j]) + alpha * float(inv[k, i])
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_k = k

        if best_k is None:
            return float("inf"), None

        assignment[i] = int(best_k)
        total += best_cost
        used.add(int(best_k))

    for k in used:
        total += float(b[k, j])

    return total, assignment


def _select_candidates(items, j, S, c, b, inv, alpha, max_candidates):
    """Select real facilities by their best single-facility savings vs fallback."""
    K = S.shape[0]
    if K <= 1:
        return []

    c0_by_item = {i: float(c[0, i, j]) for i in items}
    baseline = sum(c0_by_item.values()) + float(b[0, j])

    scored = []

    for k in range(1, K):
        avail = []
        missing_cost = 0.0
        all_available = True
        ck_by_item = {}

        for i in items:
            if S[k, i] > 0.5:
                ck = float(c[k, i, j]) + alpha * float(inv[k, i])
                ck_by_item[i] = ck
                avail.append(i)
            else:
                missing_cost += c0_by_item[i]
                all_available = False

        if not avail:
            continue

        best_single_cost = baseline  # fallback only

        # Use only k, possible only if every item is available at k.
        if all_available:
            cost_only_k = sum(ck_by_item.values()) + float(b[k, j])
            if cost_only_k < best_single_cost:
                best_single_cost = cost_only_k

        # Use both k and facility 0.
        cost_both = (
            missing_cost
            + sum(min(c0_by_item[i], ck_by_item[i]) for i in avail)
            + float(b[0, j])
            + float(b[k, j])
        )
        if cost_both < best_single_cost:
            best_single_cost = cost_both

        savings = baseline - best_single_cost
        scored.append((savings, k))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [k for _, k in scored[:max_candidates]]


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

    real_candidates = _select_candidates(
        items, j, S_arr, c, b, inv, alpha, max_candidates=min(K - 1, 7)
    )

    # Facility 0 is included as an optional candidate so subsets without fallback
    # can be evaluated as well. The enumeration is bounded: at most 2^8 subsets.
    all_candidates = [0] + real_candidates

    best_total = float("inf")
    best_assignment = None

    for mask in range(1 << len(all_candidates)):
        selected = [
            all_candidates[i]
            for i in range(len(all_candidates))
            if (mask >> i) & 1
        ]
        total, assignment = _evaluate_subset(
            selected, items, j, S_arr, c, b, inv, alpha
        )
        if total < best_total - 1e-12:
            best_total = total
            best_assignment = assignment

    if best_assignment is None:
        best_assignment = {i: 0 for i in items}

    return best_assignment