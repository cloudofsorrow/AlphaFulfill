# DISPATCH_STRATEGY: Use the presolve Artifact's expected marginal values to build a
# dynamic per-unit scarcity penalty for real inventory. For each arriving order we
# minimize current variable cost + current per-order box fees + scarcity penalties.
# Small orders are solved exactly by subset-partition DP over items; larger orders use
# a greedy assignment followed by local search. The Artifact fields unit_value,
# expected_usage, and value_cap are the primary signal for the scarcity penalty.

import numpy as np


def _artifact_penalties(artifact, S, t, T):
    """Decode the presolve artifact into a (K, I) real-facility penalty array.

    The presolve Artifact is interpreted as:
        F = max(0, T - t - 1)
        target = expected_usage * F / max(1, T - 1)
        scarcity = 1 - S / target
        penalty = clip(unit_value + (value_cap - unit_value) * scarcity,
                       0, value_cap)
    Facility 0 gets zero penalty.
    If the artifact is missing or malformed, zero penalty is returned.
    """
    K, I = S.shape
    data = artifact_data(artifact, {})

    p = np.zeros((K, I), dtype=np.float64)
    if not isinstance(data, dict):
        return p

    try:
        unit = np.asarray(data.get("unit_value"), dtype=np.float64)
        usage = np.asarray(data.get("expected_usage"), dtype=np.float64)
        cap = np.asarray(data.get("value_cap"), dtype=np.float64)
    except Exception:
        return p

    if unit.shape != (K, I) or usage.shape != (K, I) or cap.shape != (K, I):
        return p

    unit = np.nan_to_num(unit, nan=0.0, posinf=0.0, neginf=0.0)
    usage = np.nan_to_num(usage, nan=0.0, posinf=0.0, neginf=0.0)
    cap = np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0)

    np.maximum(unit, 0.0, out=unit)
    np.maximum(cap, 0.0, out=cap)
    np.maximum(usage, 0.0, out=usage)
    np.minimum(unit, cap, out=unit)

    F = max(0.0, float(T) - float(t) - 1.0)
    if F <= 0.0:
        return p

    denom = max(1.0, float(T) - 1.0)
    target = usage * (F / denom)

    # Where there is essentially no expected remaining demand, do not hoard inventory.
    ratio = np.zeros_like(target)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(S, target, out=ratio, where=target > 1e-12)

    scarcity = 1.0 - ratio
    raw = unit + (cap - unit) * scarcity
    p = np.clip(raw, 0.0, cap)
    p = np.where(target > 1e-12, p, 0.0)
    p[0, :] = 0.0
    return p


def _assignment_cost(assignment, items, j, S, penalties):
    """Total current cost + real-inventory scarcity penalty for an assignment."""
    c = inst.c
    b = inst.b

    used = set(assignment.values())
    total = 0.0
    for k in used:
        total += float(b[k, j])

    for item, k in assignment.items():
        if k > 0 and S[k, item] <= 0:
            return 1e100
        total += float(c[k, item, j])
        if k > 0:
            total += float(penalties[k, item])

    return total


def _exact_assignment(items, j, S, penalties):
    """Exact set-partition DP for small orders.

    For each non-empty subset of items, compute the best single-facility cost
    (including that facility's box fee once). Then partition the items by
    dynamic programming over item subsets.
    """
    c = inst.c
    b = inst.b

    K = S.shape[0]
    n = len(items)
    full = (1 << n) - 1
    INF = 1e100

    best_group_cost = [INF] * (1 << n)
    best_group_fac = [-1] * (1 << n)

    lsb_idx = [0] * (1 << n)
    for mask in range(1, 1 << n):
        lsb_idx[mask] = (mask & -mask).bit_length() - 1

    # For each facility, compute the item-cost sum for every item subset.
    for k in range(K):
        cost_k = [0.0] * (1 << n)
        for mask in range(1, 1 << n):
            idx = lsb_idx[mask]
            item = items[idx]
            if k > 0 and S[k, item] <= 0:
                cost_k[mask] = INF
            else:
                prev = mask ^ (1 << idx)
                if cost_k[prev] >= INF:
                    cost_k[mask] = INF
                else:
                    item_cost = float(c[k, item, j])
                    if k > 0:
                        item_cost += float(penalties[k, item])
                    cost_k[mask] = cost_k[prev] + item_cost

        box = float(b[k, j])
        for mask in range(1, 1 << n):
            if cost_k[mask] < INF:
                total = cost_k[mask] + box
                if total < best_group_cost[mask]:
                    best_group_cost[mask] = total
                    best_group_fac[mask] = k

    # Partition DP.
    dp = [INF] * (1 << n)
    choice = [0] * (1 << n)
    dp[0] = 0.0

    for mask in range(1, 1 << n):
        lsb = mask & -mask
        sub = mask
        best = INF
        best_sub = 0

        while sub:
            if sub & lsb:
                rest = mask ^ sub
                cand = best_group_cost[sub] + dp[rest]
                if cand < best:
                    best = cand
                    best_sub = sub
            sub = (sub - 1) & mask

        dp[mask] = best
        choice[mask] = best_sub

    assignment = {}
    mask = full
    while mask:
        sub = choice[mask]
        if sub == 0:
            break
        fac = best_group_fac[sub]
        for idx in range(n):
            if sub & (1 << idx):
                assignment[items[idx]] = int(fac)
        mask ^= sub

    return assignment


def _heuristic_assignment(items, j, S, penalties, rng):
    """Greedy assignment followed by local search for larger orders."""
    c = inst.c
    b = inst.b

    K = S.shape[0]
    assignment = {}
    used = set()

    order = list(range(len(items)))
    if rng is not None:
        rng.shuffle(order)

    # Greedy: assign each item by incremental cost, accounting for a new box fee.
    for idx in order:
        item = items[idx]
        best_k = 0
        best_cost = float("inf")

        for k in range(K):
            if k > 0 and S[k, item] <= 0:
                continue

            inc = float(c[k, item, j])
            if k > 0:
                inc += float(penalties[k, item])
            if k not in used:
                inc += float(b[k, j])

            if inc < best_cost - 1e-12 or (
                abs(inc - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = inc
                best_k = k

        assignment[item] = int(best_k)
        used.add(best_k)

    current_cost = _assignment_cost(assignment, items, j, S, penalties)
    improved = True
    passes = 0

    # Local search: single-item moves and whole-facility moves.
    while improved and passes < 40:
        improved = False
        passes += 1

        # Single-item moves.
        for item in items:
            old = assignment[item]
            for k in range(K):
                if k == old:
                    continue
                if k > 0 and S[k, item] <= 0:
                    continue

                new_assign = assignment.copy()
                new_assign[item] = k
                new_cost = _assignment_cost(new_assign, items, j, S, penalties)

                if new_cost < current_cost - 1e-12:
                    assignment = new_assign
                    current_cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility moves: shift all items currently assigned to one facility
        # to another facility to potentially eliminate an entire box fee.
        used_facs = set(assignment.values())
        for old_k in used_facs:
            old_items = [it for it, kk in assignment.items() if kk == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if all(new_k == 0 or S[new_k, it] > 0 for it in old_items):
                    new_assign = assignment.copy()
                    for it in old_items:
                        new_assign[it] = new_k
                    new_cost = _assignment_cost(new_assign, items, j, S, penalties)

                    if new_cost < current_cost - 1e-12:
                        assignment = new_assign
                        current_cost = new_cost
                        improved = True
                        break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    """Order-level allocation using the presolve Artifact's scarcity penalties."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    penalties = _artifact_penalties(artifact, S, t, T)

    # Exact subset DP is fast and high-quality for small orders.
    if len(items) <= 10:
        return _exact_assignment(items, j, S, penalties)

    return _heuristic_assignment(items, j, S, penalties, rng)