# DISPATCH_STRATEGY: Decode artifact preferred_rate and capacity_value_cap into per-item real-inventory scarcity penalties.
# For each arriving order, build an order-level cost matrix: variable cost c plus scarcity penalty for each real facility,
# and per-facility box fee b added once when any item uses that facility. Then choose the assignment minimizing this cost,
# using exhaustive subset enumeration when number of facilities <= 13, otherwise a deterministic local search that respects box fees.
# Facility 0 is always available with its literal c/b and no scarcity penalty. The artifact is the primary signal: its rates
# define target remaining usage = preferred_rate * (T - t), and its caps scale the penalty when live stock is below target.

import numpy as np

MAX_EXACT_K = 13


def _safe_artifact_arrays(artifact, inst):
    """Return validated (preferred_rate, capacity_value_cap) float64 arrays, or zeros."""
    S_np = np.asarray(inst.S, dtype=np.float64)
    K, I = S_np.shape
    zero_pref = np.zeros((K, I), dtype=np.float64)
    zero_cap = np.zeros((K, I), dtype=np.float64)

    if artifact is None:
        return zero_pref, zero_cap

    try:
        data = artifact_data(artifact, default=None)
    except NameError:
        data = getattr(artifact, "data", None)

    if not isinstance(data, dict):
        return zero_pref, zero_cap

    pref = data.get("preferred_rate")
    cap = data.get("capacity_value_cap")
    if pref is None or cap is None:
        return zero_pref, zero_cap

    try:
        pref = np.asarray(pref, dtype=np.float64)
        cap = np.asarray(cap, dtype=np.float64)
    except Exception:
        return zero_pref, zero_cap

    if pref.shape != (K, I) or cap.shape != (K, I):
        return zero_pref, zero_cap

    if not np.all(np.isfinite(pref)):
        pref = np.where(np.isfinite(pref), pref, 0.0)
    if not np.all(np.isfinite(cap)):
        cap = np.where(np.isfinite(cap), cap, 0.0)

    pref = np.clip(pref, 0.0, None)
    cap = np.clip(cap, 0.0, None)

    # Facility 0 artificial row is never scarce.
    pref[0, :] = 0.0
    cap[0, :] = 0.0

    return pref, cap


def _build_scarcity_costs(inst, items, j, S, t, T, artifact):
    """Build item x facility cost matrix and facility box fee vector for one order."""
    S_np = np.asarray(S, dtype=np.float64)
    K, I = S_np.shape

    pref, cap = _safe_artifact_arrays(artifact, inst)

    # Remaining periods including the current arrival.
    R = max(1.0, float(T) - float(t))

    penalty = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        target = pref[1:, :] * R
        coverage = np.ones_like(target)
        np.divide(S_np[1:, :], target, out=coverage, where=target > 1e-12)

        real_penalty = np.where(
            target > 1e-12,
            cap[1:, :] * np.clip(1.0 - coverage, 0.0, 1.0),
            0.0,
        )
        penalty[1:, :] = real_penalty

    c = np.asarray(inst.c, dtype=np.float64)
    m = len(items)
    costs = np.full((m, K), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        costs[idx, 0] = c[0, item, j]
        for k in range(1, K):
            if S_np[k, item] > 1e-12:
                costs[idx, k] = c[k, item, j] + penalty[k, item]

    box = np.asarray(inst.b, dtype=np.float64)[:, j]
    return costs, box


def _assignment_cost(assign, item_to_idx, costs, box):
    """Return exact simulator cost for one complete order assignment."""
    total = 0.0
    used = set()
    for item, k in assign.items():
        total += float(costs[item_to_idx[item], k])
        used.add(k)
    total += float(sum(box[k] for k in used))
    return total


def _exact_solve(items, costs, box):
    """Exhaustive subset enumeration over facilities when the instance is small enough."""
    K = costs.shape[1]
    if K > MAX_EXACT_K:
        return None

    candidates = [k for k in range(K) if np.any(np.isfinite(costs[:, k]))]
    if 0 not in candidates:
        candidates.insert(0, 0)
    if len(candidates) > MAX_EXACT_K:
        return None

    item_to_idx = {item: i for i, item in enumerate(items)}
    best_assign = None
    best_cost = np.inf

    for mask in range(1 << len(candidates)):
        assign = {}
        feasible = True

        for item in items:
            idx = item_to_idx[item]
            best_k = -1
            best_v = np.inf

            for ci, k in enumerate(candidates):
                if mask & (1 << ci):
                    v = costs[idx, k]
                    if v < best_v - 1e-12 or (
                        v <= best_v + 1e-12 and best_k == 0 and k > 0
                    ):
                        best_v = v
                        best_k = k

            if best_k < 0 or not np.isfinite(best_v):
                feasible = False
                break

            assign[item] = best_k

        if feasible:
            cost = _assignment_cost(assign, item_to_idx, costs, box)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign

    return best_assign


def _local_solve(items, costs, box):
    """Deterministic local search respecting per-order box fees."""
    K = costs.shape[1]
    m = len(items)
    item_to_idx = {item: i for i, item in enumerate(items)}

    def improve(assign):
        current = assign.copy()
        current_cost = _assignment_cost(current, item_to_idx, costs, box)
        improved = True

        while improved:
            improved = False

            # Single-item moves.
            for item in items:
                idx = item_to_idx[item]
                old_k = current[item]

                for new_k in range(K):
                    if new_k == old_k or not np.isfinite(costs[idx, new_k]):
                        continue

                    cand_assign = current.copy()
                    cand_assign[item] = new_k
                    cand_cost = _assignment_cost(cand_assign, item_to_idx, costs, box)

                    if cand_cost < current_cost - 1e-12:
                        current = cand_assign
                        current_cost = cand_cost
                        improved = True
                        break

                if improved:
                    break

            if improved:
                continue

            # Move every item currently using one facility to another facility.
            used_facs = set(current.values())
            for old_k in used_facs:
                old_items = [it for it, k in current.items() if k == old_k]
                if not old_items:
                    continue

                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    feasible = all(
                        np.isfinite(costs[item_to_idx[it], new_k]) for it in old_items
                    )
                    if not feasible:
                        continue

                    cand_assign = current.copy()
                    for it in old_items:
                        cand_assign[it] = new_k

                    cand_cost = _assignment_cost(cand_assign, item_to_idx, costs, box)
                    if cand_cost < current_cost - 1e-12:
                        current = cand_assign
                        current_cost = cand_cost
                        improved = True
                        break

                if improved:
                    break

        return current, current_cost

    # Start from the independent best item assignment.
    assign = {}
    for item in items:
        idx = item_to_idx[item]
        best_k = -1
        best_v = np.inf

        for k in range(K):
            v = costs[idx, k]
            if np.isfinite(v):
                if v < best_v - 1e-12 or (v <= best_v + 1e-12 and best_k == 0 and k > 0):
                    best_v = v
                    best_k = k

        if best_k < 0:
            best_k = 0
        assign[item] = best_k

    best_assign, best_cost = improve(assign)

    # Also try all items assigned to one feasible facility.
    for k in range(K):
        if all(np.isfinite(costs[idx, k]) for idx in range(m)):
            cand = {item: k for idx, item in enumerate(items)}
            cand_assign, cand_cost = improve(cand)
            if cand_cost < best_cost - 1e-12:
                best_assign = cand_assign
                best_cost = cand_cost

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order allocation dict mapping item -> facility int."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    costs, box = _build_scarcity_costs(inst, items, j, S, t, T, artifact)

    assignment = _exact_solve(items, costs, box)
    if assignment is None:
        assignment = _local_solve(items, costs, box)

    if assignment is None:
        assignment = {item: 0 for item in items}

    return {int(item): int(k) for item, k in assignment.items()}