# DISPATCH_STRATEGY: Use the fixed Artifact's preferred_rate and shadow_cap to derive
# stock-aware opportunity penalties for consuming real inventory. Build effective item
# costs that are finite only when real stock is strictly positive (stockless real
# assignments are never considered). Then solve the current order-level assignment with
# exact order/box-fee accounting using subset search when bounded, and a stock-feasible
# greedy + local-improvement fallback otherwise.

import numpy as np
from itertools import combinations
from math import comb


def _get_artifact_opp(artifact, K, I, S, R):
    """Return per-unit opportunity penalty array (K,I) from the Artifact."""
    opp = np.zeros((K, I), dtype=np.float64)
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return opp

    pref = data.get("preferred_rate")
    shadow_cap = data.get("shadow_cap")
    if pref is None or shadow_cap is None:
        return opp

    try:
        pref = np.asarray(pref, dtype=np.float64)
        shadow_cap = float(shadow_cap)
    except Exception:
        return opp

    if pref.shape != (K, I):
        return opp
    if not np.isfinite(shadow_cap) or shadow_cap <= 0:
        return opp

    # Clean malformed preferred-rate data without silently mutating the artifact.
    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)

    R = max(1, int(R))
    rate = pref[1:, :]
    stock = S[1:, :]

    # preferred_rate is a per-period target rate. The remaining target consumption
    # is rate * R. When current stock is below that target, the corresponding
    # inventory is scarce and using one unit carries an opportunity charge.
    target = rate * R
    safe_target = np.where(target > 1e-12, target, 1e-12)
    frac = 1.0 - stock / safe_target
    frac = np.where(target <= 1e-12, 0.0, frac)
    frac = np.clip(frac, 0.0, 1.0)

    opp[1:, :] = shadow_cap * frac
    return opp


def _build_effective_costs(inst, j, items, S, opp):
    """Build item-cost matrix and facility box-cost vector."""
    K = S.shape[0]
    m = len(items)
    item_cost = np.full((K, m), np.inf, dtype=np.float64)

    for p, item in enumerate(items):
        item_cost[0, p] = float(inst.c[0, item, j])
        for k in range(1, K):
            # Strict stock-feasibility: a real facility with no stock is
            # never treated as a usable assignment.
            if S[k, item] > 0:
                item_cost[k, p] = float(inst.c[k, item, j]) + float(opp[k, item])

    box = np.asarray([float(inst.b[k, j]) for k in range(K)], dtype=np.float64)
    return item_cost, box


def _eval_assignment(assignment, item_cost, box):
    """Evaluate a full order-level assignment, including per-facility box fees."""
    total = 0.0
    used = set()
    for p, k in enumerate(assignment):
        total += item_cost[k, p]
        used.add(k)
    for k in used:
        total += box[k]
    return total


def _local_improve(assignment, item_cost, box):
    """Improve an assignment by stock-feasible single, pair, and facility moves."""
    K, m = item_cost.shape
    best_a = list(assignment)
    best_total = _eval_assignment(best_a, item_cost, box)

    improved = True
    passes = 0
    while improved and passes < 20:
        improved = False
        passes += 1

        # Single-item reassignments.
        for p in range(m):
            old = best_a[p]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(item_cost[k, p]):
                    continue
                cand = best_a.copy()
                cand[p] = k
                cand_total = _eval_assignment(cand, item_cost, box)
                if cand_total < best_total - 1e-12:
                    best_a, best_total = cand, cand_total
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Pair moves from one currently-used facility to a common target.
        old_to_items = {}
        for p, k in enumerate(best_a):
            old_to_items.setdefault(k, []).append(p)

        for old, ps in old_to_items.items():
            if len(ps) < 2:
                continue
            for k in range(K):
                if k == old:
                    continue
                for i1 in range(len(ps)):
                    for i2 in range(i1 + 1, len(ps)):
                        p1, p2 = ps[i1], ps[i2]
                        if not np.isfinite(item_cost[k, p1]) or not np.isfinite(item_cost[k, p2]):
                            continue
                        cand = best_a.copy()
                        cand[p1] = k
                        cand[p2] = k
                        cand_total = _eval_assignment(cand, item_cost, box)
                        if cand_total < best_total - 1e-12:
                            best_a, best_total = cand, cand_total
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # Move all items currently assigned to one facility to a common target.
        old_to_items = {}
        for p, k in enumerate(best_a):
            old_to_items.setdefault(k, []).append(p)

        for old, ps in old_to_items.items():
            for k in range(K):
                if k == old:
                    continue
                if all(np.isfinite(item_cost[k, p]) for p in ps):
                    cand = best_a.copy()
                    for p in ps:
                        cand[p] = k
                    cand_total = _eval_assignment(cand, item_cost, box)
                    if cand_total < best_total - 1e-12:
                        best_a, best_total = cand, cand_total
                        improved = True
                        break
            if improved:
                break

    return best_a, best_total


def _solve_assignment(item_cost, box):
    """Select an order-level assignment using exact subset search when bounded."""
    K, m = item_cost.shape

    # Exact search over used-facility subsets. Using a facility that is never the
    # cheapest for any item cannot be optimal, but we keep the candidate set
    # bounded by a combination count to avoid excessive per-order work.
    candidates = [k for k in range(K) if any(np.isfinite(item_cost[k, p]) for p in range(m))]
    max_r = min(m, len(candidates))
    total_comb = 0
    for r in range(1, max_r + 1):
        total_comb += comb(len(candidates), r)
        if total_comb > 100000:
            break

    if total_comb <= 100000:
        best = None
        best_total = np.inf
        for r in range(1, max_r + 1):
            for subset in combinations(candidates, r):
                assign = [-1] * m
                var_total = 0.0
                feasible = True
                for p in range(m):
                    best_k = None
                    best_v = np.inf
                    for k in subset:
                        v = item_cost[k, p]
                        if np.isfinite(v) and v < best_v - 1e-12:
                            best_v = v
                            best_k = k
                    if best_k is None:
                        feasible = False
                        break
                    assign[p] = best_k
                    var_total += best_v
                if not feasible:
                    continue
                total = var_total + sum(box[k] for k in subset)
                if total < best_total - 1e-12:
                    best_total = total
                    best = assign
        return best, best_total

    # Fallback heuristic for larger candidate sets.
    def greedy(order):
        used_counts = [0] * K
        assign = [0] * m
        for p in order:
            best_k = -1
            best_delta = np.inf
            for k in range(K):
                cik = item_cost[k, p]
                if not np.isfinite(cik):
                    continue
                delta = cik + (box[k] if used_counts[k] == 0 else 0.0)
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_k = k
            if best_k < 0:
                best_k = 0
            assign[p] = best_k
            used_counts[best_k] += 1
        return assign, _eval_assignment(assign, item_cost, box)

    starts = []
    starts.append([0] * m)

    for k in range(K):
        if all(np.isfinite(item_cost[k, p]) for p in range(m)):
            starts.append([k] * m)

    real_counts = [
        sum(1 for k in range(1, K) if np.isfinite(item_cost[k, p]))
        for p in range(m)
    ]
    orders = [
        list(range(m)),
        sorted(range(m), key=lambda p: real_counts[p]),
    ]

    fallback_costs = item_cost[0, :]
    best_real = [
        min([item_cost[k, p] for k in range(1, K) if np.isfinite(item_cost[k, p])] or [fallback_costs[p]])
        for p in range(m)
    ]
    orders.append(sorted(range(m), key=lambda p: best_real[p] - fallback_costs[p]))

    for order in orders:
        a, _ = greedy(order)
        starts.append(a)

    best = None
    best_total = np.inf
    for a in starts:
        a, total = _local_improve(a, item_cost, box)
        if total < best_total - 1e-12:
            best_total = total
            best = a

    return best, best_total


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape
    R = max(1, int(T) - int(t))

    opp = _get_artifact_opp(artifact, K, I, S, R)
    item_cost, box = _build_effective_costs(inst, j, items, S, opp)
    assignment, _ = _solve_assignment(item_cost, box)

    return {item: int(facility) for item, facility in zip(items, assignment)}