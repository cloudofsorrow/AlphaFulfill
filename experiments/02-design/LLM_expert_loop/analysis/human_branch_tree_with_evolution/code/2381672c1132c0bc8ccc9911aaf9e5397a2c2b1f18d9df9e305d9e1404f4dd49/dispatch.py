# DISPATCH_STRATEGY: Use the presolve artifact (preferred_rate, shadow_cap) as a
# future-scarcity signal. For a current order we compute a per-unit penalty for
# using real stock below its remaining target:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, T - t - 1) (periods after the current order).
# Then we solve the current order's complete facility-location problem:
#   sum_i (c[k,i,j] + penalty[k,i]) + sum_{used k} b[k,j]
# exactly when the facility/order size is small, otherwise by deterministic
# heuristic + local search. Box fees are charged once per used facility.

import itertools
import numpy as np

def _decode_guidance(artifact, inst, S):
    """Return (preferred_rate, shadow_cap, ok) from Artifact, or None if unusable."""
    K, I = S.shape
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None, 0.0, False

    pr = data.get("preferred_rate")
    sc = data.get("shadow_cap")
    if pr is None or sc is None:
        return None, 0.0, False

    try:
        pr = np.asarray(pr, dtype=np.float64)
        sc = float(sc)
    except Exception:
        return None, 0.0, False

    if pr.shape != (K, I) or not np.isfinite(pr).all() or not np.isfinite(sc) or sc <= 0:
        return None, 0.0, False

    pr = np.clip(pr, 0.0, None)
    pr[0, :] = 0.0
    return pr, sc, True


def _compute_item_costs(inst, items, j, S, pr, sc, future_periods):
    """Return item_cost[pos,k] = variable cost + scarcity penalty for one unit.

    Infeasible real facilities (zero stock) are marked with +inf.
    """
    K, I = S.shape
    c_arr = np.asarray(inst.c, dtype=np.float64)
    m = len(items)
    costs = np.full((m, K), np.inf, dtype=np.float64)

    for pos, item in enumerate(items):
        for k in range(K):
            if k > 0 and S[k, item] <= 0:
                continue

            cost = float(c_arr[k, item, j])

            if k > 0 and pr is not None and future_periods > 0:
                rate = float(pr[k, item])
                stock = float(S[k, item])
                if rate > 1e-12 and stock > 0:
                    target = rate * future_periods
                    if target > 1e-12 and stock < target:
                        cost += sc * (1.0 - stock / target)

            costs[pos, k] = cost

    return costs


def _assignment_cost(item_costs, assign, b_j):
    """Cost of a complete assignment, including box fees only for used facilities."""
    total = sum(float(b_j[k]) for k in set(assign))
    for pos, k in enumerate(assign):
        total += item_costs[pos, k]
    return total


def _solve_order_assignment(item_costs, b_j):
    """Solve the fixed-charge facility assignment for the current order."""
    K = item_costs.shape[1]
    m = item_costs.shape[0]
    if m == 0:
        return []

    best_assign = [0] * m
    best_cost = np.inf

    # Exact subset enumeration when 2^K is not too large.
    if (1 << K) <= 100000:
        for mask in range(1, 1 << K):
            subset = [k for k in range(K) if (mask >> k) & 1]
            if not subset:
                continue

            assign = []
            item_total = 0.0
            feasible = True

            for pos in range(m):
                best_k = -1
                best_v = np.inf
                for k in subset:
                    v = item_costs[pos, k]
                    if v < best_v - 1e-12 or (abs(v - best_v) <= 1e-12 and k < best_k):
                        best_k = k
                        best_v = v

                if best_k < 0 or not np.isfinite(best_v):
                    feasible = False
                    break

                assign.append(best_k)
                item_total += best_v

            if not feasible:
                continue

            used_k = set(assign)
            total = item_total + sum(float(b_j[k]) for k in used_k)

            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = assign

        return best_assign

    # Exact assignment enumeration when the search space is still moderate.
    if pow(K, m) <= 100000:
        for assign_tuple in itertools.product(range(K), repeat=m):
            if any(not np.isfinite(item_costs[pos, k]) for pos, k in enumerate(assign_tuple)):
                continue
            total = _assignment_cost(item_costs, assign_tuple, b_j)
            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = list(assign_tuple)
        return best_assign

    # Deterministic heuristic for very large cases.
    candidates = []

    # All fallback.
    candidates.append([0] * m)

    # All items to a single facility, if feasible.
    for k in range(K):
        if all(np.isfinite(item_costs[pos, k]) for pos in range(m)):
            candidates.append([k] * m)

    # Greedy sequential assignment with one-time box fee awareness.
    used = set()
    greedy = []
    for pos in range(m):
        best_k = -1
        best_inc = np.inf
        for k in range(K):
            v = item_costs[pos, k]
            if not np.isfinite(v):
                continue
            inc = v + (float(b_j[k]) if k not in used else 0.0)
            if inc < best_inc - 1e-12 or (abs(inc - best_inc) <= 1e-12 and k < best_k):
                best_k = k
                best_inc = inc

        if best_k < 0:
            best_k = 0
        greedy.append(best_k)
        used.add(best_k)

    candidates.append(greedy)

    # Local search from each candidate.
    for cand in candidates:
        current = list(cand)
        current_cost = _assignment_cost(item_costs, current, b_j)
        improved = True

        while improved:
            improved = False
            for pos in range(m):
                old = current[pos]
                for k in range(K):
                    if k == old or not np.isfinite(item_costs[pos, k]):
                        continue
                    trial = current[:]
                    trial[pos] = k
                    trial_cost = _assignment_cost(item_costs, trial, b_j)

                    if trial_cost < current_cost - 1e-12:
                        current = trial
                        current_cost = trial_cost
                        improved = True
                        break
                if improved:
                    break

        if current_cost < best_cost - 1e-12:
            best_cost = current_cost
            best_assign = current

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape
    b_j = np.asarray(inst.b, dtype=np.float64)[:, j]

    preferred_rate, shadow_cap, _ = _decode_guidance(artifact, inst, S)

    # Future periods after the current order.
    future_periods = max(0, int(T) - int(t) - 1)

    item_costs = _compute_item_costs(
        inst, items, j, S, preferred_rate, shadow_cap, future_periods
    )

    assign = _solve_order_assignment(item_costs, b_j)

    return {items[pos]: int(assign[pos]) for pos in range(len(items))}