# DISPATCH_STRATEGY:
# The fixed presolve artifact stores capacity-aware expected per-period target rates
# for real facility-item pairs.  During dispatch we decode a scarcity penalty from
# preferred_rate and shadow_cap: if current stock is below the remaining expected
# target usage, a real facility-item pair is penalized.  The order-level decision
# minimizes (current variable cost + decoded scarcity penalty + exact per-order box
# fees).  Exact DP is used when K and the order size make it cheap; otherwise a
# bounded greedy + local-search order-level heuristic is used.  All decisions are
# made from the current live stock S, the current order (q,j), t, T, and the decoded
# artifact.  The artifact is the primary signal through the decoded penalties; if it
# is missing/corrupt, penalties are zero and the policy falls back to myopic exact
# box-fee-aware assignment.

import numpy as np


def _load_artifact(inst, artifact, K, I):
    """Return (preferred_rate, shadow_cap).  Zero/empty if artifact is bad."""
    zero = np.zeros((K, I), dtype=np.float64)
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zero, 0.0

    if not isinstance(data, dict):
        return zero, 0.0

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return zero, 0.0

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        return pref, shadow_cap
    except Exception:
        return zero, 0.0


def _decode_penalties(S, pref, shadow_cap, t, T):
    """Decode preferred_rate into unit scarcity penalties for real facilities."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0, int(T) - int(t) - 1)
    if future_periods <= 0 or shadow_cap <= 0.0:
        return penalties

    target = pref * future_periods
    denom = np.maximum(target, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        shortage = np.maximum(0.0, 1.0 - S / denom)

    shortage = np.nan_to_num(shortage, nan=0.0, posinf=0.0, neginf=0.0)
    penalties = shadow_cap * shortage
    penalties[0, :] = 0.0
    penalties = np.clip(penalties, 0.0, shadow_cap)
    return penalties


def _build_candidates(S, items, K):
    """Fallback plus all real facilities with positive stock for each item."""
    candidates = {}
    for item in items:
        cand = [0]
        for k in range(1, K):
            if S[k, item] > 0.5:
                cand.append(k)
        candidates[item] = cand
    return candidates


def _exact_assign(items, j, S, c, b, penalties, candidates, K):
    """Exact DP over used-facility masks for small K/order size."""
    INF = 1e100
    costs = {0: 0.0}
    paths = {0: ()}

    for item in items:
        new_costs = {}
        new_paths = {}
        item_cands = candidates[item]

        for mask, cur_cost in costs.items():
            for k in item_cands:
                if k > 0 and S[k, item] < 0.5:
                    continue

                new_mask = mask | (1 << k)
                inc = float(c[k, item, j])
                if k > 0:
                    inc += float(penalties[k, item])

                if not (mask & (1 << k)):
                    inc += float(b[k, j])

                nc = cur_cost + inc
                old = new_costs.get(new_mask)
                if old is None or nc < old - 1e-12:
                    new_costs[new_mask] = nc
                    new_paths[new_mask] = paths[mask] + (k,)

        costs = new_costs
        paths = new_paths

    best_mask = min(costs, key=costs.get)
    return dict(zip(items, paths[best_mask]))


def _heuristic_assign(items, j, S, c, b, penalties, candidates, K):
    """Greedy + local search for large K/order size."""
    def total_cost(assign):
        used = set(assign.values())
        total = sum(float(b[k, j]) for k in used)
        for item, k in assign.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(penalties[k, item])
        return total

    # Greedy initial order-level assignment.
    assign = {}
    used = set()
    for item in items:
        best_k = 0
        best_inc = float("inf")
        for k in candidates[item]:
            inc = float(c[k, item, j])
            if k > 0:
                inc += float(penalties[k, item])
            if k not in used:
                inc += float(b[k, j])

            if inc < best_inc - 1e-12 or (inc <= best_inc + 1e-12 and k > 0 and best_k == 0):
                best_inc = inc
                best_k = k

        assign[item] = best_k
        used.add(best_k)

    current = assign
    cur_cost = total_cost(current)

    for _ in range(5):
        improved = False

        # Single-item moves.
        for item in items:
            old_k = current[item]
            for k in candidates[item]:
                if k == old_k:
                    continue
                new_assign = current.copy()
                new_assign[item] = k
                nc = total_cost(new_assign)
                if nc < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = nc
                    improved = True

        if improved:
            continue

        # Move all items currently at one facility to another feasible facility.
        used_facs = set(current.values())
        for old_k in used_facs:
            old_items = [it for it, k in current.items() if k == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for it in old_items:
                    if new_k > 0 and S[new_k, it] < 0.5:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = current.copy()
                for it in old_items:
                    new_assign[it] = new_k

                nc = total_cost(new_assign)
                if nc < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = nc
                    improved = True

        if not improved:
            break

    return current


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow_cap = _load_artifact(inst, artifact, K, I)
    penalties = _decode_penalties(S_arr, pref, shadow_cap, t, T)
    candidates = _build_candidates(S_arr, items, K)

    use_exact = (
        K <= 15
        and (1 << K) * len(items) * max(1, K) <= 3_000_000
    )

    if use_exact:
        return _exact_assign(items, j, S_arr, c, b, penalties, candidates, K)
    else:
        return _heuristic_assign(items, j, S_arr, c, b, penalties, candidates, K)