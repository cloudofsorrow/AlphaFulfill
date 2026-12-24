# DISPATCH_STRATEGY:
# The fixed presolve artifact stores capacity-aware expected per-period target rates
# for real facility-item pairs.  We decode a scarcity penalty by comparing live stock
# to the remaining target usage (preferred_rate * remaining periods).  The order-level
# decision minimizes variable cost + decoded scarcity penalty + exact per-order box
# fees.  Exact DP is used whenever the number of reachable used-facility subsets is
# small enough; otherwise a bounded greedy + local-search heuristic is used.  If the
# artifact is missing/corrupt, penalties are zero and the same box-fee-aware decision
# is solved exactly when cheap, otherwise heuristically.

import math
import numpy as np


def _load_artifact(inst, artifact, K, I):
    """Return (preferred_rate, shadow_cap, rate_horizon, ok)."""
    zero = np.zeros((K, I), dtype=np.float64)
    default_horizon = max(1, int(inst.T) - 1)

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zero, 0.0, default_horizon, False

    if not isinstance(data, dict):
        return zero, 0.0, default_horizon, False

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return zero, 0.0, default_horizon, False

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        rate_horizon = int(data.get("rate_horizon", default_horizon))
        if rate_horizon <= 0:
            rate_horizon = default_horizon

        return pref, shadow_cap, rate_horizon, True
    except Exception:
        return zero, 0.0, default_horizon, False


def _decode_penalties(S, pref, shadow_cap, rate_horizon, t, T):
    """Decode preferred_rate into current unit scarcity penalties."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    if shadow_cap <= 0.0:
        return penalties

    future_periods = max(0, min(rate_horizon, int(T) - int(t) - 1))
    if future_periods <= 0:
        return penalties

    target = pref * float(future_periods)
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
    """Exact order-level DP over used-facility masks."""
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

        if not new_costs:
            return {item: 0 for item in items}

        costs, paths = new_costs, new_paths

    best_mask = min(costs, key=costs.get)
    return dict(zip(items, paths[best_mask]))


def _heuristic_assign(items, j, S, c, b, penalties, candidates, K):
    """Bounded greedy + local search for large instances."""

    def total_cost(assign):
        used = set()
        total = 0.0
        for item, k in assign.items():
            used.add(k)
            total += float(c[k, item, j])
            if k > 0:
                total += float(penalties[k, item])
        for k in used:
            total += float(b[k, j])
        return total

    def local_search(current):
        cur_cost = total_cost(current)

        for _ in range(6):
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

            # Move all items from one used facility to another feasible facility.
            used_facs = list(set(current.values()))
            moved = False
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
                        moved = True
                        break
                if moved:
                    break

            if improved:
                continue

            # Pair swaps can improve fixed-fee interactions without oversplitting.
            swap_improved = False
            for idx1, item1 in enumerate(items):
                if swap_improved:
                    break
                k1 = current[item1]
                for item2 in items[idx1 + 1:]:
                    k2 = current[item2]
                    if k1 == k2:
                        continue

                    if k2 > 0 and S[k2, item1] < 0.5:
                        continue
                    if k1 > 0 and S[k1, item2] < 0.5:
                        continue

                    new_assign = current.copy()
                    new_assign[item1] = k2
                    new_assign[item2] = k1
                    nc = total_cost(new_assign)
                    if nc < cur_cost - 1e-12:
                        current = new_assign
                        cur_cost = nc
                        improved = True
                        swap_improved = True
                        break

            if not improved:
                break

        return current, cur_cost

    def greedy(seed_items):
        assign = {}
        used = set()

        for item in seed_items:
            best_k = 0
            best_inc = float("inf")

            for k in candidates[item]:
                inc = float(c[k, item, j])
                if k > 0:
                    inc += float(penalties[k, item])
                if k not in used:
                    inc += float(b[k, j])

                if inc < best_inc - 1e-12 or (
                    inc <= best_inc + 1e-12 and k > 0 and best_k == 0
                ):
                    best_inc = inc
                    best_k = k

            assign[item] = best_k
            used.add(best_k)

        return assign

    def real_cost_max(item):
        vals = [
            float(penalties[k, item]) + float(c[k, item, j])
            for k in candidates[item]
            if k > 0
        ]
        return max(vals) if vals else 0.0

    seeds = [items]
    if len(items) > 1:
        seeds.append(sorted(items, key=real_cost_max, reverse=True))

    best_assign = None
    best_cost = float("inf")

    for seed in seeds:
        current, cur_cost = local_search(greedy(seed))
        if cur_cost < best_cost - 1e-12:
            best_cost = cur_cost
            best_assign = current

    if best_assign is None:
        best_assign = {item: 0 for item in items}

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow_cap, rate_horizon, _ = _load_artifact(inst, artifact, K, I)
    penalties = _decode_penalties(S_arr, pref, shadow_cap, rate_horizon, t, T)
    candidates = _build_candidates(S_arr, items, K)

    # Exact DP is feasible when only a modest number of used-facility subsets can
    # be reached.  K_eff ignores facilities with no relevant stock.
    possible_real = set()
    for item in items:
        for k in candidates[item]:
            if k > 0:
                possible_real.add(k)
    K_eff = len(possible_real)

    m = len(items)
    state_bound = 0
    for r in range(1, min(m, K_eff) + 1):
        state_bound += math.comb(K_eff, r)

    use_exact = state_bound * m * max(1, K_eff) <= 4_000_000

    if use_exact:
        return _exact_assign(items, j, S_arr, c, b, penalties, candidates, K)
    else:
        return _heuristic_assign(items, j, S_arr, c, b, penalties, candidates, K)