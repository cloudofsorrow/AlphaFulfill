# DISPATCH_STRATEGY: Decode the artifact's preferred_rate into a scarcity penalty using
# penalty = shadow_cap * max(0, 1 - S / (preferred_rate * future_periods)),
# where future_periods = max(0, rate_horizon - t - 1) (periods after the current order).
# Then solve an order-level assignment minimizing exact current variable cost + exact per-order
# box fees + scarcity penalties. Exact subset enumeration is used when bounded; otherwise a
# deterministic greedy/local-search heuristic is used.

import numpy as np
import itertools
import math

LARGE = 1e30


def _assignment_cost(assign_idx, costs, box_arr):
    total = 0.0
    used = 0
    for pos, idx in enumerate(assign_idx):
        total += costs[pos, idx]
        used |= 1 << idx
    mm = used
    while mm:
        lsb = mm & -mm
        idx = lsb.bit_length() - 1
        total += box_arr[idx]
        mm ^= lsb
    return total


def _load_and_penalize(artifact, S, items, t, K, I):
    data = artifact_data(artifact, None)
    pref = None
    shadow = None
    rate_horizon = None

    if isinstance(data, dict):
        try:
            raw = data.get("preferred_rate")
            if raw is not None:
                pref = np.asarray(raw, dtype=np.float64)
                if pref.ndim != 2 or pref.shape[0] != K or pref.shape[1] != I:
                    pref = None

            shadow = float(data.get("shadow_cap", 0.0))
            rate_horizon = int(data.get("rate_horizon", 0))

            if not np.isfinite(shadow) or shadow < 0.0 or rate_horizon <= 0:
                pref = None

            if pref is not None:
                pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
                pref = np.maximum(pref, 0.0)
        except Exception:
            pref = None
            shadow = None
            rate_horizon = None

    m = len(items)
    pen = np.zeros((K, m), dtype=np.float64)
    future_periods = 0

    if pref is not None and shadow is not None and rate_horizon is not None:
        future_periods = max(0, int(rate_horizon) - int(t) - 1)
        if future_periods > 0 and shadow > 0.0:
            for pos, item in enumerate(items):
                for k in range(1, K):
                    rate = float(pref[k, item])
                    if rate > 1e-12 and S[k, item] > 0:
                        target = rate * future_periods
                        if target > 0:
                            pen[k, pos] = shadow * max(
                                0.0, 1.0 - float(S[k, item]) / target
                            )

    return pen, future_periods


def _build_item_costs(inst, items, j, S, penalty):
    def safe_float(x):
        try:
            v = float(x)
        except Exception:
            return LARGE
        if not np.isfinite(v):
            return LARGE
        return v

    K = S.shape[0]
    m = len(items)

    eligible = [0]
    for k in range(1, K):
        if any(S[k, item] > 0 for item in items):
            eligible.append(k)

    E = len(eligible)
    costs = np.full((m, E), LARGE, dtype=np.float64)

    for pos, item in enumerate(items):
        for idx, k in enumerate(eligible):
            if k == 0:
                costs[pos, idx] = safe_float(inst.c[0, item, j])
            else:
                if S[k, item] > 0:
                    costs[pos, idx] = safe_float(inst.c[k, item, j]) + penalty[k, pos]

    box_arr = np.array([safe_float(inst.b[k, j]) for k in eligible], dtype=np.float64)
    return eligible, costs, box_arr


def _solve_exact_combinations(eligible, costs, box_arr, max_combinations=250000):
    E = len(eligible)
    m = costs.shape[0]
    max_r = min(m, E)

    total_combos = 0
    for r in range(1, max_r + 1):
        total_combos += math.comb(E, r)

    if total_combos > max_combinations:
        return None

    best_cost = LARGE * 1000.0
    best_assign = None

    for r in range(1, max_r + 1):
        for subset in itertools.combinations(range(E), r):
            total = 0.0
            assign_pos = [0] * m
            used = 0
            feasible = True

            for pos in range(m):
                best_idx = -1
                best_v = LARGE * 1000.0
                for idx in subset:
                    v = costs[pos, idx]
                    if v < best_v - 1e-12 or (abs(v - best_v) <= 1e-12 and idx < best_idx):
                        best_v = v
                        best_idx = idx

                if best_idx < 0:
                    feasible = False
                    break

                assign_pos[pos] = best_idx
                used |= 1 << best_idx
                total += best_v

            if not feasible:
                continue

            mm = used
            while mm:
                lsb = mm & -mm
                idx = lsb.bit_length() - 1
                total += box_arr[idx]
                mm ^= lsb

            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = assign_pos[:]

    return best_assign


def _solve_heuristic(eligible, costs, box_arr):
    E = len(eligible)
    m = costs.shape[0]

    def greedy(order):
        assign = [0] * m
        used = 0
        for pos in order:
            best_idx = -1
            best_inc = LARGE * 1000.0
            for idx in range(E):
                inc = costs[pos, idx]
                if not (used >> idx) & 1:
                    inc += box_arr[idx]
                if inc < best_inc - 1e-12 or (abs(inc - best_inc) <= 1e-12 and idx < best_idx):
                    best_inc = inc
                    best_idx = idx
            if best_idx < 0:
                best_idx = 0
            assign[pos] = best_idx
            used |= 1 << best_idx
        return assign

    def local_search(assign):
        current = list(assign)
        current_cost = _assignment_cost(current, costs, box_arr)
        improved = True

        while improved:
            improved = False
            for pos in range(m):
                old = current[pos]
                for new_idx in range(E):
                    if new_idx == old:
                        continue
                    trial = current[:]
                    trial[pos] = new_idx
                    trial_cost = _assignment_cost(trial, costs, box_arr)
                    if trial_cost < current_cost - 1e-12:
                        current = trial
                        current_cost = trial_cost
                        improved = True
                        break
                if improved:
                    break

        return current

    candidates = [[0] * m]

    for idx in range(1, E):
        assign = [idx] * m
        if all(costs[pos, idx] < LARGE - 1.0 for pos in range(m)):
            candidates.append(assign)

    candidates.append(greedy(list(range(m))))

    if E > 1:
        order = sorted(
            range(m),
            key=lambda p: float(np.max(costs[p, 1:]) - np.min(costs[p, 1:])),
            reverse=True,
        )
    else:
        order = list(range(m))

    candidates.append(greedy(order))

    best_assign = None
    best_cost = LARGE * 1000.0

    for cand in candidates:
        improved = local_search(cand)
        c = _assignment_cost(improved, costs, box_arr)
        if c < best_cost - 1e-12:
            best_cost = c
            best_assign = improved

    if best_assign is None:
        return [0] * m

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    penalty, _ = _load_and_penalize(artifact, S_arr, items, t, K, I)

    eligible, costs, box_arr = _build_item_costs(inst, items, j, S_arr, penalty)

    assign_idx = _solve_exact_combinations(eligible, costs, box_arr)
    if assign_idx is None:
        assign_idx = _solve_heuristic(eligible, costs, box_arr)

    if assign_idx is None or len(assign_idx) != len(items):
        return {int(item): 0 for item in items}

    return {
        int(item): int(eligible[assign_idx[pos]])
        for pos, item in enumerate(items)
    }