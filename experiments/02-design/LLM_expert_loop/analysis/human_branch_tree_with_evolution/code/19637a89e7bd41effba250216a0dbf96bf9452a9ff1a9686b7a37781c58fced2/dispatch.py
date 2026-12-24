# DISPATCH_STRATEGY: The dispatch solves a single-order adjusted-cost facility assignment.
# It decodes the artifact's preferred_rate into per-unit scarcity penalties:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods)).
# It adds these penalties to real-facility variable costs, forbids out-of-stock real
# assignments, and chooses an order-level assignment minimizing adjusted item costs plus
# b[k,j] per facility used. For small K it uses exact subset enumeration over facilities;
# otherwise a greedy/local-search facility-choice heuristic with the same objective.

import numpy as np

_EXACT_MAX_K = 12


def _load_artifact_data(artifact, K, I, T, t):
    """Read and validate the fixed presolve artifact.

    Returns rates (K,I), shadow_cap, rate_horizon. Corrupted or missing artifact
    fields degrade to zero penalty, which is the safe fallback for bad artifacts.
    """
    rates = np.zeros((K, I), dtype=float)
    shadow = 0.0
    rate_horizon = max(1, int(T) - 1)

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return rates, shadow, rate_horizon

    arr = data.get("preferred_rate")
    if arr is not None:
        try:
            a = np.asarray(arr, dtype=float)
            if a.shape == (K, I):
                a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
                rates = np.clip(a, 0.0, None)
        except (TypeError, ValueError):
            pass

    try:
        sc = float(data.get("shadow_cap", 0.0))
        if np.isfinite(sc) and sc > 0.0:
            shadow = sc
    except (TypeError, ValueError):
        pass

    try:
        rh = int(data.get("rate_horizon", max(1, int(T) - 1)))
        if rh > 0:
            rate_horizon = rh
    except (TypeError, ValueError):
        pass

    return rates, shadow, rate_horizon


def _future_periods(t, T, rate_horizon):
    """Number of remaining periods after the current arrival."""
    try:
        T_int = int(T)
        t_int = int(t)
        rh = int(rate_horizon)
    except (TypeError, ValueError):
        T_int = int(T)
        t_int = max(0, int(t))
        rh = max(1, T_int - 1)

    rem = max(1, T_int - t_int - 1)
    return float(max(1, min(rem, rh)))


def _build_cost_matrix(inst, S, items, j, rates, shadow, future_periods):
    """Return adjusted item-to-facility costs and a feasibility mask."""
    K, I = S.shape
    n = len(items)

    c = np.asarray(inst.c, dtype=float)
    adj_cost = np.zeros((K, n), dtype=float)
    feasible = np.zeros((K, n), dtype=bool)

    # Facility 0 is always feasible.
    feasible[0, :] = True
    for idx, item in enumerate(items):
        adj_cost[0, idx] = float(c[0, item, j])

    for k in range(1, K):
        for idx, item in enumerate(items):
            stock = S[k, item]
            if stock > 1e-9:
                feasible[k, idx] = True
                penalty = 0.0
                rate = rates[k, item]
                if rate > 0.0 and shadow > 0.0:
                    target = rate * future_periods
                    if target > 0.0:
                        ratio = float(stock) / target
                        penalty = shadow * max(0.0, 1.0 - ratio)
                adj_cost[k, idx] = float(c[k, item, j]) + penalty
            else:
                feasible[k, idx] = False
                adj_cost[k, idx] = np.inf

    return adj_cost, feasible


def _exact_assignment(items, j, adj_cost, feasible, b_vec):
    """Exact subset enumeration over facilities for small K.

    For each facility subset U, assign every item to the cheapest feasible
    facility in U. The box fee is charged for every facility in U; taking the
    min over all subsets recovers the true order-level optimum because any
    unused facility in U only adds cost and can be removed.
    """
    K, n = adj_cost.shape

    item_masks = []
    for idx in range(n):
        mask = 0
        for k in range(K):
            if feasible[k, idx]:
                mask |= (1 << k)
        item_masks.append(mask)

    best_cost = float("inf")
    best_assign = [0] * n

    for mask in range(1, 1 << K):
        box_cost = 0.0
        for k in range(K):
            if mask & (1 << k):
                box_cost += float(b_vec[k])

        item_cost = 0.0
        assign = [0] * n
        ok = True

        for idx, fm in enumerate(item_masks):
            m = mask & fm
            if m == 0:
                ok = False
                break

            best_k = -1
            best_v = float("inf")
            for k in range(K):
                if m & (1 << k):
                    v = float(adj_cost[k, idx])
                    if v < best_v - 1e-12 or (
                        abs(v - best_v) <= 1e-12 and (best_k < 0 or k < best_k)
                    ):
                        best_v = v
                        best_k = k

            item_cost += best_v
            assign[idx] = best_k

        if ok:
            total = item_cost + box_cost
            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = assign

    return best_assign


def _heuristic_assignment(items, j, adj_cost, feasible, b_vec, rng):
    """Greedy facility addition followed by local search for larger K."""
    K, n = adj_cost.shape

    def assign_with_candidates(cands):
        assign = []
        used = set()
        item_cost = 0.0

        for idx in range(n):
            best_k = -1
            best_v = float("inf")
            for k in cands:
                if feasible[k, idx]:
                    v = float(adj_cost[k, idx])
                    if v < best_v - 1e-12 or (
                        abs(v - best_v) <= 1e-12 and (best_k < 0 or k < best_k)
                    ):
                        best_v = v
                        best_k = k

            if best_k < 0:
                return None, None, None

            assign.append(best_k)
            used.add(best_k)
            item_cost += best_v

        return assign, used, item_cost

    candidates = {0}
    assign, used, item_cost = assign_with_candidates(candidates)
    if assign is None:
        assign = [0] * n
        used = {0}
        item_cost = sum(float(adj_cost[0, idx]) for idx in range(n))

    best_cost = item_cost + sum(float(b_vec[k]) for k in used)

    feasible_ks = [k for k in range(1, K) if bool(np.any(feasible[k, :]))]
    if rng is not None:
        rng.shuffle(feasible_ks)

    changed = True
    while changed:
        changed = False
        best_add = None
        best_add_assign = None
        best_add_used = None
        best_add_cost = best_cost

        for k in feasible_ks:
            if k in candidates:
                continue

            trial_assign, trial_used, trial_item_cost = assign_with_candidates(
                candidates | {k}
            )
            if trial_assign is None:
                continue

            trial_cost = trial_item_cost + sum(float(b_vec[kk]) for kk in trial_used)
            if trial_cost < best_add_cost - 1e-12:
                best_add_cost = trial_cost
                best_add = k
                best_add_assign = trial_assign
                best_add_used = trial_used

        if best_add is not None and best_add_cost < best_cost - 1e-12:
            candidates.add(best_add)
            assign = best_add_assign
            used = best_add_used
            best_cost = best_add_cost
            changed = True

    # Local item moves, allowing moves to previously unused facilities.
    for _ in range(3):
        improved = False
        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old or not feasible[k, idx]:
                    continue

                trial = list(assign)
                trial[idx] = k
                trial_used = set(trial)

                trial_item_cost = 0.0
                for ii, kk in enumerate(trial):
                    trial_item_cost += float(adj_cost[kk, ii])
                trial_cost = trial_item_cost + sum(
                    float(b_vec[kk]) for kk in trial_used
                )

                if trial_cost < best_cost - 1e-12:
                    assign = trial
                    used = trial_used
                    best_cost = trial_cost
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return {int(item): int(k) for item, k in zip(items, assign)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K, I = S_arr.shape

    rates, shadow, rate_horizon = _load_artifact_data(artifact, K, I, T, t)
    future_periods = _future_periods(t, T, rate_horizon)

    adj_cost, feasible = _build_cost_matrix(
        inst, S_arr, items, j, rates, shadow, future_periods
    )
    b_vec = np.asarray(inst.b, dtype=float)[:, j]

    if K <= _EXACT_MAX_K:
        assign_list = _exact_assignment(items, j, adj_cost, feasible, b_vec)
        return {int(item): int(k) for item, k in zip(items, assign_list)}

    return _heuristic_assignment(items, j, adj_cost, feasible, b_vec, rng)