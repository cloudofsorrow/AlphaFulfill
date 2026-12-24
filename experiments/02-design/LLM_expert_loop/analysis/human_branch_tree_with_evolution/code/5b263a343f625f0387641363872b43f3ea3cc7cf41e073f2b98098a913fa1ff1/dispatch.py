# DISPATCH_STRATEGY: Use the presolve artifact's preferred_rate to decode per-unit inventory penalties.
# A deterministic mean-target scarcity penalty and a Poisson safety-stock penalty are ADDED and clipped
# to shadow_cap. Assignment minimizes variable cost + penalty + per-order box fee with order-level local
# search, so facility grouping and box fees are handled explicitly.
import numpy as np

SAFETY_Z = 1.0
SAFETY_WEIGHT = 0.3


def _compute_penalties(inst, S_arr, artifact, t, T):
    """Decode preferred_rate into per-unit real-facility scarcity penalties."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I = S_arr.shape

    art = artifact_data(artifact, default=None)

    pref = np.zeros((K, I), dtype=np.float64)
    shadow_cap = 0.0

    if isinstance(art, dict):
        pref_raw = art.get("preferred_rate", None)
        shadow_raw = art.get("shadow_cap", None)
    else:
        pref_raw = None
        shadow_raw = None

    if pref_raw is not None:
        try:
            arr = np.asarray(pref_raw, dtype=np.float64)
            if arr.shape == (K, I):
                pref[...] = arr
            elif arr.size == K * I:
                pref[...] = arr.reshape(K, I)
            else:
                pref.fill(0.0)
        except Exception:
            pref.fill(0.0)

    pref = np.clip(pref, 0.0, None)
    pref[0, :] = 0.0

    if shadow_raw is not None:
        try:
            shadow_cap = float(np.asarray(shadow_raw).reshape(-1)[0])
        except Exception:
            shadow_cap = 0.0

    if shadow_cap <= 1e-12 or not np.isfinite(shadow_cap):
        # Fallback cap if artifact is missing/corrupt. Still instance-derived.
        if K <= 1:
            shadow_cap = max(float(np.max(b)) if b.size else 0.0, 1e-6)
        else:
            c0 = c[0:1, :, :]
            cr = c[1:, :, :]
            b0 = b[0, :]
            savings = np.maximum(0.0, c0 - cr) + np.maximum(0.0, b0)[None, None, :]
            shadow_cap = max(float(np.max(savings)), 1e-6)

    shadow_cap = max(float(shadow_cap), 1e-6)

    future_periods = max(0, T - t - 1)
    target = pref * future_periods

    penalty = np.zeros((K, I), dtype=np.float64)
    BIG = 1e9 * shadow_cap + 1e9

    if future_periods > 0:
        target_real = target[1:, :]
        stock_real = S_arr[1:, :]

        active = target_real > 1e-12
        denom = np.maximum(target_real, 1e-9)

        det_pen = np.where(
            active,
            shadow_cap * np.clip((target_real - stock_real + 1.0) / denom, 0.0, 1.0),
            0.0,
        )

        safety_target = target_real + SAFETY_Z * np.sqrt(target_real)
        denom_s = np.maximum(safety_target, 1e-9)
        safety_pen = np.where(
            active,
            shadow_cap * SAFETY_WEIGHT * np.clip(
                (safety_target - stock_real + 1.0) / denom_s, 0.0, 1.0
            ),
            0.0,
        )

        # Fixed consistency: ADD the safety-stock penalty, not max.
        penalty[1:, :] = det_pen + safety_pen
        penalty = np.clip(penalty, 0.0, shadow_cap)

    # Stockless real assignments are infeasible without repair.
    penalty[1:, :] = np.where(S_arr[1:, :] <= 1e-12, BIG, penalty[1:, :])

    return penalty


def _order_cost(assign, items, j, c, b, penalty):
    used = set()
    cost = 0.0
    for i in items:
        k = int(assign[i])
        cost += float(c[k, i, j]) + float(penalty[k, i])
        used.add(k)
    for k in used:
        cost += float(b[k, j])
    return cost


def _local_improve(assign, items, j, c, b, penalty, max_passes=6):
    current = dict(assign)
    best_cost = _order_cost(current, items, j, c, b, penalty)
    passes = 0

    while passes < max_passes:
        improved = False

        # Single-item moves.
        for i in items:
            old = current[i]
            for k in range(c.shape[0]):
                if k == old:
                    continue
                cand = dict(current)
                cand[i] = k
                cand_cost = _order_cost(cand, items, j, c, b, penalty)
                if cand_cost < best_cost - 1e-12:
                    current, best_cost = cand, cand_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            passes += 1
            continue

        # Merge all items of one used facility into another facility.
        used_facs = list(set(current.values()))
        for old_k in used_facs:
            old_items = [i for i, k in current.items() if k == old_k]
            if not old_items:
                continue
            for new_k in range(c.shape[0]):
                if new_k == old_k:
                    continue
                cand = dict(current)
                for i in old_items:
                    cand[i] = new_k
                cand_cost = _order_cost(cand, items, j, c, b, penalty)
                if cand_cost < best_cost - 1e-12:
                    current, best_cost = cand, cand_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            passes += 1
            continue

        break

    return current


def _solve_order_assignment(inst, q, j, S_arr, penalty, rng):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    items = list(inst.order_types[q])
    K = c.shape[0]

    if not items:
        return {}

    candidates = []

    # All fallback.
    candidates.append({i: 0 for i in items})

    # All items to a single real facility when stock is positive for every needed item.
    for k in range(1, K):
        if all(S_arr[k, i] > 1e-12 for i in items):
            candidates.append({i: k for i in items})

    # Independent best adjusted variable cost, before box fees.
    assign_ind = {}
    for i in items:
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = float(c[k, i, j]) + float(penalty[k, i])
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif abs(val - best_val) <= 1e-12 and best_k == 0 and k > 0:
                best_k = k
        assign_ind[i] = int(best_k)
    if assign_ind not in candidates:
        candidates.append(assign_ind)

    # Greedy sequential construction with box-fee increments, in two item orders.
    for sort_mode in (False, True):
        order_items = list(items)
        if sort_mode:
            def key(i):
                real_vals = [
                    float(c[k, i, j]) + float(penalty[k, i])
                    for k in range(1, K)
                    if S_arr[k, i] > 1e-12
                ]
                best_real = min(real_vals) if real_vals else float(c[0, i, j]) + float(penalty[0, i])
                fallback_val = float(c[0, i, j]) + float(penalty[0, i])
                return fallback_val - best_real

            order_items.sort(key=key, reverse=True)

        assign = {}
        used = set()
        for i in order_items:
            best_k = 0
            best_inc = float("inf")
            for k in range(K):
                inc = float(c[k, i, j]) + float(penalty[k, i])
                if k not in used:
                    inc += float(b[k, j])
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k
                elif abs(inc - best_inc) <= 1e-12 and best_k == 0 and k > 0:
                    best_k = k
            assign[i] = int(best_k)
            used.add(int(best_k))
        if assign not in candidates:
            candidates.append(assign)

    improved_candidates = []
    for assign in candidates:
        improved = _local_improve(assign, items, j, c, b, penalty)
        if improved not in improved_candidates:
            improved_candidates.append(improved)

    best = None
    best_cost = float("inf")
    for assign in improved_candidates:
        cost = _order_cost(assign, items, j, c, b, penalty)
        if best is None or cost < best_cost - 1e-12:
            best = assign
            best_cost = cost
        elif abs(cost - best_cost) <= 1e-12:
            if rng is not None and hasattr(rng, "integers"):
                if int(rng.integers(0, 2)) == 0:
                    best = assign

    if best is None:
        best = {i: 0 for i in items}

    return {int(i): int(k) for i, k in best.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    S_arr = np.asarray(S, dtype=np.float64)
    penalty = _compute_penalties(inst, S_arr, artifact, t, T)
    allocation = _solve_order_assignment(inst, q, j, S_arr, penalty, rng)
    return allocation