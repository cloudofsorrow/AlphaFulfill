# DISPATCH_STRATEGY: Decode the artifact's preferred_rate back into a per-unit scarcity penalty
# using the same global shadow_cap stored in the artifact. For each real facility-item pair, the
# expected remaining target is preferred_rate[k,i]*(T-t); penalty = shadow_cap*max(0, 1 - stock/target).
# Then solve the order-level assignment (variable cost + penalty + per-facility box fee) over
# facilities with positive stock, using exact subset DP for small cases and bounded local search otherwise.
import numpy as np

def _load_artifact(artifact, K, I):
    if artifact is None:
        return None, None

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    cap_raw = data.get("shadow_cap")
    if pref_raw is None or cap_raw is None:
        return None, None

    try:
        preferred_rate = np.asarray(pref_raw, dtype=np.float64)
        shadow_cap = float(cap_raw)
    except (TypeError, ValueError):
        return None, None

    if preferred_rate.ndim != 2 or preferred_rate.shape[0] != K or preferred_rate.shape[1] != I:
        return None, None
    if not np.isfinite(preferred_rate).all() or not np.isfinite(shadow_cap) or shadow_cap <= 0:
        return None, None

    preferred_rate = np.maximum(preferred_rate, 0.0)
    return preferred_rate, shadow_cap


def _decode_penalties(preferred_rate, shadow_cap, S, remaining_periods):
    penalty = np.zeros_like(S, dtype=np.float64)
    K = S.shape[0]
    if K <= 1 or remaining_periods <= 0:
        return penalty

    stock_real = np.asarray(S[1:, :], dtype=np.float64)
    rate_real = np.asarray(preferred_rate[1:, :], dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        need = rate_real * float(remaining_periods)
        ratio = np.divide(stock_real, need, out=np.ones_like(stock_real), where=need > 0)
        short = 1.0 - ratio
        pen = shadow_cap * np.clip(short, 0.0, 1.0)
        pen = np.where((stock_real > 0) & (need > 0), pen, 0.0)

    penalty[1:, :] = pen
    return penalty


def _build_costs(inst, q, j, S, penalty):
    items = list(inst.order_types[q])
    K = inst.n_facilities
    n = len(items)

    item_cost = np.full((K, n), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        item_cost[0, idx] = float(inst.c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 0:
                item_cost[k, idx] = float(inst.c[k, item, j]) + float(penalty[k, item])

    box = np.array([float(inst.b[k, j]) for k in range(K)], dtype=np.float64)
    return items, item_cost, box


def _assign_exact(items, item_cost, box):
    K = item_cost.shape[0]
    n = item_cost.shape[1]
    if n == 0:
        return {}

    limit = 1 << K
    popcount = [0] * limit
    box_sum = [0.0] * limit

    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        box_sum[mask] = box_sum[prev] + box[k]
        popcount[mask] = popcount[prev] + 1

    best_mask = 1  # facility 0 is always a feasible fallback
    best_cost = float('inf')

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            m = mask
            best_item = float('inf')
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = item_cost[k, idx]
                if val < best_item:
                    best_item = val
                m ^= lsb

            if best_item >= float('inf'):
                feasible = False
                break

            total += best_item
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = float('inf')
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_cost[k, idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m ^= lsb
        assign[item] = int(best_k)

    return assign


def _assign_greedy(items, item_cost, box):
    K = item_cost.shape[0]
    n = item_cost.shape[1]
    pos = {item: idx for idx, item in enumerate(items)}

    assign = {}
    used = set()

    # Cheap order-aware construction: charge box fee only when a facility is first used.
    for idx, item in enumerate(items):
        best_k = 0
        best_val = float('inf')
        for k in range(K):
            val = item_cost[k, idx]
            if val < float('inf'):
                val += 0.0 if k in used else box[k]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for item, k in a.items():
            total += item_cost[k, pos[item]]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    # Bounded local search: single-item reassignments and facility-group moves.
    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                if item_cost[k, idx] >= float('inf'):
                    continue

                new_assign = assign.copy()
                new_assign[item] = int(k)
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for item in items_old:
                    if item_cost[new_k, pos[item]] >= float('inf'):
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = int(new_k)

                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S)
    K = inst.n_facilities
    I = S.shape[1]

    preferred_rate, shadow_cap = _load_artifact(artifact, K, I)
    if preferred_rate is None or shadow_cap is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        remaining_periods = max(0, int(T) - int(t))
        penalty = _decode_penalties(preferred_rate, shadow_cap, S, remaining_periods)

    items, item_cost, box = _build_costs(inst, q, j, S, penalty)

    # Exact subset DP is used only when the per-order work is bounded.
    if K <= 12 and (1 << K) * item_cost.shape[1] <= 200000:
        return _assign_exact(items, item_cost, box)

    return _assign_greedy(items, item_cost, box)