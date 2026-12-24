# DISPATCH_STRATEGY: decode the presolved preferred_rate/shadow_cap artifact into scarcity
# penalties for real inventory, using only future periods after the current order. Then solve a
# per-order facility-location problem: exact subset DP for small orders, exact facility-subset
# enumeration for moderate-facility instances, and local-search fallback otherwise. The artifact
# is the primary scarcity signal; when it is malformed, the penalty contribution is zero.

import numpy as np


def _decode_artifact(artifact, K, I):
    """Sanitize preferred_rate, shadow_cap, and rate_horizon from the artifact."""
    data = None
    if artifact is not None:
        try:
            data = artifact_data(artifact, default=None)
        except Exception:
            data = None

    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64), 0.0, 1

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            pref = np.zeros((K, I), dtype=np.float64)
        else:
            pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
            pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        rate_horizon = int(data.get("rate_horizon", 1))
        if not np.isfinite(rate_horizon) or rate_horizon < 1:
            rate_horizon = 1

        return pref, shadow_cap, rate_horizon
    except Exception:
        return np.zeros((K, I), dtype=np.float64), 0.0, 1


def _build_costs(inst, q, j, S, pref, shadow_cap, rate_horizon, t, T):
    """Build effective variable costs for the current order.

    The scarcity penalty is based on future periods *after* the current order,
    up to the encoded rate_horizon. This avoids penalizing inventory use on the
    final period when no future arrivals remain.
    """
    K = int(inst.n_facilities)
    items = list(inst.order_types[q])
    m = len(items)

    future_after = int(T) - int(t) - 1
    future_after = max(0, future_after)
    future_after = min(future_after, int(rate_horizon))

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    V = np.zeros((m, K), dtype=np.float64)

    for idx, item in enumerate(items):
        item = int(item)
        jj = int(j)

        # Facility 0 is always available and never scarcity-penalized.
        V[idx, 0] = c_arr[0, item, jj]

        for k in range(1, K):
            if S_arr[k, item] <= 0.0:
                V[idx, k] = 1e30
                continue

            v = float(c_arr[k, item, jj])

            rate = pref[k, item] if k < pref.shape[0] and item < pref.shape[1] else 0.0
            if future_after > 0 and rate > 1e-12:
                target = rate * future_after
                if target > 1e-12:
                    shortage = 1.0 - S_arr[k, item] / target
                    if shortage > 0.0:
                        v += shadow_cap * shortage

            V[idx, k] = v

    bvec = np.asarray(b_arr[:, jj], dtype=np.float64)
    return V, bvec, items


def _assignment_cost(V, bvec, assign):
    """Variable plus used-facility box fees for a candidate assignment."""
    total = 0.0
    used = set()
    for i, k in enumerate(assign):
        total += V[i, k]
        used.add(k)
    total += sum(bvec[k] for k in used)
    return float(total)


def _local_improve_assignment(V, bvec, assign):
    """Improve an assignment by single-item moves and full-facility merges."""
    m, K = V.shape
    current = list(assign)
    cur_cost = _assignment_cost(V, bvec, current)

    improved = True
    while improved:
        improved = False

        # Single-item move.
        for i in range(m):
            old = current[i]
            for k in range(K):
                if k == old or V[i, k] >= 1e30:
                    continue
                trial = current.copy()
                trial[i] = k
                trial_cost = _assignment_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from one used facility to another facility.
        used = set(current)
        for old in list(used):
            items_old = [i for i, k in enumerate(current) if k == old]
            for new in range(K):
                if new == old:
                    continue
                trial = current.copy()
                feasible = True
                for i in items_old:
                    if V[i, new] >= 1e30:
                        feasible = False
                        break
                    trial[i] = new
                if not feasible:
                    continue
                trial_cost = _assignment_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    return current


def _solve_order(V, bvec):
    """Solve the order-level assignment problem.

    For small orders, this uses an exact subset DP over items. For moderate
    real-facility counts, it enumerates facility subsets exactly. For large
    orders with many facilities, it falls back to a fast local search.
    """
    m, K = V.shape
    if m == 0:
        return []

    # Exact partition DP over item subsets.
    if m <= 10:
        size = 1 << m
        lsb_index = [0] * size
        for i in range(m):
            lsb_index[1 << i] = i

        F = np.full(size, 1e30, dtype=np.float64)
        block_fac = np.zeros(size, dtype=np.int64)

        for k in range(K):
            sums = np.zeros(size, dtype=np.float64)
            for mask in range(1, size):
                lsb = mask & -mask
                idx = lsb_index[lsb]
                sums[mask] = sums[mask ^ lsb] + V[idx, k]
                val = sums[mask] + bvec[k]
                if val < F[mask]:
                    F[mask] = val
                    block_fac[mask] = k

        dp = np.full(size, 1e30, dtype=np.float64)
        prev = np.zeros(size, dtype=np.int64)
        dp[0] = 0.0

        for mask in range(1, size):
            sub = mask
            best = 1e30
            best_sub = 0
            while sub:
                cand = dp[mask ^ sub] + F[sub]
                if cand < best:
                    best = cand
                    best_sub = sub
                sub = (sub - 1) & mask
            dp[mask] = best
            prev[mask] = best_sub

        if dp[size - 1] < 1e30:
            assign = [0] * m
            mask = size - 1
            while mask:
                sub = int(prev[mask])
                if sub == 0:
                    break
                k = int(block_fac[sub])
                s = sub
                while s:
                    lsb = s & -s
                    idx = lsb_index[lsb]
                    assign[idx] = k
                    s ^= lsb
                mask ^= sub
            return assign

    # Exact enumeration over used-facility subsets when real-facility count is small.
    R = K - 1
    if R <= 12:
        best_assign = None
        best_total = 1e30

        for mask_real in range(1 << R):
            for include0 in (0, 1):
                allowed = []
                if include0:
                    allowed.append(0)
                for k in range(1, K):
                    if mask_real & (1 << (k - 1)):
                        allowed.append(k)

                if not allowed:
                    continue

                assign = []
                total_var = 0.0
                feasible = True

                for i in range(m):
                    best_k = allowed[0]
                    best_v = V[i, best_k]

                    for k in allowed[1:]:
                        v = V[i, k]
                        if v < best_v - 1e-12:
                            best_k = k
                            best_v = v
                        elif abs(v - best_v) <= 1e-12 and k < best_k:
                            best_k = k
                            best_v = v

                    if best_v >= 1e30:
                        feasible = False
                        break

                    assign.append(best_k)
                    total_var += best_v

                if not feasible:
                    continue

                total = total_var + sum(bvec[k] for k in allowed)
                if total < best_total - 1e-12:
                    best_total = total
                    best_assign = assign

        if best_assign is not None:
            return best_assign

    # Large-order fallback: build diverse initials and locally improve them.
    candidates = [[0] * m]
    for k in range(1, K):
        feasible = True
        for i in range(m):
            if V[i, k] >= 1e30:
                feasible = False
                break
        if feasible:
            candidates.append([k] * m)

    assign = []
    used = set()
    for i in range(m):
        best_k = 0
        best_inc = V[i, 0] + (bvec[0] if 0 not in used else 0.0)
        for k in range(1, K):
            if V[i, k] >= 1e30:
                continue
            inc = V[i, k] + (bvec[k] if k not in used else 0.0)
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k
            elif abs(inc - best_inc) <= 1e-12 and k < best_k:
                best_inc = inc
                best_k = k
        assign.append(best_k)
        used.add(best_k)
    candidates.append(assign)

    best_assign = None
    best_cost = 1e30
    for cand in candidates:
        cand = _local_improve_assignment(V, bvec, cand)
        cost = _assignment_cost(V, bvec, cand)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = cand

    return best_assign if best_assign is not None else [0] * m


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for order type q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(np.asarray(S).shape[1])

    pref, shadow_cap, rate_horizon = _decode_artifact(artifact, K, I)
    V, bvec, items = _build_costs(inst, q, j, S, pref, shadow_cap, rate_horizon, t, T)

    assign = _solve_order(V, bvec)

    return {int(item): int(assign[i]) for i, item in enumerate(items)}