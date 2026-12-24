# DISPATCH_STRATEGY: Decode the presolve artifact into per-facility-item scarcity penalties.
# For each order, build penalty-adjusted per-item costs and solve the complete order-level
# assignment problem with actual per-order box fees. Small facility counts are solved exactly
# via subset enumeration; larger counts use candidate generation plus bounded open/close/single
# moves. Fallback box fee is charged only if fallback is actually used.

import numpy as np


def _load_penalty_params_from_artifact(inst, artifact):
    """Return penalty_params as (K, I, 2) float64, or zeros if artifact is invalid."""
    K, I = inst.S.shape
    zeros = np.zeros((K, I, 2), dtype=np.float64)

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zeros

    if not isinstance(data, dict):
        return zeros

    try:
        raw = data.get("penalty_params")
        if raw is None:
            return zeros

        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != (K, I, 2):
            return zeros
        if not np.all(np.isfinite(arr)):
            return zeros

        rate_h_raw = data.get("rate_horizon")
        if rate_h_raw is None:
            return zeros

        # int(inf) / int(nan) raises OverflowError/ValueError; corrupted metadata must not crash.
        rate_horizon = int(rate_h_raw)
        if rate_horizon <= 0:
            return zeros

        fids = data.get("facility_ids")
        iids = data.get("item_ids")
        if fids is not None and np.asarray(fids).shape != (K,):
            return zeros
        if iids is not None and np.asarray(iids).shape != (I,):
            return zeros

        return arr
    except (OverflowError, ValueError, TypeError):
        return zeros
    except Exception:
        return zeros


def _build_item_adj(inst, S_arr, penalty_params, j, t, T, items):
    """Penalty-adjusted cost per item: c[k,i,j] + scarcity_penalty; infeasible real cells are INF."""
    c_arr = np.asarray(inst.c, dtype=np.float64)
    K = c_arr.shape[0]
    m = len(items)
    item_adj = np.array(c_arr[:, items, j], dtype=np.float64, copy=True)

    # The guidance requires the final-period penalty to be exactly zero.
    if int(t) < int(T) - 1:
        remaining = max(1, int(T) - int(t))
        for k in range(1, K):
            for idx, item in enumerate(items):
                shadow = float(penalty_params[k, item, 1])
                if shadow <= 0.0:
                    continue
                rate = float(penalty_params[k, item, 0])
                if rate > 1e-12:
                    target = rate * remaining
                    scarcity = max(0.0, 1.0 - float(S_arr[k, item]) / max(target, 1e-12))
                else:
                    scarcity = 0.0
                item_adj[k, idx] += shadow * scarcity

    INF = 1e100
    for k in range(1, K):
        for idx, item in enumerate(items):
            if S_arr[k, item] <= 0.0:
                item_adj[k, idx] = INF

    return item_adj


def _solve_exact_subset(item_adj, b_j, K, max_ops=2500000):
    """Exact subset enumeration for small K. Returns a facility list or None if too large."""
    m = item_adj.shape[1]
    if m == 0:
        return []

    full = 1 << K
    if full * (m + 1) > max_ops:
        return None

    INF = 1e100

    # Precompute lsb bit and remaining mask for each mask.
    bit_k = np.empty(full, dtype=np.int32)
    rest = np.empty(full, dtype=np.int32)
    bit_k[0] = 0
    rest[0] = 0
    for mask in range(1, full):
        lsb = mask & -mask
        bit_k[mask] = lsb.bit_length() - 1
        rest[mask] = mask ^ lsb

    # item_sum[mask] = sum_i min_{k in mask} item_adj[k, i]
    item_sum = np.zeros(full, dtype=np.float64)
    best = np.empty(full, dtype=np.float64)
    best[0] = INF

    for idx in range(m):
        for mask in range(1, full):
            prev = best[rest[mask]]
            val = item_adj[bit_k[mask], idx]
            best[mask] = prev if prev < val else val
        item_sum += best

    # Box fee for the used facility set.
    box_cost = np.zeros(full, dtype=np.float64)
    for mask in range(1, full):
        box_cost[mask] = box_cost[rest[mask]] + b_j[bit_k[mask]]

    total = item_sum + box_cost
    best_mask = int(np.argmin(total))
    if not np.isfinite(total[best_mask]):
        return None

    # Reconstruct. If there is a tie, prefer a real facility over fallback.
    assign = []
    for idx in range(m):
        best_k = -1
        best_v = INF
        for k in range(K):
            if (best_mask >> k) & 1:
                val = item_adj[k, idx]
                if val < best_v - 1e-12:
                    best_v = val
                    best_k = k
                elif abs(val - best_v) <= 1e-12 and best_k == 0 and k > 0:
                    best_k = k
        if best_k < 0:
            best_k = 0
        assign.append(best_k)

    return assign


def _solve_large_order(item_adj, b_j, K):
    """Bounded candidate/local-search solver for larger K."""
    m = item_adj.shape[1]
    if m == 0:
        return []

    INF = 1e100

    def eval_assign(assign):
        var = 0.0
        used = set()
        for idx, k in enumerate(assign):
            val = item_adj[k, idx]
            if val >= INF / 2:
                return INF
            var += val
            used.add(k)
        return var + sum(b_j[k] for k in used)

    candidates = []
    seen = set()

    def add_candidate(assign):
        tup = tuple(assign)
        if tup in seen:
            return
        seen.add(tup)
        cost = eval_assign(assign)
        if cost < INF / 2:
            candidates.append((tup, cost))

    # Single-facility candidates, including every real facility able to cover the order.
    for k in range(K):
        if all(item_adj[k, idx] < INF / 2 for idx in range(m)):
            add_candidate([k] * m)

    # Independent per-item cheapest, ignoring box fees.
    assign = []
    for idx in range(m):
        best_k = -1
        best_v = INF
        for k in range(K):
            val = item_adj[k, idx]
            if val < best_v - 1e-12:
                best_v = val
                best_k = k
            elif abs(val - best_v) <= 1e-12 and best_k == 0 and k > 0:
                best_k = k
        if best_k < 0:
            best_k = 0
        assign.append(best_k)
    add_candidate(assign)

    # Greedy marginal assignment, including box fee only when a facility is newly opened.
    assign = []
    used = set()
    for idx in range(m):
        best_k = -1
        best_v = INF
        for k in range(K):
            val = item_adj[k, idx]
            if val >= INF / 2:
                continue
            cand = val + (0.0 if k in used else b_j[k])
            if cand < best_v - 1e-12:
                best_v = cand
                best_k = k
            elif abs(cand - best_v) <= 1e-12 and best_k == 0 and k > 0:
                best_k = k
        if best_k < 0:
            best_k = 0
        assign.append(best_k)
        used.add(best_k)
    add_candidate(assign)

    # For moderate K, also try exact best assignment restricted to every pair of facilities.
    if K <= 30:
        for a in range(K):
            for b in range(a + 1, K):
                assign = []
                for idx in range(m):
                    va = item_adj[a, idx]
                    vb = item_adj[b, idx]
                    if vb < va - 1e-12:
                        assign.append(b)
                    elif va < vb - 1e-12:
                        assign.append(a)
                    else:
                        if a == 0 and b > 0:
                            assign.append(b)
                        elif b == 0 and a > 0:
                            assign.append(a)
                        else:
                            assign.append(a)
                add_candidate(assign)

    def local_improve(assign_in):
        current = list(assign_in)
        cost = eval_assign(current)
        improved = True

        while improved:
            improved = False

            # Facility open/close moves: move every item currently using facility a to facility b.
            used = list(set(current))
            for a in used:
                positions = [idx for idx, k in enumerate(current) if k == a]
                for b in range(K):
                    if b == a:
                        continue
                    if any(item_adj[b, idx] >= INF / 2 for idx in positions):
                        continue
                    new_assign = current.copy()
                    for idx in positions:
                        new_assign[idx] = b
                    new_cost = eval_assign(new_assign)
                    if new_cost < cost - 1e-12:
                        current = new_assign
                        cost = new_cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            # Single-item moves.
            for idx in range(m):
                old = current[idx]
                for b in range(K):
                    if b == old:
                        continue
                    if item_adj[b, idx] >= INF / 2:
                        continue
                    new_assign = current.copy()
                    new_assign[idx] = b
                    new_cost = eval_assign(new_assign)
                    if new_cost < cost - 1e-12:
                        current = new_assign
                        cost = new_cost
                        improved = True
                        break
                if improved:
                    break

        return tuple(current), cost

    if not candidates:
        return [0] * m

    candidates.sort(key=lambda x: x[1])
    best_tup, best_cost = candidates[0]

    for tup, cost in candidates[:12]:
        improved_tup, improved_cost = local_improve(list(tup))
        if improved_cost < best_cost - 1e-12:
            best_tup = improved_tup
            best_cost = improved_cost

    return list(best_tup)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    S_arr = np.asarray(S, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    b_j = b_arr[:, j].astype(np.float64)

    penalty_params = _load_penalty_params_from_artifact(inst, artifact)
    item_adj = _build_item_adj(inst, S_arr, penalty_params, j, t, T, items)

    facs = _solve_exact_subset(item_adj, b_j, K)
    if facs is None:
        facs = _solve_large_order(item_adj, b_j, K)

    return {item: int(k) for item, k in zip(items, facs)}