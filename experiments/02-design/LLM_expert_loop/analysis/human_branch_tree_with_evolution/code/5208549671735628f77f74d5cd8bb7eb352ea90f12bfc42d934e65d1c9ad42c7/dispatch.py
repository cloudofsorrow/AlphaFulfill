# DISPATCH_STRATEGY: Decode presolve artifact into per-facility-item linear scarcity penalties.
# For each order, build penalty-adjusted per-item costs. Small facility sets are solved exactly by
# subset enumeration. Larger sets use multiple greedy/restricted candidates plus a bounded
# best-improvement local search. All candidate and move evaluations score exactly
# sum_i adj[k_i,i] + sum_{k in used} b[k,j], so box fees are charged only for facilities that
# are actually used by the final assignment. Terminal periods use zero scarcity penalty.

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

    raw = data.get("penalty_params")
    if raw is None:
        return zeros

    try:
        arr = np.asarray(raw, dtype=np.float64)
    except Exception:
        return zeros

    if arr.shape != (K, I, 2):
        return zeros
    if not np.all(np.isfinite(arr)):
        return zeros

    try:
        rate_horizon = int(data.get("rate_horizon"))
    except Exception:
        return zeros
    if rate_horizon <= 0:
        return zeros

    try:
        fids = data.get("facility_ids")
        iids = data.get("item_ids")
        if fids is not None and np.asarray(fids).shape != (K,):
            return zeros
        if iids is not None and np.asarray(iids).shape != (I,):
            return zeros
    except Exception:
        return zeros

    return arr


def _build_item_adj(inst, S_arr, penalty_params, j, t, T, items):
    """Penalty-adjusted per-item costs.

    Real facility cells with zero stock are marked INF. Terminal periods t >= T-1
    have no scarcity penalty, matching the parent behavior.
    """
    c_arr = np.asarray(inst.c, dtype=np.float64)
    K = c_arr.shape[0]
    m = len(items)
    item_adj = np.array(c_arr[:, items, j], dtype=np.float64, copy=True)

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

    bit_k = np.empty(full, dtype=np.int32)
    rest = np.empty(full, dtype=np.int32)
    bit_k[0] = 0
    rest[0] = 0
    for mask in range(1, full):
        lsb = mask & -mask
        bit_k[mask] = lsb.bit_length() - 1
        rest[mask] = mask ^ lsb

    item_sum = np.zeros(full, dtype=np.float64)
    best = np.empty(full, dtype=np.float64)
    best[0] = INF

    for idx in range(m):
        for mask in range(1, full):
            prev = best[rest[mask]]
            val = item_adj[bit_k[mask], idx]
            best[mask] = prev if prev < val else val
        item_sum += best

    box_cost = np.zeros(full, dtype=np.float64)
    for mask in range(1, full):
        box_cost[mask] = box_cost[rest[mask]] + b_j[bit_k[mask]]

    total = item_sum + box_cost
    best_mask = int(np.argmin(total))
    if not np.isfinite(total[best_mask]):
        return None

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
    """Bounded candidate generation and best-improvement local search for larger K."""
    m = item_adj.shape[1]
    if m == 0:
        return []

    INF = 1e100
    tol = 1e-12

    def eval_assign(assign):
        var = 0.0
        used = set()
        for idx, k in enumerate(assign):
            val = item_adj[k, idx]
            if val >= INF / 2.0:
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
        cost = eval_assign(tup)
        if cost < INF / 2.0:
            candidates.append((tup, cost))

    # 1. Single-facility candidates, including fallback.
    for k in range(K):
        if all(item_adj[k, idx] < INF / 2.0 for idx in range(m)):
            add_candidate((k,) * m)

    # 2. Per-item cheapest independent assignment, ignoring box fees but tie-preferring real.
    independent = []
    for idx in range(m):
        best_k = 0
        best_v = item_adj[0, idx]
        for k in range(1, K):
            val = item_adj[k, idx]
            if val >= INF / 2.0:
                continue
            if val < best_v - tol or (abs(val - best_v) <= tol and best_k == 0 and k > 0):
                best_k = k
                best_v = val
            elif abs(val - best_v) <= tol and best_k > 0 and k > 0 and k < best_k:
                best_k = k
        independent.append(best_k)
    add_candidate(independent)

    # 3. Greedy marginal assignment with multiple item orderings.
    def greedy(order):
        assign = []
        used = set()
        for idx in order:
            best_k = 0
            best_cost = INF
            for k in range(K):
                val = item_adj[k, idx]
                if val >= INF / 2.0:
                    continue
                cand = val + (0.0 if k in used else b_j[k])
                if cand < best_cost - tol:
                    best_cost = cand
                    best_k = k
                elif abs(cand - best_cost) <= tol and best_k == 0 and k > 0:
                    best_k = k
                elif abs(cand - best_cost) <= tol and best_k > 0 and k > 0 and k < best_k:
                    best_k = k
            assign.append(best_k)
            used.add(best_k)
        return tuple(assign)

    add_candidate(greedy(range(m)))

    regrets = []
    for idx in range(m):
        vals = sorted([item_adj[k, idx] for k in range(K) if item_adj[k, idx] < INF / 2.0])
        regret = (vals[1] - vals[0]) if len(vals) >= 2 else 0.0
        feasible_real = sum(1 for k in range(1, K) if item_adj[k, idx] < INF / 2.0)
        regrets.append((regret, feasible_real, idx))

    order_regret = [x[2] for x in sorted(regrets, key=lambda x: (-x[0], x[1]))]
    add_candidate(greedy(order_regret))
    order_few = [x[2] for x in sorted(regrets, key=lambda x: (x[1], -x[0]))]
    add_candidate(greedy(order_few))

    # 4. Facility-subset restricted candidates.
    def best_for_subset(subset):
        assign = []
        for idx in range(m):
            best_k = 0
            best_v = INF
            for k in subset:
                val = item_adj[k, idx]
                if val < best_v - tol:
                    best_v = val
                    best_k = k
                elif abs(val - best_v) <= tol and best_k == 0 and k > 0:
                    best_k = k
                elif abs(val - best_v) <= tol and best_k > 0 and k > 0 and k < best_k:
                    best_k = k
            if best_v >= INF / 2.0:
                best_k = 0
            assign.append(best_k)
        return tuple(assign)

    if K <= 40:
        for a in range(K):
            for b in range(a + 1, K):
                add_candidate(best_for_subset((a, b)))

    if K <= 20:
        for a in range(K):
            for b in range(a + 1, K):
                for c in range(b + 1, K):
                    add_candidate(best_for_subset((a, b, c)))

    if not candidates:
        return [0] * m

    # 5. Bounded best-improvement local search.
    def local_improve(assign_in, max_iter):
        current = list(assign_in)
        cost = eval_assign(current)
        if cost >= INF / 2.0:
            return tuple(current), cost

        for _ in range(max_iter):
            best_move = None
            best_move_cost = cost

            # Single-item moves.
            for idx in range(m):
                old = current[idx]
                for b in range(K):
                    if b == old or item_adj[b, idx] >= INF / 2.0:
                        continue
                    new_assign = current.copy()
                    new_assign[idx] = b
                    new_cost = eval_assign(new_assign)
                    if new_cost < best_move_cost - tol:
                        best_move = new_assign
                        best_move_cost = new_cost

            # Facility open/close moves: move every item currently assigned to a to b.
            used = list(set(current))
            for a in used:
                positions = [idx for idx, k in enumerate(current) if k == a]
                for b in range(K):
                    if b == a:
                        continue
                    if any(item_adj[b, idx] >= INF / 2.0 for idx in positions):
                        continue
                    new_assign = current.copy()
                    for idx in positions:
                        new_assign[idx] = b
                    new_cost = eval_assign(new_assign)
                    if new_cost < best_move_cost - tol:
                        best_move = new_assign
                        best_move_cost = new_cost

            # Swap moves between two items assigned to different facilities.
            for i in range(m):
                for l in range(i + 1, m):
                    if current[i] == current[l]:
                        continue
                    if item_adj[current[l], i] >= INF / 2.0 or item_adj[current[i], l] >= INF / 2.0:
                        continue
                    new_assign = current.copy()
                    new_assign[i], new_assign[l] = new_assign[l], new_assign[i]
                    new_cost = eval_assign(new_assign)
                    if new_cost < best_move_cost - tol:
                        best_move = new_assign
                        best_move_cost = new_cost

            if best_move is None:
                break
            current = best_move
            cost = best_move_cost

        return tuple(current), cost

    candidates.sort(key=lambda x: x[1])
    best_tup, best_cost = candidates[0]

    top_n = min(10 if K <= 35 else 6, len(candidates))
    max_iter = 20 if K <= 35 else 12

    for tup, _ in candidates[:top_n]:
        improved_tup, improved_cost = local_improve(tup, max_iter)
        if improved_cost < best_cost - tol:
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