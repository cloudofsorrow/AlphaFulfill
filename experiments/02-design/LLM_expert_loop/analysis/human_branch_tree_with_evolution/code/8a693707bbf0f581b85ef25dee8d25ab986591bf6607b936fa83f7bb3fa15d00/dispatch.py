# DISPATCH_STRATEGY: Decode pair-specific scarcity penalties from the presolve artifact
# using the fixed preferred_rate/value_cap contract. Build adjusted item costs
# c[k,i,j] + penalty[k,i] for available real stock. Then solve the order-level
# fixed-charge assignment exactly when the number of facilities is small (<=12) and
# by a MILP for larger K when available; ties are broken toward the assignment with
# lower current actual cost and fewer fallback shipments. This keeps future scarcity
# incentives from the artifact while making the per-order box/consolidation decision
# more exact.

import numpy as np

try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    HAS_MILP = True
except Exception:
    HAS_MILP = False


def _decode_artifact(artifact, shape):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None, None

    pref = data.get("preferred_rate")
    cap = data.get("value_cap")
    if pref is None or cap is None:
        return None, None

    try:
        pref = np.asarray(pref, dtype=np.float64)
        cap = np.asarray(cap, dtype=np.float64)
    except Exception:
        return None, None

    if pref.shape != shape or cap.shape != shape:
        return None, None

    if not (np.all(np.isfinite(pref)) and np.all(np.isfinite(cap))):
        return None, None

    pref = np.maximum(pref, 0.0)
    cap = np.maximum(cap, 0.0)
    return pref, cap


def _build_item_costs(inst, S, q, j, t, T, artifact):
    c = np.asarray(inst.c, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape

    items = list(inst.order_types[q])
    n = len(items)

    real_costs = np.full((n, K), np.inf, dtype=np.float64)
    adjusted_costs = np.full((n, K), np.inf, dtype=np.float64)

    # Facility 0 is always available and never carries a scarcity penalty.
    for idx, item in enumerate(items):
        real_costs[idx, 0] = float(c[0, item, j])
        adjusted_costs[idx, 0] = real_costs[idx, 0]

    future_periods = max(0, int(T) - int(t) - 1)

    pref, cap = _decode_artifact(artifact, (K, I))
    penalty = np.zeros((K, I), dtype=np.float64)

    if pref is not None and cap is not None and future_periods > 0:
        target = pref * future_periods
        denom = np.where(target > 1e-12, target, 1.0)
        scarcity = np.clip(1.0 - S / denom, 0.0, 1.0)
        scarcity = np.where(target > 1e-12, scarcity, 0.0)
        penalty = cap * scarcity
        penalty[0, :] = 0.0

    for idx, item in enumerate(items):
        for k in range(1, K):
            if S[k, item] > 0:
                real_costs[idx, k] = float(c[k, item, j])
                adjusted_costs[idx, k] = real_costs[idx, k] + float(penalty[k, item])

    return items, adjusted_costs, real_costs


def _order_cost(assign, cost_matrix, box):
    used = set()
    total = 0.0

    for i, k in enumerate(assign):
        if k < 0 or k >= cost_matrix.shape[1]:
            return np.inf
        val = cost_matrix[i, k]
        if not np.isfinite(val):
            return np.inf
        total += float(val)
        used.add(int(k))

    for k in used:
        total += float(box[k])

    return total


def _solve_item_costs(item_costs, box, real_costs=None):
    n, K = item_costs.shape

    if real_costs is None:
        real_costs = item_costs

    def local_search(assign):
        current = _order_cost(assign, item_costs, box)
        improved = True

        while improved:
            improved = False

            # Single-item reassignment.
            for i in range(n):
                old_k = assign[i]
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if not np.isfinite(item_costs[i, new_k]):
                        continue

                    new_assign = assign.copy()
                    new_assign[i] = new_k
                    new_total = _order_cost(new_assign, item_costs, box)

                    if new_total < current - 1e-12:
                        assign = new_assign
                        current = new_total
                        improved = True
                        break

                if improved:
                    break

            if improved:
                continue

            # Merge move: move all items from one facility to another.
            used_facs = set(assign)
            for old_k in used_facs:
                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    new_assign = [new_k if x == old_k else x for x in assign]

                    if any(not np.isfinite(item_costs[i, k]) for i, k in enumerate(new_assign)):
                        continue

                    new_total = _order_cost(new_assign, item_costs, box)
                    if new_total < current - 1e-12:
                        assign = new_assign
                        current = new_total
                        improved = True
                        break

                if improved:
                    break

        return assign, current

    # Exact subset enumeration for small facility sets.
    if K <= 12:
        best_assign = None
        best_adj = np.inf
        best_real = np.inf
        best_fb = 1 << 30

        for mask in range(1, 1 << K):
            used_cost = 0.0
            for k in range(K):
                if mask & (1 << k):
                    used_cost += float(box[k])

            if used_cost >= best_adj:
                continue

            total = used_cost
            assign = [0] * n
            feasible = True

            for i in range(n):
                best_k = -1
                best_c = np.inf

                for k in range(K):
                    if mask & (1 << k):
                        val = item_costs[i, k]
                        if val < best_c - 1e-12:
                            best_c = val
                            best_k = k

                if best_k < 0 or not np.isfinite(best_c):
                    feasible = False
                    break

                total += float(best_c)
                assign[i] = int(best_k)

                if total >= best_adj:
                    feasible = False
                    break

            if not feasible:
                continue

            adj = total

            if adj < best_adj - 1e-10:
                best_adj = adj
                best_assign = assign
                best_real = _order_cost(assign, real_costs, box)
                best_fb = sum(1 for k in assign if k == 0)
            elif abs(adj - best_adj) <= 1e-10:
                real_c = _order_cost(assign, real_costs, box)
                fb = sum(1 for k in assign if k == 0)

                if real_c < best_real - 1e-10 or (abs(real_c - best_real) <= 1e-10 and fb < best_fb):
                    best_adj = adj
                    best_assign = assign
                    best_real = real_c
                    best_fb = fb

        if best_assign is None:
            return [0] * n, np.inf

        return best_assign, best_adj

    # Mixed-integer linear programming for larger facility sets, when available.
    if HAS_MILP:
        BIG = 1e12
        item_f = np.where(np.isfinite(item_costs), item_costs, BIG)

        c_obj = np.concatenate([item_f.ravel(), np.asarray(box, dtype=np.float64)])
        integrality = np.concatenate([np.zeros(n * K, dtype=np.int32), np.ones(K, dtype=np.int32)])
        lb = np.zeros(n * K + K)
        ub = np.ones(n * K + K)

        # sum_k x_{i,k} = 1
        A_eq = np.zeros((n, n * K + K))
        for i in range(n):
            A_eq[i, i * K:(i + 1) * K] = 1.0

        # x_{i,k} <= y_k
        A_ub = np.zeros((n * K, n * K + K))
        for i in range(n):
            for k in range(K):
                row = i * K + k
                A_ub[row, i * K + k] = 1.0
                A_ub[row, n * K + k] = -1.0

        constraints = [
            LinearConstraint(A_eq, np.ones(n), np.ones(n)),
            LinearConstraint(A_ub, np.full(n * K, -np.inf), np.zeros(n * K)),
        ]

        try:
            res = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=constraints,
                options={'time_limit': 0.5},
            )
        except Exception:
            res = None

        if res is not None and getattr(res, "x", None) is not None:
            x = res.x[:n * K].reshape(n, K)
            y = res.x[n * K:]

            assign = [0] * n
            ok = True

            for i in range(n):
                candidates = [k for k in range(K) if y[k] > 0.5]
                if not candidates:
                    candidates = list(range(K))

                k_best = max(candidates, key=lambda k: x[i, k])

                if not np.isfinite(item_costs[i, k_best]):
                    if np.isfinite(item_costs[i, 0]):
                        k_best = 0
                    else:
                        ok = False
                        break

                assign[i] = int(k_best)

            if ok:
                return assign, _order_cost(assign, item_costs, box)

    # Heuristic fallback for larger facility sets without MILP.
    candidates = []

    # All items to the same facility.
    for k in range(K):
        if all(np.isfinite(item_costs[i, k]) for i in range(n)):
            candidates.append([k] * n)

    # Independent cheapest assignment.
    ind = []
    feasible = True
    for i in range(n):
        chosen = None
        order = np.argsort(item_costs[i])
        for k in order:
            if np.isfinite(item_costs[i, k]):
                chosen = int(k)
                break
        if chosen is None:
            feasible = False
            break
        ind.append(chosen)

    if feasible:
        candidates.append(ind)

    # Greedy original order.
    used = set()
    assign_g = []
    feasible = True
    for i in range(n):
        best_k = None
        best_add = np.inf
        for k in range(K):
            if not np.isfinite(item_costs[i, k]):
                continue
            add = item_costs[i, k] + (float(box[k]) if k not in used else 0.0)
            if add < best_add - 1e-12:
                best_add = add
                best_k = k
        if best_k is None:
            feasible = False
            break
        assign_g.append(int(best_k))
        used.add(int(best_k))

    if feasible:
        candidates.append(assign_g)

    # Greedy reversed order.
    used = set()
    assign_rev = []
    feasible = True
    for i in reversed(range(n)):
        best_k = None
        best_add = np.inf
        for k in range(K):
            if not np.isfinite(item_costs[i, k]):
                continue
            add = item_costs[i, k] + (float(box[k]) if k not in used else 0.0)
            if add < best_add - 1e-12:
                best_add = add
                best_k = k
        if best_k is None:
            feasible = False
            break
        assign_rev.append(int(best_k))
        used.add(int(best_k))

    if feasible:
        assign_orig = [0] * n
        for pos, i in enumerate(reversed(range(n))):
            assign_orig[i] = assign_rev[pos]
        candidates.append(assign_orig)

    best_assign = [0] * n
    best_cost = np.inf

    for cand in candidates:
        assign, cost = local_search(cand)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items, item_costs, real_costs = _build_item_costs(inst, S, q, j, t, T, artifact)

    if not items:
        return {}

    K = item_costs.shape[1]
    b = np.asarray(inst.b, dtype=np.float64)
    box = [float(b[k, j]) for k in range(K)]

    assign, _ = _solve_item_costs(item_costs, box, real_costs)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign[idx])
        if k < 0 or k >= K or not np.isfinite(item_costs[idx, k]):
            k = 0
        allocation[item] = k

    return allocation