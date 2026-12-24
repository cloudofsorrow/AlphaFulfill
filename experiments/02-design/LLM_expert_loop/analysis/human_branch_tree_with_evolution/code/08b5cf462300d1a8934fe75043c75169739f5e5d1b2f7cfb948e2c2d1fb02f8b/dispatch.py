# DISPATCH_STRATEGY: The dispatch solves a single-order adjusted-cost facility assignment.
# It decodes the artifact's preferred_rate into scarcity penalties:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods)).
# It adds these penalties to real-facility variable costs, forbids out-of-stock real
# assignments, and chooses an order-level assignment minimizing adjusted item costs plus
# b[k,j] per facility actually used. For K<=12 it uses exact subset enumeration over
# facilities. For larger K it uses a compact MILP when scipy is available and the size is
# bounded; otherwise a multi-start greedy/local-search facility-choice heuristic with the
# same objective. Future periods are zero after the final arrival, so no artificial
# scarcity penalty remains when no future demand remains.

import numpy as np

try:
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    HAS_MILP = True
except Exception:
    HAS_MILP = False

_EXACT_MAX_K = 12
_MILP_MAX_VARS = 600
_MILP_TIME_LIMIT = 0.15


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
    """Number of remaining periods after the current arrival; zero on final period."""
    try:
        T_int = int(T)
        t_int = int(t)
        rh = int(rate_horizon)
    except (TypeError, ValueError):
        T_int = int(T)
        t_int = max(0, int(t))
        rh = max(1, T_int - 1)

    rem = max(0, T_int - t_int - 1)
    if rem <= 0:
        return 0.0
    if rh <= 0:
        rh = max(1, T_int - 1)
    return float(min(rem, rh))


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
                if future_periods > 0.0 and rate > 0.0 and shadow > 0.0:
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

    For each facility subset, assign every item to the cheapest feasible facility
    in that subset. The box fee is charged for every facility actually used.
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
        assign = [0] * n
        item_cost = 0.0
        used_mask = 0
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
                        abs(v - best_v) <= 1e-12 and (
                            best_k < 0 or
                            float(b_vec[k]) < float(b_vec[best_k]) - 1e-12 or
                            (abs(float(b_vec[k]) - float(b_vec[best_k])) <= 1e-12 and k < best_k)
                        )
                    ):
                        best_v = v
                        best_k = k

            item_cost += best_v
            assign[idx] = best_k
            used_mask |= (1 << best_k)

        if ok:
            box_cost = 0.0
            for k in range(K):
                if used_mask & (1 << k):
                    box_cost += float(b_vec[k])

            total = item_cost + box_cost
            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = assign

    return best_assign


def _heuristic_assignment(items, j, adj_cost, feasible, b_vec, rng):
    """MILP or multi-start greedy/local-search assignment for larger K."""
    K, n = adj_cost.shape

    # Use exact MILP for moderate-sized instances when scipy is available.
    if HAS_MILP and K * n <= _MILP_MAX_VARS:
        x_idx = {}
        next_x = 0
        for idx in range(n):
            for k in range(K):
                if feasible[k, idx]:
                    x_idx[(idx, k)] = next_x
                    next_x += 1

        if next_x > 0 and next_x <= _MILP_MAX_VARS:
            used_facs = sorted({k for (_idx, k) in x_idx.keys()})
            y_idx = {k: next_x + i for i, k in enumerate(used_facs)}
            n_vars = next_x + len(used_facs)

            obj = np.zeros(n_vars, dtype=float)
            for (idx, k), xv in x_idx.items():
                obj[xv] = float(adj_cost[k, idx])
            for k, yv in y_idx.items():
                obj[yv] = float(b_vec[k])

            rows = []
            cols = []
            data = []
            lb = []
            ub = []
            r = 0

            for idx in range(n):
                for k in range(K):
                    key = (idx, k)
                    if key in x_idx:
                        rows.append(r)
                        cols.append(x_idx[key])
                        data.append(1.0)
                lb.append(1.0)
                ub.append(1.0)
                r += 1

            for (idx, k), xv in x_idx.items():
                rows.append(r)
                cols.append(xv)
                data.append(1.0)
                rows.append(r)
                cols.append(y_idx[k])
                data.append(-1.0)
                lb.append(-np.inf)
                ub.append(0.0)
                r += 1

            A = coo_matrix((data, (rows, cols)), shape=(r, n_vars)).tocsr()
            constraints = LinearConstraint(A, np.array(lb), np.array(ub))
            bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))
            integrality = np.ones(n_vars, dtype=int)

            try:
                res = milp(
                    c=obj,
                    constraints=constraints,
                    integrality=integrality,
                    bounds=bounds,
                    options={"time_limit": _MILP_TIME_LIMIT},
                )
            except Exception:
                res = None

            if res is not None and res.x is not None:
                assign = [0] * n
                for idx in range(n):
                    chosen = None
                    for k in range(K):
                        key = (idx, k)
                        if key in x_idx and res.x[x_idx[key]] > 0.5:
                            chosen = k
                            break
                    if chosen is None:
                        maxv = -1.0
                        chosen = 0
                        for k in range(K):
                            key = (idx, k)
                            if key in x_idx:
                                val = res.x[x_idx[key]]
                                if val > maxv:
                                    maxv = val
                                    chosen = k
                    assign[idx] = chosen
                return {int(items[idx]): int(assign[idx]) for idx in range(n)}

    def assign_cands(cands):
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
                        abs(v - best_v) <= 1e-12 and (
                            best_k < 0 or
                            float(b_vec[k]) < float(b_vec[best_k]) - 1e-12 or
                            (abs(float(b_vec[k]) - float(b_vec[best_k])) <= 1e-12 and k < best_k)
                        )
                    ):
                        best_v = v
                        best_k = k
            assign.append(best_k)
            used.add(best_k)
            item_cost += best_v
        return assign, used, item_cost

    def evaluate(assign):
        used = set(assign)
        item_cost = sum(float(adj_cost[k, idx]) for idx, k in enumerate(assign))
        box_cost = sum(float(b_vec[kk]) for kk in used)
        return item_cost + box_cost, used

    init_candidates = []

    # All fallback.
    init_candidates.append([0] * n)

    # Per-item cheapest feasible facility, preferring lower box fee on ties.
    per_item = []
    for idx in range(n):
        best_k = 0
        best_v = float("inf")
        for k in range(K):
            if feasible[k, idx]:
                v = float(adj_cost[k, idx])
                if v < best_v - 1e-12 or (
                    abs(v - best_v) <= 1e-12 and (
                        best_k < 0 or
                        float(b_vec[k]) < float(b_vec[best_k]) - 1e-12 or
                        (abs(float(b_vec[k]) - float(b_vec[best_k])) <= 1e-12 and k < best_k)
                    )
                ):
                    best_v = v
                    best_k = k
        per_item.append(best_k)
    init_candidates.append(per_item)

    # Single real facility attempts.
    for k in range(1, K):
        if not any(feasible[k, idx] for idx in range(n)):
            continue
        assign = [0] * n
        for idx in range(n):
            if feasible[k, idx]:
                assign[idx] = k
        init_candidates.append(assign)

    # Sequential greedy with box fee included, with a few shuffles.
    for rep in range(3):
        order_items = list(range(n))
        if rep > 0 and rng is not None:
            rng.shuffle(order_items)
        selected = set()
        assign = [0] * n
        for idx in order_items:
            best_k = 0
            best_v = float("inf")
            for k in range(K):
                if feasible[k, idx]:
                    v = float(adj_cost[k, idx])
                    if k not in selected:
                        v += float(b_vec[k])
                    if v < best_v - 1e-12 or (
                        abs(v - best_v) <= 1e-12 and (
                            best_k < 0 or
                            float(b_vec[k]) < float(b_vec[best_k]) - 1e-12 or
                            (abs(float(b_vec[k]) - float(b_vec[best_k])) <= 1e-12 and k < best_k)
                        )
                    ):
                        best_v = v
                        best_k = k
            assign[idx] = best_k
            selected.add(best_k)
        init_candidates.append(assign)

    max_starts = 2 if K > 200 else 3
    best_starts = []
    for assign in init_candidates:
        cost, used = evaluate(assign)
        if len(best_starts) < max_starts:
            best_starts.append((assign, used, cost))
            best_starts.sort(key=lambda x: x[2])
        elif cost < best_starts[-1][2]:
            best_starts[-1] = (assign, used, cost)
            best_starts.sort(key=lambda x: x[2])

    best_overall_assign = None
    best_overall_used = None
    best_overall_cost = float("inf")

    for start_assign, start_used, start_cost in best_starts:
        assign = list(start_assign)
        used = set(start_used)
        cost = start_cost

        for _ in range(20):
            improved = False

            # Item moves.
            for idx in range(n):
                old = assign[idx]
                for k in range(K):
                    if k == old or not feasible[k, idx]:
                        continue
                    trial = list(assign)
                    trial[idx] = k
                    t_cost, t_used = evaluate(trial)
                    if t_cost < cost - 1e-12:
                        assign = trial
                        used = t_used
                        cost = t_cost
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Add a facility if it improves the best assignment under the current used set.
            best_add = None
            best_add_assign = None
            best_add_used = None
            best_add_cost = cost
            for k in range(1, K):
                if k in used:
                    continue
                cands = used | {k}
                t_assign, t_used, t_item_cost = assign_cands(cands)
                t_cost = t_item_cost + sum(float(b_vec[kk]) for kk in t_used)
                if t_cost < best_add_cost - 1e-12:
                    best_add_cost = t_cost
                    best_add = k
                    best_add_assign = t_assign
                    best_add_used = t_used

            if best_add is not None and best_add_cost < cost - 1e-12:
                assign = best_add_assign
                used = best_add_used
                cost = best_add_cost
                continue

            # Remove a facility if it improves cost.
            removed_improved = False
            for k in list(used):
                if k == 0:
                    continue
                cands = set(used)
                cands.remove(k)
                t_assign, t_used, t_item_cost = assign_cands(cands)
                t_cost = t_item_cost + sum(float(b_vec[kk]) for kk in t_used)
                if t_cost < cost - 1e-12:
                    assign = t_assign
                    used = t_used
                    cost = t_cost
                    removed_improved = True
                    break
            if removed_improved:
                continue

            break

        if cost < best_overall_cost - 1e-12:
            best_overall_assign = list(assign)
            best_overall_used = set(used)
            best_overall_cost = cost

    if best_overall_assign is None:
        best_overall_assign = [0] * n

    return {int(items[idx]): int(best_overall_assign[idx]) for idx in range(n)}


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