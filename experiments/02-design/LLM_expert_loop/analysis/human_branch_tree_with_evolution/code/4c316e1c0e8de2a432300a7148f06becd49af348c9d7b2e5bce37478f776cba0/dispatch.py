# DISPATCH_STRATEGY: The dispatch solves a single-order adjusted-cost facility assignment.
# It decodes the artifact's preferred_rate into scarcity penalties:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods)).
# It adds penalties to real-facility variable costs, forbids out-of-stock real assignments,
# and chooses an order-level assignment minimizing adjusted item costs plus b[k,j] per
# facility actually used. For single-item orders it scans all facilities exactly. For small
# K it enumerates all facility subsets. For larger K it builds a compact candidate set from
# per-item cheapest facilities and low-box hubs, then uses exact subset enumeration, scipy MILP,
# or a robust multi-start local-search heuristic on those candidates.

import numpy as np

try:
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    HAS_MILP = True
except Exception:
    HAS_MILP = False

_FULL_EXACT_MAX_K = 15
_EXACT_MAX_CANDIDATES = 16
_EXACT_WORK_LIMIT = 2_000_000
_MILP_MAX_VARS = 2500
_MILP_TIME_LIMIT = 0.2
_TOP_PER_SCORE = 4
_TOP_BOX_HUBS = 12
_MAX_CANDIDATES = 100


def _load_artifact_data(artifact, K, I, T, t):
    """Read and validate the fixed presolve artifact.

    Corrupted or missing artifact fields degrade to zero penalty, which is the safe
    fallback for a malformed artifact. The true artifact supplies preferred_rate,
    shadow_cap, and rate_horizon and is the primary decision signal.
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
    """Remaining periods after the current arrival; zero on the final period."""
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

    c_all = np.asarray(inst.c, dtype=float)
    adj_cost = np.zeros((K, n), dtype=float)
    feasible = np.zeros((K, n), dtype=bool)

    # Facility 0 is always feasible and carries no scarcity penalty.
    feasible[0, :] = True
    adj_cost[0, :] = c_all[0, items, j]

    if K > 1:
        feasible[1:, :] = S[1:, items] > 1e-9
        adj_cost[1:, :] = c_all[1:, items, j]

        if future_periods > 0.0 and shadow > 0.0:
            stock_real = S[1:, items].astype(float)
            target = rates[1:, items] * future_periods

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.divide(
                    stock_real,
                    target,
                    out=np.zeros_like(stock_real),
                    where=target > 0.0,
                )

            penalty = shadow * np.maximum(0.0, 1.0 - ratio)
            penalty = np.where(target > 0.0, penalty, 0.0)
            adj_cost[1:, :] += penalty

        adj_cost[1:, :] = np.where(feasible[1:, :], adj_cost[1:, :], np.inf)

    return adj_cost, feasible


def _solve_order_assignment(adj_cost, feasible, b_vec, rng):
    """Solve the order-level assignment and return original facility indices."""
    K, n = adj_cost.shape

    # Single-item orders: exhaustive O(K) scan is exact and cheap.
    if n == 1:
        idx = 0
        best_k = 0
        best_cost = float(adj_cost[0, idx]) + float(b_vec[0])
        for k in range(1, K):
            if feasible[k, idx]:
                cost = float(adj_cost[k, idx]) + float(b_vec[k])
                if cost < best_cost - 1e-12 or (
                    abs(cost - best_cost) <= 1e-12 and k < best_k
                ):
                    best_cost = cost
                    best_k = k
        return [best_k]

    def exact_subset(adj, feas, b):
        """Exact subset enumeration over a compact candidate set."""
        C, m = adj.shape
        best_cost = float("inf")
        best_assign = [0] * m

        for mask in range(1, 1 << C):
            assign = [0] * m
            item_cost = 0.0
            used_mask = 0
            ok = True

            for idx in range(m):
                best_ck = -1
                best_v = float("inf")
                for ck in range(C):
                    if (mask & (1 << ck)) and feas[ck, idx]:
                        v = float(adj[ck, idx])
                        if v < best_v - 1e-12 or (
                            abs(v - best_v) <= 1e-12
                            and (
                                best_ck < 0
                                or b[ck] < b[best_ck] - 1e-12
                                or (
                                    abs(b[ck] - b[best_ck]) <= 1e-12
                                    and ck < best_ck
                                )
                            )
                        ):
                            best_v = v
                            best_ck = ck

                if best_ck < 0:
                    ok = False
                    break

                assign[idx] = best_ck
                used_mask |= 1 << best_ck
                item_cost += best_v

            if ok:
                box_cost = 0.0
                for ck in range(C):
                    if used_mask & (1 << ck):
                        box_cost += float(b[ck])

                total = item_cost + box_cost
                if total < best_cost - 1e-12:
                    best_cost = total
                    best_assign = assign

        return best_assign

    # Small K: exact subset enumeration over all facilities when bounded.
    if K <= _FULL_EXACT_MAX_K and (1 << K) * n * K <= _EXACT_WORK_LIMIT:
        return exact_subset(adj_cost, feasible, b_vec)

    # Compact candidate set construction.
    cand_set = {0}

    for idx in range(n):
        real_ks = np.nonzero(feasible[1:, idx])[0] + 1
        if real_ks.size == 0:
            continue

        vals = adj_cost[real_ks, idx]

        # Cheapest variable cost.
        kth = min(_TOP_PER_SCORE, real_ks.size - 1)
        cand_set.update(real_ks[np.argpartition(vals, kth)[:kth]].tolist())

        # Cheapest adjusted variable plus per-item box share (consolidation proxy).
        vals2 = vals + b_vec[real_ks] / max(1, n)
        kth2 = min(_TOP_PER_SCORE, real_ks.size - 1)
        cand_set.update(real_ks[np.argpartition(vals2, kth2)[:kth2]].tolist())

        # Cheapest if used for this item alone.
        vals3 = vals + b_vec[real_ks]
        kth3 = min(_TOP_PER_SCORE, real_ks.size - 1)
        cand_set.update(real_ks[np.argpartition(vals3, kth3)[:kth3]].tolist())

    # Low-box hubs are useful for consolidation even if variable costs are not top.
    real_mask = np.any(feasible[1:, :], axis=1)
    real_hub_ks = np.nonzero(real_mask)[0] + 1
    if real_hub_ks.size > 0:
        kth_hubs = min(_TOP_BOX_HUBS, real_hub_ks.size - 1)
        hubs = real_hub_ks[np.argpartition(b_vec[real_hub_ks], kth_hubs)[:kth_hubs]]
        cand_set.update(hubs.tolist())

    cand_list = [k for k in cand_set if k != 0]
    if len(cand_list) > _MAX_CANDIDATES:
        scores = []
        for k in cand_list:
            row_feas = feasible[k, :]
            if np.any(row_feas):
                min_adj = np.min(adj_cost[k, row_feas])
                score = min_adj + float(b_vec[k]) / max(1, n)
            else:
                score = float("inf")
            scores.append(score)
        order = np.argsort(scores, kind="stable")[: _MAX_CANDIDATES]
        cand_list = [cand_list[i] for i in order]

    cands = [0] + cand_list
    adj_c = adj_cost[cands, :]
    feas_c = feasible[cands, :]
    b_c = b_vec[cands]
    C = len(cands)

    if C <= _EXACT_MAX_CANDIDATES and (1 << C) * n * C <= _EXACT_WORK_LIMIT:
        assign_c = exact_subset(adj_c, feas_c, b_c)
        return [cands[ck] for ck in assign_c]

    def milp_subset(adj, feas, b):
        C, m = adj.shape
        x_idx = {}
        next_x = 0
        for idx in range(m):
            for ck in range(C):
                if feas[ck, idx]:
                    x_idx[(idx, ck)] = next_x
                    next_x += 1

        if next_x == 0:
            return [0] * m

        used_cands = sorted({ck for (idx, ck) in x_idx.keys()})
        y_idx = {ck: next_x + i for i, ck in enumerate(used_cands)}
        n_vars = next_x + len(used_cands)

        obj = np.zeros(n_vars, dtype=float)
        for (idx, ck), xv in x_idx.items():
            obj[xv] = float(adj[ck, idx])
        for ck, yv in y_idx.items():
            obj[yv] = float(b[ck])

        rows = []
        cols = []
        data = []
        lb = []
        ub = []
        r = 0

        for idx in range(m):
            for ck in range(C):
                key = (idx, ck)
                if key in x_idx:
                    rows.append(r)
                    cols.append(x_idx[key])
                    data.append(1.0)
            lb.append(1.0)
            ub.append(1.0)
            r += 1

        for (idx, ck), xv in x_idx.items():
            rows.append(r)
            cols.append(xv)
            data.append(1.0)
            rows.append(r)
            cols.append(y_idx[ck])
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
            return None

        if res is None or res.x is None:
            return None

        assign = [0] * m
        for idx in range(m):
            chosen = None
            max_v = -1.0
            for ck in range(C):
                key = (idx, ck)
                if key in x_idx:
                    val = float(res.x[x_idx[key]])
                    if val > 0.5:
                        chosen = ck
                        break
                    if val > max_v:
                        max_v = val
                        chosen = ck
            if chosen is None:
                chosen = 0
            assign[idx] = chosen
        return assign

    if HAS_MILP and n * C + C <= _MILP_MAX_VARS:
        assign_c = milp_subset(adj_c, feas_c, b_c)
        if assign_c is not None:
            return [cands[ck] for ck in assign_c]

    def heuristic_subset(adj, feas, b):
        C, m = adj.shape

        def eval_assign(assign):
            used = set()
            item_cost = 0.0
            for idx, ck in enumerate(assign):
                item_cost += float(adj[ck, idx])
                used.add(ck)
            box_cost = sum(float(b[ck]) for ck in used)
            return item_cost + box_cost, used

        def assign_subset(cands):
            assign = [0] * m
            used = set()
            item_cost = 0.0

            for idx in range(m):
                best_ck = 0
                best_v = float(adj[0, idx]) if feas[0, idx] else float("inf")

                for ck in cands:
                    if ck == 0:
                        continue
                    if feas[ck, idx]:
                        v = float(adj[ck, idx])
                        if v < best_v - 1e-12 or (
                            abs(v - best_v) <= 1e-12
                            and b[ck] < b[best_ck] - 1e-12
                        ):
                            best_v = v
                            best_ck = ck

                assign[idx] = best_ck
                used.add(best_ck)
                item_cost += best_v

            return assign, used, item_cost

        starts = []
        starts.append([0] * m)

        # Per-item cheapest feasible candidate.
        per_item = [0] * m
        for idx in range(m):
            best_ck = 0
            best_v = float(adj[0, idx]) if feas[0, idx] else float("inf")
            for ck in range(1, C):
                if feas[ck, idx]:
                    v = float(adj[ck, idx])
                    if v < best_v - 1e-12 or (
                        abs(v - best_v) <= 1e-12
                        and b[ck] < b[best_ck] - 1e-12
                    ):
                        best_v = v
                        best_ck = ck
            per_item[idx] = best_ck
        starts.append(per_item)

        # Single real candidate facilities.
        for ck in range(1, C):
            assign = [0] * m
            for idx in range(m):
                if feas[ck, idx]:
                    assign[idx] = ck
            starts.append(assign)

        # Sequential greedy with box fees included, a few shuffles.
        for rep in range(3):
            order = list(range(m))
            if rep > 0 and rng is not None:
                rng.shuffle(order)
            selected = set()
            assign = [0] * m
            for idx in order:
                best_ck = 0
                best_v = float(adj[0, idx]) if feas[0, idx] else float("inf")
                for ck in range(1, C):
                    if feas[ck, idx]:
                        v = float(adj[ck, idx])
                        if ck not in selected:
                            v += float(b[ck])
                        if v < best_v - 1e-12 or (
                            abs(v - best_v) <= 1e-12
                            and b[ck] < b[best_ck] - 1e-12
                        ):
                            best_v = v
                            best_ck = ck
                assign[idx] = best_ck
                selected.add(best_ck)
            starts.append(assign)

        unique = []
        seen = set()
        for assign in starts:
            tup = tuple(assign)
            if tup in seen:
                continue
            seen.add(tup)
            cost, used = eval_assign(assign)
            unique.append((list(assign), used, cost))

        unique.sort(key=lambda x: x[2])
        max_starts = 4 if C <= 60 else 3
        best_starts = unique[:max_starts]

        best_assign = None
        best_used = None
        best_cost = float("inf")

        for start_assign, start_used, start_cost in best_starts:
            assign = list(start_assign)
            used = set(start_used)
            cost = start_cost

            for _ in range(12):
                improved = False

                # Item moves.
                for idx in range(m):
                    old = assign[idx]
                    for ck in range(C):
                        if ck == old or not feas[ck, idx]:
                            continue
                        trial = list(assign)
                        trial[idx] = ck
                        t_cost, t_used = eval_assign(trial)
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

                # Add a facility and reassign within the enlarged subset.
                for ck in range(1, C):
                    if ck in used:
                        continue
                    cands = set(used)
                    cands.add(ck)
                    t_assign, t_used, t_item_cost = assign_subset(cands)
                    t_cost = t_item_cost + sum(float(b[xx]) for xx in t_used)
                    if t_cost < cost - 1e-12:
                        assign = t_assign
                        used = t_used
                        cost = t_cost
                        improved = True
                        break
                if improved:
                    continue

                # Remove a real facility and reassign within the reduced subset.
                for ck in list(used):
                    if ck == 0:
                        continue
                    cands = set(used)
                    cands.discard(ck)
                    t_assign, t_used, t_item_cost = assign_subset(cands)
                    t_cost = t_item_cost + sum(float(b[xx]) for xx in t_used)
                    if t_cost < cost - 1e-12:
                        assign = t_assign
                        used = t_used
                        cost = t_cost
                        improved = True
                        break
                if improved:
                    continue

                # Re-optimize within the current used set only.
                t_assign, t_used, t_item_cost = assign_subset(used)
                t_cost = t_item_cost + sum(float(b[xx]) for xx in t_used)
                if t_cost < cost - 1e-12:
                    assign = t_assign
                    used = t_used
                    cost = t_cost
                    continue

                break

            if cost < best_cost - 1e-12:
                best_assign = list(assign)
                best_used = set(used)
                best_cost = cost

        if best_assign is None:
            best_assign = [0] * m
        return best_assign

    assign_c = heuristic_subset(adj_c, feas_c, b_c)
    return [cands[ck] for ck in assign_c]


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

    assign_list = _solve_order_assignment(adj_cost, feasible, b_vec, rng)

    return {int(item): int(k) for item, k in zip(items, assign_list)}