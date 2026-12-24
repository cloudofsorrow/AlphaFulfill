# DISPATCH_STRATEGY: Decode the artifact's scarcity_curve into per-unit scarcity penalties
# penalty = cap * max(0, 1 - S / (rate * remaining_periods)). Add those penalties to real
# facility item costs. Then make an order-level fixed-charge assignment (including per-order
# box fees b[k, j]) over a bounded candidate set. Small orders (<=10 items) are solved exactly
# by subset DP. Larger orders use a scipy.optimize.milp exact solve when available/tractable,
# otherwise a multi-start greedy + local-search fixed-charge heuristic. The artifact is the
# primary signal shaping inventory protection, while c and b reflect actual simulated costs.
import numpy as np


def _load_artifact_arrays(artifact, K, I):
    """Load and validate the scarcity_curve artifact. Returns (target_rate, penalty_cap)
    arrays of shape (K, I), or None if the artifact is missing/corrupted."""
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    if not isinstance(data, dict):
        return None

    raw = data.get("scarcity_curve")
    if raw is None:
        return None

    try:
        arr = np.asarray(raw, dtype=np.float64)
    except Exception:
        return None

    if arr.ndim != 3 or arr.shape[0] < 2:
        return None

    arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=1e9, neginf=0.0), 0.0)

    if arr.shape[2] != I:
        return None

    R_expected = max(0, K - 1)
    if arr.shape[1] == R_expected:
        arr_use = arr
    elif arr.shape[1] == K and K > 1:
        arr_use = arr[:, 1:, :]
    else:
        return None

    R = arr_use.shape[1]

    def safe_int_arr(v, expected_len, default):
        try:
            a = np.asarray(v).reshape(-1)
            if a.size != expected_len:
                return default
            a = a.astype(np.int64, copy=False)
            return a
        except Exception:
            return default

    fac_default = np.arange(1, R + 1, dtype=np.int64)
    item_default = np.arange(I, dtype=np.int64)

    fac_ids = safe_int_arr(data.get("facility_ids"), R, fac_default)
    item_ids = safe_int_arr(data.get("item_ids"), I, item_default)

    if fac_ids is None or item_ids is None:
        return None
    if np.any(fac_ids < 0) or np.any(fac_ids >= K):
        return None
    if np.any(item_ids < 0) or np.any(item_ids >= I):
        return None

    target_rate = np.zeros((K, I), dtype=np.float64)
    penalty_cap = np.zeros((K, I), dtype=np.float64)

    for r, fid in enumerate(fac_ids):
        if fid == 0:
            continue
        for col, iid in enumerate(item_ids):
            target_rate[fid, iid] = arr_use[0, r, col]
            penalty_cap[fid, iid] = arr_use[1, r, col]

    return target_rate, penalty_cap


def _decode_penalties(inst, S, artifact, t, T, K, I):
    """Decode the artifact into a stock-dependent per-unit penalty matrix."""
    loaded = _load_artifact_arrays(artifact, K, I)
    if loaded is None:
        return np.zeros((K, I), dtype=np.float64)

    target_rate, penalty_cap = loaded
    rem = max(1, int(T) - int(t))

    penalty = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return penalty

    tr = target_rate[1:, :]
    cap = penalty_cap[1:, :]
    stock = S[1:, :]

    denom = np.maximum(tr * rem, 1e-12)
    ratio = stock / denom

    val = cap * np.maximum(0.0, 1.0 - ratio)

    zero_rate = tr <= 1e-12
    zero_stock = stock <= 1e-12
    val = np.where(zero_rate & zero_stock, cap, val)
    val = np.where(zero_rate & ~zero_stock, 0.0, val)

    penalty[1:, :] = np.clip(val, 0.0, cap)
    return penalty


def _select_candidates(K, items, adj_cost, box, max_cand=100):
    """Build a bounded facility candidate set for fixed-charge assignment."""
    if K <= 1:
        return [0]

    if K <= 80:
        return list(range(K))

    cand = {0}
    top_per_item = 5
    top_total = 10
    top_box = 8

    for item in items:
        ranked = []
        for k in range(1, K):
            v = adj_cost[k, item]
            if np.isfinite(v):
                ranked.append((float(v), k))
        ranked.sort(key=lambda x: x[0])
        for _, k in ranked[:top_per_item]:
            cand.add(k)

    ranked_total = []
    for k in range(1, K):
        total = float(box[k])
        ok = True
        for item in items:
            v = adj_cost[k, item]
            if not np.isfinite(v):
                ok = False
                break
            total += float(v)
        if ok:
            ranked_total.append((total, k))
    ranked_total.sort(key=lambda x: x[0])
    for _, k in ranked_total[:top_total]:
        cand.add(k)

    if ranked_total:
        best_total = ranked_total[0][0]
        for total, k in ranked_total:
            if total <= best_total * 2.0 + 1e-12:
                cand.add(k)
            else:
                break

    ranked_box = []
    for k in range(1, K):
        if any(np.isfinite(adj_cost[k, item]) for item in items):
            ranked_box.append((float(box[k]), k))
    ranked_box.sort(key=lambda x: x[0])
    for _, k in ranked_box[:top_box]:
        cand.add(k)

    def score(k):
        total = float(box[k])
        for item in items:
            v = adj_cost[k, item]
            if np.isfinite(v):
                total += float(v)
        return total

    real_cands = [k for k in cand if k != 0]
    real_cands.sort(key=score)
    if len(real_cands) > max_cand - 1:
        real_cands = real_cands[:max_cand - 1]

    return [0] + real_cands


def _solve_exact_candidates(items, j, adj_cost, box, candidates):
    """Exact fixed-charge DP over a bounded candidate set for small orders."""
    n = len(items)
    if n == 0:
        return {}

    full = (1 << n) - 1
    INF = 1e100
    m = len(candidates)

    cost_sub = np.full((m, 1 << n), INF, dtype=np.float64)

    for ci, k in enumerate(candidates):
        for mask in range(1, 1 << n):
            total = 0.0
            ok = True
            mm = mask
            while mm:
                bit = mm & -mm
                i = int(bit.bit_length() - 1)
                v = adj_cost[k, items[i]]
                if not np.isfinite(v):
                    ok = False
                    break
                total += float(v)
                mm -= bit
            if ok:
                cost_sub[ci, mask] = total + float(box[k])

    dp = np.full(1 << n, INF, dtype=np.float64)
    dp[0] = 0.0
    stages = [dp.copy()]

    for ci in range(m):
        before = dp
        new = before.copy()
        cs = cost_sub[ci]

        for mask in range(1, 1 << n):
            best = new[mask]
            s = mask
            while s:
                prev = mask ^ s
                bv = before[prev]
                cv = cs[s]
                if bv < INF / 2 and cv < INF / 2:
                    val = bv + cv
                    if val < best:
                        best = val
                s = (s - 1) & mask
            new[mask] = best

        dp = new
        stages.append(dp.copy())

    if not np.isfinite(dp[full]) or dp[full] >= INF / 2:
        return None

    assignment = {}
    mask = full

    for ci in range(m - 1, -1, -1):
        before = stages[ci]
        after = stages[ci + 1]
        target = after[mask]
        cs = cost_sub[ci]
        s = mask
        found = False

        while s:
            prev = mask ^ s
            bv = before[prev]
            cv = cs[s]
            if bv < INF / 2 and cv < INF / 2:
                tol = 1e-7 * max(1.0, abs(target))
                if abs(bv + cv - target) <= tol:
                    for i, item in enumerate(items):
                        if (s >> i) & 1:
                            assignment[item] = candidates[ci]
                    mask = prev
                    found = True
                    break
            s = (s - 1) & mask

    if mask != 0:
        for i, item in enumerate(items):
            if item not in assignment:
                assignment[item] = 0

    return assignment


def _solve_heuristic(items, j, adj_cost, box, candidates, rng):
    """Improved fixed-charge assignment for larger orders.

    Tries scipy.optimize.milp for moderate-size orders, then falls back to a
    multi-start greedy + local-search heuristic.
    """
    n = len(items)
    cand_list = list(candidates)

    def total_cost(assign):
        used = set()
        total = 0.0
        for it, k in assign.items():
            used.add(k)
        for k in used:
            total += float(box[k])
        for it, k in assign.items():
            v = adj_cost[k, it]
            if not np.isfinite(v):
                return float("inf")
            total += float(v)
        return total

    def greedy_assign(order, cand_order):
        assign = {}
        used = set()
        for it in order:
            best_k = 0
            best_val = float("inf")
            for k in cand_order:
                v = adj_cost[k, it]
                if not np.isfinite(v):
                    continue
                add = float(box[k]) if k not in used else 0.0
                val = float(v) + add
                if val < best_val - 1e-12 or (
                    abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_val = val
                    best_k = k
            assign[it] = best_k
            used.add(best_k)
        return assign

    def try_milp():
        try:
            from scipy.optimize import milp, LinearConstraint, Bounds
            from scipy.sparse import csr_matrix
        except Exception:
            return None

        m = len(cand_list)
        if m * n + m > 6000:
            return None

        c_obj = np.zeros(m * n + m, dtype=np.float64)
        for ci, k in enumerate(cand_list):
            c_obj[m * n + ci] = float(box[k])
        for i, it in enumerate(items):
            for ci, k in enumerate(cand_list):
                v = adj_cost[k, it]
                c_obj[i * m + ci] = float(v) if np.isfinite(v) else 1e9

        rows = []
        cols = []
        data = []
        lb = []
        ub = []

        for i in range(n):
            for ci in range(m):
                rows.append(i)
                cols.append(i * m + ci)
                data.append(1.0)
            lb.append(1.0)
            ub.append(1.0)

        r = n
        for i in range(n):
            for ci in range(m):
                rows.append(r)
                cols.append(i * m + ci)
                data.append(1.0)
                rows.append(r)
                cols.append(m * n + ci)
                data.append(-1.0)
                lb.append(-np.inf)
                ub.append(0.0)
                r += 1

        A = csr_matrix((data, (rows, cols)), shape=(r, m * n + m))
        integrality = np.zeros(m * n + m, dtype=np.int8)
        integrality[:m * n] = 1
        bounds = Bounds(np.zeros(m * n + m), np.ones(m * n + m))

        try:
            res = milp(
                c_obj,
                integrality=integrality,
                bounds=bounds,
                constraints=LinearConstraint(A, lb, ub),
                options={"time_limit": 0.35, "presolve": True},
            )
        except Exception:
            return None

        if res is None or not getattr(res, "success", False) or res.x is None:
            return None

        assign = {}
        for i, it in enumerate(items):
            seg = res.x[i * m:(i + 1) * m]
            idx = int(np.argmax(seg))
            assign[it] = cand_list[idx]
        return assign

    if n <= 30:
        milp_assign = try_milp()
        if milp_assign is not None:
            return milp_assign

    best_assign = None
    best_cost = float("inf")

    for seed in range(6):
        order = list(items)
        cand_order = cand_list[:]
        if rng is not None and seed > 0:
            try:
                rng.shuffle(order)
            except Exception:
                pass
        if rng is not None and seed > 1:
            try:
                rng.shuffle(cand_order)
            except Exception:
                pass
        assign = greedy_assign(order, cand_order)
        cost = total_cost(assign)
        if cost < best_cost - 1e-12:
            best_assign = assign
            best_cost = cost

    for k in cand_list:
        total = float(box[k])
        ok = True
        for it in items:
            v = adj_cost[k, it]
            if not np.isfinite(v):
                ok = False
                break
            total += float(v)
        if ok:
            assign = {it: k for it in items}
            if total < best_cost - 1e-12:
                best_assign = assign
                best_cost = total

    if best_assign is None:
        best_assign = {it: 0 for it in items}
        best_cost = total_cost(best_assign)

    def local_improve(assign):
        current = total_cost(assign)
        improved = True
        passes = 0

        while improved and passes < 15:
            improved = False
            passes += 1

            for it in items:
                old = assign[it]
                for k in cand_list:
                    if k == old:
                        continue
                    if not np.isfinite(adj_cost[k, it]):
                        continue
                    trial = assign.copy()
                    trial[it] = k
                    c = total_cost(trial)
                    if c < current - 1e-12:
                        assign = trial
                        current = c
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            used_facs = list(set(assign.values()))
            for old_k in used_facs:
                old_items = [it for it, k in assign.items() if k == old_k]
                for new_k in cand_list:
                    if new_k == old_k:
                        continue
                    ok = True
                    for it in old_items:
                        if not np.isfinite(adj_cost[new_k, it]):
                            ok = False
                            break
                    if not ok:
                        continue
                    trial = assign.copy()
                    for it in old_items:
                        trial[it] = new_k
                    c = total_cost(trial)
                    if c < current - 1e-12:
                        assign = trial
                        current = c
                        improved = True
                        break
                if improved:
                    break

        return assign

    improved_assign = local_improve(dict(best_assign))
    improved_cost = total_cost(improved_assign)
    if improved_cost < best_cost - 1e-12:
        best_assign = improved_assign
        best_cost = improved_cost

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.ndim != 2:
        return {item: 0 for item in items}

    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.ndim != 3 or b.ndim != 2:
        return {item: 0 for item in items}
    if c.shape[0] != K or c.shape[1] != I or b.shape[0] != K:
        return {item: 0 for item in items}
    if j < 0 or j >= c.shape[2] or j >= b.shape[1]:
        return {item: 0 for item in items}

    penalty = _decode_penalties(inst, S_arr, artifact, t, T, K, I)

    adj_cost = np.full((K, I), np.inf, dtype=np.float64)
    for k in range(K):
        for item in items:
            val = c[k, item, j]
            if not np.isfinite(val):
                continue
            if k == 0:
                adj_cost[k, item] = float(val)
            else:
                if S_arr[k, item] > 0:
                    adj_cost[k, item] = float(val) + float(penalty[k, item])

    box = np.zeros(K, dtype=np.float64)
    for k in range(K):
        val = b[k, j]
        if np.isfinite(val):
            box[k] = max(0.0, float(val))
        else:
            box[k] = 0.0

    candidates = _select_candidates(K, items, adj_cost, box)

    assignment = None
    if len(items) <= 10:
        assignment = _solve_exact_candidates(items, j, adj_cost, box, candidates)

    if assignment is None:
        assignment = _solve_heuristic(items, j, adj_cost, box, candidates, rng)

    result = {}
    for item in items:
        k = assignment.get(item, 0)
        try:
            k = int(k)
        except Exception:
            k = 0
        if k < 0 or k >= K:
            k = 0
        result[item] = k

    return result