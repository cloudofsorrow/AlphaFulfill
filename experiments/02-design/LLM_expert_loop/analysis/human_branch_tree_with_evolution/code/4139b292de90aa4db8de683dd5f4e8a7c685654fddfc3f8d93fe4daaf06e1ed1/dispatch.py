# DISPATCH_STRATEGY: Decode the scarcity_curve into per-unit scarcity penalties using
# penalty = cap * max(0, 1 - S / (rate * remaining_periods)). Add those penalties to real
# facility item costs, then solve an order-level fixed-charge assignment over a bounded
# candidate set. The artifact is the primary signal for inventory protection; c and b still
# reflect actual simulated costs. Small orders are solved exactly with a bitmask DP; larger
# orders use multi-start greedy + local search (single moves, pair swaps, facility merges).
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


def _select_candidates(K, items, adj_cost, box, max_cand=60):
    """Build a bounded facility candidate set for fixed-charge assignment."""
    if K - 1 <= 60:
        return list(range(K))

    cand = {0}
    top_per_item = 5
    top_total = 8
    top_box = 5
    n = len(items)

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

    ranked_box = []
    for k in range(1, K):
        if any(np.isfinite(adj_cost[k, item]) for item in items):
            ranked_box.append((float(box[k]), k))
    ranked_box.sort(key=lambda x: x[0])
    for _, k in ranked_box[:top_box]:
        cand.add(k)

    pair_top = 0
    if n <= 12:
        pair_top = 3 if n <= 8 else 2
    elif n <= 20 and K <= 1500:
        pair_top = 1

    if pair_top:
        for a in range(n):
            for b in range(a + 1, n):
                item_a, item_b = items[a], items[b]
                ranked_pair = []
                for k in range(1, K):
                    va = adj_cost[k, item_a]
                    vb = adj_cost[k, item_b]
                    if np.isfinite(va) and np.isfinite(vb):
                        ranked_pair.append((float(va) + float(vb) + float(box[k]), k))
                ranked_pair.sort(key=lambda x: x[0])
                for _, k in ranked_pair[:pair_top]:
                    cand.add(k)

    result = [0] + sorted(c for c in cand if c != 0)
    if len(result) > max_cand:
        result = result[:max_cand]
    return result


def _solve_exact_candidates(items, adj_cost, box, candidates):
    """Exact fixed-charge DP over a bounded candidate set."""
    n = len(items)
    if n == 0:
        return {}

    full = (1 << n) - 1
    INF = 1e100
    m = len(candidates)

    cost_sub = np.full((m, 1 << n), INF, dtype=np.float64)

    for ci, k in enumerate(candidates):
        cost_sub[ci, 0] = 0.0
        for mask in range(1, 1 << n):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = adj_cost[k, items[i]]
            prev_c = cost_sub[ci, prev]
            if np.isfinite(v) and np.isfinite(prev_c):
                cost_sub[ci, mask] = prev_c + float(v)
        for mask in range(1, 1 << n):
            if cost_sub[ci, mask] < INF / 2:
                cost_sub[ci, mask] += float(box[k])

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
        target = stages[ci + 1][mask]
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

        if not found:
            # Candidate was not used; mask remains unchanged.
            pass

    if mask != 0:
        for i, item in enumerate(items):
            if item not in assignment:
                assignment[item] = 0

    return assignment


def _solve_heuristic(items, adj_cost, box, candidates, rng, n_starts=5):
    """Multi-start greedy + local search for larger orders."""
    n = len(items)
    if n == 0:
        return {}

    cand_list = list(candidates)
    if 0 not in cand_list:
        cand_list = [0] + cand_list

    def total_cost(assign):
        used_facs = set(assign.values())
        total = sum(float(box[k]) for k in used_facs)
        for it, k in assign.items():
            v = adj_cost[k, it]
            if not np.isfinite(v):
                return float("inf")
            total += float(v)
        return total

    def greedy_assign(item_order, cand_order):
        assign = {}
        used = set()
        for it in item_order:
            best_k = 0
            best_val = float("inf")
            for k in cand_order:
                v = adj_cost[k, it]
                if not np.isfinite(v):
                    continue
                add = float(box[k]) if k not in used else 0.0
                val = float(v) + add
                if val < best_val - 1e-12 or (
                    val <= best_val + 1e-12 and k == 0 and best_k != 0
                ):
                    best_val = val
                    best_k = k
            assign[it] = best_k
            used.add(best_k)
        return assign

    def improve(assign, cost):
        improved = True
        passes = 0
        while improved and passes < 12:
            improved = False
            passes += 1

            # Single-item moves
            for it in items:
                old = assign[it]
                for k in cand_list:
                    if k == old:
                        continue
                    v = adj_cost[k, it]
                    if not np.isfinite(v):
                        continue
                    trial = assign.copy()
                    trial[it] = k
                    c = total_cost(trial)
                    if c < cost - 1e-12:
                        assign = trial
                        cost = c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Pair swaps
            for a in range(n):
                if improved:
                    break
                it_a = items[a]
                for b in range(a + 1, n):
                    it_b = items[b]
                    k_a = assign[it_a]
                    k_b = assign[it_b]
                    if k_a == k_b:
                        continue
                    if not np.isfinite(adj_cost[k_b, it_a]) or not np.isfinite(adj_cost[k_a, it_b]):
                        continue
                    trial = assign.copy()
                    trial[it_a] = k_b
                    trial[it_b] = k_a
                    c = total_cost(trial)
                    if c < cost - 1e-12:
                        assign = trial
                        cost = c
                        improved = True
                        break
            if improved:
                continue

            # Move all items currently assigned to one facility to another facility
            used_facs = set(assign.values())
            for old_k in used_facs:
                if improved:
                    break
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
                    if c < cost - 1e-12:
                        assign = trial
                        cost = c
                        improved = True
                        break
            if not improved:
                break

        return assign, cost

    # Deterministic start
    det_cand = sorted(cand_list, key=lambda k: (min(1.0, float(box[k])), k))
    assign = greedy_assign(items, det_cand)
    cost = total_cost(assign)
    assign, cost = improve(assign, cost)
    best_assign = assign
    best_cost = cost

    if rng is None:
        rng = np.random.default_rng(0)

    for _ in range(max(1, n_starts - 1)):
        sh_c = cand_list.copy()
        rng.shuffle(sh_c)
        sh_i = items.copy()
        rng.shuffle(sh_i)

        assign = greedy_assign(sh_i, sh_c)
        cost = total_cost(assign)
        assign, cost = improve(assign, cost)

        if cost < best_cost - 1e-12:
            best_assign = assign
            best_cost = cost

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S)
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

    # Tiny tie-break epsilon helps prefer fallback when real and fallback are equally good,
    # which saves scarce real inventory at no simulated-cost penalty.
    tie_eps = 1e-9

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
                    adj_cost[k, item] = float(val) + float(penalty[k, item]) + tie_eps

    box = np.zeros(K, dtype=np.float64)
    for k in range(K):
        val = b[k, j]
        if np.isfinite(val):
            box[k] = max(0.0, float(val))
        else:
            box[k] = 0.0

    candidates = _select_candidates(K, items, adj_cost, box)

    assignment = None
    if len(items) <= 10 and len(candidates) <= 65:
        assignment = _solve_exact_candidates(items, adj_cost, box, candidates)

    if assignment is None:
        assignment = _solve_heuristic(items, adj_cost, box, candidates, rng, n_starts=5)

    result = {}
    for item in items:
        k = assignment.get(item, 0)
        try:
            k = int(k)
        except Exception:
            k = 0
        if k < 0 or k >= K:
            k = 0
        if k != 0:
            if S_arr[k, item] <= 0 or not np.isfinite(adj_cost[k, item]):
                k = 0
        result[item] = k

    return result