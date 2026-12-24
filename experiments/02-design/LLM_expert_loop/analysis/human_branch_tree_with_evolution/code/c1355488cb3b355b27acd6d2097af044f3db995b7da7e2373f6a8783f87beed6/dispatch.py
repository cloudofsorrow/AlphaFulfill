# DISPATCH_STRATEGY:
# Use the presolve Artifact's preferred_rate and shadow_cap to impose a per-item
# real-inventory scarcity penalty:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, T - t - 1). At the terminal period t >= T-1 the
# penalty is strictly zero. Dispatch then solves an order-level assignment that
# minimizes exact per-order cost: variable c[k,i,j] plus the per-used-facility
# box fee b[k,j], plus the decoded scarcity penalty. Small orders are solved with
# an exact subset-partition DP using every facility; larger orders use a
# multiple-start local-search/merge heuristic with the same cost model.
import numpy as np

_EXACT_MAX_ITEMS = 10
_INF = 1e100


def _build_penalties(artifact, items, S, t, T, K, I):
    """Decode the Artifact into a K x len(items) scarcity penalty matrix."""
    future_periods = max(0, int(T) - int(t) - 1)
    penalty_mat = np.zeros((K, len(items)), dtype=np.float64)
    shadow_cap = 0.0

    if future_periods <= 0:
        return penalty_mat, shadow_cap, future_periods

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        data = None

    if not isinstance(data, dict):
        return penalty_mat, shadow_cap, future_periods

    def _safe_float(value, default=0.0):
        try:
            v = float(value)
            if not np.isfinite(v):
                return default
            return v
        except Exception:
            return default

    sc = _safe_float(data.get("shadow_cap"), 0.0)
    if sc < 0.0:
        sc = 0.0
    shadow_cap = sc

    if shadow_cap <= 0.0:
        return penalty_mat, shadow_cap, future_periods

    try:
        arr = np.asarray(data.get("preferred_rate"), dtype=np.float64)
    except Exception:
        return penalty_mat, shadow_cap, future_periods

    if arr is None or arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
        return penalty_mat, shadow_cap, future_periods

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)

    for k in range(1, K):
        for idx, item in enumerate(items):
            if item < 0 or item >= I:
                continue
            rate = arr[k, item]
            if rate <= 1e-12:
                continue
            try:
                stock = float(S[k, item])
            except Exception:
                continue
            if not np.isfinite(stock) or stock <= 0.0:
                continue
            target = rate * future_periods
            if target <= 1e-12:
                continue
            ratio = stock / target
            if ratio < 1.0:
                penalty_mat[k, idx] = shadow_cap * (1.0 - ratio)

    return penalty_mat, shadow_cap, future_periods


def _solve_exact(items, j, S, c, b, K, penalty_mat):
    """Exact subset-partition DP for small orders, using all facilities."""
    n = len(items)
    if n == 0:
        return {}

    full = 1 << n

    fixed = np.empty(K, dtype=np.float64)
    for k in range(K):
        fv = float(b[k, j])
        if not np.isfinite(fv):
            fv = _INF
        fixed[k] = fv

    item_cost = np.full((K, n), _INF, dtype=np.float64)
    feasible = np.ones((K, n), dtype=bool)

    for k in range(K):
        for idx, item in enumerate(items):
            if k > 0 and float(S[k, item]) <= 0.0:
                feasible[k, idx] = False
                continue
            val = float(c[k, item, j]) + float(penalty_mat[k, idx])
            if not np.isfinite(val):
                val = _INF
            item_cost[k, idx] = val

    def _bits(mask):
        out = []
        while mask:
            lsb = mask & -mask
            out.append(lsb.bit_length() - 1)
            mask ^= lsb
        return out

    sub_cost = np.full(full, _INF, dtype=np.float64)
    sub_fac = np.full(full, -1, dtype=np.int32)

    for sub in range(1, full):
        idxs = _bits(sub)
        best = _INF
        bestk = -1
        for k in range(K):
            total = fixed[k]
            ok = True
            for idx in idxs:
                if not feasible[k, idx]:
                    ok = False
                    break
                total += item_cost[k, idx]
            if ok and total < best:
                best = total
                bestk = k
        if bestk >= 0:
            sub_cost[sub] = best
            sub_fac[sub] = bestk

    dp = np.full(full, _INF, dtype=np.float64)
    dp[0] = 0.0
    parent_sub = np.zeros(full, dtype=np.int32)

    for mask in range(1, full):
        best = _INF
        best_sub = 0
        sub = mask
        while sub:
            prev = mask ^ sub
            if dp[prev] < _INF and sub_cost[sub] < _INF:
                val = dp[prev] + sub_cost[sub]
                if val < best - 1e-12:
                    best = val
                    best_sub = sub
            sub = (sub - 1) & mask
        dp[mask] = best
        parent_sub[mask] = best_sub

    if dp[full - 1] >= _INF / 2:
        return None

    assignment = {}
    mask = full - 1
    while mask:
        sub = int(parent_sub[mask])
        if sub == 0:
            return None
        k = int(sub_fac[sub])
        if k < 0:
            return None
        temp = sub
        while temp:
            lsb = temp & -temp
            idx = lsb.bit_length() - 1
            assignment[items[idx]] = k
            temp ^= lsb
        mask ^= sub

    if len(assignment) != n:
        return None
    return assignment


def _solve_heuristic(items, j, S, c, b, K, penalty_mat):
    """Multiple-start local search for larger orders, same cost model."""
    n = len(items)

    fixed = np.empty(K, dtype=np.float64)
    var_mat = np.full((K, n), _INF, dtype=np.float64)

    for k in range(K):
        fv = float(b[k, j])
        if not np.isfinite(fv):
            fv = _INF
        fixed[k] = fv
        for idx, item in enumerate(items):
            if k > 0 and float(S[k, item]) <= 0.0:
                continue
            val = float(c[k, item, j]) + float(penalty_mat[k, idx])
            if not np.isfinite(val):
                val = _INF
            var_mat[k, idx] = val

    def calc_total(assign):
        used = set(assign)
        total = sum(fixed[k] for k in used)
        for idx, k in enumerate(assign):
            total += var_mat[k, idx]
        return total

    def local_improve(assign):
        counts = [0] * K
        for k in assign:
            counts[k] += 1
        used = set(assign)
        total = calc_total(assign)

        improved = True
        while improved:
            improved = False
            best_delta = 0.0
            best_move = None

            for idx in range(n):
                old = assign[idx]
                old_var = var_mat[old, idx]
                for new in range(K):
                    if new == old:
                        continue
                    new_var = var_mat[new, idx]
                    if new_var >= _INF / 2:
                        continue

                    delta = new_var - old_var
                    if new not in used:
                        delta += fixed[new]
                    if counts[old] == 1:
                        delta -= fixed[old]

                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_move = (idx, new)

            if best_delta < -1e-12:
                idx, new = best_move
                old = assign[idx]
                assign[idx] = new

                counts[old] -= 1
                if counts[old] == 0:
                    used.remove(old)

                if new not in used:
                    used.add(new)
                    counts[new] = 1
                else:
                    counts[new] += 1

                total += best_delta
                improved = True

        return total

    def merge_pass(assign):
        counts = [0] * K
        for k in assign:
            counts[k] += 1
        used = set(assign)
        changed = False

        while True:
            best_delta = 0.0
            best_move = None

            for src in list(used):
                src_items = [idx for idx in range(n) if assign[idx] == src]
                if not src_items:
                    continue

                for dst in range(K):
                    if dst == src:
                        continue

                    delta = 0.0
                    ok = True
                    for idx in src_items:
                        if var_mat[dst, idx] >= _INF / 2:
                            ok = False
                            break
                        delta += var_mat[dst, idx] - var_mat[src, idx]

                    if not ok:
                        continue

                    if dst not in used:
                        delta += fixed[dst]
                    delta -= fixed[src]

                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_move = (src, dst)

            if best_delta < -1e-12:
                src, dst = best_move
                src_items = [idx for idx in range(n) if assign[idx] == src]
                for idx in src_items:
                    assign[idx] = dst

                counts[dst] += len(src_items)
                if dst not in used:
                    used.add(dst)

                counts[src] -= len(src_items)
                if counts[src] == 0:
                    used.remove(src)

                changed = True
            else:
                break

        return changed

    def optimize(assign):
        assign = assign[:]
        for _ in range(8):
            local_improve(assign)
            if not merge_pass(assign):
                break
        local_improve(assign)
        return assign, calc_total(assign)

    candidates = []

    # All fallback.
    candidates.append([0] * n)

    # Independent best with fixed fee included.
    cand = []
    for idx in range(n):
        best_val = _INF
        best_k = 0
        for k in range(K):
            if var_mat[k, idx] >= _INF / 2:
                continue
            val = var_mat[k, idx] + fixed[k]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        cand.append(best_k)
    candidates.append(cand)

    # Variable-cost-only best.
    cand = []
    for idx in range(n):
        best_val = _INF
        best_k = 0
        for k in range(K):
            if var_mat[k, idx] >= _INF / 2:
                continue
            val = var_mat[k, idx]
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        cand.append(best_k)
    candidates.append(cand)

    # Greedy incremental assignment.
    assign = [-1] * n
    used = set()
    remaining = set(range(n))
    while remaining:
        best_inc = _INF
        best_idx = -1
        best_k = -1
        for idx in remaining:
            for k in range(K):
                if var_mat[k, idx] >= _INF / 2:
                    continue
                inc = var_mat[k, idx]
                if k not in used:
                    inc += fixed[k]
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_idx = idx
                    best_k = k
        if best_idx < 0:
            for idx in remaining:
                assign[idx] = 0
            break
        assign[best_idx] = best_k
        used.add(best_k)
        remaining.remove(best_idx)
    candidates.append(assign)

    best_assign = None
    best_total = _INF
    for cand in candidates:
        assign, total = optimize(cand)
        if total < best_total - 1e-12:
            best_total = total
            best_assign = assign[:]

    if best_assign is None:
        best_assign = [0] * n

    return {items[idx]: int(best_assign[idx]) for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])

    penalty_mat, shadow_cap, future_periods = _build_penalties(
        artifact, items, S, t, T, K, I
    )

    if len(items) <= _EXACT_MAX_ITEMS:
        exact = _solve_exact(items, j, S, inst.c, inst.b, K, penalty_mat)
        if exact is not None and len(exact) == len(items):
            return exact

    sol = _solve_heuristic(items, j, S, inst.c, inst.b, K, penalty_mat)

    if len(sol) != len(items):
        return {item: 0 for item in items}

    return sol