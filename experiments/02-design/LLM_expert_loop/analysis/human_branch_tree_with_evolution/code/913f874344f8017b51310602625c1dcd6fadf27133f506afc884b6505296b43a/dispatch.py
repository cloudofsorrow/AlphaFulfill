# DISPATCH_STRATEGY: Decode the fixed presolve artifact into scarcity penalties using the
# shadow_cap/rate/horizon contract without the previous arbitrary local replacement cap.
# Additionally add a stochastic marginal-value correction: for each item, future demand is
# modeled as Binomial(T-t-1, sum of arrival probabilities for orders containing that item),
# and the marginal value of aggregate real stock is allocated to facilities by the artifact's
# preferred_rate. The assignment then minimizes deterministic current order cost plus these
# per-unit opportunity costs, with exact DP for small orders, scipy MILP for medium orders,
# and multi-start local search otherwise.

import math
import numpy as np


def _decode_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap, rate_horizon) or None if unusable."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    try:
        preferred = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        cap = float(data.get("shadow_cap"))
        horizon = int(data.get("rate_horizon"))
        item_ids = np.asarray(data.get("item_ids"))
        facility_ids = np.asarray(data.get("facility_ids"))
    except Exception:
        return None

    if preferred.shape != (K, I):
        return None
    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return None
    if not np.array_equal(item_ids, np.arange(I)) or not np.array_equal(facility_ids, np.arange(K)):
        return None
    if not math.isfinite(cap) or cap <= 0:
        return None

    preferred = np.nan_to_num(preferred, nan=0.0, posinf=0.0, neginf=0.0)
    preferred = np.clip(preferred, 0.0, None)
    preferred[0, :] = 0.0
    return preferred, cap, max(1, horizon)


def _compute_adj_matrix(inst, S, items, j, t, T, artifact):
    """Item-to-facility costs adjusted by decoded scarcity penalties."""
    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)
    adj = np.full((K, m), np.inf, dtype=np.float64)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    J = lam_arr.shape[1] if lam_arr.ndim > 1 else 0

    decoded = _decode_artifact(artifact, K, I)
    future_periods = int(T) - int(t) - 1
    if future_periods < 0:
        future_periods = 0

    # Fallback facility always has finite variable cost.
    for idx, item in enumerate(items):
        adj[0, idx] = float(c[0, item, j])

    if decoded is None:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S_arr[k, item]) > 0:
                    adj[k, idx] = float(c[k, item, j])
        return adj

    preferred, cap, _ = decoded

    if future_periods == 0:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if float(S_arr[k, item]) > 0:
                    adj[k, idx] = float(c[k, item, j])
        return adj

    # Precompute per-item aggregate scarcity information for the current order.
    item_info = {}
    for item in items:
        p_i = 0.0
        repl_sum = 0.0
        total_stock = float(np.sum(S_arr[1:, item]))
        total_pref = float(np.sum(preferred[1:, item]))

        for q, order_items in enumerate(inst.order_types):
            if item not in order_items:
                continue
            n = max(1, len(order_items))
            for jj in range(J):
                lam = float(lam_arr[q, jj])
                if lam <= 0:
                    continue
                p_i += lam

                c0 = float(c[0, item, jj])
                b0 = float(b[0, jj])
                fallback_unit = c0 + b0 / n

                best_real = float("inf")
                for kk in range(1, K):
                    if float(S_arr[kk, item]) > 0 and float(preferred[kk, item]) > 1e-12:
                        val = float(c[kk, item, jj]) + float(b[kk, jj]) / n
                        if val < best_real:
                            best_real = val

                if math.isfinite(best_real):
                    diff = fallback_unit - best_real
                    if diff > 0:
                        repl_sum += lam * diff

        item_info[item] = (p_i, repl_sum, total_stock, total_pref)

    try:
        from scipy.stats import binom as _binom
    except Exception:
        _binom = None

    for idx, item in enumerate(items):
        p_i, repl_sum, total_stock, total_pref = item_info[item]

        news_value_total = 0.0
        if (
            _binom is not None
            and future_periods > 0
            and p_i > 1e-12
            and total_pref > 1e-12
            and total_stock > 0.5
        ):
            repl_i = min(cap, repl_sum / p_i)
            short_prob = float(_binom.sf(int(total_stock) - 1, future_periods, min(1.0, p_i)))
            news_value_total = repl_i * short_prob

        for k in range(1, K):
            stock = float(S_arr[k, item])
            if stock <= 0:
                continue

            pr = float(preferred[k, item])

            # Raw artifact penalty: same scale/horizon convention as the fixed presolve.
            p_art = 0.0
            if pr > 1e-12:
                denom = pr * float(future_periods)
                if denom > 1e-12:
                    ratio = stock / denom
                    if ratio < 1.0:
                        p_art = cap * (1.0 - ratio)

            # Stochastic binomial correction allocated to this facility according to
            # the presolve preferred_rate shares.
            p_news = 0.0
            if news_value_total > 0 and total_pref > 1e-12:
                p_news = news_value_total * (pr / total_pref)

            penalty = max(p_art, 0.5 * p_news)
            penalty = min(cap, max(0.0, penalty))

            adj[k, idx] = float(c[k, item, j]) + penalty

    return adj


def _exact_assignment(adj, box, K, m):
    """Exact set-partition DP over items. Used only for small orders."""
    size = 1 << m
    one_cost = [float("inf")] * size
    one_fac = [-1] * size
    one_cost[0] = 0.0

    for k in range(K):
        adj_k = adj[k]
        box_k = float(box[k])

        sum_adj = [0.0] * size
        any_finite = False
        for mask in range(1, size):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            prev = sum_adj[mask ^ lsb]
            val = float(adj_k[idx])
            if math.isinf(prev) or math.isinf(val):
                sum_adj[mask] = float("inf")
            else:
                sum_adj[mask] = prev + val
                any_finite = True

        if not any_finite:
            continue

        for mask in range(1, size):
            s = sum_adj[mask]
            if not math.isinf(s):
                cand = s + box_k
                if cand < one_cost[mask] - 1e-12:
                    one_cost[mask] = cand
                    one_fac[mask] = k

    dp = [float("inf")] * size
    dp[0] = 0.0
    arg_sub = [0] * size

    for mask in range(1, size):
        sub = mask
        best_val = float("inf")
        best_sub = 0
        while sub:
            rem = mask ^ sub
            if one_cost[sub] < float("inf") and (rem == 0 or dp[rem] < float("inf")):
                val = dp[rem] + one_cost[sub]
                if val < best_val - 1e-12:
                    best_val = val
                    best_sub = sub
            sub = (sub - 1) & mask
        dp[mask] = best_val
        arg_sub[mask] = best_sub

    assign = [-1] * m
    mask = size - 1
    while mask:
        sub = arg_sub[mask]
        if sub <= 0 or one_fac[sub] < 0:
            for idx in range(m):
                if (mask >> idx) & 1:
                    assign[idx] = 0
            break
        k = one_fac[sub]
        for idx in range(m):
            if (sub >> idx) & 1:
                assign[idx] = k
        mask ^= sub

    return assign


def _milp_assignment(adj, box, K, m):
    """Exact MILP assignment for medium-size orders when scipy is available."""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import coo_matrix
    except Exception:
        return None

    n_y = K
    n_x = K * m
    n_vars = n_y + n_x
    big = 1e9

    c_obj = np.empty(n_vars, dtype=np.float64)
    for k in range(K):
        v = float(box[k])
        c_obj[k] = v if math.isfinite(v) else big
    for idx in range(m):
        base = n_y + idx * K
        for k in range(K):
            v = float(adj[k, idx])
            c_obj[base + k] = v if math.isfinite(v) else big

    eq_rows = []
    eq_cols = []
    eq_data = []
    for idx in range(m):
        for k in range(K):
            eq_rows.append(idx)
            eq_cols.append(n_y + idx * K + k)
            eq_data.append(1.0)
    A_eq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(m, n_vars)).tocsr()

    ub_rows = []
    ub_cols = []
    ub_data = []
    for idx in range(m):
        for k in range(K):
            row = idx * K + k
            ub_rows.append(row)
            ub_cols.append(n_y + idx * K + k)
            ub_data.append(1.0)
            ub_rows.append(row)
            ub_cols.append(k)
            ub_data.append(-1.0)
    A_ub = coo_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_x, n_vars)).tocsr()

    constraints = [
        LinearConstraint(A_eq, np.ones(m), np.ones(m)),
        LinearConstraint(A_ub, -np.inf, np.zeros(n_x)),
    ]
    bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))
    integrality = np.ones(n_vars, dtype=np.int32)

    try:
        res = milp(
            c=c_obj,
            constraints=constraints,
            bounds=bounds,
            integrality=integrality,
            options={"time_limit": 1.5, "mip_rel_gap": 0.0005},
        )
    except Exception:
        return None

    if res is None or res.x is None:
        return None
    if not np.all(np.isfinite(res.x)):
        return None

    assign = [0] * m
    for idx in range(m):
        base = n_y + idx * K
        vals = res.x[base:base + K]
        k_best = int(np.argmax(vals))
        if vals[k_best] < 0.5:
            k_best = 0
        assign[idx] = k_best
    return assign


def _heuristic_assignment(adj, box, K, m, rng):
    """Bounded multi-start local search for larger orders."""
    if K * m <= 12000:
        include_all = True
        top_n = K
    else:
        include_all = False
        top_n = max(25, min(60, 2000 // max(1, m)))

    finite_candidates = []
    for idx in range(m):
        scored = []
        for k in range(K):
            val = float(adj[k, idx])
            if math.isfinite(val):
                indiv = val + float(box[k])
                scored.append((indiv, val, float(box[k]), k))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        if include_all:
            chosen = [k for _, _, _, k in scored]
        else:
            chosen = [k for _, _, _, k in scored[:top_n]]
        if 0 not in chosen:
            chosen.insert(0, 0)
        finite_candidates.append(chosen)

    fac_score = []
    for k in range(K):
        s = float(box[k])
        cnt = 0
        for idx in range(m):
            v = float(adj[k, idx])
            if math.isfinite(v):
                s += v
                cnt += 1
        if cnt:
            fac_score.append((s, k))
    fac_score.sort()

    merge_candidates = {0}
    for cand in finite_candidates:
        merge_candidates.update(cand)
    for _, k in fac_score[:40]:
        merge_candidates.add(k)

    for idx in range(m):
        existing = set(finite_candidates[idx])
        for k in merge_candidates:
            if k not in existing and math.isfinite(float(adj[k, idx])):
                finite_candidates[idx].append(k)
        finite_candidates[idx].sort(
            key=lambda k: (float(adj[k, idx]) + float(box[k]), float(adj[k, idx]), float(box[k]), k)
        )

    merge_candidates = sorted(merge_candidates)

    def total_cost(assign):
        used = set()
        total = 0.0
        for idx, k in enumerate(assign):
            total += float(adj[k, idx])
            used.add(k)
        for k in used:
            total += float(box[k])
        return total

    def best_dest(idx, used, forbidden=None):
        best_k = forbidden if forbidden is not None else 0
        best_val = float("inf")
        for k in finite_candidates[idx]:
            if k == forbidden:
                continue
            val = float(adj[k, idx]) + (float(box[k]) if k not in used else 0.0)
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif val <= best_val + 1e-12 and k > 0 and best_k == 0:
                best_val = val
                best_k = k
        return best_k

    def greedy_start(order):
        used = set()
        arr = [0] * m
        for idx in order:
            k = best_dest(idx, used)
            arr[idx] = k
            used.add(k)
        return arr

    def local(assign):
        cur = assign[:]
        cur_cost = total_cost(cur)
        max_iter = 35 if m <= 24 else 20
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1

            # Single item moves.
            for idx in range(m):
                old = cur[idx]
                for k in finite_candidates[idx]:
                    if k == old:
                        continue
                    trial = cur[:]
                    trial[idx] = k
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur, cur_cost, improved = trial, c, True
                        break
                if improved:
                    break
            if improved:
                continue

            # Move all items of one facility to another single facility.
            used = set(cur)
            for old_f in list(used):
                old_items = [idx for idx, k in enumerate(cur) if k == old_f]
                if not old_items:
                    continue
                for new_f in merge_candidates:
                    if new_f == old_f:
                        continue
                    if any(not math.isfinite(float(adj[new_f, idx])) for idx in old_items):
                        continue
                    trial = cur[:]
                    for idx in old_items:
                        trial[idx] = new_f
                    c = total_cost(trial)
                    if c < cur_cost - 1e-12:
                        cur, cur_cost, improved = trial, c, True
                        break
                if improved:
                    break
            if improved:
                continue

            # Split all items of one facility among their best alternatives.
            used = set(cur)
            for old_f in list(used):
                old_items = [idx for idx, k in enumerate(cur) if k == old_f]
                if not old_items:
                    continue
                new_used = set(used)
                new_used.discard(old_f)
                trial = cur[:]
                for idx in old_items:
                    dest = best_dest(idx, new_used, forbidden=old_f)
                    trial[idx] = dest
                    new_used.add(dest)
                c = total_cost(trial)
                if c < cur_cost - 1e-12:
                    cur, cur_cost, improved = trial, c, True
                    break
            if improved:
                continue

            # Pairwise swaps.
            if m <= 40:
                for i in range(m):
                    for l in range(i + 1, m):
                        a1 = cur[i]
                        a2 = cur[l]
                        if a1 == a2:
                            continue
                        if not math.isfinite(float(adj[a2, i])) or not math.isfinite(float(adj[a1, l])):
                            continue
                        trial = cur[:]
                        trial[i] = a2
                        trial[l] = a1
                        c = total_cost(trial)
                        if c < cur_cost - 1e-12:
                            cur, cur_cost, improved = trial, c, True
                            break
                    if improved:
                        break

        return cur, cur_cost

    starts = []
    starts.append([0] * m)
    starts.append(greedy_start(range(m)))
    starts.append(greedy_start(reversed(range(m))))

    top_fac_count = 8 if m <= 30 else 5
    for _, k_fac in fac_score[:top_fac_count]:
        arr = [0] * m
        used = set()
        for idx in range(m):
            if math.isfinite(float(adj[k_fac, idx])):
                arr[idx] = k_fac
                used.add(k_fac)
            else:
                arr[idx] = best_dest(idx, used)
                used.add(arr[idx])
        starts.append(arr)

    if rng is not None:
        random_count = 6 if m <= 25 else 2
        for _ in range(random_count):
            order = list(range(m))
            rng.shuffle(order)
            starts.append(greedy_start(order))

    best_assign = [0] * m
    best_cost = total_cost(best_assign)
    for start in starts:
        a, c = local(start)
        if c < best_cost - 1e-12:
            best_assign = a
            best_cost = c

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.c.shape[1])
    m = len(items)

    adj = _compute_adj_matrix(inst, S, items, j, t, T, artifact)
    box = np.asarray(inst.b, dtype=np.float64)[:, j]

    size = 1 << m
    use_exact = m <= 18 and size * K <= 5_000_000

    if use_exact:
        assign_idx = _exact_assignment(adj, box, K, m)
    else:
        assign_idx = None
        if m <= 40 and K * m <= 4000:
            assign_idx = _milp_assignment(adj, box, K, m)
        if assign_idx is None:
            assign_idx = _heuristic_assignment(adj, box, K, m, rng)

    allocation = {}
    for idx, item in enumerate(items):
        k = int(assign_idx[idx])
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation