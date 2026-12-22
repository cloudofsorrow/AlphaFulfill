# DISPATCH_STRATEGY: Convert live stock into per-unit future scarcity penalties from the artifact
# (savings[k,i] * P(Binomial(future_periods, use_rate[k,i]) >= S[k,i])) and add them to real
# facility variable costs. Then solve the current order's fixed-charge assignment (variable item
# costs plus per-used-facility box fees) exactly for small active facility sets, and with a
# facility-subset local search for larger sets. The local search can open a new facility for
# several items simultaneously, so it avoids the main weakness of single-item move searches.

import math
import numpy as np

try:
    from scipy.stats import binom as _binom
except Exception:
    _binom = None


def _binomial_tail(S, h, p):
    """Return P(Binomial(h, p) >= S), with a normal-approximation fallback."""
    if S <= 0:
        return 1.0
    if h <= 0 or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0 if S <= h else 0.0

    h = int(h)
    S = int(S)

    if _binom is not None:
        try:
            return float(_binom.sf(S - 1, h, p))
        except Exception:
            pass

    mean = h * p
    sd = math.sqrt(h * p * (1.0 - p))
    if sd <= 1e-12:
        return 1.0 if S <= mean else 0.0
    z = (S - 0.5 - mean) / sd
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _parse_artifact(artifact, inst):
    """Validate and return (use_rate, savings) from the artifact, or (None, None)."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None, None

    try:
        use_rate = np.asarray(data.get("use_rate"), dtype=np.float64)
        savings = np.asarray(data.get("savings"), dtype=np.float64)
    except Exception:
        return None, None

    if use_rate.ndim != 2 or savings.shape != use_rate.shape:
        return None, None

    S = np.asarray(inst.S)
    if use_rate.shape[0] != S.shape[0] or use_rate.shape[1] != S.shape[1]:
        return None, None

    use_rate = np.clip(use_rate, 0.0, 1.0)
    savings = np.clip(savings, 0.0, None)
    return use_rate, savings


def _compute_var_costs(inst, S_arr, items, j, use_rate, savings, h):
    """Adjusted per-item variable cost matrix (items x facilities)."""
    c = np.asarray(inst.c, dtype=np.float64)
    K, I = S_arr.shape
    m = len(items)
    var = np.full((m, K), np.inf, dtype=np.float64)

    for i_idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                if c.ndim == 3:
                    var[i_idx, k] = c[k, item, j]
                elif c.ndim == 2:
                    var[i_idx, k] = c[k, item]
                continue

            stock = S_arr[k, item]
            if stock <= 0:
                continue

            if c.ndim == 3:
                base = c[k, item, j]
            elif c.ndim == 2:
                base = c[k, item]
            else:
                continue

            if not np.isfinite(base):
                continue

            penalty = 0.0
            if h > 0 and savings[k, item] > 0.0 and use_rate[k, item] > 0.0:
                tail = _binomial_tail(stock, h, use_rate[k, item])
                penalty = savings[k, item] * tail

            var[i_idx, k] = base + penalty

    return var


def _solve_order_assignment(var_cost, box_fees, active, rng):
    """Solve a single order's fixed-charge item->facility assignment.

    Returns a list of global facility indices, one per item in var_cost order.
    """
    m = var_cost.shape[0]
    A = active.size

    local_var = var_cost[:, active].astype(np.float64, copy=True)
    local_box = box_fees[active].astype(np.float64, copy=True)

    # Exact DP over used-facility subsets for small active sets.
    use_exact = False
    if A <= 15:
        use_exact = True
    elif A <= 17:
        work = m * (1 << A) * A
        use_exact = work <= 4_000_000

    if use_exact:
        n_states = 1 << A
        inf = np.inf
        dp = np.full(n_states, inf, dtype=np.float64)
        dp[0] = 0.0
        parent = np.full((m, n_states), -1, dtype=np.int32)
        choice = np.full((m, n_states), -1, dtype=np.int8)

        for i in range(m):
            ndp = np.full(n_states, inf, dtype=np.float64)
            finite_masks = np.flatnonzero(np.isfinite(dp))

            row = local_var[i]
            finite_local = np.where(np.isfinite(row))[0]

            for mask in finite_masks:
                base = dp[mask]
                for k in finite_local:
                    nm = mask | (1 << int(k))
                    cand = base + row[k]
                    if cand < ndp[nm]:
                        ndp[nm] = cand
                        parent[i, nm] = mask
                        choice[i, nm] = int(k)
            dp = ndp

        box_sum = np.zeros(n_states, dtype=np.float64)
        for mask in range(1, n_states):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + local_box[k]

        best_total = inf
        best_mask = -1
        for mask in range(n_states):
            if np.isfinite(dp[mask]):
                total = dp[mask] + box_sum[mask]
                if total < best_total:
                    best_total = total
                    best_mask = mask

        if best_mask >= 0:
            assign_local = [0] * m
            mask = best_mask
            for i in range(m - 1, -1, -1):
                k = int(choice[i, mask])
                assign_local[i] = k
                mask = int(parent[i, mask])
                if mask < 0:
                    break
            return [int(active[k]) for k in assign_local]

    # For large active sets, prune to a promising candidate subset for local search.
    if A > 60:
        chosen = set()

        fb_positions = np.where(active == 0)[0]
        if fb_positions.size:
            chosen.add(int(fb_positions[0]))

        L = max(2, min(8, 20 // max(1, m)))
        for i in range(m):
            row = local_var[i]
            finite_local = np.where(np.isfinite(row))[0]
            if finite_local.size > L:
                top = finite_local[np.argsort(row[finite_local], kind="stable")[:L]]
            else:
                top = finite_local
            chosen.update(int(x) for x in top)

        avg = np.full(A, np.inf, dtype=np.float64)
        for k in range(A):
            vals = local_var[:, k]
            finite_vals = vals[np.isfinite(vals)]
            if finite_vals.size:
                avg[k] = float(np.mean(finite_vals)) + float(local_box[k]) / max(1, m)

        valid = np.where(np.isfinite(avg))[0]
        if valid.size > 6:
            top_global = valid[np.argsort(avg[valid], kind="stable")[:6]]
        else:
            top_global = valid
        chosen.update(int(x) for x in top_global)

        cand_local = np.array(sorted(chosen), dtype=np.int64)
        local_var2 = local_var[:, cand_local]
        local_box2 = local_box[cand_local]
        active2 = active[cand_local]

        # If pruning made exact DP feasible, use it.
        A2 = cand_local.size
        use_exact2 = A2 <= 15
        if A2 <= 17 and not use_exact2:
            use_exact2 = m * (1 << A2) * A2 <= 4_000_000
        if use_exact2:
            n_states2 = 1 << A2
            inf = np.inf
            dp2 = np.full(n_states2, inf, dtype=np.float64)
            dp2[0] = 0.0
            parent2 = np.full((m, n_states2), -1, dtype=np.int32)
            choice2 = np.full((m, n_states2), -1, dtype=np.int8)

            for i in range(m):
                ndp2 = np.full(n_states2, inf, dtype=np.float64)
                finite_masks2 = np.flatnonzero(np.isfinite(dp2))
                row2 = local_var2[i]
                finite_local2 = np.where(np.isfinite(row2))[0]
                for mask in finite_masks2:
                    base = dp2[mask]
                    for k in finite_local2:
                        nm = mask | (1 << int(k))
                        cand = base + row2[k]
                        if cand < ndp2[nm]:
                            ndp2[nm] = cand
                            parent2[i, nm] = mask
                            choice2[i, nm] = int(k)
                dp2 = ndp2

            box_sum2 = np.zeros(n_states2, dtype=np.float64)
            for mask in range(1, n_states2):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                box_sum2[mask] = box_sum2[mask ^ lsb] + local_box2[k]

            best_total2 = inf
            best_mask2 = -1
            for mask in range(n_states2):
                if np.isfinite(dp2[mask]):
                    total = dp2[mask] + box_sum2[mask]
                    if total < best_total2:
                        best_total2 = total
                        best_mask2 = mask

            if best_mask2 >= 0:
                assign_local2 = [0] * m
                mask = best_mask2
                for i in range(m - 1, -1, -1):
                    k = int(choice2[i, mask])
                    assign_local2[i] = k
                    mask = int(parent2[i, mask])
                    if mask < 0:
                        break
                return [int(active2[k]) for k in assign_local2]
    else:
        cand_local = np.arange(A)
        local_var2 = local_var
        local_box2 = local_box
        active2 = active

    return _used_set_local_search(local_var2, local_box2, active2, rng)


def _used_set_local_search(local_var, local_box, active, rng):
    """Facility-subset local search with multi-item facility-opening moves."""
    A = local_var.shape[1]
    m = local_var.shape[0]

    fb_arr = np.where(active == 0)[0]
    fb = int(fb_arr[0]) if fb_arr.size else -1

    def _eval_U(U):
        U = set(U)
        assign = np.empty(m, dtype=np.int64)
        used = set()
        total_var = 0.0

        for i in range(m):
            best_k = -1
            best_val = np.inf
            for k in U:
                val = local_var[i, k]
                if not np.isfinite(val):
                    continue
                if (
                    best_k < 0
                    or val < best_val - 1e-12
                    or (val <= best_val + 1e-12 and k != fb and best_k == fb)
                ):
                    best_val = val
                    best_k = k

            if best_k < 0:
                return None, set(), np.inf

            assign[i] = best_k
            used.add(best_k)
            total_var += best_val

        total = total_var + sum(local_box[k] for k in used)
        return assign, used, total

    def _greedy_seed(order):
        assign = np.empty(m, dtype=np.int64)
        used = set()
        for i in order:
            best_k = -1
            best_cost = np.inf
            for k in range(A):
                val = local_var[i, k]
                if not np.isfinite(val):
                    continue
                cost = val + (local_box[k] if k not in used else 0.0)
                if (
                    best_k < 0
                    or cost < best_cost - 1e-12
                    or (cost <= best_cost + 1e-12 and k != fb and best_k == fb)
                ):
                    best_cost = cost
                    best_k = k
            if best_k < 0:
                best_k = fb
            assign[i] = best_k
            used.add(int(best_k))
        return set(used)

    seeds = []
    seeds.append({fb} | _greedy_seed(range(m)))
    seeds.append({fb} | _greedy_seed(range(m - 1, -1, -1)))
    if rng is not None:
        order = list(range(m))
        rng.shuffle(order)
        seeds.append({fb} | _greedy_seed(order))

    per_best = {fb}
    for i in range(m):
        row = local_var[i]
        finite_local = np.where(np.isfinite(row))[0]
        if finite_local.size:
            best_local = finite_local[np.argmin(row[finite_local])]
            per_best.add(int(best_local))
    seeds.append(per_best)

    seeds.append({fb})

    avg = np.full(A, np.inf, dtype=np.float64)
    for k in range(A):
        vals = local_var[:, k]
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size:
            avg[k] = float(np.mean(finite_vals)) + float(local_box[k]) / max(1, m)
    valid = np.where(np.isfinite(avg))[0]
    if valid.size > 6:
        top_singletons = valid[np.argsort(avg[valid], kind="stable")[:6]]
    else:
        top_singletons = valid
    for k in top_singletons:
        seeds.append({fb, int(k)})

    unique_seeds = []
    for s in seeds:
        if s not in unique_seeds:
            unique_seeds.append(s)
        if len(unique_seeds) >= 10:
            break

    best_assign_global = None
    best_total_global = np.inf

    for seed in unique_seeds:
        assign, used, total = _eval_U(seed)
        if not np.isfinite(total):
            continue

        U = set(used)
        best_assign = assign
        best_total = total
        best_U = U

        while True:
            improved = False

            # Add one facility.
            for k in range(A):
                if k in U:
                    continue
                a, u, t = _eval_U(U | {k})
                if t < best_total - 1e-12:
                    best_total = t
                    best_U = set(u)
                    best_assign = a
                    improved = True

            # Remove one facility.
            for k in list(U):
                if len(U) == 1 and k == fb:
                    continue
                a, u, t = _eval_U(U - {k})
                if t < best_total - 1e-12:
                    best_total = t
                    best_U = set(u)
                    best_assign = a
                    improved = True

            if improved:
                U = best_U
                continue

            # Swap one used facility with one unused facility.
            swap_improved = False
            U_list = list(U)
            for k in U_list:
                if len(U) == 1 and k == fb:
                    continue
                for kk in range(A):
                    if kk in U:
                        continue
                    a, u, t = _eval_U((U - {k}) | {kk})
                    if t < best_total - 1e-12:
                        best_total = t
                        best_U = set(u)
                        best_assign = a
                        swap_improved = True

            if swap_improved:
                U = best_U
                continue
            break

        if best_total < best_total_global:
            best_total_global = best_total
            best_assign_global = best_assign.copy()

    if best_assign_global is None:
        best_assign_global = np.zeros(m, dtype=np.int64)

    return [int(active[k]) for k in best_assign_global]


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    use_rate, savings = _parse_artifact(artifact, inst)
    if use_rate is None:
        use_rate = np.zeros((K, I), dtype=np.float64)
        savings = np.zeros((K, I), dtype=np.float64)

    h_future = max(0, int(T) - int(t) - 1)
    var_cost = _compute_var_costs(inst, S_arr, items, j, use_rate, savings, h_future)

    b = np.asarray(inst.b, dtype=np.float64)
    if b.ndim == 2:
        box_fees = b[:, j].astype(np.float64)
    elif b.ndim == 1:
        box_fees = b.astype(np.float64)
    else:
        box_fees = np.zeros(K, dtype=np.float64)

    active = np.array(
        [k for k in range(K) if np.any(np.isfinite(var_cost[:, k]))],
        dtype=np.int64,
    )
    if active.size == 0:
        return {item: 0 for item in items}

    if int(active[0]) != 0:
        active = np.array([0] + [int(k) for k in active if int(k) != 0], dtype=np.int64)

    assign_global = _solve_order_assignment(var_cost, box_fees, active, rng)
    return {item: int(assign_global[i]) for i, item in enumerate(items)}