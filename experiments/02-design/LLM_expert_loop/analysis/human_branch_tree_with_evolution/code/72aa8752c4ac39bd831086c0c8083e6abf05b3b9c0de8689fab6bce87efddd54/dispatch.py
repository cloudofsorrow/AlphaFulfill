# DISPATCH_STRATEGY: Convert live inventory into per-unit opportunity penalties
# using the artifact: penalty = savings[k,i] * P(Binomial(future_periods,
# use_rate[k,i]) >= S[k,i]). Add that penalty to real-facility variable costs,
# then solve the current order's fixed-charge facility assignment problem
# (variable item costs plus per-used-facility box fees). Small active facility
# sets are solved exactly by DP; larger sets use seeded local search. The
# artifact is the primary guidance signal through use_rate and savings.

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
    """Extract and validate artifact arrays. Returns (use_rate, savings) or None."""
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


def _compute_var_costs(inst, S, items, j, use_rate, savings, h):
    """Adjusted per-item variable cost matrix (items x facilities)."""
    c = np.asarray(inst.c, dtype=np.float64)
    K, I = S.shape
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

            stock = S[k, item]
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


def _solve_exact_dp(var_cost, box_fees, active):
    """Exact fixed-charge assignment via DP over used-facility subsets."""
    m = var_cost.shape[0]
    A = len(active)

    local_var = var_cost[:, active].astype(np.float64, copy=True)
    local_box = box_fees[active].astype(np.float64, copy=True)

    n_states = 1 << A
    inf = np.inf
    dp = np.full(n_states, inf, dtype=np.float64)
    dp[0] = 0.0

    parent = np.full((m, n_states), -1, dtype=np.int32)
    choice = np.full((m, n_states), -1, dtype=np.int8)

    for i in range(m):
        ndp = np.full(n_states, inf, dtype=np.float64)
        finite_masks = np.flatnonzero(np.isfinite(dp))

        for mask in finite_masks:
            base = dp[mask]
            for k in range(A):
                val = local_var[i, k]
                if not np.isfinite(val):
                    continue
                nm = mask | (1 << k)
                cand = base + val
                if cand < ndp[nm]:
                    ndp[nm] = cand
                    parent[i, nm] = mask
                    choice[i, nm] = k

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

    if best_mask < 0:
        return [0] * m

    assign_local = [0] * m
    mask = best_mask
    for i in range(m - 1, -1, -1):
        k = int(choice[i, mask])
        assign_local[i] = k
        mask = int(parent[i, mask])
        if mask < 0:
            break

    return [int(active[k]) for k in assign_local]


def _solve_local_search(var_cost, box_fees, active, rng):
    """Local search with several order-level seeds for larger active sets."""
    m = var_cost.shape[0]

    if len(active) > 250:
        cand_set = set()
        for i in range(m):
            row = var_cost[i, active]
            finite_local = np.where(np.isfinite(row))[0]
            if finite_local.size > 10:
                top_local = finite_local[np.argsort(row[finite_local], kind="stable")[:10]]
            else:
                top_local = finite_local
            cand_set.update(active[top_local].tolist())
        cand_set.add(0)
        candidates = np.array(sorted(cand_set), dtype=np.int64)
    else:
        candidates = active.astype(np.int64, copy=True)

    A = len(candidates)
    local_var = var_cost[:, candidates].astype(np.float64, copy=True)
    local_box = box_fees[candidates].astype(np.float64, copy=True)

    def eval_assign(assign):
        used = np.zeros(A, dtype=bool)
        total = 0.0
        for i, k in enumerate(assign):
            if not np.isfinite(local_var[i, k]):
                return np.inf
            total += local_var[i, k]
            used[k] = True
        total += float(np.sum(local_box[used]))
        return total

    def greedy(order):
        assign = np.empty(m, dtype=np.int64)
        used = set()
        for i in order:
            best_k = -1
            best_cost = np.inf
            for k in range(A):
                if not np.isfinite(local_var[i, k]):
                    continue
                cost = local_var[i, k] + (local_box[k] if k not in used else 0.0)
                if cost < best_cost - 1e-12 or (
                    cost <= best_cost + 1e-12 and k > 0 and best_k == 0
                ):
                    best_cost = cost
                    best_k = k
            if best_k < 0:
                best_k = 0
            assign[i] = best_k
            used.add(best_k)
        return assign

    def improve(assign):
        total = eval_assign(assign)
        if not np.isfinite(total):
            return assign, total

        improved = True
        while improved:
            improved = False
            order = list(range(m))
            if rng is not None:
                rng.shuffle(order)

            for i in order:
                old_k = assign[i]
                old_count = int(np.count_nonzero(assign == old_k)) or 1

                for k in range(A):
                    if k == old_k or not np.isfinite(local_var[i, k]):
                        continue

                    delta = local_var[i, k] - local_var[i, old_k]

                    if old_count == 1:
                        delta -= local_box[old_k]

                    if not np.any(assign[o] == k for o in range(m) if o != i):
                        delta += local_box[k]

                    if delta < -1e-12:
                        assign[i] = k
                        total += delta
                        improved = True
                        break

                if improved:
                    break

        return assign, total

    seeds = []
    seeds.append(greedy(range(m)))
    seeds.append(greedy(reversed(range(m))))

    for _ in range(2):
        shuf = list(range(m))
        if rng is not None:
            rng.shuffle(shuf)
        seeds.append(greedy(shuf))

    min_assign = np.empty(m, dtype=np.int64)
    for i in range(m):
        best_k = -1
        best_val = np.inf
        for k in range(A):
            val = local_var[i, k]
            if np.isfinite(val) and val < best_val - 1e-12:
                best_val = val
                best_k = k
            elif np.isfinite(val) and val <= best_val + 1e-12 and k > 0 and best_k == 0:
                best_val = val
                best_k = k
        min_assign[i] = best_k if best_k >= 0 else 0
    seeds.append(min_assign)

    single_costs = []
    for k in range(A):
        col = local_var[:, k]
        if np.all(np.isfinite(col)):
            cost = float(np.sum(col)) + float(local_box[k])
            single_costs.append((cost, k))
    single_costs.sort(key=lambda x: x[0])
    for _, k in single_costs[:5]:
        seeds.append(np.full(m, k, dtype=np.int64))

    best_assign = None
    best_total = np.inf
    for seed in seeds:
        assign, total = improve(seed.copy())
        if total < best_total:
            best_total = total
            best_assign = assign.copy()

    if best_assign is None:
        best_assign = np.zeros(m, dtype=np.int64)

    return [int(candidates[k]) for k in best_assign]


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

    use_exact = False
    if active.size <= 12:
        use_exact = True
    elif active.size <= 15:
        work = len(items) * (1 << active.size) * active.size
        use_exact = work <= 1_500_000

    if use_exact:
        orig_assign = _solve_exact_dp(var_cost, box_fees, active)
    else:
        orig_assign = _solve_local_search(var_cost, box_fees, active, rng)

    return {item: int(orig_assign[i]) for i, item in enumerate(items)}