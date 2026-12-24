# DISPATCH_STRATEGY: Use the presolved preferred_rate/shadow_cap artifact as a per-unit scarcity
# penalty. For each real facility-item, target demand equals preferred_rate times the number of
# future periods after the current order (T-t-1). If current stock is below target, variable cost
# is increased by shadow_cap * (1 - S/target). Then the order-level facility-choice problem is
# solved exactly for moderate item counts; larger cases use exact enumeration when possible,
# a compact MILP when available, and otherwise a locally improved candidate search.
import itertools
import numpy as np

try:
    from scipy.optimize import milp as _milp, LinearConstraint, Bounds as _Bounds
    HAS_MILP = True
except Exception:
    HAS_MILP = False


def _decode_artifact(artifact, K, I):
    """Return sanitized (preferred_rate, shadow_cap, rate_horizon) from the artifact."""
    data = None
    if artifact is not None:
        try:
            data = artifact_data(artifact, default=None)
        except Exception:
            data = None

    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64), 0.0, 1

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            pref = np.zeros((K, I), dtype=np.float64)
        else:
            pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
            pref = np.maximum(pref, 0.0)
            pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        rate_horizon = int(data.get("rate_horizon", 1))
        if not np.isfinite(rate_horizon) or rate_horizon < 1:
            rate_horizon = 1

        return pref, shadow_cap, rate_horizon
    except Exception:
        return np.zeros((K, I), dtype=np.float64), 0.0, 1


def _build_costs(inst, q, j, S, pref, shadow_cap, t, T, rate_horizon):
    """Build effective item-facility variable costs for the current order."""
    K = int(inst.n_facilities)
    items = list(inst.order_types[q])
    m = len(items)

    # Only future periods after the current arrival can still create demand.
    # The artifact was encoded with rate_horizon = max(1, T-1), so use the
    # same convention here: no future penalty when the current order is the
    # last possible arrival period.
    future = max(0, int(T) - int(t) - 1)
    future = min(future, int(rate_horizon))

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    V = np.zeros((m, K), dtype=np.float64)

    for idx, item in enumerate(items):
        # Facility 0 is always available and never carries a scarcity penalty.
        V[idx, 0] = c_arr[0, item, j]

        for k in range(1, K):
            if S_arr[k, item] <= 0.0:
                V[idx, k] = 1e30
                continue

            v = c_arr[k, item, j]

            if future > 0 and shadow_cap > 0.0:
                rate = pref[k, item] if k < pref.shape[0] and item < pref.shape[1] else 0.0
                if rate > 1e-12:
                    target = rate * future
                    if target > 1e-12:
                        stock_ratio = S_arr[k, item] / target
                        if stock_ratio < 1.0:
                            v += shadow_cap * (1.0 - stock_ratio)

            V[idx, k] = v

    bvec = np.asarray(b_arr[:, j], dtype=np.float64)
    return V, bvec, items


def _order_cost(V, bvec, assign):
    """Compute actual per-order cost of an assignment list."""
    total = 0.0
    used = set()
    for i, k in enumerate(assign):
        total += V[i, k]
        used.add(k)
    total += sum(bvec[k] for k in used)
    return total


def _local_improve_assignment(V, bvec, assign):
    """Improve an assignment by single-item moves and full-facility merges."""
    m, K = V.shape
    current = list(assign)
    cur_cost = _order_cost(V, bvec, current)

    improved = True
    while improved:
        improved = False

        # Single-item move.
        for i in range(m):
            old = current[i]
            for k in range(K):
                if k == old or V[i, k] >= 1e30:
                    continue
                trial = current.copy()
                trial[i] = k
                trial_cost = _order_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from one used facility to another facility.
        used = set(current)
        for old in list(used):
            items_old = [i for i, k in enumerate(current) if k == old]
            for new in range(K):
                if new == old:
                    continue
                trial = current.copy()
                feasible = True
                for i in items_old:
                    if V[i, new] >= 1e30:
                        feasible = False
                        break
                    trial[i] = new
                if not feasible:
                    continue
                trial_cost = _order_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    return current


def _solve_order(V, bvec, rng=None):
    """Choose an order-level assignment minimizing adjusted costs plus box fees."""
    m, K = V.shape
    if m == 0:
        return []

    # Exact dynamic programming over item subsets. This solves the uncapacitated
    # order-level facility-choice problem for moderate item counts and any K.
    if m <= 10:
        max_mask = 1 << m
        sum_cost = np.full((max_mask, K), 1e30, dtype=np.float64)
        sum_cost[0, :] = 0.0

        for mask in range(1, max_mask):
            lb = mask & -mask
            i = lb.bit_length() - 1
            prev = mask ^ lb
            for k in range(K):
                pv = sum_cost[prev, k]
                vi = V[i, k]
                if pv < 1e30 and vi < 1e30:
                    sum_cost[mask, k] = pv + vi

        block_cost = [1e30] * max_mask
        block_fac = [-1] * max_mask
        for mask in range(1, max_mask):
            best = 1e30
            best_k = 0
            for k in range(K):
                row_v = sum_cost[mask, k]
                if row_v < 1e30:
                    total = row_v + bvec[k]
                    if total < best - 1e-12:
                        best = total
                        best_k = k
            block_cost[mask] = best
            block_fac[mask] = best_k

        dp = [1e30] * max_mask
        choose = [0] * max_mask
        dp[0] = 0.0

        for mask in range(1, max_mask):
            sub = mask
            best = 1e30
            best_sub = 0
            while sub:
                cost = block_cost[sub] + dp[mask ^ sub]
                if cost < best - 1e-12:
                    best = cost
                    best_sub = sub
                sub = (sub - 1) & mask
            dp[mask] = best
            choose[mask] = best_sub

        assign = [0] * m
        mask = max_mask - 1
        while mask:
            sub = choose[mask]
            k = block_fac[sub]
            if k < 0:
                k = 0
            for i in range(m):
                if sub & (1 << i):
                    assign[i] = k
            mask ^= sub
        return assign

    # Exact complete assignment enumeration for very small search spaces.
    try:
        prod_size = K ** m
    except OverflowError:
        prod_size = 10 ** 30

    if prod_size <= 150000:
        best_assign = None
        best_cost = 1e30
        for combo in itertools.product(range(K), repeat=m):
            c = _order_cost(V, bvec, list(combo))
            if c < best_cost - 1e-12:
                best_cost = c
                best_assign = list(combo)
        return best_assign

    # Exact subset enumeration over facilities that are allowed and paid for.
    R = K - 1
    if R <= 12:
        best_assign = None
        best_total = 1e30

        for mask_real in range(1 << R):
            for include0 in (0, 1):
                allowed = []
                if include0:
                    allowed.append(0)
                for k in range(1, K):
                    if mask_real & (1 << (k - 1)):
                        allowed.append(k)

                if not allowed:
                    continue

                assign = []
                total_var = 0.0
                feasible = True

                for i in range(m):
                    best_k = allowed[0]
                    best_v = V[i, best_k]

                    for k in allowed[1:]:
                        v = V[i, k]
                        if v < best_v - 1e-12:
                            best_k = k
                            best_v = v
                        elif abs(v - best_v) <= 1e-12 and k < best_k:
                            best_k = k
                            best_v = v

                    if best_v >= 1e30:
                        feasible = False
                        break

                    assign.append(best_k)
                    total_var += best_v

                if not feasible:
                    continue

                total = total_var + sum(bvec[k] for k in allowed)
                if total < best_total - 1e-12:
                    best_total = total
                    best_assign = assign

        return best_assign

    # For larger problem sizes, try a compact exact MILP if scipy's milp is available.
    if HAS_MILP and m * K <= 600:
        try:
            V_capped = np.minimum(V, 1e9)
            nvar = m * K + K
            c_obj = np.concatenate([V_capped.ravel(), bvec])
            integrality = np.ones(nvar, dtype=np.uint8)
            lb = np.zeros(nvar, dtype=np.float64)
            ub = np.ones(nvar, dtype=np.float64)

            # Equality: every item is assigned to exactly one facility.
            A_eq = np.zeros((m, nvar), dtype=np.float64)
            for i in range(m):
                A_eq[i, i * K:(i + 1) * K] = 1.0

            # y_k >= x_{i,k} for all real item-facility pairs.
            A_ub = np.zeros((m * K, nvar), dtype=np.float64)
            row = 0
            for i in range(m):
                base = i * K
                for k in range(K):
                    A_ub[row, base + k] = 1.0
                    A_ub[row, m * K + k] = -1.0
                    row += 1

            constraints = [
                LinearConstraint(A_eq, 1.0, 1.0),
                LinearConstraint(A_ub, -np.inf, 0.0),
            ]
            bounds = _Bounds(lb, ub)

            res = _milp(
                c=c_obj,
                integrality=integrality,
                bounds=bounds,
                constraints=constraints,
            )
            if res.success and res.x is not None:
                x = res.x[:m * K].reshape(m, K)
                return [int(np.argmax(x[i])) for i in range(m)]
        except Exception:
            pass

    # Large-facility fallback: build diverse candidates and locally improve them.
    candidates = [[0] * m]
    for k in range(1, K):
        if all(V[i, k] < 1e30 for i in range(m)):
            candidates.append([k] * m)

    # Greedy incremental candidate.
    assign = []
    used = set()
    for i in range(m):
        best_k = 0
        best_inc = V[i, 0] + (bvec[0] if 0 not in used else 0.0)
        for k in range(1, K):
            if V[i, k] >= 1e30:
                continue
            inc = V[i, k] + (bvec[k] if k not in used else 0.0)
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k
            elif abs(inc - best_inc) <= 1e-12 and k < best_k:
                best_inc = inc
                best_k = k
        assign.append(best_k)
        used.add(best_k)
    candidates.append(assign)

    # Diversify with random facility subsets.
    if rng is not None:
        for _ in range(30):
            allowed = [0]
            include_real = rng.integers(0, 2, size=K - 1).astype(bool)
            for idx, use in enumerate(include_real, start=1):
                if use:
                    allowed.append(idx)

            assign = []
            total_var = 0.0
            feasible = True
            for i in range(m):
                best_k = allowed[0]
                best_v = V[i, best_k]
                for k in allowed[1:]:
                    v = V[i, k]
                    if v < best_v - 1e-12:
                        best_k = k
                        best_v = v
                    elif abs(v - best_v) <= 1e-12 and k < best_k:
                        best_k = k
                        best_v = v
                if best_v >= 1e30:
                    feasible = False
                    break
                assign.append(best_k)
                total_var += best_v
            if feasible:
                candidates.append(assign)

    best_assign = None
    best_cost = 1e30
    for cand in candidates:
        cand = _local_improve_assignment(V, bvec, cand)
        c = _order_cost(V, bvec, cand)
        if c < best_cost - 1e-12:
            best_cost = c
            best_assign = cand

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for order type q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(np.asarray(S).shape[1])

    pref, shadow_cap, rate_horizon = _decode_artifact(artifact, K, I)
    V, bvec, items = _build_costs(
        inst, q, j, S, pref, shadow_cap, t, T, rate_horizon
    )

    assign = _solve_order(V, bvec, rng)

    return {int(item): int(assign[i]) for i, item in enumerate(items)}