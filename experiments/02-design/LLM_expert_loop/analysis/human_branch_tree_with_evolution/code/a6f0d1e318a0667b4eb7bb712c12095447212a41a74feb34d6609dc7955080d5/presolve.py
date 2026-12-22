# PRESOLVE_PURPOSE: Provide expected per-period optimal fluid-usage rates by facility and item,
# plus a directly usable per-facility/item penalty cap for inventory-protection. The rates are
# computed from a deterministic fluid LP followed by sampled scenario LP duals, blending the
# deterministic and stochastic solutions. The penalty cap is stored explicitly so dispatch does
# not recompute it from raw costs.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array, K=inst.n_facilities,
# I=number of items; "penalty_cap": (K, I) float32 numpy array; "item_ids": (I,) int32 numpy
# array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected number of
# arriving orders per period that the presolved fluid policy targets for facility k and item i.
# penalty_cap[k,i] is the nonnegative per-unit penalty cap to use when current stock is below
# the remaining target. Facility 0 entries are zero in both arrays.}

import numpy as np


def _build_order_groups(inst, demand_flat=None):
    lam_prob = np.asarray(inst.lam, dtype=np.float64)
    Q = len(inst.order_types)
    J = lam_prob.shape[1]
    if demand_flat is None:
        D = lam_prob * float(inst.T)
    else:
        D = np.asarray(demand_flat, dtype=np.float64).reshape(Q, J)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = D[q, j]
            if d > 1e-12:
                orders.append((items, j, d))
    return orders


def _solve_fluid_lp(orders, S, c, b, K, I):
    try:
        import scipy.optimize as opt
        import scipy.sparse as sp
    except Exception:
        return None

    n_orders = len(orders)
    n_items_each = [len(items) for items, _, _ in orders]
    n_x = sum(ni * K for ni in n_items_each)
    n_z = n_orders * K
    n_vars = n_x + n_z

    if n_vars == 0 or n_vars > 30000:
        return None

    x_start = []
    pos = 0
    for ni in n_items_each:
        x_start.append(pos)
        pos += ni * K

    obj = np.zeros(n_vars, dtype=np.float64)

    n_eq = int(sum(n_items_each))
    eq_rows = []
    eq_cols = []
    eq_vals = []
    b_eq = np.ones(n_eq, dtype=np.float64)

    n_ub = n_x + (K - 1) * I
    ub_rows = []
    ub_cols = []
    ub_vals = []
    b_ub = np.zeros(n_ub, dtype=np.float64)

    eq_row = 0
    for o, (items, j, D) in enumerate(orders):
        x0 = x_start[o]
        z0 = n_x + o * K

        for a, item in enumerate(items):
            for k in range(K):
                col = x0 + a * K + k
                obj[col] = D * float(c[k, item, j])
                eq_rows.append(eq_row)
                eq_cols.append(col)
                eq_vals.append(1.0)
            eq_row += 1

        for k in range(K):
            obj[z0 + k] = D * float(b[k, j])

    ub_row = 0
    for o, (items, j, D) in enumerate(orders):
        x0 = x_start[o]
        z0 = n_x + o * K
        for a in range(len(items)):
            for k in range(K):
                colx = x0 + a * K + k
                ub_rows.append(ub_row)
                ub_cols.append(colx)
                ub_vals.append(1.0)
                ub_rows.append(ub_row)
                ub_cols.append(z0 + k)
                ub_vals.append(-1.0)
                ub_row += 1

    cap_start = n_x
    for o, (items, j, D) in enumerate(orders):
        x0 = x_start[o]
        for a, item in enumerate(items):
            for k in range(1, K):
                row = cap_start + (k - 1) * I + item
                ub_rows.append(row)
                ub_cols.append(x0 + a * K + k)
                ub_vals.append(float(D))

    if K > 1:
        b_ub[cap_start:] = S[1:, :].reshape(-1)

    A_ub = sp.coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(n_ub, n_vars)).tocsr()
    A_eq = sp.coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_eq, n_vars)).tocsr()

    try:
        res = opt.linprog(
            obj,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0, None),
            method="highs",
        )
        if not res.success:
            res = opt.linprog(
                obj,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="interior-point",
            )
    except Exception:
        return None

    if not res.success:
        return None

    try:
        marg = np.asarray(res.ineqlin.marginals, dtype=np.float64).ravel()
    except Exception:
        return None

    if marg.size < n_ub:
        return None

    # Absolute value gives the correct positive marginal value for an upper-bound
    # capacity constraint regardless of the solver's sign convention.
    dual_cap = np.abs(marg[cap_start:]).astype(np.float64)
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = dual_cap.reshape(K - 1, I)

    x = np.asarray(res.x, dtype=np.float64).ravel()
    usage = np.zeros((K, I), dtype=np.float64)

    for o, (items, j, D) in enumerate(orders):
        x0 = x_start[o]
        for a, item in enumerate(items):
            for k in range(K):
                val = x[x0 + a * K + k]
                if val > 1e-9:
                    usage[k, item] += D * val

    return usage, lam


def _fallback_rates(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)
    K = S.shape[0]
    I = S.shape[1]
    Q = len(inst.order_types)
    J = lam_prob.shape[1]
    T = float(inst.T)

    usage = np.zeros((K, I), dtype=np.float64)
    item_demand = np.zeros(I, dtype=np.float64)

    for q in range(Q):
        items = list(inst.order_types[q])
        for j in range(J):
            d = lam_prob[q, j] * T
            for item in items:
                item_demand[item] += d

    if K <= 1:
        return usage

    # Cost weights by order arrival probability for each item.
    for i in range(I):
        demand = item_demand[i]
        if demand <= 1e-12:
            continue

        w = np.zeros(J, dtype=np.float64)
        for q in range(Q):
            if i in inst.order_types[q]:
                for j in range(J):
                    w[j] += lam_prob[q, j]

        w_sum = w.sum()
        if w_sum <= 1e-12:
            cost = np.array([np.mean(c[k, i, :]) for k in range(1, K)])
        else:
            cost = np.array([np.sum(c[k, i, :] * w) / w_sum for k in range(1, K)])

        order = sorted(range(1, K), key=lambda k: cost[k - 1])
        remaining = demand
        for k in order:
            if remaining <= 1e-12:
                break
            take = min(S[k, i], remaining)
            usage[k, i] = take
            remaining -= take

    return usage


def _compute_fluid_preferred_rate(inst, n_scenarios=20):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    Q = len(inst.order_types)
    J = lam_prob.shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    zero_rate = np.zeros((K, I), dtype=np.float32)

    if K <= 1 or T <= 0:
        return zero_rate, zero_rate

    orders_exp = _build_order_groups(inst, None)
    if not orders_exp:
        return zero_rate, zero_rate

    lp_exp = _solve_fluid_lp(orders_exp, S, c, b, K, I)
    if lp_exp is not None:
        usage_exp, lam_exp = lp_exp
        usage_exp = np.maximum(usage_exp, 0.0)
        lam_exp = np.maximum(lam_exp, 0.0)
    else:
        usage_exp = _fallback_rates(inst)
        lam_exp = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        real_min = np.min(c[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c[0, :, :] - real_min)))
        max_box = float(np.max(b)) if b.size else 0.0
        global_cap = max(max_var_gap + max_box, 1e-6)
    else:
        global_cap = 1e-6

    probs = np.concatenate(([float(inst.lam0)], lam_prob.ravel())).astype(np.float64)
    probs = np.clip(probs, 0.0, None)
    prob_sum = probs.sum()
    if prob_sum > 0:
        probs = probs / prob_sum

    rng = np.random.default_rng(20250701)
    counts_all = rng.multinomial(T_int, probs, size=n_scenarios)

    usage_samples = []
    lam_samples = []
    valid = 0

    for counts in counts_all:
        demand_flat = counts[1:].astype(np.float64)
        orders_m = _build_order_groups(inst, demand_flat)
        if not orders_m:
            continue

        lp_m = _solve_fluid_lp(orders_m, S, c, b, K, I)
        if lp_m is None:
            continue

        usage_m, lam_m = lp_m
        usage_samples.append(np.maximum(usage_m, 0.0))
        lam_samples.append(np.maximum(lam_m, 0.0))
        valid += 1

    if valid > 0:
        avg_usage = sum(usage_samples) / valid
        avg_lam = sum(lam_samples) / valid
        usage_total = 0.25 * usage_exp + 0.75 * avg_usage
        lam_avg = 0.25 * lam_exp + 0.75 * avg_lam
    else:
        usage_total = usage_exp
        lam_avg = lam_exp

    item_arrival_rate = np.zeros(I, dtype=np.float64)
    for q in range(Q):
        items = list(inst.order_types[q])
        for j in range(J):
            rate = lam_prob[q, j]
            for item in items:
                item_arrival_rate[item] += rate
    item_arrival_rate = np.minimum(item_arrival_rate, 1.0)

    preferred_total = usage_total.copy()

    if K > 1:
        S_real = S[1:, :]
        base_real = np.minimum(usage_total[1:, :], S_real)
        lam_real = np.clip(lam_avg[1:, :], 0.0, global_cap)

        frac = np.clip(lam_real / global_cap, 0.0, 0.999999)
        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)

        tol = 1e-6 * np.maximum(S_real, 1.0)
        binding = (usage_total[1:, :] >= S_real - tol) & (S_real > 1e-9)
        use_scarcity = binding & (lam_real > 1e-6)

        chosen = np.where(
            use_scarcity,
            np.maximum(target_from_lam, base_real),
            base_real,
        )
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)
        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    preferred_rate = preferred_total / max(T, 1.0)

    # At most one order arrives per period, so no item can have a preferred
    # per-period rate greater than its total arrival probability.
    preferred_rate[1:, :] = np.minimum(
        preferred_rate[1:, :],
        item_arrival_rate.reshape(1, I),
    )

    penalty_cap = np.zeros((K, I), dtype=np.float32)
    if K > 1:
        item_has_demand = item_arrival_rate > 1e-12
        penalty_cap[1:, :] = float(global_cap) * item_has_demand.astype(np.float32).reshape(1, I)
        penalty_cap[1:, :] = np.where(S[1:, :] > 1e-12, penalty_cap[1:, :], 0.0)
    penalty_cap[0, :] = 0.0

    return preferred_rate.astype(np.float32), penalty_cap.astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate, penalty_cap = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "penalty_cap": penalty_cap.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="scenario_lp_fluid_rate_v1",
        description=(
            "Expected optimal per-period fluid usage rates by facility and item, plus an explicit "
            "per-unit penalty cap for inventory protection. Rates are obtained from a deterministic "
            "fluid LP and refined by sampled scenario LPs. The stored penalty_cap is the exact scale "
            "dispatch should use; it does not need to be recomputed from raw costs."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I)), "
            "penalty_cap (float32 array shape (K, I), K=inst.n_facilities, I=number of items), "
            "item_ids (int32 array shape (I,)), facility_ids (int32 array shape (K,)). "
            "preferred_rate[k,i] is the expected number of arriving orders per period that should be "
            "used as the fluid target for real facility k and item i. penalty_cap[k,i] is the direct "
            "nonnegative penalty cap for that facility/item pair. Facility 0 entries are zero."
        ),
        data=data,
    )