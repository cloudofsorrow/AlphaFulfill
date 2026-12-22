# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by real facility and item.
# The rates are computed from a sparse fluid LP over the post-arrival future horizon (rate_horizon=T-1).
# A small number of multinomial demand scenarios are solved to capture stochastic scarcity, and
# dispatch decodes each rate into a per-unit scarcity penalty using the same local opportunity-cost cap.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                     preferred_rate[0, :] is always zero.
#   "rate_horizon": int, the number of future periods used to encode preferred_rate (max(1, T-1)).
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + max(0, b[0, j] - b[k, j]) ]
#   future_periods = max(0, T - t - 1)
#   target = preferred_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)   (target > 0)
# At the initial state this reproduces the estimated scarcity penalty for real inventory.

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

import numpy as np


def _compute_local_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _fallback_dual_usage(flow_orders, S, c, b, K, I, local_cap):
    """Small and safe Lagrangian fallback used only if scipy is unavailable."""
    S_arr = np.asarray(S, dtype=np.float64)
    usage = np.zeros((K, I), dtype=np.float64)
    lam = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        lam[1:, :] = np.where(S_arr[1:, :] <= 1e-9, local_cap[1:, :], 0.0)

    n_vars_est = sum((len(items) + 1) * K for _, items, _, d in flow_orders if d > 1e-12)
    if n_vars_est == 0:
        return usage, lam, 0

    def greedy_assign(items, j):
        assign = {}
        used = set()
        for item in items:
            best_k = 0
            best_val = float("inf")
            for k in range(K):
                if k > 0 and S_arr[k, item] <= 1e-12:
                    continue
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if k not in used:
                    val += float(b[k, j])
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)
        return assign

    for it in range(60):
        usage.fill(0.0)
        for _, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = greedy_assign(items, j)
            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        violation = usage[1:, :] - S_arr[1:, :]
        scale = np.maximum(S_arr[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.5 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, local_cap[1:, :])
        lam[1:, :] = np.where(S_arr[1:, :] <= 1e-9, local_cap[1:, :], lam[1:, :])

    slack = S_arr[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S_arr[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, local_cap):
    """Solve a sparse fluid LP and return usage, duals, and actual variable count."""
    S_arr = np.asarray(S, dtype=np.float64)
    avail = S_arr > 1e-12

    # First pass: count variables and decide whether to use HIP; also guard a zero-demand case.
    n_vars_est = 0
    active_orders = []
    for q, items, j, d in flow_orders:
        if d <= 1e-12 or not items:
            continue

        real_ys = 0
        for k in range(1, K):
            if any(avail[k, item] for item in items):
                real_ys += 1

        x_count = len(items)  # fallback facility 0
        for item in items:
            for k in range(1, K):
                if avail[k, item]:
                    x_count += 1

        n_vars_est += 1 + real_ys + x_count
        active_orders.append((q, items, j, d))

    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if (not HAS_SCIPY) or n_vars_est > 120000:
        return _fallback_dual_usage(active_orders, S_arr, c, b, K, I, local_cap)

    # Build sparse LP.
    obj = []
    bounds = []
    eq_rows = []
    eq_cols = []
    eq_data = []
    eq_b = []
    ub_rows = []
    ub_cols = []
    ub_data = []
    ub_b = []
    cap_meta = []

    y_idx = {}
    x_idx = {}
    usage_cols = {}
    link_pairs = []

    n_vars = 0

    for q, items, j, d in active_orders:
        # y variable for fallback
        y_idx[(q, j, 0)] = n_vars
        obj.append(d * float(b[0, j]))
        bounds.append((0.0, 1.0))
        n_vars += 1

        # y variables for real facilities that can serve at least one item
        for k in range(1, K):
            if any(avail[k, item] for item in items):
                y_idx[(q, j, k)] = n_vars
                obj.append(d * float(b[k, j]))
                bounds.append((0.0, 1.0))
                n_vars += 1

        # x variables
        for item in items:
            # fallback
            x_idx[(q, j, item, 0)] = n_vars
            obj.append(d * float(c[0, item, j]))
            bounds.append((0.0, None))
            link_pairs.append((n_vars, y_idx[(q, j, 0)]))
            n_vars += 1

            # real facilities with positive initial stock
            for k in range(1, K):
                if avail[k, item]:
                    x_idx[(q, j, item, k)] = n_vars
                    obj.append(d * float(c[k, item, j]))
                    bounds.append((0.0, None))
                    link_pairs.append((n_vars, y_idx[(q, j, k)]))
                    usage_cols.setdefault((k, item), []).append((n_vars, d))
                    n_vars += 1

    # Equality: every item of every order is fully assigned.
    row = 0
    for q, items, j, d in active_orders:
        for item in items:
            row_cols = []
            for k in range(K):
                key = (q, j, item, k)
                if key in x_idx:
                    row_cols.append(x_idx[key])
            if row_cols:
                for col in row_cols:
                    eq_rows.append(row)
                    eq_cols.append(col)
                    eq_data.append(1.0)
                eq_b.append(1.0)
                row += 1

    # Capacity constraints for real facility-item pairs.
    for k in range(1, K):
        for item in range(I):
            cols = usage_cols.get((k, item))
            if not cols:
                continue
            r = len(ub_b)
            cap_meta.append((k, item))
            for var, d in cols:
                ub_rows.append(r)
                ub_cols.append(var)
                ub_data.append(d)
            ub_b.append(float(S_arr[k, item]))

    # Linking constraints: x <= y.
    for xvar, yvar in link_pairs:
        r = len(ub_b)
        ub_rows.append(r)
        ub_cols.append(xvar)
        ub_data.append(1.0)

        ub_rows.append(r)
        ub_cols.append(yvar)
        ub_data.append(-1.0)

        ub_b.append(0.0)

    A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(len(eq_b), n_vars))
    A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), n_vars))

    try:
        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=np.asarray(ub_b, dtype=np.float64),
            A_eq=A_eq,
            b_eq=np.asarray(eq_b, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )
    except Exception:
        return _fallback_dual_usage(active_orders, S_arr, c, b, K, I, local_cap)

    if res.status != 0 or res.x is None:
        return _fallback_dual_usage(active_orders, S_arr, c, b, K, I, local_cap)

    usage = np.zeros((K, I), dtype=np.float64)
    for (k, item), cols in usage_cols.items():
        total = 0.0
        for var, d in cols:
            val = float(res.x[var])
            if val > 1e-12:
                total += val * d
        usage[k, item] = total

    dual = np.zeros((K, I), dtype=np.float64)
    ineq = getattr(res, "ineqlin", None)
    marginals = None
    if ineq is not None:
        marginals = getattr(ineq, "marginals", None)

    if marginals is not None and len(marginals) >= len(cap_meta):
        for cap_idx, (k, item) in enumerate(cap_meta):
            m = abs(float(marginals[cap_idx]))
            if np.isfinite(m) and m > 0:
                dual[k, item] = min(m, float(local_cap[k, item]))

    return usage, dual, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, local_cap, rate_horizon):
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or H <= 0:
        return preferred

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    cap_real = np.nan_to_num(local_cap[1:, :], nan=1e-6, posinf=1e-6, neginf=1e-6)

    cap_real = np.maximum(cap_real, 1e-6)
    dual_real = np.clip(dual_real, 0.0, cap_real)

    frac = np.clip(dual_real / cap_real, 0.0, 0.999999)
    base_rate = usage_real / H
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = dual_real > 1e-8
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T_int = int(inst.T)

    local_cap = _compute_local_cap(inst)

    # The relevant future for the first dispatch is after the current arrival.
    rate_horizon = max(1, T_int - 1)

    def make_artifact(rate):
        data = {
            "preferred_rate": rate.astype(np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate_sparse",
            description=(
                "Capacity-aware expected per-period target rates for real facility-item pairs. "
                "Rates are encoded from sparse stochastic LP shadow prices over the post-arrival "
                "future horizon (T-1 periods). Dispatch decodes scarcity penalties with the same "
                "per-item local opportunity-cost cap used here."
            ),
            form=(
                "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
                "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
                "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
                "Dispatch decodes: local_cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j])); "
                "future=max(0,T-t-1); penalty=local_cap[k,i]*max(0,1-S[k,i]/(preferred_rate[k,i]*future))."
            ),
            data=data,
        )

    if T_int <= 1:
        return make_artifact(np.zeros((K, I), dtype=np.float64))

    H = float(rate_horizon)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * H
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        return make_artifact(np.zeros((K, I), dtype=np.float64))

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, local_cap
    )

    # Sparse variable count lets us solve more scenarios on small instances,
    # while keeping large instances bounded.
    if n_vars <= 1000:
        n_scenarios = 24
    elif n_vars <= 5000:
        n_scenarios = 16
    elif n_vars <= 15000:
        n_scenarios = 8
    elif n_vars <= 40000:
        n_scenarios = 4
    else:
        n_scenarios = 2

    probs = np.concatenate(([float(inst.lam0)], np.asarray(inst.lam, dtype=np.float64).ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20250701)
    scenario_duals = []

    for _ in range(n_scenarios):
        counts = rng.multinomial(rate_horizon, probs)
        flow_orders_scenario = []

        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                cnt = counts[1 + q * J + j]
                if cnt > 0:
                    flow_orders_scenario.append((q, list(items), j, float(cnt)))

        if not flow_orders_scenario:
            continue

        _, dual_scenario, _ = _solve_flow_orders(
            flow_orders_scenario, S, c, b, K, I, local_cap
        )
        scenario_duals.append(dual_scenario)

    if scenario_duals:
        scen = np.stack(scenario_duals, axis=0)
        if len(scenario_duals) >= 8:
            # Trimmed mean reduces outlier scenario noise.
            sorted_scen = np.sort(scen, axis=0)
            lo = len(scenario_duals) // 4
            hi = len(scenario_duals) - lo
            scen_avg = np.mean(sorted_scen[lo:hi], axis=0)
        else:
            scen_avg = np.mean(scen, axis=0)

        dual_avg = 0.3 * dual_expected + 0.7 * scen_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.minimum(np.maximum(dual_avg, 0.0), local_cap)

    preferred_rate = _compute_preferred_rate(
        inst, usage_expected, dual_avg, local_cap, rate_horizon
    )

    return make_artifact(preferred_rate)