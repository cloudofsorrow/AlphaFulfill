# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by real facility and item.
# The rates are encoded from stochastic LP shadow prices of the POST-arrival remaining horizon
# (rate_horizon = T-1). Dispatch decodes each rate into a scarcity penalty using the same local
# per-unit opportunity cost cap that presolve used. This avoids the previous global cap, which
# often over-scaled the shadow prices and made the penalty signal too weak.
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
# At the initial state this reproduces the estimated shadow price for real inventory.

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
        b0 = b[0:1, :]  # (1, J)
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    # Small floor for numerical safety. Facility 0 stays zero.
    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _fallback_dual_usage(flow_orders, S, c, b, K, I, local_cap):
    """Fallback Lagrangian relaxation for environments without scipy or very large LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * local_cap[1:, :]
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, local_cap[1:, :], lam[1:, :])

    def greedy_assign(items, j):
        used = set()
        assign = {}
        for item in items:
            best_k = 0
            best_cost = float("inf")
            for k in range(K):
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if k not in used:
                    val += float(b[k, j])
                if val < best_cost - 1e-12 or (
                    val <= best_cost + 1e-12 and k > 0 and best_k == 0
                ):
                    best_cost = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)

        def total_cost(a):
            total = sum(float(b[k, j]) for k in set(a.values()))
            for item, k in a.items():
                total += float(c[k, item, j])
                if k > 0:
                    total += float(lam[k, item])
            return total

        current = total_cost(assign)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1

            for item in items:
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    new_assign = assign.copy()
                    new_assign[item] = k
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            used_facs = set(assign.values())
            for old_k in used_facs:
                old_items = [it for it, k in assign.items() if k == old_k]
                if not old_items:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    new_assign = assign.copy()
                    for it in old_items:
                        new_assign[it] = new_k
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break
        return assign

    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)
    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, 0

    for it in range(120):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = greedy_assign(items, j)
            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.5 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, local_cap[1:, :])
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, local_cap[1:, :], lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, local_cap):
    """Solve a fluid LP for a flow_order list and return usage, duals, and variable count."""
    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, local_cap)

    n_vars = 0
    y_idx = {}
    x_idx = {}
    x_records = []
    x_links = []
    obj = []
    bounds = []

    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue

        for k in range(K):
            y_idx[(q, j, k)] = n_vars
            obj.append(d * float(b[k, j]))
            bounds.append((0.0, 1.0))
            n_vars += 1

        for item in items:
            for k in range(K):
                x_idx[(q, j, item, k)] = n_vars
                x_records.append((n_vars, k, item, d))
                x_links.append((n_vars, y_idx[(q, j, k)]))
                obj.append(d * float(c[k, item, j]))
                bounds.append((0.0, None))
                n_vars += 1

    eq_rows = []
    eq_cols = []
    eq_data = []
    eq_b = []
    row = 0

    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue
        for item in items:
            for k in range(K):
                eq_rows.append(row)
                eq_cols.append(x_idx[(q, j, item, k)])
                eq_data.append(1.0)
            eq_b.append(1.0)
            row += 1

    ub_rows = []
    ub_cols = []
    ub_data = []
    ub_b = []
    cap_map = []

    for k in range(1, K):
        for item in range(I):
            row = len(ub_b)
            cap_map.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(row)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)

            ub_b.append(float(S[k, item]))

    for x_var, y_var in x_links:
        row = len(ub_b)
        ub_rows.append(row)
        ub_cols.append(x_var)
        ub_data.append(1.0)

        ub_rows.append(row)
        ub_cols.append(y_var)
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
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, local_cap)

    if res.status != 0 or res.x is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, local_cap)

    usage = np.zeros((K, I), dtype=np.float64)
    for idx, k, item, d in x_records:
        val = float(res.x[idx])
        if val > 1e-12:
            usage[k, item] += val * d

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None and len(marginals) >= len(cap_map):
        for cap_idx, (k, item) in enumerate(cap_map):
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

    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate_future",
            description=(
                "Zero rates because there are no periods after the current arrival. "
                "Dispatch will assign based on current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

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
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate_future",
            description="Zero rates: no positive expected future arrivals.",
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, local_cap
    )

    if n_vars <= 5000:
        n_scenarios = 16
    elif n_vars <= 20000:
        n_scenarios = 8
    elif n_vars <= 60000:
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
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        if len(scenario_duals) >= 6:
            dual_avg = 0.2 * dual_expected + 0.8 * dual_scenario_avg
        else:
            dual_avg = 0.5 * dual_expected + 0.5 * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.minimum(np.maximum(dual_avg, 0.0), local_cap)

    preferred_rate = _compute_preferred_rate(
        inst, usage_expected, dual_avg, local_cap, rate_horizon
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate_future",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from stochastic LP shadow prices over the future horizon after "
            "the current arrival (T-1 periods). Dispatch decodes scarcity penalties with the "
            "same per-item local opportunity-cost cap used here."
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