# PRESOLVE_PURPOSE: Provide per-future-period expected usage rates for real facility-item pairs.
# These rates are decoded by dispatch as target remaining usage. The method uses a fluid LP
# relaxation plus a small number of stochastic demand-count scenarios, and stores a
# conservative cost-difference scale for converting stock-to-target gaps into item penalties.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array; preferred_rate[0, :] = 0,
#   "penalty_scale": float32 scalar,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# Dispatch decode convention:
#   remaining = max(0, int(T) - int(t) - 1)
#   target    = preferred_rate[k, i] * remaining
#   penalty   = penalty_scale * max(0.0, 1.0 - S[k, i] / target)   when target > 0
#
# At t = T - 1, remaining = 0. For T = 1 there are no future periods and preferred_rate is all zero.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_penalty_scale(inst):
    """Simple conservative per-unit cost-difference scale, not a proven upper bound."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return 0.0

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]

    var_gap = np.maximum(0.0, c0 - cr)
    box_avoid = np.maximum(0.0, b0)
    per_unit = var_gap + box_avoid[None, None, :]

    base = float(np.max(per_unit)) if per_unit.size else 0.0
    return max(base, 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, penalty_scale):
    """Compact Lagrangian fallback for very large LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * penalty_scale
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, penalty_scale, lam[1:, :])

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
        return assign

    def total_cost(assign):
        total = sum(float(b[k, j]) for k in set(assign.values()))
        for item, k in assign.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

    n_vars_est = 0
    for q, items, j, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(100):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = greedy_assign(items, j)

            improved = True
            passes = 0
            while improved and passes < 5:
                improved = False
                passes += 1

                current = total_cost(assign)
                for item, old_k in list(assign.items()):
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        new_assign = assign.copy()
                        new_assign[item] = new_k
                        if total_cost(new_assign) < current - 1e-12:
                            assign = new_assign
                            improved = True
                            break
                    if improved:
                        break

                if improved:
                    continue

                used_facs = set(assign.values())
                for old_k in list(used_facs):
                    old_items = [it for it, k in assign.items() if k == old_k]
                    if not old_items:
                        continue
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        new_assign = assign.copy()
                        for it in old_items:
                            new_assign[it] = new_k
                        if total_cost(new_assign) < current - 1e-12:
                            assign = new_assign
                            improved = True
                            break
                    if improved:
                        break

            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.5 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, penalty_scale)
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, penalty_scale, lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, penalty_scale):
    """Solve a fluid LP relaxation for a set of order flows.

    y[(q,j,k)] is the expected fraction of the fluid order flow using facility k.
    Objective terms d*b*y are expected fluid box-fee spend, not exact MIP box charges.
    """
    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, penalty_scale)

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

    if n_vars == 0:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, penalty_scale)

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
            cap_row = len(ub_b)
            cap_map.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(cap_row)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)

            ub_b.append(float(S[k, item]))

    for x_var, y_var in x_links:
        cap_row = len(ub_b)
        ub_rows.append(cap_row)
        ub_cols.append(x_var)
        ub_data.append(1.0)

        ub_rows.append(cap_row)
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
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, penalty_scale)

    if res.status != 0 or res.x is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, penalty_scale)

    usage = np.zeros((K, I), dtype=np.float64)
    for idx, k, item, d in x_records:
        val = float(res.x[idx])
        if val > 1e-12:
            usage[k, item] += val * d

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = np.asarray(res.ineqlin.marginals, dtype=np.float64).ravel()
    except Exception:
        marginals = None

    if marginals is not None and marginals.shape[0] >= len(cap_map):
        for cap_idx, (k, item) in enumerate(cap_map):
            m = abs(float(marginals[cap_idx]))
            if np.isfinite(m) and m > 0:
                dual[k, item] = min(m, float(penalty_scale))

    return usage, dual, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, penalty_scale, future_periods):
    """Convert expected future usage and dual pressure into per-future-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1 or future_periods <= 0:
        return preferred

    H = float(future_periods)

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=penalty_scale, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, float(penalty_scale))

    base_rate = usage_real / H

    if float(penalty_scale) > 1e-12:
        frac = np.clip(dual_real / float(penalty_scale), 0.0, 0.999999)
    else:
        frac = np.zeros_like(dual_real)

    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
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

    # Exclusive future-period convention: at t=0 the current order is excluded.
    future_periods = max(0, int(inst.T) - 1)

    penalty_scale = _compute_penalty_scale(inst)

    zero_data = {
        "preferred_rate": np.zeros((K, I), dtype=np.float32),
        "penalty_scale": np.float32(penalty_scale),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if K <= 1 or future_periods == 0:
        return Artifact(
            id="fluid_shadow_rate",
            description=(
                "Per-future-period expected usage rates for real facility-item pairs. "
                "No real facilities or no future periods exist, so all rates are zero."
            ),
            form=(
                "Artifact.data keys: preferred_rate (float32 array shape (K,I)); "
                "penalty_scale (float32 scalar); item_ids (int32 array shape (I,)); "
                "facility_ids (int32 array shape (K,)). Dispatch uses remaining=max(0,T-t-1)."
            ),
            data=zero_data,
        )

    lam = np.asarray(inst.lam, dtype=np.float64)
    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * float(future_periods)
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        return Artifact(
            id="fluid_shadow_rate",
            description=(
                "Per-future-period expected usage rates for real facility-item pairs. "
                "No positive future demand exists, so all rates are zero."
            ),
            form=(
                "Artifact.data keys: preferred_rate (float32 array shape (K,I)); "
                "penalty_scale (float32 scalar); item_ids (int32 array shape (I,)); "
                "facility_ids (int32 array shape (K,)). Dispatch uses remaining=max(0,T-t-1)."
            ),
            data=zero_data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, penalty_scale
    )

    # Reduced scenario counts to save wall-clock time while retaining scenario signal.
    if n_vars <= 2000:
        n_scenarios = 12
    elif n_vars <= 8000:
        n_scenarios = 8
    elif n_vars <= 20000:
        n_scenarios = 6
    elif n_vars <= 50000:
        n_scenarios = 4
    elif n_vars <= 90000:
        n_scenarios = 3
    else:
        n_scenarios = 2

    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20250701)
    scenario_duals = []

    if n_scenarios > 0:
        counts_matrix = rng.multinomial(future_periods, probs, size=n_scenarios)

        for counts in counts_matrix:
            flow_orders_scenario = []

            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                for j in range(J):
                    cnt = int(counts[1 + q * J + j])
                    if cnt > 0:
                        flow_orders_scenario.append((q, list(items), j, float(cnt)))

            if not flow_orders_scenario:
                continue

            _, dual_scenario, _ = _solve_flow_orders(
                flow_orders_scenario, S, c, b, K, I, penalty_scale
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        m_scen = len(scenario_duals)
        w_scen = min(0.85, m_scen / (m_scen + 3.0))
        dual_avg = (1.0 - w_scen) * dual_expected + w_scen * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.clip(dual_avg, 0.0, float(penalty_scale))

    preferred_rate = _compute_preferred_rate(
        inst, usage_expected, dual_avg, penalty_scale, future_periods
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "penalty_scale": np.float32(penalty_scale),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="fluid_shadow_rate",
        description=(
            "Per-future-period expected usage rates for real facility-item pairs. "
            "Rates are derived from a fluid LP relaxation and a small number of stochastic "
            "demand-count scenarios. penalty_scale is a conservative cost-difference scale, "
            "not a claimed upper bound. Dispatch decodes with remaining=max(0,T-t-1)."
        ),
        form=(
            "Artifact.data keys: preferred_rate (float32 array shape (K,I)); "
            "penalty_scale (float32 scalar); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:]=0. "
            "For period t, dispatch uses remaining=max(0,T-t-1) and "
            "target=preferred_rate*remaining."
        ),
        data=data,
    )