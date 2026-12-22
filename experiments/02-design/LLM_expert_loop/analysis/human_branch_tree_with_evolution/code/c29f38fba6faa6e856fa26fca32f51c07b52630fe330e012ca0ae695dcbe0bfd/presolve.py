# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are derived from a stochastic sample-average LP relaxation for the future horizon
# remaining after the current order. Capacity duals are encoded into preferred_rate using a
# tight per-unit opportunity-cost bound computed from exact one-order cost differences.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, the value passed to dispatch's remaining-period calculation,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Dispatch decodes future_periods = max(0, rate_horizon - t - 1). The rates are encoded over
# rate_horizon - 1 future periods, so the initial decode at t=0 recovers the exact marginal
# value from the LP duals.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _exact_one_order_cap(items, j, c, b, K):
    """Exact maximum value of one unit of stock for a single order."""
    m = len(items)
    R = K - 1
    if R <= 0 or m == 0:
        return 0.0

    base_best = float("inf")
    without = np.full((m, R), float("inf"), dtype=np.float64)

    for mask in range(1 << R):
        for include0 in (0, 1):
            allowed = []
            if include0:
                allowed.append(0)
            for r in range(R):
                if mask & (1 << r):
                    allowed.append(r + 1)

            if not allowed:
                continue

            top1_k = [None] * m
            top1_v = [float("inf")] * m
            top2_v = [float("inf")] * m

            for idx, item in enumerate(items):
                best1 = float("inf")
                best2 = float("inf")
                best1k = -1

                for k in allowed:
                    v = float(c[k, item, j])
                    if v < best1 - 1e-12:
                        best2 = best1
                        best1 = v
                        best1k = k
                    elif v < best2 - 1e-12:
                        best2 = v

                top1_k[idx] = best1k
                top1_v[idx] = best1
                top2_v[idx] = best2

            if any(v >= float("inf") / 2 for v in top1_v):
                continue

            box_sum = sum(float(b[k, j]) for k in allowed)
            base_cost_mask = float(sum(top1_v) + box_sum)

            if base_cost_mask < base_best - 1e-12:
                base_best = base_cost_mask

            for idx, item in enumerate(items):
                for allowed_k in allowed:
                    if allowed_k == 0:
                        continue
                    r_idx = allowed_k - 1

                    if top1_k[idx] == allowed_k:
                        if top2_v[idx] >= float("inf") / 2:
                            cost = float("inf")
                        else:
                            cost = base_cost_mask - top1_v[idx] + top2_v[idx]
                    else:
                        cost = base_cost_mask

                    if cost < without[idx, r_idx]:
                        without[idx, r_idx] = cost

    if base_best >= float("inf") / 2:
        return 0.0

    cap = 0.0
    for idx in range(m):
        for r_idx in range(R):
            val = without[idx, r_idx]
            if val < float("inf") / 2:
                diff = val - base_best
                if diff > cap:
                    cap = diff

    return float(cap)


def _compute_shadow_cap(inst):
    """Tight upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]

    var_gap = np.maximum(0.0, c0 - cr)
    box_avoid = np.maximum(0.0, b0)
    saving = var_gap + box_avoid[None, None, :]
    base_cap = float(np.max(saving))

    Q = len(inst.order_types)
    J = np.asarray(inst.lam).shape[1]
    R = K - 1
    n_orders = 0
    m_max = 0

    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        m_max = max(m_max, len(items))
        for j in range(J):
            if float(inst.lam[q, j]) > 1e-12:
                n_orders += 1

    exact_cap = 0.0
    if R <= 14 and n_orders > 0:
        est_ops = n_orders * (1 << (R + 1)) * max(1, m_max) * max(1, R)
        if est_ops <= 20_000_000:
            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                for j in range(J):
                    if float(inst.lam[q, j]) > 1e-12:
                        cap_order = _exact_one_order_cap(list(items), j, c, b, K)
                        exact_cap = max(exact_cap, cap_order)

    if exact_cap > 0.0:
        cap = min(base_cap, exact_cap)
    else:
        cap = base_cap

    return max(cap, 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian relaxation for environments without scipy or huge LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    def greedy_assign(items, j):
        used = set()
        assign = {}
        for idx, item in enumerate(items):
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

            for idx, item in enumerate(items):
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

    n_vars_est = 0
    for q, items, j, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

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
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, shadow_cap)
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a fluid LP for a given set of order flows and return usage and duals."""
    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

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
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    if res.status != 0 or res.x is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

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
                dual[k, item] = min(m, shadow_cap)

    return usage, dual, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap,
                            future_horizon, rate_horizon):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    H = float(max(1, future_horizon))

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / H
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred, shadow_cap, rate_horizon


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    # Dispatch uses future_periods = max(0, rate_horizon - t - 1).
    # Therefore encode rates over the post-current future horizon T-1.
    future_horizon = max(0, T_int - 1)
    rate_horizon = max(1, T_int)

    shadow_cap = _compute_shadow_cap(inst)

    if future_horizon <= 0:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description=(
                "Scaled shadow-price rates for real inventory. The horizon after the "
                "current order is zero, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * future_horizon
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description=(
                "Scaled shadow-price rates for real inventory. No positive-demand "
                "orders exist in the future horizon."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    if n_vars <= 2000:
        n_scenarios = 24
    elif n_vars <= 8000:
        n_scenarios = 16
    elif n_vars <= 20000:
        n_scenarios = 10
    elif n_vars <= 50000:
        n_scenarios = 6
    elif n_vars <= 90000:
        n_scenarios = 3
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

    if n_scenarios > 0:
        counts_matrix = rng.multinomial(future_horizon, probs, size=n_scenarios)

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
                flow_orders_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        m_scen = len(scenario_duals)
        w_scen = min(0.8, m_scen / (m_scen + 4.0))
        dual_avg = (1.0 - w_scen) * dual_expected + w_scen * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    preferred_rate, shadow_cap_stored, rate_horizon_stored = _compute_preferred_rate(
        inst, usage_expected, dual_avg, shadow_cap, future_horizon, rate_horizon
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap_stored)),
        "rate_horizon": rate_horizon_stored,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from stochastic shadow prices of a sample-average LP relaxation "
            "for the future horizon after the current order. The stored shadow_cap is tightened "
            "using exact one-order opportunity costs, and preferred_rate is encoded so that the "
            "dispatch convention future_periods = max(0, rate_horizon - t - 1) recovers the "
            "shadow-price penalty exactly at t=0."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to decode "
            "preferred_rate into a scarcity penalty); rate_horizon (int, as consumed by dispatch); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,)). "
            "preferred_rate[0,:] is always zero."
        ),
        data=data,
    )