# PRESOLVE_PURPOSE: Provide a piecewise-linear scarcity-penalty model for real inventory.
# The single main artifact is a (2, R, I) float32 table:
#   layer 0 = dual-calibrated scarcity threshold rate (NOT expected per-period usage),
#   layer 1 = maximum per-unit penalty cap.
# The threshold rate is deliberately calibrated from current initial stock and the
# estimated dual so that at t=0 the decoded penalty recovers that dual.
# ARTIFACT_DATA_SCHEMA:
# {
#   "scarcity_curve": float32 array shape (2, R, I), where R = K-1 real facilities.
#       scarcity_curve[0, r, i] = scarcity threshold rate for real facility r+1, item i.
#       scarcity_curve[1, r, i] = penalty cap for real facility r+1, item i.
#   "rate_horizon": int, max(1, inst.T), number of periods used to encode threshold_rate.
#   "item_ids": int32 array shape (I,), indices of items.
#   "facility_ids": int32 array shape (R,), real facility indices.
# }
# Facility 0 is omitted because it has no inventory and carries no scarcity penalty.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """Upper bound on the value of one unit of real inventory."""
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

    if saving.size == 0:
        return 1e-6

    cap = float(np.max(saving))
    return max(cap, 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian fallback used when scipy is unavailable or the LP is huge."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    def greedy_assign(items, j):
        used = set()
        assign = {}
        for _, item in enumerate(items):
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

    def total_cost(a):
        total = sum(float(b[k, j]) for k in set(a.values()))
        for item, k in a.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

    def improve(assign):
        current = total_cost(assign)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1

            for _, item in enumerate(items):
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
    for _, items, _, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

    items_j = {order_id: (items, j) for order_id, (_, items, j, _) in enumerate(flow_orders)}

    for it in range(120):
        usage.fill(0)
        for order_id, (_, _, _, d) in enumerate(flow_orders):
            if d <= 1e-12:
                continue
            items, j = items_j[order_id]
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
    """Solve a fluid LP for a set of order flows and return usage and capacity duals."""
    n_vars_est = sum((len(items) + 1) * K for _, items, _, d in flow_orders if d > 1e-12)

    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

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


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    if lam_arr.ndim == 1:
        lam_arr = lam_arr.reshape(-1, 1)
    J = lam_arr.shape[1]

    T_int = int(inst.T)
    T_float = float(inst.T)
    rate_horizon = max(1, T_int)

    internal_cap = _compute_shadow_cap(inst)

    flow_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam_arr[q, j]) * T_float
            if d > 1e-12:
                flow_expected.append((q, list(items), j, d))

    if not flow_expected:
        R = max(0, K - 1)
        curve = np.zeros((2, R, I), dtype=np.float32)
        data = {
            "scarcity_curve": curve,
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(1, K, dtype=np.int32),
        }
        return Artifact(
            id="scarcity_curve",
            description="Zero-valued scarcity-penalty model; instance has no positive-demand orders.",
            form="Top-level keys: scarcity_curve (2,R,I float32), rate_horizon int, item_ids (I,), facility_ids (R,).",
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_expected, S, c, b, K, I, internal_cap
    )

    if n_vars <= 2000:
        n_scenarios = 30
    elif n_vars <= 5000:
        n_scenarios = 20
    elif n_vars <= 10000:
        n_scenarios = 14
    elif n_vars <= 20000:
        n_scenarios = 8
    elif n_vars <= 50000:
        n_scenarios = 5
    elif n_vars <= 100000:
        n_scenarios = 3
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam_arr.ravel()))
    probs = np.maximum(probs, 0.0)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20260701)
    scenario_usages = []
    scenario_duals = []

    if n_scenarios > 0:
        counts_matrix = rng.multinomial(rate_horizon, probs, size=n_scenarios)

        for counts in counts_matrix:
            flow_scenario = []

            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                for j in range(J):
                    cnt = int(counts[1 + q * J + j])
                    if cnt > 0:
                        flow_scenario.append((q, list(items), j, float(cnt)))

            if flow_scenario:
                usage_scenario, dual_scenario, _ = _solve_flow_orders(
                    flow_scenario, S, c, b, K, I, internal_cap
                )
            else:
                usage_scenario = np.zeros((K, I), dtype=np.float64)
                dual_scenario = np.zeros((K, I), dtype=np.float64)

            scenario_usages.append(usage_scenario)
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        scenario_usage_avg = np.mean(np.stack(scenario_usages, axis=0), axis=0)
        scenario_dual_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        usage_avg = 0.5 * usage_expected + 0.5 * scenario_usage_avg
        dual_base = 0.5 * dual_expected + 0.5 * scenario_dual_avg
    else:
        usage_avg = usage_expected
        dual_base = dual_expected

    usage_avg = np.nan_to_num(usage_avg, nan=0.0, posinf=0.0, neginf=0.0)
    dual_base = np.clip(
        np.nan_to_num(dual_base, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

    # Stressed-capacity duals approximate the shape of the scarcity penalty.
    S_half = S.copy()
    S_half[1:, :] = S[1:, :] * 0.5
    _, dual_half, _ = _solve_flow_orders(
        flow_expected, S_half, c, b, K, I, internal_cap
    )

    S_used = S.copy()
    S_used[1:, :] = np.maximum(0.0, S[1:, :] - usage_avg[1:, :])
    _, dual_used, _ = _solve_flow_orders(
        flow_expected, S_used, c, b, K, I, internal_cap
    )

    dual_half = np.clip(
        np.nan_to_num(dual_half, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )
    dual_used = np.clip(
        np.nan_to_num(dual_used, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

    real_mask = S[1:, :] > 1e-9

    cap_real = np.maximum.reduce([
        dual_base[1:, :],
        dual_half[1:, :],
        dual_used[1:, :],
    ])

    if scenario_duals:
        scenario_dual_max = np.max(np.stack(scenario_duals, axis=0), axis=0)
        scenario_dual_max = np.clip(
            np.nan_to_num(scenario_dual_max, nan=0.0, posinf=internal_cap, neginf=0.0),
            0.0,
            internal_cap,
        )
        cap_real = np.maximum(cap_real, scenario_dual_max[1:, :])

    cap_real = np.clip(cap_real, 0.0, internal_cap)
    cap_real = np.where(real_mask, cap_real, 0.0)

    # Layer 0 is a scarcity threshold rate, not expected usage. It is chosen so
    # that at t=0, with S equal to the current initial stock, the linear penalty
    # recovers the estimated current dual exactly:
    #   penalty = cap * max(0, 1 - S_initial / (threshold_rate * H)).
    dual_base_real = dual_base[1:, :]
    S_real = S[1:, :]
    H = float(rate_horizon)

    safe_cap = np.maximum(cap_real, 1e-10)
    frac = np.where(
        real_mask & (safe_cap > 1e-10),
        np.clip(dual_base_real / safe_cap, 0.0, 0.999999),
        0.0,
    )

    threshold_real = np.where(
        real_mask & (safe_cap > 1e-10),
        S_real / (np.maximum(1.0 - frac, 1e-6) * H),
        0.0,
    )
    threshold_real = np.clip(threshold_real, 0.0, 1e9)

    threshold_full = np.zeros((K, I), dtype=np.float64)
    cap_full = np.zeros((K, I), dtype=np.float64)
    threshold_full[1:, :] = threshold_real
    cap_full[1:, :] = cap_real

    R = max(0, K - 1)
    curve = np.stack([
        threshold_full[1:, :],
        cap_full[1:, :],
    ], axis=0).astype(np.float32)

    data = {
        "scarcity_curve": curve,
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(1, K, dtype=np.int32),
    }

    return Artifact(
        id="scarcity_curve",
        description=(
            "Piecewise-linear scarcity-penalty model for real facility-item inventory. "
            "Layer 0 is a dual-calibrated scarcity threshold rate, not expected per-period usage. "
            "Layer 1 is the per-unit penalty cap. "
            "The dispatcher decodes penalty = cap * max(0, 1 - S / (threshold_rate * remaining_periods)); "
            "at time zero with initial stock this recovers the estimated current dual."
        ),
        form=(
            "Artifact.data has keys: scarcity_curve (float32 array shape (2, R, I), "
            "R=K-1 real facilities; layer 0 scarcity_threshold_rate, layer 1 penalty_cap); "
            "rate_horizon (int, max(1,T) periods used to encode threshold_rate); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (R,))."
        ),
        data=data,
    )