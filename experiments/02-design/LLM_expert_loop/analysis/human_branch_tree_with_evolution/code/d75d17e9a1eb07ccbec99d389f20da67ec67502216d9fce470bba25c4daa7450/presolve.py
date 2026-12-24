# PRESOLVE_PURPOSE: Provide a calibrated piecewise-linear inventory scarcity penalty for
# real facility-item pairs. The single main artifact is a (2, R, I) float32 table:
# layer 0 is a calibrated reference rate, layer 1 is a maximum per-unit penalty cap.
# A dispatch consumer can decode a stock-dependent penalty as
#     penalty = cap[k,i] * max(0, 1 - S[k,i] / (rate[k,i] * remaining_periods)).
# Layer 0 is intentionally calibrated against initial stock so that, at t=0 with the full
# horizon remaining, the decoded penalty equals the LP-based base dual. It is NOT expected
# per-period usage.
# ARTIFACT_DATA_SCHEMA:
# {
#   "scarcity_curve": float32 array shape (2, R, I), where R = K-1 real facilities.
#       scarcity_curve[0, r, i] = calibrated reference rate for real facility r+1, item i.
#       scarcity_curve[1, r, i] = maximum per-unit penalty cap for real facility r+1, item i.
#   "rate_horizon": int, max(1, inst.T), the number of periods used to decode the rate.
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
    b0 = b[0, :][None, None, :]

    var_gap = np.maximum(0.0, c0 - cr)
    box_avoid = np.maximum(0.0, b0)
    saving = var_gap + box_avoid
    cap = float(np.max(saving))

    return max(cap, 1e-6)


def _build_expected_flow(inst, T_float):
    """Build deterministic expected flows over the whole horizon."""
    flow = []
    lam = np.asarray(inst.lam, dtype=np.float64)
    if lam.ndim != 2:
        return flow

    Q, J = lam.shape
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * T_float
            if d > 1e-12:
                flow.append((q, items, j, d))
    return flow


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian fallback when scipy is unavailable or the LP is too large."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, 1e-3 * shadow_cap)

    n_vars_est = sum(
        (len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12
    )

    def total_cost(assign, items, j):
        used = set(assign.values())
        total = sum(float(b[k, j]) for k in used)
        for item, k in assign.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

    def greedy_assign(items, j):
        assign = {}
        used = set()
        for item in items:
            best_k = 0
            best_val = 1e100
            for k in range(K):
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if k not in used:
                    val += float(b[k, j])
                if val < best_val - 1e-12 or (
                    abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_val = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)

        improved = True
        passes = 0
        while improved and passes < 3:
            improved = False
            passes += 1
            for item in items:
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    trial = assign.copy()
                    trial[item] = k
                    if total_cost(trial, items, j) < total_cost(assign, items, j) - 1e-12:
                        assign = trial
                        improved = True
                        break
                if improved:
                    break
        return assign

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(40):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = greedy_assign(items, j)
            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip((usage[1:, :] - S[1:, :]) / scale, -1.0, 1.0)
        step = 0.35 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, shadow_cap)
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a fluid LP for a set of order flows and return usage and capacity duals."""
    n_vars_est = sum(
        (len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12
    )

    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    n_vars = 0
    y_idx = {}
    x_idx = {}
    obj = []
    bounds = []
    x_records = []
    x_links = []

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
            cap_idx = len(ub_b)
            cap_map.append((k, item))
            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(cap_idx)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)
            ub_b.append(float(S[k, item]))

    for x_var, y_var in x_links:
        cap_idx = len(ub_b)
        ub_rows.append(cap_idx)
        ub_cols.append(x_var)
        ub_data.append(1.0)

        ub_rows.append(cap_idx)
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
        for idx, (k, item) in enumerate(cap_map):
            m = abs(float(marginals[idx]))
            if np.isfinite(m) and m > 0:
                dual[k, item] = min(m, shadow_cap)

    return usage, dual, n_vars


def presolve(inst):
    c = np.nan_to_num(
        np.asarray(inst.c, dtype=np.float64), nan=1e9, posinf=1e9, neginf=0.0
    )
    b = np.nan_to_num(
        np.asarray(inst.b, dtype=np.float64), nan=0.0, posinf=1e9, neginf=0.0
    )
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    if lam_arr.ndim == 2:
        Q_lam, J_lam = lam_arr.shape
    else:
        Q_lam, J_lam = len(inst.order_types), (b.shape[1] if b.ndim == 2 else 0)

    Q = len(inst.order_types)
    J = b.shape[1] if b.ndim == 2 else J_lam

    T_int = int(inst.T)
    T_float = float(inst.T)
    rate_horizon = max(1, T_int)

    internal_cap = _compute_shadow_cap(inst)

    if K <= 1:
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
            description="Zero-valued scarcity-penalty model; no real facilities.",
            form="Top-level keys: scarcity_curve (2,R,I float32), rate_horizon int, item_ids (I,), facility_ids (R,).",
            data=data,
        )

    flow_expected = _build_expected_flow(inst, T_float)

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

    if n_vars <= 1200:
        n_scenarios = 24
    elif n_vars <= 3000:
        n_scenarios = 16
    elif n_vars <= 6000:
        n_scenarios = 10
    elif n_vars <= 12000:
        n_scenarios = 6
    elif n_vars <= 24000:
        n_scenarios = 4
    elif n_vars <= 60000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam_arr.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / probs.size, dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20260701)
    scenario_usages = []
    scenario_duals = []

    counts_matrix = rng.multinomial(rate_horizon, probs, size=n_scenarios)

    for counts in counts_matrix:
        flow_scenario = []

        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            if q >= Q_lam:
                continue
            for j in range(J_lam):
                cnt = int(counts[1 + q * J_lam + j])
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

    stack_u = np.stack(scenario_usages, axis=0)
    stack_d = np.stack(scenario_duals, axis=0)

    scenario_usage_avg = stack_u.mean(axis=0)
    scenario_dual_avg = stack_d.mean(axis=0)

    usage_avg = 0.5 * usage_expected + 0.5 * scenario_usage_avg
    dual_base = 0.5 * dual_expected + 0.5 * scenario_dual_avg

    usage_avg = np.nan_to_num(usage_avg, nan=0.0, posinf=0.0, neginf=0.0)
    dual_base = np.clip(
        np.nan_to_num(dual_base, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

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

    scenario_std = stack_d.std(axis=0)
    if n_scenarios >= 4:
        scenario_cap = np.percentile(stack_d, 75, axis=0)
    else:
        scenario_cap = stack_d.max(axis=0)

    scenario_cap = np.maximum(scenario_cap, scenario_dual_avg + 0.5 * scenario_std)
    scenario_cap = np.clip(
        np.nan_to_num(scenario_cap, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

    cap_real = np.maximum.reduce([
        np.clip(dual_expected[1:, :], 0.0, internal_cap),
        dual_half[1:, :],
        dual_used[1:, :],
        scenario_cap[1:, :],
    ])
    cap_real = np.maximum(cap_real, dual_base[1:, :])
    cap_real = np.clip(cap_real, 0.0, internal_cap)

    real_mask = S[1:, :] > 1e-9
    cap_real = np.where(real_mask, cap_real, 0.0)

    # Calibrated reference rate:
    #     dual_base = cap * (1 - S / (target * H))
    # =>  target = S / ((1 - dual_base / cap) * H)
    # This is intentionally calibrated against initial stock and full horizon.
    H = float(rate_horizon)
    S_real_safe = np.maximum(S[1:, :], 0.0)
    safe_cap = np.where(cap_real > 1e-8, cap_real, 1.0)
    frac = np.where(
        cap_real > 1e-8,
        np.clip(dual_base[1:, :] / safe_cap, 0.0, 0.999999),
        0.0,
    )
    target_real = np.where(
        real_mask,
        S_real_safe / (np.maximum(1.0 - frac, 1e-6) * H),
        0.0,
    )
    target_real = np.clip(target_real, 0.0, 1e9)

    R = max(0, K - 1)
    curve = np.stack([target_real, cap_real], axis=0).astype(np.float32)

    data = {
        "scarcity_curve": curve,
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(1, K, dtype=np.int32),
    }

    return Artifact(
        id="scarcity_curve",
        description=(
            "Piecewise-linear inventory scarcity penalties for real facility-item pairs. "
            "Layer 0 is a calibrated reference rate chosen so that, at initial stock and full "
            "horizon, the decoder penalty equals the LP-based base dual. Layer 1 is the maximum "
            "per-unit penalty cap under stressed stock paths."
        ),
        form=(
            "Artifact.data has keys: scarcity_curve (float32 array shape (2,R,I), "
            "R=K-1 real facilities; layer 0 calibrated reference rate, layer 1 penalty cap); "
            "rate_horizon (int, max(1,T) periods used to decode rates); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (R,))."
        ),
        data=data,
    )