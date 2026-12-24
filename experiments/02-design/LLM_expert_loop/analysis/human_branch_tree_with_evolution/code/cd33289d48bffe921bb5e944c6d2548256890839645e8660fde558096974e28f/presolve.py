# PRESOLVE_PURPOSE: Provide future-only capacity-aware preferred per-period target rates by
# facility and item. The rates are derived from stochastic sample-average LP relaxations on
# the remaining horizon excluding the current order, so the dispatch penalty approximates
# the opportunity cost of future demand rather than double-counting the current order.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, the encode horizon used to turn duals into rates (max(1, T)),
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Dispatch may decode penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods)).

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

    # Compare each real facility with fallback. A unit can replace fallback
    # variable cost plus possibly avoid the fallback box fee. This is an
    # intentionally conservative upper bound on the value of one unit.
    var_gap = np.maximum(0.0, c[0:1, :, :] - c[1:, :, :])
    box_avoid = np.maximum(0.0, b[0, :])
    saving = var_gap + box_avoid[None, None, :]
    cap = float(np.max(saving))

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


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected future usage and capacity duals into per-period target rates.

    The dispatcher decodes a linear target stock as rate * future_periods. The
    rate is chosen so that, at the initial stock and at the full encode horizon,
    the resulting penalty is close to the corresponding clipped dual. The cap
    avoids division by zero when a dual reaches shadow_cap. It does not
    guarantee a zero penalty for arbitrary depleted live stock in the final
    period; it only expresses a target stock trajectory consistent with the LP.
    """
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = int(inst.T)
    rate_horizon = max(1, T)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    if H <= 1.0:
        max_frac = 0.0
    else:
        max_frac = max(0.0, 1.0 - 1.0 / H - 1e-7)

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / H
    frac = np.clip(dual_real / shadow_cap, 0.0, max_frac)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-8) / H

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
    T_int = int(inst.T)

    shadow_cap = _compute_shadow_cap(inst)

    # Exclude the current order itself. The dispatch already accounts for the
    # current order's variable benefit; the scarcity penalty should represent
    # future opportunity cost only.
    future_horizon = max(0, T_int - 1)

    if future_horizon == 0:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": int(max(1, T_int)),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_lp_shadow_rate",
            description=(
                "Future-only capacity-aware rates. Since T<=1, no future periods exist, "
                "so all preferred rates are zero and dispatch will not add scarcity penalties."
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
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": int(max(1, T_int)),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_lp_shadow_rate",
            description="No positive future demand exists, so all preferred rates are zero.",
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    # Larger scenario sets are affordable because the artifact is built once.
    if n_vars <= 4000:
        n_scenarios = 20
    elif n_vars <= 12000:
        n_scenarios = 12
    elif n_vars <= 30000:
        n_scenarios = 8
    elif n_vars <= 70000:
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
                # Zero-demand scenarios contribute zero duals; averaging remains
                # unconditional across all sampled future scenarios.
                scenario_duals.append(np.zeros((K, I), dtype=np.float64))
                continue

            _, dual_scenario, _ = _solve_flow_orders(
                flow_orders_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        dual_avg = 0.5 * dual_expected + 0.5 * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    preferred_rate, shadow_cap_stored, rate_horizon = _compute_preferred_rate(
        inst, usage_expected, dual_avg, shadow_cap
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": np.float32(shadow_cap_stored),
        "rate_horizon": int(rate_horizon),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="future_lp_shadow_rate",
        description=(
            "Future-only capacity-aware expected per-period target rates for real "
            "facility-item pairs. Rates are encoded from stochastic shadow prices of "
            "sample-average LP relaxations over the remaining horizon excluding the "
            "current order, so dispatch penalties represent future opportunity cost "
            "rather than double-counting the current order."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to "
            "decode preferred_rate into a scarcity penalty); rate_horizon (int, max(1, T) "
            "periods used to encode the rate); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )