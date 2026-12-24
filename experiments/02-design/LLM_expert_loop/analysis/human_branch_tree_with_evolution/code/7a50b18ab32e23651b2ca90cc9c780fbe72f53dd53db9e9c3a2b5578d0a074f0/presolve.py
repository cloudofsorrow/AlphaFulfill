# PRESOLVE_PURPOSE: Provide expected unit value (bid price) of real inventory at the
# start of the horizon, together with the expected total usage and a per-facility-item
# value cap. The dispatcher can interpolate these values for remaining periods and live
# stock: penalty is high when current stock is scarce relative to expected remaining
# usage and is capped by the per-facility-item maximum saving.
# ARTIFACT_DATA_SCHEMA:
# {
#   "unit_value": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#                 expected marginal value of one real unit at initial stock,
#   "expected_usage": (K, I) float32 array, expected total real usage over the horizon,
#   "value_cap": (K, I) float32 array, maximum possible saving per real unit,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Dispatch may decode a scarcity penalty from unit_value, expected_usage, and value_cap
# using remaining periods F = max(0, T-t-1): target = expected_usage*F/max(1,T-1),
# scarcity = 1 - S/target, penalty = clipped(unit_value + (value_cap-unit_value)*scarcity).

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """Tighter upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]

    var_gap = np.maximum(0.0, c0 - cr)                # (K-1, I, J)
    box_avoid = np.maximum(0.0, b0)                  # (J,)
    saving = var_gap + box_avoid[None, None, :]
    cap = float(np.max(saving))

    return max(cap, 1e-6)


def _compute_per_item_cap(inst):
    """Maximum possible value of one real unit for each real facility/item pair."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = c.shape[2]
    cap = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return cap

    item_types = [[] for _ in range(I)]
    for q, items in enumerate(inst.order_types):
        if items:
            for i in items:
                item_types[i].append(q)

    for k in range(1, K):
        for i in range(I):
            if S[k, i] <= 1e-12:
                continue
            best = 0.0
            for q in item_types[i]:
                items = list(inst.order_types[q])
                for j in range(J):
                    if inst.lam[q, j] <= 1e-12:
                        continue
                    saving = c[0, i, j] - c[k, i, j] + b[0, j]
                    if len(items) == 1:
                        saving -= b[k, j]
                    if saving > best:
                        best = saving
            cap[k, i] = max(0.0, best)

    return cap


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian relaxation for environments without scipy or huge LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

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
                old_items = [it for it, kk in assign.items() if kk == old_k]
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


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    shadow_cap = _compute_shadow_cap(inst)
    value_cap = _compute_per_item_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "unit_value": np.zeros((K, I), dtype=np.float32),
            "expected_usage": np.zeros((K, I), dtype=np.float32),
            "value_cap": value_cap.astype(np.float32),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="direct_bid_prices",
            description=(
                "Direct expected marginal value of real inventory units at initial stock, "
                "with zero value because no positive demand orders exist."
            ),
            form=(
                "Top-level keys: unit_value (K,I float32), expected_usage (K,I float32), "
                "value_cap (K,I float32), item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    if n_vars <= 5000:
        n_scenarios = 12
    elif n_vars <= 15000:
        n_scenarios = 8
    elif n_vars <= 40000:
        n_scenarios = 4
    elif n_vars <= 90000:
        n_scenarios = 2
    else:
        n_scenarios = 1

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
        counts_matrix = rng.multinomial(T_int, probs, size=n_scenarios)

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

    dual_avg = np.clip(dual_avg, 0.0, value_cap)
    dual_avg[0, :] = 0.0
    usage_expected[0, :] = 0.0

    # Keep the artifact compact.  If there are many facility-item pairs, float16
    # keeps the pickled size safely below the hard limit while preserving the
    # order of magnitude needed for a bid-price approximation.
    if K * I * 12 + 8 * (K + I) > 240000:
        unit_dtype = np.float32
        usage_dtype = np.float16
        cap_dtype = np.float16
    else:
        unit_dtype = np.float32
        usage_dtype = np.float32
        cap_dtype = np.float32

    data = {
        "unit_value": dual_avg.astype(unit_dtype),
        "expected_usage": usage_expected.astype(usage_dtype),
        "value_cap": value_cap.astype(cap_dtype),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="direct_bid_prices",
        description=(
            "Expected marginal value of real inventory at initial stock, together with "
            "expected horizon usage and per-facility-item value caps. The value is the "
            "primary decision signal: dispatch can interpolate a dynamic scarcity penalty "
            "from remaining expected usage and live inventory."
        ),
        form=(
            "Artifact.data has keys: unit_value (float array shape (K,I), direct expected "
            "unit value for real facilities); expected_usage (float array shape (K,I), "
            "expected total real usage over the horizon); value_cap (float array shape "
            "(K,I), maximum per-unit saving cap); item_ids (int32 shape (I,)); "
            "facility_ids (int32 shape (K,)). K=inst.n_facilities, I=number of items. "
            "Row 0 of unit_value and expected_usage is zero."
        ),
        data=data,
    )