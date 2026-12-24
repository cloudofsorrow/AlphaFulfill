# PRESOLVE_PURPOSE: Provide per-facility-item scarcity penalty curves. The curve for a real
# facility-item pair is encoded by two values: an expected per-period usage rate and a
# facility-item specific maximum scarcity penalty. Future dispatch can decode a linear
# bid-price penalty for a shipment:
#     penalty = shadow[k, i] * max(0, 1 - S[k, i] / (rate[k, i] * remaining_periods)).
# The values are calibrated from fluid LPs. For small/medium instances (K<=10 and at most
# 12 items per order), the fluid LP uses complete order-assignment columns with exact
# per-order fixed-charge box fees; otherwise it falls back to a fractional x/y relaxation.
# ARTIFACT_DATA_SCHEMA:
# {
#   "penalty_params": (K, I, 2) float32 array where K=inst.n_facilities, I=number of items.
#       penalty_params[k, i, 0] is the expected per-period target rate for real facility k.
#       penalty_params[k, i, 1] is the maximum scarcity penalty for real facility k.
#       Facility 0 rows are zero.
#   "rate_horizon": int, number of periods used when converting the rate into a target.
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }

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
    cap = float(np.max(saving))

    return max(cap, 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Approximate compact Lagrangian solver for rare no-scipy/huge-LP paths."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, 1e-4 * shadow_cap)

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
                    abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_cost = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)
        return assign

    n_vars_est = sum((len(items) + 1) * K for _, items, _, d in flow_orders if d > 1e-12)
    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), lam, 0

    for it in range(80):
        usage = np.zeros((K, I), dtype=np.float64)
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


def _solve_config_lp(flow_orders, S, c, b, K, I, shadow_cap, n_vars_est):
    """Complete order-assignment column-generation LP for exact per-order box fees."""
    orders = [(q, list(items), j, float(d)) for q, items, j, d in flow_orders if d > 1e-12]
    n_orders = len(orders)
    if n_orders == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), n_vars_est

    n_cap = (K - 1) * I
    cap_rhs = np.asarray(S[1:, :], dtype=np.float64).ravel()
    demands = np.array([o[3] for o in orders], dtype=np.float64)

    col_costs = []
    col_order = []
    col_assign = []
    eq_cols = []
    ub_cols = []
    seen = [set() for _ in range(n_orders)]

    def append_column(o, assign, cost):
        assign = tuple(assign)
        if assign in seen[o]:
            return False
        seen[o].add(assign)
        items = orders[o][1]

        col_costs.append(float(cost))
        col_order.append(o)
        col_assign.append(assign)

        eq = np.zeros(n_orders, dtype=np.float64)
        eq[o] = 1.0

        ub = np.zeros(n_cap, dtype=np.float64)
        for idx, k in enumerate(assign):
            if k > 0:
                ub[(k - 1) * I + items[idx]] = 1.0

        eq_cols.append(eq)
        ub_cols.append(ub)
        return True

    # Initial feasible columns: everything uses fallback facility 0.
    for o, (q, items, j, d) in enumerate(orders):
        assign = (0,) * len(items)
        cost = sum(float(c[0, item, j]) for item in items) + float(b[0, j])
        append_column(o, assign, cost)

    def solve_master():
        ncols = len(col_costs)
        if ncols == 0:
            return None
        A_eq = np.column_stack(eq_cols) if eq_cols else np.zeros((n_orders, 0), dtype=np.float64)
        A_ub = np.column_stack(ub_cols) if ub_cols else np.zeros((n_cap, 0), dtype=np.float64)
        try:
            return linprog(
                np.asarray(col_costs, dtype=np.float64),
                A_ub=A_ub,
                b_ub=cap_rhs,
                A_eq=A_eq,
                b_eq=demands,
                bounds=[(0.0, None)] * ncols,
                method="highs",
            )
        except Exception:
            return None

    def best_config(adj, b_j, K, m, original_c, items, j):
        total_masks = 1 << K
        total_items = np.zeros(total_masks, dtype=np.float64)

        for item_idx in range(m):
            f = np.empty(total_masks, dtype=np.float64)
            f[0] = np.inf
            for mask in range(1, total_masks):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                v = f[prev]
                if adj[k, item_idx] < v:
                    v = adj[k, item_idx]
                f[mask] = v
            total_items += f

        box_sum = np.zeros(total_masks, dtype=np.float64)
        for mask in range(1, total_masks):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + float(b_j[k])

        total = total_items + box_sum
        total[0] = np.inf
        best_mask = int(np.argmin(total))

        assign = []
        for item_idx in range(m):
            best_k = 0
            best_v = np.inf
            for k in range(K):
                if (best_mask >> k) & 1:
                    v = adj[k, item_idx]
                    if v < best_v - 1e-15:
                        best_v = v
                        best_k = k
            assign.append(best_k)

        used = set(assign)
        true_adj = sum(float(adj[assign[idx], idx]) for idx in range(m)) + sum(float(b_j[k]) for k in used)
        true_cost = sum(float(original_c[assign[idx], items[idx], j]) for idx in range(m)) + sum(float(b_j[k]) for k in used)
        return tuple(assign), true_adj, true_cost

    res = None
    # Up to 60 master solves: 59 pricing rounds plus one final solve if the cap is hit.
    for _ in range(59):
        res = solve_master()
        if res is None or res.status != 0 or res.x is None:
            return None

        try:
            ineq_dual = np.asarray(res.ineqlin.marginals, dtype=np.float64)
            eq_dual = np.asarray(res.eqlin.marginals, dtype=np.float64)
        except Exception:
            return None

        if ineq_dual.shape != (n_cap,) or eq_dual.shape != (n_orders,):
            return None

        alpha = eq_dual
        raw_cap = ineq_dual.reshape(K - 1, I)
        shadow = np.zeros((K, I), dtype=np.float64)
        shadow[1:, :] = np.maximum(0.0, -raw_cap)
        lam = shadow

        added_any = False
        for o, (q, items, j, d) in enumerate(orders):
            adj = np.asarray(c[:, items, j], dtype=np.float64) + lam[:, items]
            assign, true_adj, true_cost = best_config(
                adj, b[:, j], K, len(items), c, items, j
            )
            if true_adj - alpha[o] < -1e-7:
                if append_column(o, assign, true_cost):
                    added_any = True

        if not added_any:
            break
    else:
        res = solve_master()
        if res is None or res.status != 0 or res.x is None:
            return None

    try:
        z = np.asarray(res.x, dtype=np.float64)
        ineq_dual = np.asarray(res.ineqlin.marginals, dtype=np.float64)
    except Exception:
        return None

    usage = np.zeros((K, I), dtype=np.float64)
    for col_idx, (o, assign) in enumerate(zip(col_order, col_assign)):
        if col_idx >= len(z) or z[col_idx] <= 1e-12:
            continue
        items = orders[o][1]
        for pos, k in enumerate(assign):
            usage[k, items[pos]] += z[col_idx]

    dual = np.zeros((K, I), dtype=np.float64)
    raw_cap = ineq_dual.reshape(K - 1, I)
    dual[1:, :] = np.clip(np.maximum(0.0, -raw_cap), 0.0, shadow_cap)

    return usage, dual, n_vars_est


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve one fluid LP for a set of order flows and return usage and capacity duals."""
    n_vars_est = sum((len(items) + 1) * K for _, items, _, d in flow_orders if d > 1e-12)

    # Use exact complete-order column generation for small/medium instances.
    if HAS_SCIPY and K > 1 and K <= 10:
        eligible = True
        for _, items, _, d in flow_orders:
            if d > 1e-12 and len(items) > 12:
                eligible = False
                break
        if eligible:
            try:
                result = _solve_config_lp(flow_orders, S, c, b, K, I, shadow_cap, n_vars_est)
                if result is not None:
                    return result
            except Exception:
                pass

    if (not HAS_SCIPY) or n_vars_est > 120000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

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
            if np.isfinite(m) and m > 0.0:
                dual[k, item] = min(m, shadow_cap)

    return usage, dual, n_vars


def _compute_rate_shadow(inst, usage_base, dual_base, shadow_matrix, shadow_cap):
    """Convert expected usage and per-cell shadow values into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    H = float(max(1, int(inst.T)))

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_matrix

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_base[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_base[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    shadow_real = np.nan_to_num(shadow_matrix[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    shadow_real = np.clip(shadow_real, 0.0, shadow_cap)

    base_rate = usage_real / max(H, 1.0)

    frac = np.zeros_like(shadow_real, dtype=np.float64)
    np.divide(
        np.clip(dual_real, 0.0, shadow_cap),
        np.maximum(shadow_real, 1e-12),
        out=frac,
        where=shadow_real > 1e-12,
    )
    frac = np.clip(frac, 0.0, 0.999999)

    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    real_rate = np.where(
        shadow_real > 1e-12,
        np.maximum(base_rate, scarcity_rate),
        base_rate,
    )
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred, shadow_matrix


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    Q = len(inst.order_types)
    J = np.asarray(inst.lam).shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    internal_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    rate_horizon = max(1, T_int)

    if not flow_orders_expected:
        penalty_params = np.zeros((K, I, 2), dtype=np.float32)
        data = {
            "penalty_params": penalty_params,
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_penalty_curves",
            description="Per-facility-item scarcity penalties and target rates. No positive-demand order flows exist, so all parameters are zero.",
            form="Top-level keys: penalty_params (K,I,2) float32; rate_horizon int; item_ids (I,) int32; facility_ids (K,) int32.",
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, internal_cap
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

    arrivals = np.asarray(inst.lam, dtype=np.float64)
    probs = np.concatenate(([float(inst.lam0)], arrivals.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0.0:
        probs = np.full_like(probs, 1.0 / max(len(probs), 1), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20260701)
    scenario_usages = []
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
                scenario_usages.append(np.zeros((K, I), dtype=np.float64))
                scenario_duals.append(np.zeros((K, I), dtype=np.float64))
                continue

            usage_scenario, dual_scenario, _ = _solve_flow_orders(
                flow_orders_scenario, S, c, b, K, I, internal_cap
            )
            scenario_usages.append(usage_scenario)
            scenario_duals.append(dual_scenario)

    if scenario_usages:
        scenario_usage_avg = np.mean(np.stack(scenario_usages, axis=0), axis=0)
        scenario_dual_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        scenario_dual_max = np.max(np.stack(scenario_duals, axis=0), axis=0)
    else:
        scenario_usage_avg = np.zeros((K, I), dtype=np.float64)
        scenario_dual_avg = np.zeros((K, I), dtype=np.float64)
        scenario_dual_max = np.zeros((K, I), dtype=np.float64)

    dual_base = 0.5 * dual_expected + 0.5 * scenario_dual_avg
    usage_base = 0.5 * usage_expected + 0.5 * scenario_usage_avg
    dual_base = np.clip(dual_base, 0.0, internal_cap)
    usage_base = np.nan_to_num(usage_base, nan=0.0, posinf=0.0, neginf=0.0)

    S_half = S.copy()
    S_half[1:, :] = S[1:, :] * 0.5
    _, dual_half, _ = _solve_flow_orders(
        flow_orders_expected, S_half, c, b, K, I, internal_cap
    )

    S_used = S.copy()
    S_used[1:, :] = np.maximum(0.0, S[1:, :] - usage_base[1:, :])
    _, dual_used, _ = _solve_flow_orders(
        flow_orders_expected, S_used, c, b, K, I, internal_cap
    )

    dual_half = np.clip(dual_half, 0.0, internal_cap)
    dual_used = np.clip(dual_used, 0.0, internal_cap)
    scenario_dual_max = np.clip(scenario_dual_max, 0.0, internal_cap)

    components = [dual_base[1:, :], dual_half[1:, :], dual_used[1:, :]]
    if scenario_usages:
        components.append(scenario_dual_max[1:, :])

    shadow_real = np.maximum.reduce(components)
    shadow_real = np.clip(shadow_real, 0.0, internal_cap)

    shadow_matrix = np.zeros((K, I), dtype=np.float64)
    shadow_matrix[1:, :] = shadow_real
    shadow_matrix[0, :] = 0.0

    preferred_rate, shadow_matrix = _compute_rate_shadow(
        inst, usage_base, dual_base, shadow_matrix, internal_cap
    )

    penalty_params = np.zeros((K, I, 2), dtype=np.float32)
    penalty_params[:, :, 0] = preferred_rate.astype(np.float32)
    penalty_params[:, :, 1] = shadow_matrix.astype(np.float32)

    data = {
        "penalty_params": penalty_params,
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_penalty_curves",
        description=(
            "Per-facility-item linear scarcity penalty curves. Each real cell stores an expected "
            "per-period target rate and a facility-item specific maximum penalty calibrated from "
            "fluid LPs. Small/medium instances use exact complete-order assignment columns with "
            "per-order box fees; larger/fallback paths use a fractional x/y box-fee relaxation."
        ),
        form=(
            "Artifact.data has keys: penalty_params (float32 array shape (K,I,2)); "
            "penalty_params[k,i,0] is preferred_rate, penalty_params[k,i,1] is shadow_cap; "
            "rate_horizon (int); item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,))."
        ),
        data=data,
    )