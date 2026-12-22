# PRESOLVE_PURPOSE: Provide expected marginal inventory values from a deterministic
# fluid LP over the future horizon remaining after the current order at time t=0.
# The main stored signal inventory_value[k,i] is the expected cost saving from one
# extra unit of real inventory at facility k for item i over value_horizon future
# periods. Dispatch can linearly scale this value by remaining_horizon/value_horizon
# to build order-level effective costs.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "inventory_value": (K, I) float32 array where K=inst.n_facilities, I=number of items.
#       Rows/columns use canonical facility/item indices. Row 0 is always zero.
#       For k>0, inventory_value[k,i] is the absolute cost-unit value of one unit of
#       real inventory at facility k for item i over value_horizon future periods.
#   "value_horizon": int, equal to max(0, T-1). It is the number of future periods
#       after the current order at t=0. Dispatch should decode the remaining future
#       after the current order at time t as remaining = value_horizon - t, and scale
#       penalties by max(0, remaining)/value_horizon when value_horizon > 0.
# }

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """A safe absolute upper bound on the value of one real inventory unit."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    # Using a real facility instead of facility 0 can save at most variable-cost
    # gap plus fallback box fee. This is deliberately an overestimate.
    var_gap = np.maximum(0.0, c[0][None, :, :] - c[1:])
    var_gap = float(np.max(var_gap))
    box_gap = float(np.max(b[0])) if b.shape[1] > 0 else 0.0

    return max(var_gap + box_gap, 1e-6)


def _fallback_duals(S, order_types, lam, horizon, shadow_cap):
    """Simple scarcity-based fallback if LP solving is unavailable."""
    K, I = S.shape
    dual = np.zeros((K, I), dtype=np.float64)

    if K <= 1 or horizon <= 0:
        return dual

    J = np.asarray(lam).shape[1]
    item_rate = np.zeros(I, dtype=np.float64)

    for q, items in enumerate(order_types):
        if not items:
            continue
        rate_q = sum(float(lam[q, j]) for j in range(J))
        if rate_q <= 1e-12:
            continue
        for i in items:
            item_rate[i] += rate_q

    expected_item_demand = item_rate * horizon
    total_real_stock = S[1:, :].sum(axis=0)
    coverage = total_real_stock / np.maximum(expected_item_demand, 1e-9)
    scarcity = np.clip(1.0 - coverage, 0.0, 1.0)

    dual[1:, :] = shadow_cap * scarcity[None, :]
    dual[1:, :] = np.where(S[1:, :] > 0.5, dual[1:, :], 0.0)

    return dual


def _solve_expected_duals(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve the deterministic expected-flow LP and extract capacity duals."""
    if not HAS_SCIPY or K <= 1 or not flow_orders:
        return None

    n_vars = 0
    y_idx = {}
    x_idx = {}
    x_records = []
    obj = []
    bounds = []

    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue

        for k in range(K):
            y_idx[(q, j, k)] = n_vars
            obj.append(float(d) * float(b[k, j]))
            bounds.append((0.0, 1.0))
            n_vars += 1

        for item in items:
            for k in range(K):
                x_idx[(q, j, item, k)] = n_vars
                x_records.append((n_vars, k, item, d))
                obj.append(float(d) * float(c[k, item, j]))
                bounds.append((0.0, None))
                n_vars += 1

    if n_vars == 0:
        return np.zeros((K, I), dtype=np.float64)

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

    # Inventory capacity constraints first. The first len(cap_map) rows of A_ub
    # are the only rows whose duals are stored.
    for k in range(1, K):
        for i in range(I):
            cap_row = len(ub_b)
            cap_map.append((k, i))
            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if i in items:
                    ub_rows.append(cap_row)
                    ub_cols.append(x_idx[(q, j, i, k)])
                    ub_data.append(float(d))
            ub_b.append(float(S[k, i]))

    # Linking constraints: x_{q,j,item,k} - y_{q,j,k} <= 0.
    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue
        for item in items:
            for k in range(K):
                link_row = len(ub_b)
                ub_rows.append(link_row)
                ub_cols.append(x_idx[(q, j, item, k)])
                ub_data.append(1.0)

                ub_rows.append(link_row)
                ub_cols.append(y_idx[(q, j, k)])
                ub_data.append(-1.0)

                ub_b.append(0.0)

    try:
        A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(len(eq_b), n_vars))
        A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), n_vars))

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
        return None

    if res.status != 0 or res.x is None:
        return None

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None and len(marginals) >= len(cap_map):
        for idx, (k, i) in enumerate(cap_map):
            val = float(abs(marginals[idx]))
            if np.isfinite(val) and val > 1e-12:
                dual[k, i] = min(val, shadow_cap)

    return dual


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    J = np.asarray(inst.lam).shape[1]
    T = int(inst.T)

    # Future periods after the current order at t=0. This is exactly T-1 when
    # dispatch is called on an arrival at period 0.
    value_horizon = max(0, T - 1)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders = []
    if value_horizon > 0:
        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                rate = float(inst.lam[q, j])
                if rate > 1e-12:
                    flow_orders.append((q, list(items), j, rate * value_horizon))

    dual = None
    if flow_orders:
        dual = _solve_expected_duals(flow_orders, S, c, b, K, I, shadow_cap)

    if dual is None:
        dual = _fallback_duals(S, inst.order_types, inst.lam, value_horizon, shadow_cap)

    low_stock_mask = S[1:, :] <= 0.5
    zero_row = np.zeros((1, I), dtype=np.float64)
    inventory_value = np.vstack([zero_row, np.where(low_stock_mask, 0.0, dual[1:, :])])
    inventory_value = np.clip(inventory_value, 0.0, shadow_cap)

    data = {
        "inventory_value": inventory_value.astype(np.float32),
        "value_horizon": int(value_horizon),
    }

    return Artifact(
        id="lp_inventory_value",
        description=(
            "Expected marginal value of one additional unit of real inventory for each "
            "facility-item pair. Values are obtained from the capacity duals of a "
            "deterministic expected-flow LP over value_horizon future periods and are "
            "absolute cost units. Dispatch should scale by remaining_future/value_horizon "
            "when applying them to order-level effective costs."
        ),
        form=(
            "Top-level keys: inventory_value (float32 array shape (K,I), canonical "
            "facility/item indices, row 0 zero); value_horizon (int, T-1). "
            "Remaining future after current order at time t is value_horizon - t."
        ),
        data=data,
    )