# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by real facility and item.
# The rates are encoded from the shadow prices of a single deterministic expected-flow LP over the
# post-arrival remaining horizon (rate_horizon = T-1). Dispatch decodes each rate into a scarcity
# penalty using the same local per-unit opportunity-cost cap that presolve used. This keeps the
# same artifact contract as the parent design while removing the stochastic scenario sampling and
# most of the computational cost.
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

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_local_cap(inst):
    """Per-item maximum saving from using a real facility instead of fallback."""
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


def _simple_expected_usage(inst, flow_orders, K, I):
    """Cheap infeasible fallback used only when scipy/LP is unavailable or too large.

    It assigns items independently with a rough box-fee share per item, which is
    fast and still gives dispatch a useful demand-rate target.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    usage = np.zeros((K, I), dtype=np.float64)

    for q, items, j, d in flow_orders:
        m = len(items)
        if m == 0 or d <= 1e-12:
            continue

        for item in items:
            best_k = 0
            best_cost = float(c[0, item, j]) + float(b[0, j]) / max(1, m)

            for k in range(1, K):
                cost = float(c[k, item, j]) + float(b[k, j]) / max(1, m)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_k = k

            if best_k > 0:
                usage[best_k, item] += d

    return usage


def _solve_deterministic_lp(inst, flow_orders, S, c, b, K, I, local_cap):
    """Solve one deterministic expected-flow LP and return usage and capped duals."""
    n_vars_est = sum(
        (len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12
    )

    if n_vars_est == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if (not HAS_SCIPY) or n_vars_est > 120000:
        usage = _simple_expected_usage(inst, flow_orders, K, I)
        return usage, np.zeros((K, I), dtype=np.float64), n_vars_est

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

    # Each item in each expected order must be assigned exactly once.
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

    # Real capacity constraints, then x <= y linking constraints.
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

    A_eq = csr_matrix(
        (np.asarray(eq_data, dtype=np.float64),
         (np.asarray(eq_rows, dtype=np.int32), np.asarray(eq_cols, dtype=np.int32))),
        shape=(len(eq_b), n_vars),
    )
    A_ub = csr_matrix(
        (np.asarray(ub_data, dtype=np.float64),
         (np.asarray(ub_rows, dtype=np.int32), np.asarray(ub_cols, dtype=np.int32))),
        shape=(len(ub_b), n_vars),
    )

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
        return _simple_expected_usage(inst, flow_orders, K, I), np.zeros((K, I), dtype=np.float64), n_vars_est

    if res.status != 0 or res.x is None:
        return _simple_expected_usage(inst, flow_orders, K, I), np.zeros((K, I), dtype=np.float64), n_vars_est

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
                dual[k, item] = min(m, float(local_cap[k, item]))

    return usage, dual, n_vars_est


def _compute_preferred_rate(inst, usage_expected, dual_avg, local_cap, rate_horizon):
    """Convert deterministic LP usage and duals into a per-period target rate."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or H <= 0:
        return preferred

    S_real = S[1:, :]
    usage_real = np.nan_to_num(
        usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    dual_real = np.nan_to_num(
        dual_avg[1:, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    cap_real = np.maximum(
        np.nan_to_num(local_cap[1:, :], nan=1e-6, posinf=1e-6, neginf=1e-6),
        1e-6,
    )

    dual_real = np.clip(dual_real, 0.0, cap_real)
    frac = np.clip(dual_real / cap_real, 0.0, 0.999999)

    base_rate = usage_real / H
    scarcity_rate = np.zeros_like(S_real)
    denom = np.maximum(1.0 - frac, 1e-6)
    np.divide(S_real, denom * H, out=scarcity_rate, where=S_real > 0)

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

    lam = np.asarray(inst.lam, dtype=np.float64)
    if lam.ndim == 2:
        J = lam.shape[1]
    else:
        J = 1

    T_int = int(inst.T)
    local_cap = _compute_local_cap(inst)

    # The relevant future for the first dispatch is after the current arrival.
    rate_horizon = max(1, T_int - 1)

    zero_data = {
        "preferred_rate": np.zeros((K, I), dtype=np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if T_int <= 1:
        return Artifact(
            id="capacity_rate_lp",
            description=(
                "Zero rates because there are no periods after the current arrival. "
                "Dispatch will assign based on current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=zero_data,
        )

    H = float(rate_horizon)

    flow_orders = []
    for q, items_tuple in enumerate(inst.order_types):
        items = list(items_tuple)
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * H
            if d > 1e-12:
                flow_orders.append((q, items, j, d))

    if not flow_orders:
        return Artifact(
            id="capacity_rate_lp",
            description="Zero rates: no positive expected future arrivals.",
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=zero_data,
        )

    usage, dual, _ = _solve_deterministic_lp(
        inst, flow_orders, S, c, b, K, I, local_cap
    )

    preferred_rate = _compute_preferred_rate(
        inst, usage, dual, local_cap, rate_horizon
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="capacity_rate_lp",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are computed from a single deterministic expected-flow LP over the future "
            "horizon after the current arrival (T-1 periods). Dispatch decodes scarcity "
            "penalties with the same per-item local opportunity-cost cap used here."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
            "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
            "Dispatch decodes: local_cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j])); "
            "future=max(0,T-t-1); "
            "penalty=local_cap[k,i]*max(0,1-S[k,i]/(preferred_rate[k,i]*future))."
        ),
        data=data,
    )