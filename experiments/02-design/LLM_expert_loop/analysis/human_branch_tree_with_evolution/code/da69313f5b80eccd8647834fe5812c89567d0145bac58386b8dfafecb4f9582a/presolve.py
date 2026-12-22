# PRESOLVE_PURPOSE: Provide capacity-aware inventory guidance from a deterministic
# LP relaxation of expected future demand. If scipy is unavailable, the LP is too
# large, or the solve fails, a compact subgradient Lagrangian fallback produces
# the same signal. The stored preferred_rate is a horizon-scaled per-period target
# rate, decoded by the dispatcher against current stock and remaining time.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a scarcity penalty,
#   "rate_horizon": int, max(0, T-1) future periods after the current order at t=0,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# Dispatch decode convention:
#   remaining = max(0, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# For T=1, rate_horizon is 0 and remaining is always 0.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_base_cap(inst):
    """Conservative upper bound on per-unit value of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    c0 = c[0]
    cr = c[1:]
    var_gap = float(np.max(np.maximum(0.0, c0[None, :, :] - cr)))

    box_gap = 0.0
    if b.size:
        box_gap += float(np.max(b[0, :]))
        if K > 1:
            box_gap += float(np.max(b[1:, :]))

    return max(var_gap + box_gap, 1e-6)


def _greedy_assign_with_penalty(items, j, c, b, lam, K):
    """Fast order-level greedy assignment used by the fallback dual heuristic."""
    used = set()
    assign = {}

    for item in items:
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = float(c[k, item, j])
            if k > 0:
                val += float(lam[k, item])
            if k not in used:
                val += float(b[k, j])

            if val < best_cost - 1e-12 or (
                abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = val
                best_k = k

        assign[item] = int(best_k)
        used.add(int(best_k))

    return assign


def _fallback_dual_usage(flow_orders, S, c, b, K, I, cap):
    """Subgradient Lagrangian heuristic for expected-demand guidance."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 0.25 * cap

    usage = np.zeros((K, I), dtype=np.float64)
    if not flow_orders or K <= 1:
        return usage, lam, 0

    for it in range(70):
        usage.fill(0.0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = _greedy_assign_with_penalty(items, j, c, b, lam, K)
            for item, k in assign.items():
                usage[k, item] += d

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        lam[1:, :] = np.clip(
            lam[1:, :] * np.exp(0.5 / np.sqrt(1.0 + it) * rel),
            0.0,
            cap,
        )
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, cap, lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, 0


def _solve_flow_lp(flow_orders, S, c, b, K, I, cap):
    """Solve the deterministic expected-demand LP relaxation and return usage/duals."""
    if not HAS_SCIPY:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, cap)

    n_vars_est = sum(
        (len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12
    )
    if n_vars_est == 0:
        return np.zeros((K, I)), np.zeros((K, I)), 0
    if n_vars_est > 100000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, cap)

    var_count = 0
    y_idx = {}
    x_idx = {}
    x_records = []
    obj = []
    bounds = []

    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue

        for k in range(K):
            y_idx[(q, j, k)] = var_count
            obj.append(d * float(b[k, j]))
            bounds.append((0.0, 1.0))
            var_count += 1

        for item in items:
            for k in range(K):
                x_idx[(q, j, item, k)] = var_count
                x_records.append((var_count, k, item, d))
                obj.append(d * float(c[k, item, j]))
                bounds.append((0.0, None))
                var_count += 1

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

    A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(len(eq_b), var_count))
    A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), var_count))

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
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, cap)

    if res.status != 0 or res.x is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, cap)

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
                dual[k, item] = min(m, cap)

    return usage, dual, n_vars_est


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T_int = int(inst.T)

    # Future periods exclude the current order. For T=1 this is exactly 0.
    future_periods = max(0, T_int - 1)
    H = future_periods

    base_cap = _compute_base_cap(inst)
    solver_cap = max(base_cap * 10.0, 1e-6)

    flow_orders = []
    if future_periods > 0:
        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                d = float(inst.lam[q, j]) * future_periods
                if d > 1e-12:
                    flow_orders.append((q, list(items), j, d))

    zero_data = {
        "preferred_rate": np.zeros((K, I), dtype=np.float32),
        "shadow_cap": float(np.float32(base_cap)),
        "rate_horizon": H,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if not flow_orders:
        return Artifact(
            id="lp_shadow_rate",
            description="No positive future demand exists; all preferred rates are zero.",
            form="Top-level keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=zero_data,
        )

    usage, dual, _ = _solve_flow_lp(flow_orders, S, c, b, K, I, solver_cap)

    dual = np.nan_to_num(dual, nan=0.0, posinf=solver_cap, neginf=0.0)
    dual = np.clip(dual, 0.0, solver_cap)
    dual[0, :] = 0.0

    dual_max = float(np.max(dual[1:, :])) if K > 1 else 0.0
    shadow_cap = max(base_cap, dual_max * 1.5, 1e-6)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        S_real = S[1:, :]
        usage_real = np.nan_to_num(usage[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
        dual_real = np.nan_to_num(dual[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
        dual_real = np.clip(dual_real, 0.0, shadow_cap)

        base_rate = usage_real / H
        frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
        scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

        use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
        real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
        real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
        real_rate = np.clip(real_rate, 0.0, 1e9)

        preferred[1:, :] = real_rate

    preferred[0, :] = 0.0

    data = {
        "preferred_rate": preferred.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "rate_horizon": H,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from a deterministic LP relaxation of future expected demand, "
            "with a compact subgradient fallback if the LP solver is unavailable or too large. "
            "The stored shadow_cap and preferred_rate decode to an approximate marginal "
            "inventory penalty. rate_horizon is max(0, T-1), so remaining periods equal "
            "max(0, T-t-1)."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to decode "
            "preferred_rate into a scarcity penalty); rate_horizon (int, max(0, T-1) future periods "
            "when t=0); item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,)). "
            "preferred_rate[0,:] is always zero."
        ),
        data=data,
    )