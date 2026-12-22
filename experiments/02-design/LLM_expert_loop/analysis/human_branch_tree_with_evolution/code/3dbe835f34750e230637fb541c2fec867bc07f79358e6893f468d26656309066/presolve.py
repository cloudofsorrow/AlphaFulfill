# PRESOLVE_PURPOSE: Provide expected per-period target usage rates for each real facility/item.
# Dispatch decodes these rates as dynamic inventory thresholds:
#   penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future))
# where future = max(1, rate_horizon - t), rate_horizon = T-1, so future = T-t-1.
# The rates are computed from a deterministic facility-opening fluid LP.  The LP
# uses fractional "fraction of orders opening this facility" variables, so box
# fees enter as b*d*y_k.  This is a linear relaxation of per-order box fees; it
# does *not* enumerate integer assignment patterns.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, T-1),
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
    b0 = b[0:1, :]
    br = b[1:, :]

    var_gap = np.maximum(0.0, c0 - cr)
    box_gap = np.maximum(0.0, b0 - br)
    saving = var_gap + box_gap[:, None, :]

    return max(float(np.max(saving)), 1e-6)


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a facility-opening fluid LP relaxation.

    Returns:
        usage: (K, I) expected usage of each real/fallback facility-item pair.
        dual: (K, I) capacity shadow prices clipped to shadow_cap.
        n_vars: number of LP variables.
    """
    active = []
    item_orders = [[] for _ in range(I)]

    for q, items, j, d in flow_orders:
        items = [int(x) for x in items]
        if d <= 1e-12 or not items:
            continue
        r = len(active)
        active.append((q, items, j, float(d)))
        for item in items:
            if 0 <= item < I:
                item_orders[item].append(r)

    if not active:
        return (
            np.zeros((K, I), dtype=np.float64),
            np.zeros((K, I), dtype=np.float64),
            0,
        )

    def _fallback_greedy():
        """Simple myopic order-by-order greedy fallback."""
        usage = np.zeros((K, I), dtype=np.float64)

        for q, items, j, d in active:
            used = set()
            for item in items:
                best_k = 0
                best_inc = float(c[0, item, j]) + (float(b[0, j]) if 0 not in used else 0.0)
                for k in range(1, K):
                    if S[k, item] <= 0.0:
                        continue
                    inc = float(c[k, item, j]) + (float(b[k, j]) if k not in used else 0.0)
                    if inc < best_inc - 1e-12:
                        best_inc = inc
                        best_k = k
                usage[best_k, item] += d
                used.add(best_k)

        dual = np.zeros((K, I), dtype=np.float64)
        for k in range(1, K):
            for item in range(I):
                if usage[k, item] > S[k, item] - 1e-9:
                    dual[k, item] = shadow_cap * min(
                        1.0, usage[k, item] / max(S[k, item], 1e-9)
                    )
        return usage, dual, 0

    if not HAS_SCIPY:
        return _fallback_greedy()

    n_orders = len(active)
    n_vars = 0
    y_idx = {}
    x_idx = {}
    obj = []
    bounds = []
    x_records = []
    x_links = []

    for r, (q, items, j, d) in enumerate(active):
        # Fraction of orders of this type opening each facility.
        for k in range(K):
            y_idx[(r, k)] = n_vars
            obj.append(d * float(b[k, j]))
            bounds.append((0.0, 1.0))
            n_vars += 1

        # Fraction of item demand assigned to each facility.
        for item in items:
            for k in range(K):
                x_idx[(r, item, k)] = n_vars
                x_records.append((n_vars, k, item, d))
                x_links.append((n_vars, y_idx[(r, k)]))
                obj.append(d * float(c[k, item, j]))
                bounds.append((0.0, None))
                n_vars += 1

    # Assignment constraints: sum_k x_{r,i,k} = 1.
    eq_rows = []
    eq_cols = []
    eq_data = []
    eq_b = []
    row = 0

    for r, (q, items, j, d) in enumerate(active):
        for item in items:
            for k in range(K):
                eq_rows.append(row)
                eq_cols.append(x_idx[(r, item, k)])
                eq_data.append(1.0)
            eq_b.append(1.0)
            row += 1

    # Inequality constraints: capacity and x_{r,i,k} <= y_{r,k}.
    ub_rows = []
    ub_cols = []
    ub_data = []
    ub_b = []
    cap_rows = []

    # Capacity constraints for real facility-item pairs.
    for k in range(1, K):
        for item in range(I):
            cap_idx = len(ub_b)
            cap_rows.append((k, item))
            for r in item_orders[item]:
                d = active[r][3]
                ub_rows.append(cap_idx)
                ub_cols.append(x_idx[(r, item, k)])
                ub_data.append(d)
            ub_b.append(float(S[k, item]))

    # Linking constraints: x_{r,i,k} - y_{r,k} <= 0.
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
    if ub_rows:
        A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), n_vars))
        b_ub = np.asarray(ub_b, dtype=np.float64)
    else:
        A_ub = None
        b_ub = None

    try:
        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=np.asarray(eq_b, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )
    except Exception:
        return _fallback_greedy()

    if res.status != 0 or res.x is None:
        return _fallback_greedy()

    usage = np.zeros((K, I), dtype=np.float64)
    for x_var, k, item, d in x_records:
        val = float(res.x[x_var])
        if val > 1e-12:
            usage[k, item] += val * d

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None:
        for idx, (k, item) in enumerate(cap_rows):
            if idx < len(marginals):
                m = abs(float(marginals[idx]))
                if np.isfinite(m) and m > 0.0:
                    dual[k, item] = min(m, shadow_cap)

    return usage, dual, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(max(1, int(inst.T)))
    rate_horizon = max(1, int(inst.T) - 1)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / T
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)

    scarcity_rate = np.where(
        (dual_real > 1e-8) & (base_rate <= 1e-12),
        1e-8 / np.maximum(1.0 - frac, 1e-6),
        base_rate / np.maximum(1.0 - frac, 1e-6),
    )

    real_rate = np.where(dual_real > 1e-8, scarcity_rate, base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred, shadow_cap, rate_horizon


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T = float(max(1, int(inst.T)))

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": max(1, int(inst.T) - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="flow_shadow_rate",
            description=(
                "Per-period target usage rates for real facility-item pairs. "
                "No positive expected order flow exists, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, _ = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    dual_avg = np.clip(dual_expected, 0.0, shadow_cap)

    preferred_rate, shadow_cap_stored, rate_horizon = _compute_preferred_rate(
        inst, usage_expected, dual_avg, shadow_cap
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap_stored)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="flow_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "The rates are computed from a deterministic facility-opening fluid LP with "
            "fractional per-order facility-opening variables. This is a linear relaxation, "
            "not an exact integer assignment pattern. preferred_rate[k,i] is decoded by "
            "dispatch with shadow_cap and rate_horizon; future is max(1, rate_horizon-t), "
            "so rate_horizon=T-1 gives T-t-1 remaining periods after the current order."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to "
            "decode preferred_rate into a scarcity penalty); rate_horizon (int, max(1,T-1), "
            "consumed as future=max(1, rate_horizon-t)); item_ids (int32 shape (I,)); "
            "facility_ids (int32 shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )