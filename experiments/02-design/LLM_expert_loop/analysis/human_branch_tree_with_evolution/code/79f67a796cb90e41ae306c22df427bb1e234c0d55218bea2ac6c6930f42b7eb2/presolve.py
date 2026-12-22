# PRESOLVE_PURPOSE: Provide a single capacity-aware table of expected per-period target
# rates for real facility-item pairs. The rates are decoded by dispatch as future
# inventory thresholds:
#   future = max(0, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# with rate_horizon = max(0, T-1), so future = T-t-1 after the current order.
# Rates are derived from one deterministic continuous fluid LP with facility-opening
# fractions. The LP is compact and solved once; if scipy is unavailable, the LP fails,
# or the estimated size is too large, a greedy expected-demand assignment is used.
# This is intentionally a compact continuous approximation of the exact assignment-
# pattern polytope, not an enumeration of joint assignment patterns.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#                     row 0 always zero,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(0, T-1); dispatch decodes future=max(0, rate_horizon-t),
#   "item_ids": (I,) int32 canonical indices,
#   "facility_ids": (K,) int32 canonical indices
# }

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

MAX_FLUID_LP_VARS = 200000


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

    # Worst-case saving versus fallback is c0 - ck + b0.
    # Do NOT subtract b[k]; the order may already use facility k for other items.
    raw_gap = c0 - cr + b0[None, None, :]
    saving = np.maximum(0.0, raw_gap)

    return max(float(np.max(saving)), 1e-6)


def _solve_fluid_lp(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve one compact continuous facility-opening fluid LP."""
    active = []
    for q, items, j, d in flow_orders:
        if d > 1e-12 and len(items) > 0:
            active.append((q, list(items), j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64)

    def fallback_greedy():
        usage = np.zeros((K, I), dtype=np.float64)

        for q, items, j, d in active:
            used = set()
            assign = {}

            for item in items:
                best_k = 0
                best_inc = float(c[0, item, j])
                if 0 not in used:
                    best_inc += float(b[0, j])

                for k in range(1, K):
                    if S[k, item] <= 0.0:
                        continue
                    inc = float(c[k, item, j])
                    if k not in used:
                        inc += float(b[k, j])
                    if inc < best_inc - 1e-12:
                        best_inc = inc
                        best_k = k

                assign[item] = best_k
                used.add(best_k)

            for item, k in assign.items():
                usage[k, item] += d

        dual = np.zeros((K, I), dtype=np.float64)
        for k in range(1, K):
            for item in range(I):
                if usage[k, item] > S[k, item] - 1e-9:
                    ratio = usage[k, item] / max(float(S[k, item]), 1e-9)
                    dual[k, item] = shadow_cap * min(1.0, ratio)

        return usage, dual

    est_vars = 0
    for q, items, j, d in active:
        est_vars += K + len(items) * K

    if not HAS_SCIPY or est_vars > MAX_FLUID_LP_VARS:
        return fallback_greedy()

    try:
        n_vars = 0
        y_idx = {}
        x_idx = {}
        x_records = []
        x_links = []
        obj = []
        bounds = []

        for q, items, j, d in active:
            # y_{q,j,k}: fraction of this expected order stream using facility k.
            for k in range(K):
                y_idx[(q, j, k)] = n_vars
                obj.append(d * float(b[k, j]))
                bounds.append((0.0, 1.0))
                n_vars += 1

            # x_{q,j,item,k}: fraction of item demand assigned to facility k.
            for item in items:
                for k in range(K):
                    x_idx[(q, j, item, k)] = n_vars
                    x_records.append((n_vars, k, item, d))
                    x_links.append((n_vars, y_idx[(q, j, k)]))
                    obj.append(d * float(c[k, item, j]))
                    bounds.append((0.0, None))
                    n_vars += 1

        # Equality: each item in each active order stream is fully assigned.
        eq_rows = []
        eq_cols = []
        eq_data = []
        eq_b = []

        row = 0
        for q, items, j, d in active:
            for item in items:
                for k in range(K):
                    eq_rows.append(row)
                    eq_cols.append(x_idx[(q, j, item, k)])
                    eq_data.append(1.0)
                eq_b.append(1.0)
                row += 1

        # Inequality: inventory capacities and x <= y linking constraints.
        ub_rows = []
        ub_cols = []
        ub_data = []
        ub_b = []
        cap_map = []

        for k in range(1, K):
            for item in range(I):
                cap_row = len(ub_b)
                cap_map.append((k, item))

                for q, items, j, d in active:
                    if item in items:
                        ub_rows.append(cap_row)
                        ub_cols.append(x_idx[(q, j, item, k)])
                        ub_data.append(d)

                ub_b.append(float(S[k, item]))

        for x_var, y_var in x_links:
            cap_row = len(ub_b)
            # x - y <= 0
            ub_rows.append(cap_row)
            ub_cols.append(x_var)
            ub_data.append(1.0)

            ub_rows.append(cap_row)
            ub_cols.append(y_var)
            ub_data.append(-1.0)

            ub_b.append(0.0)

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

        if res.status != 0 or res.x is None:
            return fallback_greedy()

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

        return usage, dual

    except Exception:
        return fallback_greedy()


def _compute_preferred_rate(inst, usage_expected, dual, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(max(1, int(inst.T)))
    rate_horizon = max(0, int(inst.T) - 1)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    # Per-period expected usage over the full horizon.
    base_rate = usage_real / T

    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)

    # A positive dual increases the protected target rate above the raw expected
    # usage rate, making dispatch more reluctant to consume the scarce unit.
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
    T = float(inst.T)
    T_int = max(1, int(inst.T))

    shadow_cap = _compute_shadow_cap(inst)

    if K <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": max(0, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="compact_fluid_rates",
            description=(
                "Fallback-only instance. All rates are zero because no real inventory exists. "
                "Dispatch should use facility 0 for all items."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int max(0,T-1), item_ids (I,) int32, facility_ids (K,) int32."
            ),
            data=data,
        )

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
            "rate_horizon": max(0, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="compact_fluid_rates",
            description=(
                "No positive expected order streams exist. All rates are zero; "
                "dispatch can safely use current-cost assignment."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int max(0,T-1), item_ids (I,) int32, facility_ids (K,) int32."
            ),
            data=data,
        )

    usage_expected, dual_expected = _solve_fluid_lp(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    preferred_rate, shadow_cap_stored, rate_horizon = _compute_preferred_rate(
        inst, usage_expected, dual_expected, shadow_cap
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap_stored)),
        "rate_horizon": int(rate_horizon),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="compact_fluid_rates",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are derived from one deterministic compact fluid LP with continuous "
            "facility-opening fractions and item assignments; the LP is a compact continuous "
            "approximation of exact order-assignment patterns and is solved once. "
            "preferred_rate[k,i] is the protected per-period usage rate for real facility k "
            "and item i. Dispatch decodes future=max(0, rate_horizon-t), with rate_horizon="
            "max(0,T-1), giving T-t-1 future periods after the current order."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items; row 0 is always zero); shadow_cap "
            "(float32 scalar used to decode preferred_rate into a scarcity penalty); "
            "rate_horizon (int, max(0,T-1), consumed as future=max(0, rate_horizon-t)); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,))."
        ),
        data=data,
    )