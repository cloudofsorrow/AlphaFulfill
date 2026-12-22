# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are decoded by dispatch as target stock thresholds:
#   penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future))
# where future = max(1, rate_horizon - t), and rate_horizon = T-1.
# preferred_rate comes from a box-aware item-level fluid LP plus sampled scenarios.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, T-1). dispatch must use future=max(1, rate_horizon-t),
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# preferred_rate[0, :] is always zero. Facility and item ids are canonical.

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
    br = b[1:, :]

    var_gap = np.maximum(0.0, c0 - cr)                    # (K-1, I, J)
    box_gap = np.maximum(0.0, b0[None, :] - br)          # (K-1, J)
    saving = var_gap + box_gap[:, None, :]               # (K-1, I, J)

    return max(float(np.max(saving)), 1e-6)


def _fallback_greedy(active, S, c, b, K, I, shadow_cap):
    """Simple capacity-aware greedy fluid fallback if LP is unavailable."""
    usage = np.zeros((K, I), dtype=np.float64)
    remaining = S.copy()

    for q, items, j, d in active:
        used = set()
        assigns = []

        for item in items:
            best_k = 0
            best_inc = float(c[0, item, j]) + (float(b[0, j]) if 0 not in used else 0.0)

            for k in range(1, K):
                if remaining[k, item] + 1e-9 < d:
                    continue
                inc = float(c[k, item, j]) + (float(b[k, j]) if k not in used else 0.0)
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k

            assigns.append(best_k)
            used.add(best_k)

        for item, k in zip(items, assigns):
            if k > 0:
                take = min(d, remaining[k, item])
                usage[k, item] += take
                remaining[k, item] -= take
                if d - take > 1e-12:
                    usage[0, item] += d - take
            else:
                usage[0, item] += d

    dual = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for item in range(I):
            if S[k, item] <= 1e-9:
                dual[k, item] = shadow_cap
            elif usage[k, item] > S[k, item] - 1e-9:
                dual[k, item] = shadow_cap * min(
                    1.0, usage[k, item] / max(S[k, item], 1e-9)
                )

    return usage, dual


def _solve_flow_lp(flow_orders, S, c, b, K, I, shadow_cap):
    """
    Solve a box-aware item-level fluid LP.

    Returns:
        usage_expected: (K, I) expected flow per facility-item.
        dual_expected: (K, I) shadow-price estimate per real facility-item.
        n_vars: number of LP variables.
    """
    active = []
    for q, items, j, d in flow_orders:
        items = list(items)
        if d > 1e-12 and len(items) > 0:
            active.append((q, items, j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if not HAS_SCIPY:
        return _fallback_greedy(active, S, c, b, K, I, shadow_cap) + (0,)

    try:
        n_orders = len(active)
        y_idx = {}
        x_idx = {}
        x_records = []
        obj = []
        bounds = []
        n_vars = 0

        # Variables: y[r,k] box-opening fractions, x[r,item,k] item-assignment fractions.
        for r, (q, items, j, d) in enumerate(active):
            for k in range(K):
                y_idx[(r, k)] = n_vars
                obj.append(d * float(b[k, j]))
                bounds.append((0.0, 1.0))
                n_vars += 1

            for item in items:
                for k in range(K):
                    x_idx[(r, item, k)] = n_vars
                    x_records.append((n_vars, k, item, d))
                    obj.append(d * float(c[k, item, j]))
                    bounds.append((0.0, None))
                    n_vars += 1

        # Demand balance: each item in each order is fully assigned.
        eq_rows = []
        eq_cols = []
        eq_data = []
        row = 0
        for r, (q, items, j, d) in enumerate(active):
            for item in items:
                for k in range(K):
                    eq_rows.append(row)
                    eq_cols.append(x_idx[(r, item, k)])
                    eq_data.append(1.0)
                row += 1

        n_eq = row
        A_eq = csr_matrix(
            (eq_data, (eq_rows, eq_cols)), shape=(n_eq, n_vars)
        )

        # Inequality constraints:
        # 1) real capacity: sum_{orders containing item} d * x <= S
        # 2) linking: x <= y
        cap_map = {}
        ub_rows = []
        ub_cols = []
        ub_data = []
        ub_b = []

        for k in range(1, K):
            for item in range(I):
                cap_row = len(ub_b)
                cap_map[(k, item)] = cap_row

                for r, (q, items, j, d) in enumerate(active):
                    if item in items:
                        ub_rows.append(cap_row)
                        ub_cols.append(x_idx[(r, item, k)])
                        ub_data.append(d)

                ub_b.append(float(S[k, item]))

        for r, (q, items, j, d) in enumerate(active):
            for item in items:
                for k in range(K):
                    link_row = len(ub_b)
                    ub_rows.append(link_row)
                    ub_cols.append(x_idx[(r, item, k)])
                    ub_data.append(1.0)

                    ub_rows.append(link_row)
                    ub_cols.append(y_idx[(r, k)])
                    ub_data.append(-1.0)

                    ub_b.append(0.0)

        A_ub = csr_matrix(
            (ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), n_vars)
        )

        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=np.asarray(ub_b, dtype=np.float64),
            A_eq=A_eq,
            b_eq=np.ones(n_eq, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )

        if res.status != 0 or res.x is None:
            usage, dual = _fallback_greedy(active, S, c, b, K, I, shadow_cap)
            return usage, dual, 0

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

        if marginals is not None:
            for (k, item), cap_idx in cap_map.items():
                if cap_idx < len(marginals):
                    m = abs(float(marginals[cap_idx]))
                    if np.isfinite(m) and m > 0.0:
                        dual[k, item] = min(m, shadow_cap)

        return usage, dual, n_vars

    except Exception:
        usage, dual = _fallback_greedy(active, S, c, b, K, I, shadow_cap)
        return usage, dual, 0


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected flow and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(max(1, int(inst.T)))
    rate_horizon = max(1, int(inst.T) - 1)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(
        usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    usage_real = np.clip(usage_real, 0.0, None)

    dual_real = np.nan_to_num(
        dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0
    )
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    # Per-period expected usage rate under the fluid LP.
    base_rate = usage_real / T

    # Convert shadow price into a scarcity multiplier.  The formula
    # rate = base_rate / (1 - dual/shadow_cap) is kept, but the effective
    # dual fraction is capped so the target never inflates explosively.
    frac = np.clip(dual_real / shadow_cap, 0.0, 1.0 - 1e-6)

    max_inflation = 4.0
    frac_eff = np.minimum(frac, 1.0 - 1.0 / max_inflation)

    preferred_real = base_rate / np.maximum(1.0 - frac_eff, 1e-6)
    preferred_real = np.where(S_real <= 1e-9, 0.0, preferred_real)
    preferred_real = np.clip(preferred_real, 0.0, None)

    preferred[1:, :] = preferred_real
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

    # Expected fluid orders over the full horizon.
    flow_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        items = list(items)
        for j in range(J):
            d = float(lam[q, j]) * T
            if d > 1e-12:
                flow_expected.append((q, items, j, d))

    if not flow_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": max(1, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="fluid_shadow_rate",
            description=(
                "Box-aware fluid LP target rates. No positive-demand order types "
                "exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_lp(
        flow_expected, S, c, b, K, I, shadow_cap
    )

    # Sample a small number of arrival-count scenarios.
    if n_vars <= 3000:
        n_scenarios = 4
    elif n_vars <= 15000:
        n_scenarios = 3
    elif n_vars <= 40000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0.0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    scenario_duals = []

    if n_scenarios > 0:
        rng = np.random.default_rng(20250701)
        counts_matrix = rng.multinomial(T_int, probs, size=n_scenarios)

        for counts in counts_matrix:
            flow_scenario = []

            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                items = list(items)
                for j in range(J):
                    cnt = int(counts[1 + q * J + j])
                    if cnt > 0:
                        flow_scenario.append((q, items, j, float(cnt)))

            if not flow_scenario:
                continue

            _, dual_scen, _ = _solve_flow_lp(
                flow_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scen)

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
        "shadow_cap": float(np.float32(shadow_cap_stored)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="fluid_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item "
            "pairs. Rates come from a box-aware item-level fluid LP, augmented with "
            "sampled stochastic fluid scenarios. preferred_rate[k,i] is the per-period "
            "demand-rate threshold; dispatch decodes future = max(1, rate_horizon-t), "
            "so rate_horizon=T-1 gives T-t-1 remaining periods after the current order."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used "
            "to decode preferred_rate into a scarcity penalty); rate_horizon (int, "
            "max(1,T-1)); item_ids (int32 array shape (I,)); facility_ids (int32 array "
            "shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )