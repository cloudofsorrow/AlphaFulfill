# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are decoded by dispatch as target stock thresholds:
#   penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future))
# where future = max(1, rate_horizon - t), and rate_horizon = T-1 so future = T-t-1.
# The preferred_rate values are derived from an approximate fluid relaxation over expected demand
# plus a small multinomial demand scenario sample. The relaxation is used only for marginal-value
# estimation; dispatch handles actual per-order box fees exactly.
# Worst-case fallback value cap uses the full fallback box fee:
#   shadow_cap = max_{k,i,j} (c[0,i,j] - c[k,i,j] + b[0,j])
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#                     row 0 (fallback) is always zero,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a scarcity penalty,
#   "rate_horizon": int, max(1, T-1), consumed by dispatch as future=max(1, rate_horizon-t)
# }

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_LP = True
except Exception:
    HAS_LP = False


def _compute_shadow_cap(inst):
    """Worst-case value of one unit of real inventory, with full fallback box fee b0."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]  # full fallback per-order box fee, shape (J,)

    # Prescribed formula: gap = c[0,i,j] - c[k,i,j] + b[0,j].
    # Do not subtract b[k,j] anywhere.
    saving = c0 - cr + b0[None, None, :]

    return max(float(np.max(saving)), 1e-6)


def _greedy_usage_dual(active, S, c, b, K, I, shadow_cap):
    """Cheap fallback: greedy expected usage and rough capacity duals."""
    usage = np.zeros((K, I), dtype=np.float64)

    for q, items, j, d in active:
        used = set()
        assign = []

        for item in items:
            best_k = 0
            best_inc = float(c[0, item, j]) + (float(b[0, j]) if 0 not in used else 0.0)

            for k in range(1, K):
                if S[k, item] <= 1e-12:
                    continue
                inc = float(c[k, item, j]) + (float(b[k, j]) if k not in used else 0.0)
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k

            assign.append(best_k)
            used.add(best_k)

        for item, k in zip(items, assign):
            usage[k, item] += d

    dual = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for item in range(I):
            if usage[k, item] > S[k, item] - 1e-9:
                dual[k, item] = shadow_cap * min(1.0, usage[k, item] / max(S[k, item], 1e-9))

    return usage, dual, 0


def _solve_order_flow_lp(active, S, c, b, K, I, shadow_cap):
    """Solve an approximate aggregate order-flow fluid relaxation.

    Variables:
      x[r, idx, k] = fraction of item idx of active order r assigned to facility k
      y[r, k]      = fraction of orders r using facility k

    Box fees are treated with the relaxation x <= y. This is intentionally a
    fluid marginal-value approximation, not the simulator's exact per-order
    accounting. Dispatch performs exact order-level box-fee accounting.
    """
    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if not HAS_LP:
        return _greedy_usage_dual(active, S, c, b, K, I, shadow_cap)

    n_orders = len(active)

    order_items = []
    order_item_pos = []
    available_by_item = []
    needed_facs_by_order = []

    for r, (q, items, j, d) in enumerate(active):
        items = list(items)
        pos = {}
        avail = []
        for idx, item in enumerate(items):
            pos[item] = idx
            facs = [0]
            for k in range(1, K):
                if S[k, item] > 1e-12:
                    facs.append(k)
            avail.append(facs)

        order_items.append(items)
        order_item_pos.append(pos)
        available_by_item.append(avail)

        needed = {0}
        for facs in avail:
            needed.update(facs)
        needed_facs_by_order.append(sorted(needed))

    n_vars = 0
    obj = []
    bounds = []
    x_idx = {}
    y_idx = {}
    x_records = []

    for r, (q, items, j, d) in enumerate(active):
        for k in needed_facs_by_order[r]:
            y_idx[(r, k)] = n_vars
            obj.append(float(d) * float(b[k, j]))
            bounds.append((0.0, 1.0))
            n_vars += 1

        for idx, item in enumerate(items):
            for k in available_by_item[r][idx]:
                x_idx[(r, idx, k)] = n_vars
                x_records.append((n_vars, r, idx, k, item, float(d)))
                obj.append(float(d) * float(c[k, item, j]))
                bounds.append((0.0, 1.0))
                n_vars += 1

    eq_rows = []
    eq_cols = []
    eq_data = []
    eq_b = []
    row = 0

    for r, (q, items, j, d) in enumerate(active):
        for idx in range(len(items)):
            for k in available_by_item[r][idx]:
                eq_rows.append(row)
                eq_cols.append(x_idx[(r, idx, k)])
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
            if S[k, item] > 1e-12:
                cap_row = len(ub_b)
                cap_map.append((k, item))

                for r, (q, items, j, d) in enumerate(active):
                    idx = order_item_pos[r].get(item)
                    if idx is not None:
                        var = x_idx.get((r, idx, k))
                        if var is not None:
                            ub_rows.append(cap_row)
                            ub_cols.append(var)
                            ub_data.append(float(d))

                ub_b.append(float(S[k, item]))

    for var, r, idx, k, item, d in x_records:
        cap_row = len(ub_b)
        ub_rows.append(cap_row)
        ub_cols.append(var)
        ub_data.append(1.0)
        ub_rows.append(cap_row)
        ub_cols.append(y_idx[(r, k)])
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
        return _greedy_usage_dual(active, S, c, b, K, I, shadow_cap)

    if res.status != 0 or res.x is None:
        return _greedy_usage_dual(active, S, c, b, K, I, shadow_cap)

    usage = np.zeros((K, I), dtype=np.float64)
    for var, r, idx, k, item, d in x_records:
        val = float(res.x[var])
        if val > 1e-12:
            usage[k, item] += val * d

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None:
        for idx, (k, item) in enumerate(cap_map):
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
    T = float(inst.T)
    T_int = max(1, int(inst.T))

    shadow_cap = _compute_shadow_cap(inst)

    if K <= 1 or I == 0:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": max(1, T_int - 1),
        }
        return Artifact(
            id="fluid_target_rate",
            description="Zero target rates because there is no real inventory or no items.",
            form="Artifact.data keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int.",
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
            "rate_horizon": max(1, T_int - 1),
        }
        return Artifact(
            id="fluid_target_rate",
            description="Zero target rates because no positive-demand order flows exist.",
            form="Artifact.data keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int.",
            data=data,
        )

    usage_expected, dual_expected, _ = _solve_order_flow_lp(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    # One demand scenario keeps a small amount of stochastic robustness while
    # reducing presolve runtime relative to larger scenario samples.
    n_scenarios = 1
    scenario_duals = []

    if n_scenarios > 0:
        probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
        probs = np.clip(probs, 0.0, None)
        probs_sum = probs.sum()
        if probs_sum <= 0.0:
            probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
        else:
            probs = probs / probs_sum

        rng = np.random.default_rng(20250701)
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

            _, dual_scenario, _ = _solve_order_flow_lp(
                flow_orders_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_avg = 0.5 * dual_expected + 0.5 * np.mean(
            np.stack(scenario_duals, axis=0), axis=0
        )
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
    }

    return Artifact(
        id="fluid_target_rate",
        description=(
            "Fluid target-rate policy derived from an approximate order-level fluid "
            "relaxation over expected demand plus one multinomial demand scenario. "
            "preferred_rate[k,i] is the future per-period stock target for real facility k "
            "and item i. Dispatch decodes it as "
            "penalty = shadow_cap * max(0, 1 - S[k,i]/(preferred_rate[k,i]*max(1, rate_horizon-t))). "
            "The relaxation is used only for marginal-value estimation; dispatch handles "
            "actual per-order box fees exactly. rate_horizon=T-1 gives T-t-1 remaining periods "
            "after the current order."
        ),
        form=(
            "Artifact.data keys: preferred_rate float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items; shadow_cap float32 scalar; rate_horizon int. "
            "Arrays use canonical facility/item indexing. preferred_rate[0,:] is always zero. "
            "shadow_cap uses the full fallback box fee: max(c[0,i,j] - c[k,i,j] + b[0,j], 0)."
        ),
        data=data,
    )