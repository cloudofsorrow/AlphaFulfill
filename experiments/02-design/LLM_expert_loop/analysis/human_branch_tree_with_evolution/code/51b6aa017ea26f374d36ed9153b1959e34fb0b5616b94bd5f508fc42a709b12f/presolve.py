# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are derived from multiple scenario LP relaxations of the stochastic order stream.
# Shadow prices of real inventory are averaged across scenarios and then encoded into
# preferred_rate using the same shadow_cap that the dispatch decoder will use.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, T-1),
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
    """A demand-weighted upper bound on the marginal value of one real unit.

    This is deliberately a safe upper bound, but it is restricted to items and
    regions that actually have positive expected demand.  It is only used as a
    ceiling; the final stored shadow_cap is calibrated from observed LP duals.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T = float(inst.T)

    max_cap = 1e-6
    if K <= 1:
        return max_cap

    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            expected_orders = lam[q, j] * T
            if expected_orders < 0.05:
                continue
            b0 = float(b[0, j])
            for i in items:
                c0 = float(c[0, i, j])
                for k in range(1, K):
                    # If one future unit of this item shifts from fallback to real k
                    # and k is already used by the order, the saving is at most
                    # c[0] - c[k] + b[0].  If k is not already used, the saving is
                    # smaller by b[k], so this remains a valid upper bound.
                    adv = c0 - float(c[k, i, j]) + b0
                    if adv > max_cap:
                        max_cap = adv

    return max(max_cap, 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Lagrangian fallback when scipy is missing or the LP is too large."""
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
        return assign

    def total_cost(a):
        total = sum(float(b[k, j]) for k in set(a.values()))
        for item, k in a.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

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
    """Solve a fluid LP for one demand scenario and return usage and duals."""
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


def _compute_preferred_rate(inst, usage_base, dual_avg, shadow_cap):
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(inst.T)
    rate_horizon = max(1, int(T) - 1)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_base[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / max(T, 1.0)

    # Encode each positive dual so that, at the current stock, the dispatch
    # decoder exactly returns the corresponding scarcity penalty.
    frac = np.clip(dual_real / max(shadow_cap, 1e-12), 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-12) & (S_real > 1e-9)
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
    T = float(inst.T)
    T_int = int(inst.T)

    provisional_cap = _compute_shadow_cap(inst)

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
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(provisional_cap)),
            "rate_horizon": max(1, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description="No positive demand orders exist, so all target rates are zero.",
            form="Top-level keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, provisional_cap
    )

    # More scenarios for smaller LPs, where solving is cheap.  Scenario LP duals
    # are a better estimate of the expected marginal value than the dual of the
    # expected-demand LP alone.
    if n_vars <= 3000:
        n_scenarios = 30
    elif n_vars <= 10000:
        n_scenarios = 12
    elif n_vars <= 30000:
        n_scenarios = 6
    elif n_vars <= 80000:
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
    scenario_usages = []

    for _ in range(n_scenarios):
        counts = rng.multinomial(T_int, probs)
        flow_orders_scenario = []

        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                cnt = counts[1 + q * J + j]
                if cnt > 0:
                    flow_orders_scenario.append((q, list(items), j, float(cnt)))

        if not flow_orders_scenario:
            continue

        usage_scenario, dual_scenario, _ = _solve_flow_orders(
            flow_orders_scenario, S, c, b, K, I, provisional_cap
        )
        scenario_duals.append(dual_scenario)
        scenario_usages.append(usage_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        usage_base = np.mean(np.stack([usage_expected] + scenario_usages, axis=0), axis=0)
        dual_avg = 0.2 * dual_expected + 0.8 * dual_scenario_avg

        all_dual_max = max(
            float(np.max(dual_expected)),
            float(np.max(dual_scenario_avg)),
            float(np.max(dual_avg)),
        )
        for d in scenario_duals:
            all_dual_max = max(all_dual_max, float(np.max(d)))
    else:
        usage_base = usage_expected
        dual_avg = dual_expected
        all_dual_max = float(np.max(dual_expected)) if dual_expected.size else 0.0

    # Use observed duals to set the global cap.  This avoids inflating penalties
    # for low-scarcity items because of an irrelevant item with a huge fallback
    # cost and no demand.
    global_cap = max(1e-6, min(provisional_cap, float(all_dual_max) * 1.5))

    preferred_rate, stored_cap, rate_horizon = _compute_preferred_rate(
        inst, usage_base, dual_avg, global_cap
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(stored_cap)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from averaged scenario LP shadow prices, using a shadow_cap "
            "calibrated from the same shadow prices rather than raw worst-case cost gaps."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to decode "
            "preferred_rate into a scarcity penalty); rate_horizon (int, max(1, T-1) periods used "
            "to encode the rate); item_ids (int32 array shape (I,)); facility_ids (int32 array "
            "shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )