# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are derived from a full order-configuration column-generation LP. This LP models
# complete order assignments, so every configuration pays exactly the per-used-facility box fee
# required by the environment. Initial columns include all-fallback and every available whole-order
# single-facility assignment. Capacity duals are priced with their raw restricted-master values
# and are clipped only after column generation, before being encoded into preferred_rate.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, T-1) periods used to encode preferred_rate,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# The dispatcher decoder currently uses future=max(0,min(rate_horizon,T-1)-t); this presolve
# uses the same rate_horizon so the encoding and decoder agree.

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
        return assign

    def total_cost(a):
        total = sum(float(b[k, j]) for k in set(a.values()))
        for item, k in a.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

    usage = np.zeros((K, I), dtype=np.float64)
    if not flow_orders:
        return usage, lam, 0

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

    return usage, lam, 0


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap, warm_columns=None):
    """Solve a full order-configuration LP by exact column generation.

    Each column is a complete assignment of an order type/location pair to
    facilities, so the box fee is charged exactly once for each used facility.
    Capacity duals are kept raw during pricing and clipped only on return.
    """
    if K <= 1:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    filtered = []
    for q, items, j, d in flow_orders:
        if d > 1e-12:
            filtered.append((int(q), [int(x) for x in items], int(j), float(d)))
    flow_orders = filtered
    n_r = len(flow_orders)

    if n_r == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if not HAS_SCIPY:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    if K > 12 or (1 << K) * n_r > 300000:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    pool = warm_columns if warm_columns is not None else []
    pool_set = set()
    for col in pool:
        pool_set.add((col["r_key"], col["assign"]))

    def _add_column(r_key, items_tuple, assign_tuple, j):
        key = (r_key, assign_tuple)
        if key in pool_set:
            return False
        cost = 0.0
        used = set()
        for item, k in zip(items_tuple, assign_tuple):
            cost += float(c[k, item, j])
            used.add(int(k))
        for k in used:
            cost += float(b[k, j])
        pool.append(
            {
                "r_key": r_key,
                "items": tuple(items_tuple),
                "assign": tuple(assign_tuple),
                "cost": cost,
            }
        )
        pool_set.add(key)
        return True

    # All-fallback assignments are always feasible and guarantee master feasibility.
    # In addition, initialize every whole-order single-facility assignment for which
    # the real facility has stock for every item of the order. This makes the initial
    # restricted master much stronger than starting from fallback-only.
    for q, items, j, d in flow_orders:
        r_key = (int(q), int(j), tuple(items))
        items_tuple = tuple(items)
        _add_column(r_key, items_tuple, tuple([0] * len(items)), j)

        for k in range(1, K):
            if all(float(S[k, item]) > 1e-12 for item in items):
                assign_k = tuple([int(k)] * len(items))
                _add_column(r_key, items_tuple, assign_k, j)

    r_idx_by_key = {}
    for idx, (q, items, j, d) in enumerate(flow_orders):
        r_idx_by_key[(int(q), int(j), tuple(items))] = idx

    n_cap = (K - 1) * I

    def _solve_master():
        active_cols = [col for col in pool if col["r_key"] in r_idx_by_key]
        ncols = len(active_cols)
        if ncols == 0:
            return None

        col_r = np.empty(ncols, dtype=np.int32)
        obj = np.empty(ncols, dtype=np.float64)
        for ci, col in enumerate(active_cols):
            col_r[ci] = r_idx_by_key[col["r_key"]]
            obj[ci] = col["cost"]

        A_eq = csr_matrix(
            (np.ones(ncols, dtype=np.float64), (col_r, np.arange(ncols))),
            shape=(n_r, ncols),
        )
        b_eq = np.array([d for (_, _, _, d) in flow_orders], dtype=np.float64)

        ub_rows = []
        ub_cols = []
        ub_data = []
        for ci, col in enumerate(active_cols):
            for item_id, k in zip(col["items"], col["assign"]):
                if k > 0:
                    ub_rows.append((int(k) - 1) * I + int(item_id))
                    ub_cols.append(ci)
                    ub_data.append(1.0)

        A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_cap, ncols))
        b_ub = np.asarray(S[1:, :], dtype=np.float64).flatten()
        bounds = [(0.0, None)] * ncols

        try:
            res = linprog(
                obj,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
        except Exception:
            return None

        if res.status != 0 or res.x is None:
            return None

        x = np.asarray(res.x, dtype=np.float64)
        alpha = np.zeros(n_r, dtype=np.float64)
        try:
            eq_marg = res.eqlin.marginals
            if eq_marg is not None:
                for i, val in enumerate(eq_marg):
                    v = float(val)
                    if np.isfinite(v):
                        alpha[i] = v
        except Exception:
            pass

        # Raw capacity shadow prices are used for pricing. They are clipped only
        # after column generation has finished for the caller's encoding step.
        lam = np.zeros((K, I), dtype=np.float64)
        try:
            ineq_marg = res.ineqlin.marginals
            if ineq_marg is not None:
                for k in range(1, K):
                    for i in range(I):
                        idx = (k - 1) * I + int(i)
                        if idx < len(ineq_marg):
                            v = abs(float(ineq_marg[idx]))
                            if np.isfinite(v):
                                lam[k, i] = v
        except Exception:
            pass

        usage = np.zeros((K, I), dtype=np.float64)
        for ci, col in enumerate(active_cols):
            z = x[ci]
            if z > 1e-12:
                for item_id, k in zip(col["items"], col["assign"]):
                    usage[k, item_id] += z

        return usage, lam, alpha

    max_iter = 30
    for _ in range(max_iter):
        solved = _solve_master()
        if solved is None:
            return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

        usage_current, lam_current, alpha = solved
        max_alpha = float(np.max(np.abs(alpha))) if n_r else 1.0
        tol = 1e-7 * max(1.0, max_alpha)

        new_added = 0
        for r_idx, (q, items, j, d) in enumerate(flow_orders):
            r_key = (int(q), int(j), tuple(items))
            alpha_r = alpha[r_idx]
            candidates = []

            # Exact pricing for small facility counts: enumerate all nonempty
            # subsets of facilities. Each item chooses the cheapest allowed
            # facility under c + raw capacity dual. Used facilities pay box fees.
            for mask in range(1, 1 << K):
                assign = []
                variable = 0.0
                used = set()
                feasible = True

                for item in items:
                    best_k = None
                    best_v = 1e100
                    for k in range(K):
                        if not (mask & (1 << k)):
                            continue
                        if k > 0 and S[k, item] <= 1e-12:
                            continue
                        val = float(c[k, item, j]) + (
                            float(lam_current[k, item]) if k > 0 else 0.0
                        )
                        if val < best_v - 1e-10 or (
                            abs(val - best_v) <= 1e-10
                            and best_k is not None
                            and k < best_k
                        ):
                            best_k = k
                            best_v = val
                    if best_k is None:
                        feasible = False
                        break
                    assign.append(best_k)
                    variable += best_v
                    used.add(best_k)

                if not feasible:
                    continue

                box = sum(float(b[k, j]) for k in used)
                reduced = variable + box - alpha_r

                if reduced < -tol:
                    cost = 0.0
                    for item, k in zip(items, assign):
                        cost += float(c[k, item, j])
                    for k in used:
                        cost += float(b[k, j])

                    key = (r_key, tuple(assign))
                    if key not in pool_set:
                        candidates.append((key, tuple(assign), cost))

            for key, assign_tuple, cost in candidates:
                if key not in pool_set:
                    pool.append(
                        {
                            "r_key": r_key,
                            "items": tuple(items),
                            "assign": assign_tuple,
                            "cost": cost,
                        }
                    )
                    pool_set.add(key)
                    new_added += 1

        if new_added == 0:
            lam_clipped = np.clip(lam_current, 0.0, shadow_cap)
            return usage_current, lam_clipped, len(pool)

    solved = _solve_master()
    if solved is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    usage_current, lam_current, _ = solved
    lam_clipped = np.clip(lam_current, 0.0, shadow_cap)
    return usage_current, lam_clipped, len(pool)


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T_int = int(inst.T)
    T = float(inst.T)

    # Dispatch currently decodes future=max(0,min(rate_horizon,T-1)-t).
    # Use max(1,T-1) so the encoded horizon matches the decoder exactly.
    rate_horizon = max(1, T_int - 1)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / max(T, 1.0)
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / max(H, 1.0)

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    # Avoid zero preferred rates for real pairs. A zero rate would be decoded by
    # the existing dispatcher as maximal scarcity, which is not the intended
    # semantics for zero future target usage. A tiny positive floor gives near-zero
    # penalty for any positive available inventory.
    floor = 1e-6 / max(H, 1.0)
    real_rate = np.maximum(real_rate, floor)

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

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        preferred_zero = np.zeros((K, I), dtype=np.float32)
        if K > 1:
            preferred_zero[1:, :] = np.float32(1e-6 / max(1.0, T))
        data = {
            "preferred_rate": preferred_zero,
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": max(1, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="full_order_cg_shadow_rate",
            description=(
                "Capacity-aware expected per-period target rates for real facility-item pairs. "
                "No positive expected demand exists, so real rates are set to a tiny positive floor."
            ),
            form=(
                "Keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int=max(1,T-1), item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    warm_columns = []
    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap, warm_columns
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

    probs = np.concatenate(
        ([float(inst.lam0)], np.asarray(inst.lam, dtype=np.float64).ravel())
    )
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20250701)
    scenario_duals = []
    scenario_usages = []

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
                continue

            usage_scenario, dual_scenario, _ = _solve_flow_orders(
                flow_orders_scenario, S, c, b, K, I, shadow_cap, warm_columns
            )
            scenario_usages.append(usage_scenario)
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        dual_avg = 0.5 * dual_expected + 0.5 * dual_scenario_avg

        usage_scenario_avg = np.mean(np.stack(scenario_usages, axis=0), axis=0)
        usage_avg = 0.5 * usage_expected + 0.5 * usage_scenario_avg
    else:
        dual_avg = dual_expected
        usage_avg = usage_expected

    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    preferred_rate, shadow_cap_stored, rate_horizon = _compute_preferred_rate(
        inst, usage_avg, dual_avg, shadow_cap
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": np.float32(shadow_cap_stored),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="full_order_cg_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from shadow prices of a full order-configuration column-generation LP, "
            "which models complete order assignments and therefore charges per-used-facility box fees "
            "exactly. Initial columns include fallback plus available whole-order single-facility "
            "assignments. Scenario and expected usage/duals are blended to stabilise the target-rate "
            "signal. rate_horizon matches the dispatcher's future-period decoder."
        ),
        form=(
            "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
            "rate_horizon int=max(1,T-1), item_ids (I,), facility_ids (K,). "
            "preferred_rate[0,:] is always zero. Real preferred rates are at least a tiny positive floor."
        ),
        data=data,
    )