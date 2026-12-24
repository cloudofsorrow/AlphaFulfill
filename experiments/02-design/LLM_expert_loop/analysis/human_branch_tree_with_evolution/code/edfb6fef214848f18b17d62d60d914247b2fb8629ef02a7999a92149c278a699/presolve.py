# PRESOLVE_PURPOSE: Provide capacity-aware per-period target rates for real facility-item pairs,
# derived from an exact complete-order-assignment column-generation LP over sampled demand scenarios
# plus the expected-demand LP as a stabilizer. Each pair also carries a per-pair capacity value cap
# so the dispatcher can decode the target rate into a well-scaled scarcity penalty.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items.
#                    Represents the target use rate per future period for each real facility-item pair.
#   "capacity_value_cap": (K, I) float32 array. Maximum per-unit value of real capacity used to
#                    decode preferred_rate into a scarcity penalty. Facility 0 rows are zero.
#   "rate_horizon": int, max(1, T), the number of future periods used to encode preferred_rate.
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
    """Upper bound on the value of one unit of real inventory, used in LP clipping."""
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


def _compute_local_caps(inst):
    """Per-facility-item upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I = c.shape[0], c.shape[1]

    caps = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return caps

    c0 = c[0, :, :]
    b0 = b[0, :]

    for k in range(1, K):
        saving = np.maximum(0.0, c0 - c[k, :, :] + b0[None, :])
        caps[k, :] = saving.max(axis=1)

    return caps


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian relaxation for environments without scipy or for huge LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    def greedy_assign(items, j):
        used = set()
        assign = {}
        for idx, item in enumerate(items):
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

        def total_cost(a):
            total = sum(float(b[k, j]) for k in set(a.values()))
            for item, k in a.items():
                total += float(c[k, item, j])
                if k > 0:
                    total += float(lam[k, item])
            return total

        current = total_cost(assign)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1

            for idx, item in enumerate(items):
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    new_assign = assign.copy()
                    new_assign[item] = k
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            used_facs = set(assign.values())
            for old_k in used_facs:
                old_items = [it for it, k in assign.items() if k == old_k]
                if not old_items:
                    continue
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    new_assign = assign.copy()
                    for it in old_items:
                        new_assign[it] = new_k
                    cost = total_cost(new_assign)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break
        return assign

    n_vars_est = 0
    for q, items, j, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(160):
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


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap, warm_columns=None):
    """Solve an exact full-order-assignment LP by column generation.

    Returns usage, dual, n_vars, column_map. Duals are clipped to shadow_cap.
    """
    flow = [(q, list(items), j, float(d)) for q, items, j, d in flow_orders if d > 1e-12]
    if not flow:
        usage, lam, n_vars = _fallback_dual_usage([], S, c, b, K, I, shadow_cap)
        return usage, lam, n_vars, {}

    if (not HAS_SCIPY) or K <= 1 or K > 13:
        usage, lam, n_vars = _fallback_dual_usage(flow, S, c, b, K, I, shadow_cap)
        return usage, lam, n_vars, {}

    R = len(flow)
    col_assign = [[] for _ in range(R)]
    col_cost = [[] for _ in range(R)]
    col_set = [set() for _ in range(R)]
    col_map = {}

    def add_col(r, assign_tuple):
        if assign_tuple in col_set[r]:
            return
        items = flow[r][1]
        j = flow[r][2]
        used = set(assign_tuple)
        cost = 0.0
        for p, item in enumerate(items):
            cost += c[assign_tuple[p], item, j]
        for k in used:
            cost += b[k, j]
        col_set[r].add(assign_tuple)
        col_assign[r].append(assign_tuple)
        col_cost[r].append(cost)

    for r, (q, items, j, d) in enumerate(flow):
        if warm_columns:
            for tup in warm_columns.get((q, j), []):
                if len(tup) == len(items):
                    add_col(r, tuple(tup))

        add_col(r, tuple([0] * len(items)))
        for k in range(1, K):
            add_col(r, tuple([k] * len(items)))

    cap_rows = [(k, i) for k in range(1, K) for i in range(I)]
    cap_row_to_idx = {ri: idx for idx, ri in enumerate(cap_rows)}

    max_iter = 30
    max_add_per_order = 8
    res = None

    for it in range(max_iter + 1):
        n_vars = sum(len(col_assign[r]) for r in range(R))

        obj = []
        eq_rows = []
        eq_cols = []
        eq_data = []
        cap_rows_sp = []
        cap_cols = []
        cap_data = []

        var_idx = 0
        for r, (q, items, j, d) in enumerate(flow):
            for a in range(len(col_assign[r])):
                obj.append(col_cost[r][a])
                eq_rows.append(r)
                eq_cols.append(var_idx)
                eq_data.append(1.0)
                var_idx += 1

        var_idx = 0
        for r, (q, items, j, d) in enumerate(flow):
            for a_idx, assign_tuple in enumerate(col_assign[r]):
                for p, item in enumerate(items):
                    k = assign_tuple[p]
                    if k == 0:
                        continue
                    cap_idx = cap_row_to_idx.get((k, item))
                    if cap_idx is None:
                        continue
                    cap_rows_sp.append(cap_idx)
                    cap_cols.append(var_idx)
                    cap_data.append(1.0)
                var_idx += 1

        A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(R, n_vars))
        A_ub = csr_matrix((cap_data, (cap_rows_sp, cap_cols)), shape=(len(cap_rows), n_vars))
        b_eq = np.asarray([d for (q, items, j, d) in flow], dtype=np.float64)
        b_ub = np.asarray([float(S[k, item]) for k, item in cap_rows], dtype=np.float64)

        try:
            res = linprog(
                np.asarray(obj, dtype=np.float64),
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=[(0, None)] * n_vars,
                method="highs",
            )
        except Exception:
            usage, lam, n_vars_fb = _fallback_dual_usage(flow, S, c, b, K, I, shadow_cap)
            return usage, lam, n_vars_fb, {}

        if res.status != 0 or res.x is None:
            usage, lam, n_vars_fb = _fallback_dual_usage(flow, S, c, b, K, I, shadow_cap)
            return usage, lam, n_vars_fb, {}

        if it >= max_iter:
            break

        lam = np.zeros((K, I), dtype=np.float64)
        try:
            cap_marg = res.ineqlin.marginals
            if cap_marg is not None and len(cap_marg) >= len(cap_rows):
                for idx, (k, item) in enumerate(cap_rows):
                    raw = float(cap_marg[idx])
                    if np.isfinite(raw):
                        lam[k, item] = max(0.0, -raw)
        except Exception:
            pass

        alpha = np.zeros(R, dtype=np.float64)
        try:
            eq_marg = res.eqlin.marginals
            if eq_marg is not None and len(eq_marg) >= R:
                for r in range(R):
                    raw = float(eq_marg[r])
                    if np.isfinite(raw):
                        alpha[r] = raw
        except Exception:
            pass

        new_col_count = 0
        for r, (q, items, j, d) in enumerate(flow):
            m = len(items)
            V = np.zeros((m, K), dtype=np.float64)
            for p, item in enumerate(items):
                V[p, 0] = c[0, item, j]
                for k in range(1, K):
                    V[p, k] = c[k, item, j] + lam[k, item]

            candidates = []
            seen = set()

            for mask in range(1, 1 << K):
                allowed = [k for k in range(K) if mask & (1 << k)]
                if not allowed:
                    continue

                assign = []
                total_var = 0.0

                for p in range(m):
                    best_k = allowed[0]
                    best_v = V[p, best_k]
                    for k in allowed[1:]:
                        v = V[p, k]
                        if v < best_v - 1e-12 or (
                            v <= best_v + 1e-12 and best_k == 0 and k > 0
                        ):
                            best_k = k
                            best_v = v
                    assign.append(best_k)
                    total_var += best_v

                used = set(assign)
                total = total_var + sum(b[k, j] for k in used)
                rc = total - alpha[r]
                tup = tuple(assign)

                if rc < -1e-8 and tup not in col_set[r] and tup not in seen:
                    candidates.append((rc, tup))
                    seen.add(tup)

            if candidates:
                candidates.sort(key=lambda x: x[0])
                for rc, tup in candidates[:max_add_per_order]:
                    if tup not in col_set[r]:
                        add_col(r, tup)
                        new_col_count += 1

        if new_col_count == 0:
            break

    x = res.x
    usage = np.zeros((K, I), dtype=np.float64)
    var_idx = 0
    for r, (q, items, j, d) in enumerate(flow):
        for a_idx, assign_tuple in enumerate(col_assign[r]):
            val = float(x[var_idx])
            if val > 1e-12:
                for p, item in enumerate(items):
                    usage[assign_tuple[p], item] += val
            var_idx += 1

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        cap_marg = res.ineqlin.marginals
        if cap_marg is not None and len(cap_marg) >= len(cap_rows):
            for idx, (k, item) in enumerate(cap_rows):
                raw = float(cap_marg[idx])
                if np.isfinite(raw):
                    dual[k, item] = min(max(0.0, -raw), shadow_cap)
    except Exception:
        pass

    for r, (q, items, j, d) in enumerate(flow):
        col_map[(q, j)] = [tuple(a) for a in col_assign[r]]

    return usage, dual, sum(len(col_assign[r]) for r in range(R)), col_map


def _compute_preferred_rate(inst, usage_expected, dual_avg, local_caps):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(inst.T)
    rate_horizon = max(1, int(T))
    H = max(1.0, T)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=0.0, neginf=0.0)

    cap_raw = np.asarray(local_caps[1:, :], dtype=np.float64)
    cap_real = np.maximum(cap_raw, 1e-8)

    dual_real = np.where(cap_raw > 1e-8, np.clip(dual_real, 0.0, cap_real), 0.0)

    base_rate = usage_real / H

    frac = np.clip(dual_real / cap_real, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9) & (cap_raw > 1e-8)
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred, rate_horizon


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    shadow_cap = _compute_shadow_cap(inst)
    local_caps = _compute_local_caps(inst)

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
            "capacity_value_cap": local_caps.astype(np.float32),
            "rate_horizon": max(1, T_int),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_scarcity_rate",
            description="Scaled scarcity rates for real inventory. No positive demand orders exist, so rates are zero.",
            form="Top-level keys: preferred_rate (K,I float32), capacity_value_cap (K,I float32), rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    usage_expected, dual_expected, n_vars, col_map = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap, warm_columns=None
    )

    if n_vars <= 5000:
        n_scenarios = 12
    elif n_vars <= 15000:
        n_scenarios = 10
    elif n_vars <= 40000:
        n_scenarios = 6
    elif n_vars <= 90000:
        n_scenarios = 3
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
                scenario_duals.append(np.zeros((K, I), dtype=np.float64))
                scenario_usages.append(np.zeros((K, I), dtype=np.float64))
                continue

            usage_scenario, dual_scenario, _, _ = _solve_flow_orders(
                flow_orders_scenario, S, c, b, K, I, shadow_cap, warm_columns=col_map
            )
            scenario_duals.append(dual_scenario)
            scenario_usages.append(usage_scenario)

    scenario_weight = min(0.8, n_scenarios / (n_scenarios + 1.0))

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        usage_scenario_avg = np.mean(np.stack(scenario_usages, axis=0), axis=0)
        dual_avg = (1.0 - scenario_weight) * dual_expected + scenario_weight * dual_scenario_avg
        usage_avg = (1.0 - scenario_weight) * usage_expected + scenario_weight * usage_scenario_avg
    else:
        dual_avg = dual_expected
        usage_avg = usage_expected

    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    preferred_rate, rate_horizon = _compute_preferred_rate(
        inst, usage_avg, dual_avg, local_caps
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "capacity_value_cap": local_caps.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_scarcity_rate",
        description=(
            "Capacity-aware per-period target rates for real facility-item pairs, generated from "
            "a column-generation LP over complete order assignments and sampled demand scenarios. "
            "The per-pair capacity_value_cap decodes each target rate into a well-scaled penalty."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items); capacity_value_cap (float32 array shape (K,I), maximum per-unit value "
            "of real inventory); rate_horizon (int, max(1, T)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] and capacity_value_cap[0,:] are zero."
        ),
        data=data,
    )