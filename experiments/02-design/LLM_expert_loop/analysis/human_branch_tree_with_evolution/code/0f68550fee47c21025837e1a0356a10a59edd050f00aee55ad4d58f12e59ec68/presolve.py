# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are derived from a full order-assignment LP. Column generation is used for each
# positive order type/region; the resulting capacity duals are encoded into preferred_rate.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": np.float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, future periods used to encode preferred_rate (0 if no future periods),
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
    """Tighter upper bound on the value of one unit of real inventory."""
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

    return max(float(np.max(saving)), 1e-6)


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian relaxation for environments without scipy or huge LPs."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    def greedy_assign(items, j):
        used = set()
        assign = {}

        def total_cost(a):
            total = sum(float(b[k, j]) for k in set(a.values()))
            for item, k in a.items():
                total += float(c[k, item, j])
                if k > 0:
                    total += float(lam[k, item])
            return total

        for item in items:
            best_k = 0
            best_cost = float("inf")
            for k in range(K):
                val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if k not in used:
                    val += float(b[k, j])
                if val < best_cost - 1e-12 or (
                    abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_cost = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)

        current = total_cost(assign)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1

            for item in items:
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
    for _, items, _, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    usage = np.zeros((K, I), dtype=np.float64)
    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(120):
        usage.fill(0)
        for _, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = greedy_assign(items, j)
            for item, k in assign.items():
                if k > 0:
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


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap, column_pool=None):
    """Solve a full order-assignment LP via restricted master and column generation."""
    flows = []
    for q, items, j, d in flow_orders:
        items = list(items)
        if d > 1e-12 and len(items) > 0:
            flows.append((q, items, j, float(d)))

    if not flows:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if column_pool is None:
        column_pool = {}

    if not HAS_SCIPY:
        return _fallback_dual_usage(flows, S, c, b, K, I, shadow_cap)

    n_eq = len(flows)
    cap_rows = {}
    row_idx = 0
    for k in range(1, K):
        for item in range(I):
            cap_rows[(k, item)] = row_idx
            row_idx += 1
    n_cap = row_idx

    def _actual_col_cost(assign, items, j):
        total = 0.0
        used = set(int(k) for k in assign)
        for item, k in zip(items, assign):
            total += float(c[int(k), int(item), j])
        for k in used:
            total += float(b[int(k), j])
        return total

    cols = {r_idx: [] for r_idx in range(n_eq)}
    existing = {r_idx: set() for r_idx in range(n_eq)}

    def _add_col(r_idx, assign, items, j):
        if len(assign) != len(items):
            return False
        tup = tuple(int(k) for k in assign)
        if any(k < 0 or k >= K for k in tup):
            return False
        if tup in existing[r_idx]:
            return False
        existing[r_idx].add(tup)
        cols[r_idx].append((tup, _actual_col_cost(tup, items, j)))

        q = flows[r_idx][0]
        rj = flows[r_idx][2]
        key = (q, rj)
        column_pool.setdefault(key, [])
        if tup not in column_pool[key]:
            column_pool[key].append(tup)
        return True

    for r_idx, (q, items, j, _d) in enumerate(flows):
        _add_col(r_idx, [0] * len(items), items, j)
        for k in range(1, K):
            _add_col(r_idx, [k] * len(items), items, j)

        key = (q, j)
        for seed in column_pool.get(key, []):
            if len(seed) == len(items):
                _add_col(r_idx, seed, items, j)

    def _solve_master():
        n_vars = sum(len(v) for v in cols.values())
        if n_vars == 0:
            return None

        obj = np.zeros(n_vars, dtype=np.float64)
        eq_rows = []
        eq_cols = []
        eq_data = []
        ub_rows = []
        ub_cols = []
        ub_data = []

        var_start = 0
        for r_idx, (_, items, _j, _d) in enumerate(flows):
            for col_idx, (assign, cost) in enumerate(cols[r_idx]):
                var = var_start + col_idx
                obj[var] = cost
                eq_rows.append(r_idx)
                eq_cols.append(var)
                eq_data.append(1.0)

                for pos, k in enumerate(assign):
                    if k > 0:
                        cap_row = cap_rows[(k, items[pos])]
                        ub_rows.append(cap_row)
                        ub_cols.append(var)
                        ub_data.append(1.0)
            var_start += len(cols[r_idx])

        eq_b = np.asarray([d for _, _, _, d in flows], dtype=np.float64)
        A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_eq, n_vars))
        bounds = [(0.0, None)] * n_vars

        if n_cap > 0:
            ub_b = np.asarray(
                [float(S[k, item]) for k in range(1, K) for item in range(I)],
                dtype=np.float64,
            )
            if ub_rows:
                A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_cap, n_vars))
            else:
                A_ub = csr_matrix((n_cap, n_vars))
        else:
            A_ub = None
            ub_b = None

        try:
            if n_cap > 0:
                res = linprog(
                    obj,
                    A_ub=A_ub,
                    b_ub=ub_b,
                    A_eq=A_eq,
                    b_eq=eq_b,
                    bounds=bounds,
                    method="highs",
                )
            else:
                res = linprog(
                    obj, A_eq=A_eq, b_eq=eq_b, bounds=bounds, method="highs"
                )
        except Exception:
            return None

        if res.status != 0 or res.x is None:
            return None
        return res

    def _extract_duals(res):
        pricing_lam = np.zeros((K, I), dtype=np.float64)
        dual_capped = np.zeros((K, I), dtype=np.float64)
        alpha = np.zeros(n_eq, dtype=np.float64)

        if hasattr(res, "ineqlin") and res.ineqlin is not None:
            marg = res.ineqlin.marginals
            if marg is not None:
                for (k, item), ridx in cap_rows.items():
                    if ridx < len(marg):
                        val = float(marg[ridx])
                        if np.isfinite(val):
                            lam = abs(val)
                            pricing_lam[k, item] = lam
                            dual_capped[k, item] = min(lam, shadow_cap)

        if hasattr(res, "eqlin") and res.eqlin is not None:
            marg = res.eqlin.marginals
            if marg is not None:
                for ridx in range(n_eq):
                    if ridx < len(marg):
                        val = float(marg[ridx])
                        if np.isfinite(val):
                            alpha[ridx] = val

        return pricing_lam, dual_capped, alpha

    def _price_r(flow, lam, alpha_r, tol):
        q, items, j, _d = flow
        out = []

        for mask in range(1, 1 << K):
            assign = []
            var_sum = 0.0
            used_mask = 0
            feasible = True

            for item in items:
                best_k = -1
                best_v = 1e100
                for k in range(K):
                    if mask & (1 << k):
                        v = float(c[k, item, j])
                        if k > 0:
                            v += float(lam[k, item])
                        if v < best_v - 1e-12:
                            best_v = v
                            best_k = k
                        elif abs(v - best_v) <= 1e-12 and (best_k < 0 or k < best_k):
                            best_k = k
                if best_k < 0:
                    feasible = False
                    break
                assign.append(best_k)
                var_sum += best_v
                used_mask |= 1 << best_k

            if not feasible:
                continue

            box_sum = 0.0
            for k in range(K):
                if used_mask & (1 << k):
                    box_sum += float(b[k, j])

            reduced = var_sum + box_sum - float(alpha_r)
            if reduced < -tol:
                out.append((tuple(assign), var_sum + box_sum))

        return out

    max_cg_iter = 24
    tol = 1e-8
    res = None

    for _ in range(max_cg_iter):
        res = _solve_master()
        if res is None:
            return _fallback_dual_usage(flows, S, c, b, K, I, shadow_cap)

        pricing_lam, _, alpha = _extract_duals(res)
        added_any = False

        for r_idx, flow in enumerate(flows):
            q, items, j, _d = flow
            new_assigns = _price_r(flow, pricing_lam, alpha[r_idx], tol)
            for tup, _priced in new_assigns:
                if _add_col(r_idx, tup, items, j):
                    added_any = True

        if not added_any:
            break
    else:
        res = _solve_master()
        if res is None:
            return _fallback_dual_usage(flows, S, c, b, K, I, shadow_cap)

    if res is None or res.x is None:
        return _fallback_dual_usage(flows, S, c, b, K, I, shadow_cap)

    pricing_lam, dual_capped, _alpha = _extract_duals(res)

    usage = np.zeros((K, I), dtype=np.float64)
    var_start = 0
    for r_idx, (_, items, _j, _d) in enumerate(flows):
        for col_idx, (assign, _cost) in enumerate(cols[r_idx]):
            val = float(res.x[var_start + col_idx])
            if val > 1e-12:
                for pos, k in enumerate(assign):
                    if k > 0:
                        usage[k, items[pos]] += val
        var_start += len(cols[r_idx])

    n_vars = sum(len(v) for v in cols.values())
    return usage, dual_capped, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(inst.T)
    rate_horizon = max(1, int(T) - 1)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(
        usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    dual_real = np.nan_to_num(
        dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0
    )
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / max(T, 1.0)
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
    real_rate = np.where(
        use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate
    )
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

    shadow_cap = _compute_shadow_cap(inst)

    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": 0,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description=(
                "No future periods remain after the current horizon, so real inventory "
                "has zero opportunity cost and all preferred rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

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
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": max(1, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description=(
                "Scaled shadow-price rates for real inventory. No positive demand "
                "orders exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    column_pool = {}
    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap, column_pool=column_pool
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

            _, dual_scenario, _ = _solve_flow_orders(
                flow_orders_scenario,
                S,
                c,
                b,
                K,
                I,
                shadow_cap,
                column_pool=column_pool,
            )
            scenario_duals.append(dual_scenario)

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
        "shadow_cap": np.float32(shadow_cap_stored),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item "
            "pairs. Rates are derived from full order-assignment LPs via column "
            "generation and scenario sampling."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used "
            "to decode preferred_rate into a scarcity penalty); rate_horizon (int, "
            "future periods used to encode the rate); item_ids (int32 array shape "
            "(I,)); facility_ids (int32 array shape (K,)). preferred_rate[0,:] is "
            "always zero."
        ),
        data=data,
    )