# PRESOLVE_PURPOSE: Provide future-horizon base-stock rates for real inventory.
# Each rate is derived from future-horizon stochastic LP duals, so dispatch can
# decode a stock-level-aware scarcity penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods = max(0, T - t - 1). This makes the marginal value of
# inventory sensitive both to remaining time and to whether current stock is
# below the rate-implied reservation target.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, inst.T - 1) future periods used to encode rate,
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
    """A robust per-unit cap for future scarcity penalties."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _fallback_dual(flow_orders, S, c, b, K, I, shadow_cap):
    """Iterative Lagrangian dual fallback when scipy/LP is unavailable or too large."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return lam

    lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, 0.0)
    final_usage = np.zeros((K, I), dtype=np.float64)

    for it in range(80):
        usage = np.zeros((K, I), dtype=np.float64)

        for q, items, j, d in flow_orders:
            if d <= 1e-12 or not items:
                continue

            # Greedy assignment with current lam penalties.
            assign = {}
            used = set()
            for item in items:
                best_k = 0
                best_val = float("inf")
                for k in range(K):
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                    if k not in used:
                        val += float(b[k, j])
                    if val < best_val - 1e-12:
                        best_val = val
                        best_k = k
                assign[item] = best_k
                used.add(best_k)

            def total_cost(a):
                total = sum(float(b[k, j]) for k in set(a.values()))
                for itm, k in a.items():
                    total += float(c[k, itm, j])
                    if k > 0:
                        total += float(lam[k, itm])
                return total

            cur_cost = total_cost(assign)
            improved = True
            passes = 0
            while improved and passes < 5:
                improved = False
                passes += 1

                for itm in items:
                    old = assign[itm]
                    for k in range(K):
                        if k == old:
                            continue
                        trial = assign.copy()
                        trial[itm] = k
                        tc = total_cost(trial)
                        if tc < cur_cost - 1e-12:
                            assign = trial
                            cur_cost = tc
                            improved = True
                            break
                    if improved:
                        break

                if improved:
                    continue

                for old_k in list(set(assign.values())):
                    old_items = [itm for itm, kk in assign.items() if kk == old_k]
                    if not old_items:
                        continue
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        trial = assign.copy()
                        for itm in old_items:
                            trial[itm] = new_k
                        tc = total_cost(trial)
                        if tc < cur_cost - 1e-12:
                            assign = trial
                            cur_cost = tc
                            improved = True
                            break
                    if improved:
                        break

            for itm, k in assign.items():
                usage[k, itm] += d

        final_usage = usage

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.5 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, shadow_cap)
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    slack = S[1:, :] - final_usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return lam


def _solve_lp_dual(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a compact fixed-charge assignment LP and return capacity duals."""
    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_dual(flow_orders, S, c, b, K, I, shadow_cap)

    n_vars = 0
    y_idx = {}
    x_idx = {}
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
    cap_rows = []

    # Capacity constraints: sum_qj d * x_{q,j,item,k} <= S[k,item]
    for k in range(1, K):
        for item in range(I):
            cap_idx = len(ub_b)
            cap_rows.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(cap_idx)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)

            ub_b.append(float(S[k, item]))

    # y >= x linkage as x - y <= 0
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
        return _fallback_dual(flow_orders, S, c, b, K, I, shadow_cap)

    if res.status != 0 or res.x is None:
        return _fallback_dual(flow_orders, S, c, b, K, I, shadow_cap)

    dual = np.zeros((K, I), dtype=np.float64)

    try:
        marginals = res.ineqlin.marginals
    except AttributeError:
        marginals = None

    if marginals is not None and len(marginals) >= len(cap_rows):
        for cap_idx, (k, item) in enumerate(cap_rows):
            m = abs(float(marginals[cap_idx]))
            if np.isfinite(m) and m > 0:
                dual[k, item] = min(m, shadow_cap)

    return dual


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T_int = int(inst.T)

    H0 = max(0, T_int - 1)
    rate_horizon = max(1, H0)
    shadow_cap = _compute_shadow_cap(inst)

    preferred_rate = np.zeros((K, I), dtype=np.float64)

    if H0 <= 0:
        data = {
            "preferred_rate": preferred_rate.astype(np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_base_stock_rate",
            description="Future-horizon base-stock rates. No future periods exist, so all rates are zero.",
            form="Keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    flow_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * H0
            if d > 1e-12:
                flow_expected.append((q, list(items), j, d))

    if not flow_expected:
        # Nothing to distinguish per item/facility; still provide a non-zero
        # depletion baseline so the artifact remains informative and usable.
        preferred_rate[1:, :] = S[1:, :] / float(H0)
        preferred_rate[1:, :] = np.where(S[1:, :] <= 1e-12, 0.0, preferred_rate[1:, :])
        data = {
            "preferred_rate": np.clip(preferred_rate, 0.0, 1e9).astype(np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_base_stock_rate",
            description="Future-horizon base-stock rates inferred from initial stock and horizon only.",
            form="Keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    dual_expected = _solve_lp_dual(flow_expected, S, c, b, K, I, shadow_cap)

    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_expected)

    if n_vars_est <= 4000:
        n_scenarios = 12
    elif n_vars_est <= 12000:
        n_scenarios = 8
    elif n_vars_est <= 35000:
        n_scenarios = 5
    elif n_vars_est <= 80000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], np.asarray(inst.lam, dtype=np.float64).ravel()))
    probs = np.clip(probs, 0.0, None)
    prob_sum = probs.sum()
    if prob_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / prob_sum

    rng = np.random.default_rng(20250701)
    scenario_duals = []

    for _ in range(n_scenarios):
        counts = rng.multinomial(H0, probs)
        flow_scenario = []

        for q, items in enumerate(inst.order_types):
            if not items:
                continue
            for j in range(J):
                cnt = counts[1 + q * J + j]
                if cnt > 0:
                    flow_scenario.append((q, list(items), j, float(cnt)))

        if not flow_scenario:
            continue

        dual_scenario = _solve_lp_dual(flow_scenario, S, c, b, K, I, shadow_cap)
        scenario_duals.append(dual_scenario)

    if scenario_duals:
        scenario_mean = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        n_scen = len(scenario_duals)
        if n_scen >= 6:
            dual_final = 0.15 * dual_expected + 0.85 * scenario_mean
        elif n_scen >= 2:
            dual_final = 0.30 * dual_expected + 0.70 * scenario_mean
        else:
            dual_final = 0.50 * dual_expected + 0.50 * scenario_mean
    else:
        dual_final = dual_expected

    dual_final = np.nan_to_num(dual_final, nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_final = np.clip(dual_final, 0.0, shadow_cap)

    # Convert future duals into base-stock rates.
    S_real = S[1:, :]
    dual_real = dual_final[1:, :]

    baseline = S_real / float(H0)
    frac = dual_real / shadow_cap
    scarcity = S_real / np.maximum(1.0 - frac, 1e-6) / float(H0)

    real_rate = np.where(dual_real > 1e-8, scarcity, baseline)
    real_rate = np.where(S_real <= 1e-12, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred_rate[1:, :] = real_rate

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="future_base_stock_rate",
        description=(
            "Future-horizon base-stock rates for real facility-item inventory. "
            "Rates are encoded from stochastic future LP capacity duals and dispatch can decode "
            "a stock-level-aware scarcity penalty via shadow_cap * max(0, 1 - S / (rate * future_periods))."
        ),
        form=(
            "Artifact.data keys: preferred_rate float32 array shape (K,I); shadow_cap float32; "
            "rate_horizon int max(1,T-1); item_ids int32 array shape (I,); facility_ids int32 array shape (K,)."
        ),
        data=data,
    )