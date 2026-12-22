# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates and per-resource
# shadow caps by real facility and item. The rates are decoded by dispatch as target stock
# thresholds:
#     penalty[fid, i] = shadow_cap[r, i] * max(0, 1 - S[fid, i] / (preferred_rate[r, i] * future))
# where future = max(1, rate_horizon - t). The values come from exact assignment-pattern fluid LPs
# (and stochastic scenario LPs), which capture per-order box fees exactly. Per-resource caps avoid
# over-penalizing resources whose true marginal value is much smaller than the global maximum.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (R, I) float array, R = number of real facilities = K-1,
#                     rows correspond to facility_ids in order, columns are canonical item ids,
#   "shadow_cap": (R, I) float array, per real facility-item penalty cap,
#   "rate_horizon": int, number of future periods used to encode preferred_rate (max(1, T)),
#   "facility_ids": (R,) int32 array, real facility indices for rows of the two arrays
# }

import itertools
import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

MAX_EXACT_PATTERN_VARS = 120000


def _compute_shadow_cap_table(inst):
    """Per-real-facility-item upper bound on the value of one inventory unit."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]

    cap = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return cap

    item_in_region = np.zeros((I, J), dtype=bool)
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            if float(lam[q, j]) > 1e-12:
                for i in items:
                    item_in_region[i, j] = True

    b0 = b[0, :]
    for k in range(1, K):
        savings = c[0] - c[k] + b0[None, :]   # (I, J)
        savings = np.where(item_in_region, savings, -np.inf)
        row_cap = np.max(savings, axis=1)
        cap[k, :] = np.maximum(row_cap, 0.0)

    return cap


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve the fluid assignment-pattern LP when feasible, otherwise a compact relaxation.

    Returns (usage, dual, n_vars_used). Duals are clipped by per-resource shadow_cap.
    """
    cap_arr = np.asarray(shadow_cap, dtype=np.float64)

    active = []
    for q, items, j, d in flow_orders:
        if d > 1e-12 and len(items) > 0:
            active.append((q, list(items), j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    def _exact_pattern_lp():
        n_orders = len(active)
        pattern_cache = {}

        def get_patterns(q, items):
            if q in pattern_cache:
                return pattern_cache[q]
            allowed_lists = []
            for item in items:
                facs = [0]
                for k in range(1, K):
                    if S[k, item] > 0.0:
                        facs.append(k)
                allowed_lists.append(facs)
            patterns = list(itertools.product(*allowed_lists))
            pattern_cache[q] = patterns
            return patterns

        cap_rows = [(k, item) for k in range(1, K) for item in range(I)]
        cap_index = {pair: idx for idx, pair in enumerate(cap_rows)}

        n_vars = 0
        obj = []
        eq_rows = []
        eq_cols = []
        eq_data = []
        ub_rows = []
        ub_cols = []
        ub_data = []
        ub_b = [float(S[k, item]) for k, item in cap_rows]

        pattern_vars = [[] for _ in range(n_orders)]

        for r, (q, items, j, d) in enumerate(active):
            patterns = get_patterns(q, items)
            for pattern in patterns:
                var_idx = n_vars
                n_vars += 1
                pattern_vars[r].append((var_idx, pattern))

                used = set(pattern)
                box_cost = sum(b[k, j] for k in used)
                var_cost = sum(c[pattern[idx], item, j] for idx, item in enumerate(items))
                obj.append(d * (var_cost + box_cost))

                eq_rows.append(r)
                eq_cols.append(var_idx)
                eq_data.append(1.0)

                for idx, item in enumerate(items):
                    k = pattern[idx]
                    if k > 0:
                        ub_rows.append(cap_index[(k, item)])
                        ub_cols.append(var_idx)
                        ub_data.append(d)

        bounds = [(0.0, None)] * n_vars
        A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_orders, n_vars))
        if ub_rows:
            A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(cap_rows), n_vars))
            b_ub = np.asarray(ub_b, dtype=np.float64)
        else:
            A_ub = None
            b_ub = None

        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=np.ones(n_orders, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )

        if res.status != 0 or res.x is None:
            raise RuntimeError("exact pattern LP failed")

        usage = np.zeros((K, I), dtype=np.float64)
        for r, (q, items, j, d) in enumerate(active):
            for var_idx, pattern in pattern_vars[r]:
                z = float(res.x[var_idx])
                if z > 1e-12:
                    for idx, item in enumerate(items):
                        usage[pattern[idx], item] += z * d

        dual = np.zeros((K, I), dtype=np.float64)
        try:
            marginals = res.ineqlin.marginals
        except AttributeError:
            marginals = None

        if marginals is not None:
            for idx, (k, item) in enumerate(cap_rows):
                if idx < len(marginals):
                    m = abs(float(marginals[idx]))
                    if np.isfinite(m) and m > 0.0 and cap_arr[k, item] > 0.0:
                        dual[k, item] = min(m, float(cap_arr[k, item]))

        return usage, dual, n_vars

    def _relaxed_lp():
        if not HAS_SCIPY:
            return _fallback_greedy()

        n_vars = 0
        y_idx = {}
        x_idx = {}
        x_records = []
        x_links = []
        obj = []
        bounds = []

        for q, items, j, d in active:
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
        for q, items, j, d in active:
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
                for q, items, j, d in active:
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
            return _fallback_greedy()

        if res.status != 0 or res.x is None:
            return _fallback_greedy()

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
                if np.isfinite(m) and m > 0.0 and cap_arr[k, item] > 0.0:
                    dual[k, item] = min(m, float(cap_arr[k, item]))

        return usage, dual, n_vars

    def _fallback_greedy():
        usage = np.zeros((K, I), dtype=np.float64)

        for q, items, j, d in active:
            assign = []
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
                assign.append(best_k)
                used.add(best_k)

            for item, k in zip(items, assign):
                usage[k, item] += d

        dual = np.zeros((K, I), dtype=np.float64)
        for k in range(1, K):
            for item in range(I):
                if usage[k, item] > S[k, item] - 1e-9:
                    dual[k, item] = float(cap_arr[k, item]) * min(
                        1.0, usage[k, item] / max(S[k, item], 1e-9)
                    )

        return usage, dual, 0

    total_exact_pattern_vars = 0
    for q, items, j, d in active:
        count = 1
        for item in items:
            avail = 1 + sum(1 for k in range(1, K) if S[k, item] > 0.0)
            count *= avail
            if count > MAX_EXACT_PATTERN_VARS:
                break
        total_exact_pattern_vars += count
        if total_exact_pattern_vars > MAX_EXACT_PATTERN_VARS:
            break

    if HAS_SCIPY and total_exact_pattern_vars <= MAX_EXACT_PATTERN_VARS:
        try:
            return _exact_pattern_lp()
        except Exception:
            pass

    return _relaxed_lp()


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and marginal values into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T_float = float(max(1, int(inst.T)))
    rate_horizon = max(1, int(inst.T))

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    cap_real = np.nan_to_num(shadow_cap[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    cap_safe = np.maximum(cap_real, 1e-8)

    frac = np.clip(dual_real / cap_safe, 0.0, 0.999999)

    # base target stock is the expected total usage over the full horizon.
    base_target = usage_real

    # When a dual is positive, interpret it as an initial scarcity penalty
    # cap * frac.  Choose a target stock that yields that penalty at t=0,
    # and also never lower than the expected usage target.
    inflated_target = np.maximum(usage_real, S_real) / np.maximum(1.0 - frac, 1e-6)
    target = np.where(
        (dual_real > 1e-8) & (usage_real > 1e-12),
        inflated_target,
        base_target,
    )
    target = np.where(S_real <= 1e-9, 0.0, target)
    target = np.clip(target, 0.0, 1e12)

    preferred[1:, :] = target / T_float
    return preferred, shadow_cap, rate_horizon


def _pack_artifact(preferred, shadow_cap, K, rate_horizon):
    """Pack real-facility rows only, converting to compact float arrays if needed."""
    pref_real = preferred[1:, :].copy()
    cap_real = shadow_cap[1:, :].copy()
    facility_ids = np.arange(1, K, dtype=np.int32)

    pref_arr = pref_real.astype(np.float32)
    cap_arr = cap_real.astype(np.float32)

    est_bytes = int(pref_arr.nbytes) + int(cap_arr.nbytes) + int(facility_ids.nbytes) + 2048
    if est_bytes > 240000:
        pref_arr = np.clip(pref_real, -65504.0, 65504.0).astype(np.float16)
        cap_arr = np.clip(cap_real, 0.0, 65504.0).astype(np.float16)

    return {
        "preferred_rate": pref_arr,
        "shadow_cap": cap_arr,
        "rate_horizon": int(rate_horizon),
        "facility_ids": facility_ids,
    }


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T_int = max(1, int(inst.T))

    cap_table = _compute_shadow_cap_table(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * float(T_int)
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if K <= 1 or not flow_orders_expected:
        preferred = np.zeros((K, I), dtype=np.float64)
        data = _pack_artifact(preferred, cap_table, K, T_int)
        return Artifact(
            id="lp_shadow_rate_caps",
            description=(
                "Per-real-resource target rates and shadow caps derived from fluid LPs. "
                "No positive demand orders exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (R,I float), shadow_cap (R,I float), "
                "rate_horizon int, facility_ids (R,). R=K-1 real facilities. "
                "Columns are canonical item indices."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, cap_table
    )

    if n_vars <= 5000:
        n_scenarios = 12
    elif n_vars <= 20000:
        n_scenarios = 8
    elif n_vars <= 50000:
        n_scenarios = 4
    elif n_vars <= 100000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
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
                flow_orders_scenario, S, c, b, K, I, cap_table
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        dual_avg = 0.4 * dual_expected + 0.6 * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.minimum(np.maximum(dual_avg, 0.0), cap_table)

    preferred_rate, cap_table, rate_horizon = _compute_preferred_rate(
        inst, usage_expected, dual_avg, cap_table
    )

    data = _pack_artifact(preferred_rate, cap_table, K, rate_horizon)

    return Artifact(
        id="lp_shadow_rate_caps",
        description=(
            "Per-real-resource expected target rates and shadow caps from exact assignment-pattern "
            "fluid LPs with stochastic scenario averaging. preferred_rate[r,i] is the per-period "
            "target rate used with future=max(1, rate_horizon-t); shadow_cap[r,i] is the "
            "corresponding penalty cap."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float array R x I), shadow_cap "
            "(float array R x I), rate_horizon (int, max(1,T)), facility_ids (int32 array R). "
            "R=K-1 are real facility ids in facility_ids order; columns are canonical item ids. "
            "Float arrays are stored as float32, or float16 if needed to fit the size limit."
        ),
        data=data,
    )