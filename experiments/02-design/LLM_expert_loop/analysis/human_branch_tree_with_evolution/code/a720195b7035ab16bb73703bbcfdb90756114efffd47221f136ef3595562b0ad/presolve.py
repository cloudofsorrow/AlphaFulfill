# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item,
# calibrated for the future horizon after the current arrival. The future horizon is
# T_future = max(1, T - 1). Route rates are decoded by dispatch as target stock thresholds:
#   penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future)),
# where future = max(1, rate_horizon - t).
# Rates come from an exact assignment-pattern fluid LP where each order type/region has one
# variable per feasible item-to-facility pattern. The LP captures per-order box fees exactly.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities and I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, the number of future periods used to encode preferred_rate
#                    (set to max(1, T - 1); dispatch uses future = max(1, rate_horizon - t)),
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }

import itertools
import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

MAX_EXACT_PATTERN_VARS = 80000


def _compute_shadow_cap(inst):
    """Tighter upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    # Largest per-unit saving versus fallback, ignoring real-facility box fees
    # because merely owning stock at an expensive-real-box facility is not valuable.
    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]

    var_gap = np.maximum(0.0, c0 - cr)                # (K-1, I, J)
    box_avoid = np.maximum(0.0, b0)                  # (J,)
    saving = var_gap + box_avoid[None, None, :]
    cap = float(np.max(saving))

    return max(cap, 1e-6)


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a fluid exact-pattern LP when feasible, otherwise the item-level relaxation.

    Returns (usage, dual, n_vars_used).
    """
    active = []
    for q, items, j, d in flow_orders:
        if d > 1e-12 and len(items) > 0:
            active.append((q, list(items), j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    # If scipy is missing or the exact LP is too large, use the relaxation fallback.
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
                    if np.isfinite(m) and m > 0.0:
                        dual[k, item] = min(m, shadow_cap)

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
                if np.isfinite(m) and m > 0.0:
                    dual[k, item] = min(m, shadow_cap)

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
                    dual[k, item] = shadow_cap * min(1.0, usage[k, item] / max(S[k, item], 1e-9))

        return usage, dual, 0

    # Estimate the exact-pattern variable count after pruning zero-stock real assignments.
    total_exact_pattern_vars = 0
    for q, items, j, d in active:
        count = 1
        for item in items:
            avail = 1 + sum(1 for k in range(1, K) if S[k, item] > 0.0)
            count *= avail
        total_exact_pattern_vars += count

    if HAS_SCIPY and total_exact_pattern_vars <= MAX_EXACT_PATTERN_VARS:
        try:
            return _exact_pattern_lp()
        except Exception:
            pass

    return _relaxed_lp()


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap, horizon):
    """Convert expected usage and capacity duals into per-period target rates.

    `horizon` is the future-horizon length used to encode the rate.  Dispatch
    will decode the same horizon length by using `future = max(1, rate_horizon - t)`.
    """
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T = float(max(1, int(horizon)))
    rate_horizon = max(1, int(horizon))
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / T
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)

    # When a dual is positive, the target remaining usage is expanded to
    # expected_remaining / (1 - frac), so the preferred per-period rate is
    # base_rate / (1 - frac).
    scarcity_rate = np.where(
        (dual_real > 1e-8) & (base_rate <= 1e-12),
        1e-8 / np.maximum(1.0 - frac, 1e-6),
        base_rate / np.maximum(1.0 - frac, 1e-6),
    )

    real_rate = np.where(dual_real > 1e-8, scarcity_rate, base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)

    # Each future period can generate at most one unit of demand for a given item,
    # so a meaningful per-period target rate never exceeds 1.0.
    real_rate = np.clip(real_rate, 0.0, 1.0)

    preferred[1:, :] = real_rate
    return preferred, shadow_cap, rate_horizon


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]

    T_total = int(inst.T)
    # Future periods after the current arrival are T_total - 1.  For T_total <= 1
    # there is no future and the artifact is intentionally all zeros.
    T_future = max(1, T_total - 1)

    shadow_cap = _compute_shadow_cap(inst)

    if T_total <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": T_future,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_lp_shadow_rate",
            description=(
                "Capacity-aware expected per-period target rates for real inventory. "
                "Horizon is T-1, but T<=1 means no future periods, so all rates are zero."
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
            d = float(lam[q, j]) * T_future
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": T_future,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="future_lp_shadow_rate",
            description=(
                "Capacity-aware expected per-period target rates for real inventory. "
                "No positive future demand orders exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    # Sample stochastic scenarios over the future horizon after the current order.
    if n_vars <= 5000:
        n_scenarios = 10
    elif n_vars <= 20000:
        n_scenarios = 6
    elif n_vars <= 50000:
        n_scenarios = 3
    elif n_vars <= 100000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    # At most one order arrives per period, so for very short future horizons
    # more scenarios than periods adds no additional information.
    n_scenarios = max(1, min(n_scenarios, T_future))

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
        counts_matrix = rng.multinomial(T_future, probs, size=n_scenarios)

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
                flow_orders_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
        dual_avg = 0.5 * dual_expected + 0.5 * dual_scenario_avg
    else:
        dual_avg = dual_expected

    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    preferred_rate, shadow_cap_stored, rate_horizon = _compute_preferred_rate(
        inst, usage_expected, dual_avg, shadow_cap, horizon=T_future
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap_stored)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="future_lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs, "
            "computed over the future horizon T-1 (the period after the current arrival). "
            "Rates are derived from an exact assignment-pattern fluid LP that captures per-order "
            "box fees, augmented with sampled stochastic fluid scenarios. preferred_rate[k,i] is "
            "the per-period demand rate threshold used with dispatch future = max(1, rate_horizon - t)."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to decode "
            "preferred_rate into a scarcity penalty); rate_horizon (int, max(1,T-1), matching dispatch "
            "future=max(1,rate_horizon-t) convention); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )