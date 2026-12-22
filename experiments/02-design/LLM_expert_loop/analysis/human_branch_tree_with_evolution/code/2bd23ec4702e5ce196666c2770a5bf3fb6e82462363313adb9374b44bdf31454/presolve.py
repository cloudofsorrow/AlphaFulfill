# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are decoded by dispatch as target stock thresholds:
#   target = preferred_rate[k,i] * max(1, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / target)
# Rates come from an exact assignment-pattern fluid LP where each order type/region
# has one variable per feasible item-to-facility pattern. This captures per-order box
# fees exactly. rate_horizon is set to max(1, T-1), so the target excludes the current
# order when the dispatch decodes it as max(1, rate_horizon - t).
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a scarcity penalty,
#   "rate_horizon": int, number of future periods used to decode preferred_rate after
#                    the current order (set to max(1, T-1)),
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
MAX_RATE_INFLATION = 20.0


def _compute_shadow_cap(inst):
    """Tighter upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    # Largest per-unit saving versus fallback, ignoring real-facility box fees
    # because the box-saving component is avoided fallback box b[0,j] and is an
    # upper bound on the value of avoiding one fallback item.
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


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates.

    The returned rate is used with a horizon of max(1, T-1).  Thus the
    target stock at dispatch time t is:
        target = preferred_rate[k,i] * max(1, (T - 1) - t)
    which excludes the current order from future demand.
    """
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

    # Per-period expected usage over the whole T-period horizon.  Multiplying by
    # (T - 1 - t) then gives the remaining expected demand after the current order.
    base_rate = usage_real / T

    frac = np.clip(dual_real / max(shadow_cap, 1e-6), 0.0, 0.999999)

    # A positive dual indicates that capacity is expected to be scarce.  Inflate
    # the target rate so the penalty begins before the final expected-demand
    # bound.  Cap the inflation to avoid an unstable near-zero denominator.
    multiplier = 1.0 / np.maximum(1.0 - frac, 1e-6)
    multiplier = np.where(dual_real > 1e-8, np.minimum(multiplier, MAX_RATE_INFLATION), 1.0)

    real_rate = base_rate * multiplier

    # Keep a tiny positive rate only for entries with positive dual and no
    # expected base usage; otherwise the rate is simply the inflated base rate.
    real_rate = np.where(
        (dual_real > 1e-8) & (base_rate <= 1e-12),
        1e-8,
        real_rate,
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
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T = float(inst.T)
    T_int = max(1, int(inst.T))

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    # Very short horizon: no meaningful future competition for inventory.
    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": 0.0,
            "rate_horizon": 1,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description="Zero rates because there is no future demand after the current order.",
            form="Top-level keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": max(1, T_int - 1),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate",
            description="No positive demand order flows exist, so all preferred rates are zero.",
            form="Top-level keys: preferred_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    # Increase scenario count moderately.  The exact pattern LP is used whenever
    # feasible; otherwise the relaxation fallback is used.
    if n_vars <= 5000:
        n_scenarios = 16
    elif n_vars <= 20000:
        n_scenarios = 10
    elif n_vars <= 50000:
        n_scenarios = 5
    elif n_vars <= 100000:
        n_scenarios = 3
    else:
        n_scenarios = 2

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
        id="lp_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are derived from an exact assignment-pattern fluid LP capturing per-order "
            "box fees, augmented with sampled stochastic fluid scenarios. preferred_rate[k,i] "
            "is the per-period target demand rate. Dispatch decodes it with "
            "future = max(1, rate_horizon - t), where rate_horizon = max(1, T-1), so the "
            "target excludes the current order."
        ),
        form=(
            "Artifact.data keys: preferred_rate (float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items); shadow_cap (float32 scalar, maximum per-unit scarcity penalty); "
            "rate_horizon (int, max(1,T-1), consumed as future=max(1,rate_horizon-t)); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,)). "
            "preferred_rate[0,:] is always zero."
        ),
        data=data,
    )