# PRESOLVE_PURPOSE: Provide per-facility-item future demand probabilities and calibrated savings gaps.
# The probabilities are estimated as the average fluid optimal usage across expected and sampled
# demand LPs. The savings gaps are calibrated so that the Binomial tail penalty at initial stock
# matches the average inventory dual of the sample-average LP. Dispatch can use
#   penalty = savings[k,i] * P(Binomial(future_periods, use_rate[k,i]) >= S[k,i])
# which captures both stochastic scarcity and the size of the real-to-fallback cost penalty.
# ARTIFACT_DATA_SCHEMA:
# {
#   "use_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items. Per-period
#               probability that future unconstrained/fluid optimal demand consumes that k,i pair.
#               Row 0 (fallback) is zero.
#   "savings": (K, I) float32 array. Calibrated fallback gap per unit for that facility-item pair.
#              Dispatch should use this as the cost gap in a Binomial survival-function penalty.
#   "shadow_cap": float32 scalar, global upper bound on savings used during calibration.
#   "item_ids": (I,) int32 array.
#   "facility_ids": (K,) int32 array.
# }
# Dispatch is expected to compute the scarcity penalty as savings * P(Binomial(h, p) >= S).

import math
import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    from scipy.stats import binom as _binom
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    _binom = None


def _compute_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0

    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _binomial_tail(S, h, p):
    """Return P(Binomial(h, p) >= S)."""
    if S <= 0:
        return 1.0
    if h <= 0 or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0 if S <= h else 0.0

    h = int(h)
    S = int(S)

    if _binom is not None:
        try:
            return float(_binom.sf(S - 1, h, p))
        except Exception:
            pass

    mean = h * p
    sd = math.sqrt(h * p * (1.0 - p))
    if sd <= 1e-12:
        return 1.0 if S <= mean else 0.0
    z = (S - 0.5 - mean) / sd
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    # Compact Lagrangian fallback for cases where the LP is unavailable/too large.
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
    n_vars_est = 0
    for q, items, j, d in flow_orders:
        if d > 1e-12:
            n_vars_est += (len(items) + 1) * K

    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(120):
        usage.fill(0.0)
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
            r = len(ub_b)
            cap_map.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                if item in items:
                    ub_rows.append(r)
                    ub_cols.append(x_idx[(q, j, item, k)])
                    ub_data.append(d)

            ub_b.append(float(S[k, item]))

    for x_var, y_var in x_links:
        r = len(ub_b)
        ub_rows.append(r)
        ub_cols.append(x_var)
        ub_data.append(1.0)

        ub_rows.append(r)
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

    return usage, dual, n_vars_est


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    if lam_arr.ndim == 2:
        Q, J = lam_arr.shape
    else:
        Q = len(inst.order_types)
        J = 1
        lam_arr = lam_arr.reshape(Q, J)

    T = float(inst.T)
    T_int = int(inst.T)
    h_calib = max(1, T_int - 1)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam_arr[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "use_rate": np.zeros((K, I), dtype=np.float32),
            "savings": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="binomial_scarcity_rate",
            description="No positive demand orders exist, so all demand rates and savings are zero.",
            form="Top-level keys: use_rate (K,I float32), savings (K,I float32), shadow_cap float32, item_ids (I,), facility_ids (K,).",
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    if n_vars <= 8000:
        n_scenarios = 8
    elif n_vars <= 30000:
        n_scenarios = 4
    elif n_vars <= 80000:
        n_scenarios = 2
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam_arr.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20250701)
    scenario_usages = []
    scenario_duals = []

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

        usage_sc, dual_sc, _ = _solve_flow_orders(
            flow_orders_scenario, S, c, b, K, I, shadow_cap
        )
        scenario_usages.append(usage_sc)
        scenario_duals.append(dual_sc)

    if scenario_usages:
        usage_scenario_avg = np.mean(np.stack(scenario_usages, axis=0), axis=0)
        dual_scenario_avg = np.mean(np.stack(scenario_duals, axis=0), axis=0)
    else:
        usage_scenario_avg = usage_expected
        dual_scenario_avg = dual_expected

    usage_avg = 0.5 * usage_expected + 0.5 * usage_scenario_avg
    dual_avg = 0.5 * dual_expected + 0.5 * dual_scenario_avg
    dual_avg = np.clip(dual_avg, 0.0, shadow_cap)

    use_rate = np.zeros((K, I), dtype=np.float64)
    use_rate[1:, :] = usage_avg[1:, :] / max(T, 1.0)
    use_rate = np.clip(use_rate, 0.0, 1.0)
    use_rate[0, :] = 0.0

    savings = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            p = float(use_rate[k, i])
            dual = float(dual_avg[k, i])
            if p <= 1e-12 or dual <= 1e-8:
                continue

            S0 = float(inst.S[k, i])
            if S0 <= 0:
                savings[k, i] = shadow_cap if dual > 0 else 0.0
                continue

            tail0 = _binomial_tail(S0, h_calib, p)
            if tail0 > 1e-12:
                savings[k, i] = min(shadow_cap, dual / tail0)
            else:
                savings[k, i] = shadow_cap

    savings = np.clip(savings, 0.0, shadow_cap)

    data = {
        "use_rate": use_rate.astype(np.float32),
        "savings": savings.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="binomial_shadow_rate",
        description=(
            "Per-facility-item future demand probabilities estimated from expected and sampled fluid LPs, "
            "plus calibrated fallback savings gaps. The dispatcher can convert live stock into a scarcity "
            "penalty via savings[k,i] * P(Binomial(future_periods, use_rate[k,i]) >= S[k,i])."
        ),
        form=(
            "Artifact.data has keys: use_rate (float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items); savings (float32 array shape (K,I)); shadow_cap (float32 scalar); "
            "item_ids (int32 array shape (I,)); facility_ids (int32 array shape (K,)). "
            "use_rate[0,:] and savings[0,:] are zero."
        ),
        data=data,
    )