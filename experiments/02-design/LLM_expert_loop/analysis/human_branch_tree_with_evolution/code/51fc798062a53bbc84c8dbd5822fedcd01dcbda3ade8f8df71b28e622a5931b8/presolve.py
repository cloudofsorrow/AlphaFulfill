# PRESOLVE_PURPOSE: Store per-period expected Bernoulli usage rates for real
# facility-item pairs, computed from deterministic fluid assignment LPs under
# expected demand plus a small number of sampled demand scenarios. These rates
# are the input for a future-shortage normal penalty in dispatch.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "expected_rate": (K, I) float32 array; expected_rate[k, i] is the
#                    per-period probability that item i is shipped from real
#                    facility k under the stochastic fluid policy. Row 0 is 0.
#   "shadow_cap": float32 scalar; upper bound on the per-unit saving value of
#                 real inventory, used to scale shortage probability penalties.
#   "rate_horizon": int; max(1, T - 1). Future periods excluding the current
#                   order are decoded as future = max(1, rate_horizon - t).
# }
#
# Dispatch decode convention:
#   future = max(1, rate_horizon - t)
#   p = expected_rate[k, i]
#   mu = p * future
#   sigma = sqrt(max(p * (1 - p), 1e-12) * future)
#   penalty[k, i] = shadow_cap * Phi((mu - S[k, i] + 0.5) / sigma)
# where Phi is the standard normal CDF.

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
    """Upper bound on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return float(max(np.max(b) if b.size else 0.0, 1e-6))

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]
    br = b[1:, :]

    var_gap = np.maximum(0.0, c0 - cr)                    # (K-1, I, J)
    box_gap = np.maximum(0.0, b0[None, :] - br)          # (K-1, J)
    saving = var_gap + box_gap[:, None, :]               # (K-1, I, J)

    return float(max(np.max(saving), 1e-6))


def _solve_flow_orders(flow_orders, S, c, b, K, I):
    """Solve a fluid assignment LP and return total expected usage per facility-item."""
    active = []
    for q, items, j, d in flow_orders:
        if d > 1e-12 and len(items) > 0:
            active.append((q, list(items), j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), 0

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
        return usage, n_vars

    def _relaxed_lp():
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

        for k in range(1, K):
            for item in range(I):
                cap_row = len(ub_b)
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

        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=np.asarray(ub_b, dtype=np.float64),
            A_eq=A_eq,
            b_eq=np.asarray(eq_b, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )

        if res.status != 0 or res.x is None:
            raise RuntimeError("relaxed LP failed")

        usage = np.zeros((K, I), dtype=np.float64)
        for idx, k, item, d in x_records:
            val = float(res.x[idx])
            if val > 1e-12:
                usage[k, item] += val * d
        return usage, n_vars

    def _fallback_greedy():
        usage = np.zeros((K, I), dtype=np.float64)
        remaining = S.copy()

        for q, items, j, d in active:
            assign = []
            used = set()
            for item in items:
                best_k = 0
                best_inc = float(c[0, item, j]) + (float(b[0, j]) if 0 not in used else 0.0)
                for k in range(1, K):
                    if remaining[k, item] <= 0.0:
                        continue
                    inc = float(c[k, item, j]) + (float(b[k, j]) if k not in used else 0.0)
                    if inc < best_inc - 1e-12:
                        best_inc = inc
                        best_k = k
                assign.append(best_k)
                used.add(best_k)

            for item, k in zip(items, assign):
                usage[k, item] += d

        return np.minimum(usage, S), 0

    total_exact_pattern_vars = 0
    for q, items, j, d in active:
        count = 1
        for item in items:
            avail = 1 + sum(1 for k in range(1, K) if S[k, item] > 0.0)
            count *= avail
        total_exact_pattern_vars += count

    if HAS_SCIPY and total_exact_pattern_vars <= MAX_EXACT_PATTERN_VARS:
        try:
            usage, n_vars = _exact_pattern_lp()
            return np.minimum(usage, S), n_vars
        except Exception:
            pass

    if HAS_SCIPY:
        try:
            usage, n_vars = _relaxed_lp()
            return np.minimum(usage, S), n_vars
        except Exception:
            pass

    return _fallback_greedy()


def _average_with_scenarios(inst, S, c, b, K, I, usage_expected, n_vars):
    """Average expected LP usage with usage from sampled multinomial scenarios."""
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T_int = max(1, int(inst.T))

    if n_vars <= 20000:
        n_scenarios = 6
    elif n_vars <= 50000:
        n_scenarios = 4
    else:
        n_scenarios = 2

    if n_scenarios <= 0:
        return usage_expected

    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        probs = np.full_like(probs, 1.0 / max(len(probs), 1), dtype=np.float64)
    else:
        probs = probs / probs_sum

    rng = np.random.default_rng(20250701)
    counts_matrix = rng.multinomial(T_int, probs, size=n_scenarios)

    usages = []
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
            usages.append(np.zeros((K, I), dtype=np.float64))
            continue

        usage, _ = _solve_flow_orders(flow_orders_scenario, S, c, b, K, I)
        usages.append(usage)

    if not usages:
        return usage_expected

    mean_scenario = np.mean(np.stack(usages, axis=0), axis=0)
    return 0.5 * usage_expected + 0.5 * mean_scenario


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]
    T_int = max(1, int(inst.T))
    T_float = float(T_int)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * T_float
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    rate_horizon = max(1, T_int - 1)

    if not flow_orders_expected:
        data = {
            "expected_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": float(np.float32(shadow_cap)),
            "rate_horizon": rate_horizon,
        }
        return Artifact(
            id="stochastic_bid_rates",
            description=(
                "Per-period expected Bernoulli usage rates for real facility-item pairs. "
                "No positive-demand order types exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: expected_rate (K,I float32, canonical indices, row 0 zero); "
                "shadow_cap float32 scalar; rate_horizon int. Decode future=max(1,rate_horizon-t); "
                "p=expected_rate[k,i]; mu=p*future; sigma=sqrt(max(p*(1-p),1e-12)*future); "
                "penalty=shadow_cap*Phi((mu-S[k,i]+0.5)/sigma)."
            ),
            data=data,
        )

    usage_expected, n_vars = _solve_flow_orders(
        flow_orders_expected, S, c, b, K, I
    )
    usage_expected = np.nan_to_num(usage_expected, nan=0.0, posinf=0.0, neginf=0.0)
    usage_expected = np.minimum(usage_expected, S)

    if HAS_SCIPY:
        usage_avg = _average_with_scenarios(
            inst, S, c, b, K, I, usage_expected, n_vars
        )
    else:
        usage_avg = usage_expected

    usage_avg = np.nan_to_num(usage_avg, nan=0.0, posinf=0.0, neginf=0.0)
    usage_avg = np.minimum(usage_avg, S)

    expected_rate = np.clip(usage_avg / T_float, 0.0, 1.0)
    expected_rate[0, :] = 0.0

    data = {
        "expected_rate": expected_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "rate_horizon": rate_horizon,
    }

    return Artifact(
        id="stochastic_bid_rates",
        description=(
            "Per-period expected Bernoulli usage rates for real facility-item pairs, "
            "computed from a fluid assignment LP under expected demand plus sampled "
            "multinomial scenarios. Dispatch uses these rates with rate_horizon and "
            "shadow_cap to form a normal future-shortage penalty."
        ),
        form=(
            "Top-level keys: expected_rate (float32 array shape (K,I), canonical "
            "facility/item indices, row 0 zero); shadow_cap (float32 scalar); "
            "rate_horizon (int, max(1,T-1)). Future periods excluding the current "
            "order are future=max(1,rate_horizon-t). For real k,i: p=expected_rate[k,i], "
            "mu=p*future, sigma=sqrt(max(p*(1-p),1e-12)*future), "
            "penalty=shadow_cap*Phi((mu-S[k,i]+0.5)/sigma), where Phi is the standard "
            "normal CDF. These penalties are inventory opportunity costs for dispatch."
        ),
        data=data,
    )