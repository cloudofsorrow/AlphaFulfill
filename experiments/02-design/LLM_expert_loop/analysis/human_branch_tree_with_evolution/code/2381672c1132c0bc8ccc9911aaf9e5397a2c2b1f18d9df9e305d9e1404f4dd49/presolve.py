# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates for real facility-item pairs.
# The rates are produced from a full-order configuration master LP with column generation. This LP
# uses complete assignments as columns and therefore charges the correct per-order box fee for each
# used facility, eliminating the fractional x<=y box-fee relaxation.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a scarcity penalty,
#   "rate_horizon": int, the number of periods used to encode preferred_rate (T),
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Dispatch may decode penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods)).
# preferred_rate[0, :] is always zero.

import itertools
import numpy as np

HAS_SCIPY = False
HAS_MILP = False

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True

    try:
        from scipy.optimize import LinearConstraint, Bounds, milp
        HAS_MILP = True
    except Exception:
        HAS_MILP = False
except Exception:
    HAS_SCIPY = False
    HAS_MILP = False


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

    var_gap = np.maximum(0.0, c0 - cr)                # (K-1, I, J)
    box_avoid = np.maximum(0.0, b0)                  # (J,)
    saving = var_gap + box_avoid[None, None, :]

    return max(float(np.max(saving)), 1e-6)


def _min_config_cost(c, b, j, items, lam, K):
    """Return a low-cost complete assignment for one order configuration.

    For the target small-K regime this uses exact used-facility subset
    enumeration. For larger K exact MILP or exact assignment enumeration is
    attempted when available; otherwise a deterministic bounded heuristic is
    used.
    """
    m = len(items)
    var = np.zeros((m, K), dtype=np.float64)

    for pos, item in enumerate(items):
        for k in range(K):
            v = float(c[k, item, j])
            if k > 0:
                v += float(lam[k, item])
            var[pos, k] = v

    def assignment_cost(assign):
        return (
            sum(var[pos, assign[pos]] for pos in range(m))
            + sum(float(b[k, j]) for k in set(assign))
        )

    # Exact subset enumeration is fast and reliable for the intended K.
    max_subsets = 1 << K
    if max_subsets <= 100000:
        best_assign = tuple([0] * m)
        best_cost = float("inf")

        for r in range(1, K + 1):
            for subset in itertools.combinations(range(K), r):
                subset = list(subset)
                assign = []
                total_var = 0.0
                used = set()

                for pos in range(m):
                    best_k = subset[0]
                    best_v = var[pos, best_k]
                    for k in subset[1:]:
                        v = var[pos, k]
                        if v < best_v - 1e-12 or (abs(v - best_v) <= 1e-12 and k < best_k):
                            best_k = k
                            best_v = v
                    assign.append(best_k)
                    used.add(best_k)
                    total_var += best_v

                total = total_var + sum(float(b[k, j]) for k in used)
                if total < best_cost - 1e-12:
                    best_cost = total
                    best_assign = tuple(assign)

        return best_cost, best_assign

    # For larger K, try exact enumeration over all assignments if the search
    # space is moderate.
    if pow(K, m) <= 100000:
        best_assign = tuple([0] * m)
        best_cost = float("inf")
        for assign in itertools.product(range(K), repeat=m):
            cost = assignment_cost(assign)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_assign = assign
        return best_cost, best_assign

    # Exact MILP fallback for large K when scipy's HiGHS MIP is available.
    if HAS_MILP:
        n_x = m * K
        n_var = n_x + K
        c_obj = np.zeros(n_var, dtype=np.float64)

        for pos, item in enumerate(items):
            for k in range(K):
                c_obj[pos * K + k] = var[pos, k]
        for k in range(K):
            c_obj[n_x + k] = float(b[k, j])

        integrality = np.ones(n_var, dtype=np.int8)

        A_eq = np.zeros((m, n_var), dtype=np.float64)
        for pos in range(m):
            for k in range(K):
                A_eq[pos, pos * K + k] = 1.0
        b_eq = np.ones(m, dtype=np.float64)

        # x[pos,k] <= y[k]
        # y[k] <= sum_pos x[pos,k]   (so y is 1 iff used, even if box fees were nonpositive)
        n_ub = m * K + K
        A_ub = np.zeros((n_ub, n_var), dtype=np.float64)
        row = 0
        for pos in range(m):
            for k in range(K):
                A_ub[row, pos * K + k] = 1.0
                A_ub[row, n_x + k] = -1.0
                row += 1
        for k in range(K):
            A_ub[row, n_x + k] = 1.0
            for pos in range(m):
                A_ub[row, pos * K + k] = -1.0
            row += 1

        constraints = [
            LinearConstraint(A_eq, b_eq, b_eq),
            LinearConstraint(A_ub, -np.inf, 0.0),
        ]

        try:
            res = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(0, 1),
                constraints=constraints,
            )
        except Exception:
            res = None

        if res is not None and res.success:
            x_mat = res.x[:n_x].reshape(m, K)
            assign = tuple(int(np.argmax(x_mat[pos])) for pos in range(m))
            return float(res.fun), assign

    # Deterministic bounded heuristic for rare very-large-K/no-MILP cases.
    candidates = [tuple([0] * m)]
    for k in range(1, K):
        candidates.append(tuple([k] * m))

    # Greedy sequential assignment.
    greedy = []
    used = set()
    for pos in range(m):
        best_k = 0
        best_inc = var[pos, 0] + (float(b[0, j]) if 0 not in used else 0.0)
        for k in range(1, K):
            inc = var[pos, k] + (float(b[k, j]) if k not in used else 0.0)
            if inc < best_inc - 1e-12 or (abs(inc - best_inc) <= 1e-12 and k < best_k):
                best_k = k
                best_inc = inc
        greedy.append(best_k)
        used.add(best_k)
    candidates.append(tuple(greedy))

    best_assign = None
    best_cost = float("inf")

    for cand in candidates:
        current = list(cand)
        current_cost = assignment_cost(current)
        improved = True

        while improved:
            improved = False
            for pos in range(m):
                old = current[pos]
                for k in range(K):
                    if k == old:
                        continue
                    trial = current[:]
                    trial[pos] = k
                    trial_cost = assignment_cost(trial)
                    if trial_cost < current_cost - 1e-12:
                        current = trial
                        current_cost = trial_cost
                        improved = True
                        break
                if improved:
                    break

        if current_cost < best_cost - 1e-12:
            best_cost = current_cost
            best_assign = tuple(current)

    if best_assign is None:
        best_assign = tuple([0] * m)
        best_cost = assignment_cost(best_assign)

    return best_cost, best_assign


def _solve_config_lp(flow_orders, S, c, b, K, I, shadow_cap, init_pool=None,
                     max_iter=None, max_cols=20000):
    """Solve the full-order configuration LP by column generation.

    Returns (usage, dual, n_vars, col_pool). Pricing uses the unclipped master
    duals, so the restricted master is not artificially terminated by clipped
    prices. Final duals are clipped to shadow_cap for artifact encoding.
    """

    def _fallback_dual_usage(fb_orders, fb_S, fb_c, fb_b, fb_K, fb_I, fb_cap):
        lam = np.zeros((fb_K, fb_I), dtype=np.float64)
        if fb_K > 1:
            lam[1:, :] = 1e-4 * fb_cap
            lam[1:, :] = np.where(fb_S[1:, :] <= 1e-9, fb_cap, lam[1:, :])

        usage = np.zeros((fb_K, fb_I), dtype=np.float64)
        n_est = sum((len(items) + 1) * fb_K for _, items, _, d in fb_orders if d > 1e-12)

        if n_est == 0:
            return usage, lam, n_est

        for it in range(60):
            usage.fill(0)
            for _, items, j, d in fb_orders:
                if d <= 1e-12:
                    continue
                _, assign = _min_config_cost(fb_c, fb_b, j, items, lam, fb_K)
                for pos, k in enumerate(assign):
                    usage[k, items[pos]] += d

            if fb_K <= 1:
                break

            violation = usage[1:, :] - fb_S[1:, :]
            scale = np.maximum(fb_S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.0, 1.0)
            step = 0.35 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, fb_cap)
            lam[1:, :] = np.where(fb_S[1:, :] <= 1e-9, fb_cap, lam[1:, :])

        slack = fb_S[1:, :] - usage[1:, :]
        tol = 1e-6 * np.maximum(fb_S[1:, :], 1.0)
        lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])
        return usage, lam, n_est

    flow_orders = [(q, list(items), j, float(d)) for q, items, j, d in flow_orders
                   if len(items) > 0 and d > 1e-12]
    R = len(flow_orders)
    if R == 0:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0, {}

    if K <= 1:
        usage = np.zeros((K, I), dtype=np.float64)
        dual = np.zeros((K, I), dtype=np.float64)
        col_pool = {}
        for q, items, j, d in flow_orders:
            col_pool.setdefault((int(q), int(j)), set()).add(tuple([0] * len(items)))
        return usage, dual, R, col_pool

    if not HAS_SCIPY:
        usage, dual, n_est = _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)
        return usage, dual, n_est, {}

    if max_iter is None:
        max_iter = 18 if R <= 30 else 10

    col_r = []
    col_assign = []
    col_cost = []
    col_seen = [set() for _ in range(R)]
    col_pool = {}

    def add_column(r_idx, assign_tuple):
        if assign_tuple in col_seen[r_idx]:
            return False
        col_seen[r_idx].add(assign_tuple)

        q, items, j, d = flow_orders[r_idx]
        cost = 0.0
        for pos, item in enumerate(items):
            cost += float(c[assign_tuple[pos], item, j])
        cost += sum(float(b[k, j]) for k in set(assign_tuple))

        col_r.append(r_idx)
        col_assign.append(assign_tuple)
        col_cost.append(cost)
        col_pool.setdefault((int(q), int(j)), set()).add(assign_tuple)
        return True

    # Initialize with all-fallback and whole-facility assignments. Also reuse
    # columns from previous solves for the same order type/region.
    for r_idx, (q, items, j, d) in enumerate(flow_orders):
        m = len(items)
        add_column(r_idx, tuple([0] * m))
        for k in range(1, K):
            add_column(r_idx, tuple([k] * m))

        if init_pool is not None:
            for assign_tuple in init_pool.get((int(q), int(j)), set()):
                if len(assign_tuple) == m:
                    add_column(r_idx, tuple(assign_tuple))

    final_res = None

    try:
        for iteration in range(max_iter + 1):
            n_cols = len(col_cost)
            if n_cols == 0:
                break

            eq_rows = col_r
            eq_cols = list(range(n_cols))
            eq_data = [1.0] * n_cols
            A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(R, n_cols))
            b_eq = np.array([d for _, _, _, d in flow_orders], dtype=np.float64)

            cap_count = (K - 1) * I
            ub_rows = []
            ub_cols = []
            ub_data = []

            for idx, assign in enumerate(col_assign):
                r_idx = col_r[idx]
                q, items, j, d = flow_orders[r_idx]
                for pos, k in enumerate(assign):
                    if k > 0:
                        item = items[pos]
                        cap_idx = (k - 1) * I + item
                        ub_rows.append(cap_idx)
                        ub_cols.append(idx)
                        ub_data.append(1.0)

            A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(cap_count, n_cols))
            b_ub = S[1:, :].ravel().astype(np.float64)

            res = linprog(
                np.array(col_cost, dtype=np.float64),
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=[(0.0, None)] * n_cols,
                method="highs",
            )

            if res.status != 0 or res.x is None:
                usage, dual, n_est = _fallback_dual_usage(
                    flow_orders, S, c, b, K, I, shadow_cap
                )
                return usage, dual, n_est, col_pool

            final_res = res

            if iteration >= max_iter:
                break

            # Demand duals.
            alpha = np.zeros(R, dtype=np.float64)
            if res.eqlin is not None and res.eqlin.marginals is not None:
                for r_idx in range(min(R, len(res.eqlin.marginals))):
                    raw_a = float(res.eqlin.marginals[r_idx])
                    if np.isfinite(raw_a):
                        alpha[r_idx] = raw_a

            # Capacity duals for pricing. Do NOT clip these to shadow_cap:
            # clipping makes pricing use a different LP than the master and can
            # terminate column generation prematurely.
            pricing_dual = np.zeros((K, I), dtype=np.float64)
            if res.ineqlin is not None and res.ineqlin.marginals is not None:
                margins = res.ineqlin.marginals
                for cap_idx in range(min(cap_count, len(margins))):
                    raw = float(margins[cap_idx])
                    if not np.isfinite(raw):
                        continue
                    val = max(0.0, -raw)
                    if val > 0.0:
                        k = cap_idx // I + 1
                        item = cap_idx % I
                        pricing_dual[k, item] = val

            added_any = False
            for r_idx, (q, items, j, d) in enumerate(flow_orders):
                priced_cost, assign = _min_config_cost(c, b, j, items, pricing_dual, K)
                reduced = priced_cost - alpha[r_idx]

                if reduced < -1e-6:
                    if assign in col_seen[r_idx]:
                        continue
                    if len(col_cost) >= max_cols:
                        continue
                    if add_column(r_idx, assign):
                        added_any = True

            if not added_any:
                break

    except Exception:
        usage, dual, n_est = _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)
        return usage, dual, n_est, col_pool

    if final_res is None or final_res.x is None:
        usage, dual, n_est = _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)
        return usage, dual, n_est, col_pool

    usage = np.zeros((K, I), dtype=np.float64)
    for idx, assign in enumerate(col_assign):
        val = float(final_res.x[idx])
        if val > 1e-12:
            r_idx = col_r[idx]
            q, items, j, d = flow_orders[r_idx]
            for pos, k in enumerate(assign):
                usage[k, items[pos]] += val

    # Recover final capacity duals from the final solved master, then clip only
    # for artifact encoding as required by the shared dispatch contract.
    dual = np.zeros((K, I), dtype=np.float64)
    if final_res.ineqlin is not None and final_res.ineqlin.marginals is not None:
        margins = final_res.ineqlin.marginals
        cap_count = (K - 1) * I
        for cap_idx in range(min(cap_count, len(margins))):
            raw = float(margins[cap_idx])
            if not np.isfinite(raw):
                continue
            val = max(0.0, -raw)
            if val > 0.0:
                val = min(val, shadow_cap)
                k = cap_idx // I + 1
                item = cap_idx % I
                dual[k, item] = val

    return usage, dual, len(col_cost), col_pool


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected configuration-LP usage and capacity duals into per-period target rates."""
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T_int = int(inst.T)
    rate_horizon = max(1, T_int)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / float(rate_horizon)
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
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
    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    J = lam_arr.shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        items = list(items)
        for j in range(J):
            d = float(lam_arr[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, items, j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": max(1, T_int),
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="colgen_config_rate",
            description="Scaled shadow-price rates for real inventory. No positive demand orders exist, so all rates are zero.",
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
                "rate_horizon int, item_ids (I,) int32, facility_ids (K,) int32."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars, col_pool = _solve_config_lp(
        flow_orders_expected, S, c, b, K, I, shadow_cap, max_iter=18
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

    probs = np.concatenate(([float(inst.lam0)], lam_arr.ravel()))
    probs = np.clip(probs, 0.0, None)
    probs_sum = float(probs.sum())
    if probs_sum <= 0.0:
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
                items = list(items)
                for j in range(J):
                    cnt = int(counts[1 + q * J + j])
                    if cnt > 0:
                        flow_orders_scenario.append((q, items, j, float(cnt)))

            if not flow_orders_scenario:
                continue

            _, dual_scenario, _, _ = _solve_config_lp(
                flow_orders_scenario, S, c, b, K, I, shadow_cap,
                init_pool=col_pool, max_iter=10,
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
        id="colgen_config_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs, "
            "computed from the duals of a full-order configuration LP solved by column generation. "
            "The configuration LP uses complete assignments as columns, so per-used-facility box fees "
            "are charged exactly rather than through a fractional-opening relaxation. "
            "The shared shadow_cap bounds the value of one unit of real inventory."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items); shadow_cap (float32 scalar used to decode preferred_rate into a scarcity "
            "penalty); rate_horizon (int, full horizon T used to encode per-period rates); item_ids "
            "(int32 array shape (I,)); facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )