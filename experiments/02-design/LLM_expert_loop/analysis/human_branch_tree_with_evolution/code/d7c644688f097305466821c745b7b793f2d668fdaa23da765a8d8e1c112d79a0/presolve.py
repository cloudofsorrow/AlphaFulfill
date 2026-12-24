# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# Rates are derived from a full order-configuration column-generation LP. The LP models complete
# order assignments, so every configuration pays exactly the per-used-facility box fee required by
# the environment. Pricing is done by order-level assignment DP over all facilities with relevant
# stock; this makes the restricted master's duals a high-quality measure of inventory scarcity.
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array where K=inst.n_facilities, I=number of items,
#   "shadow_cap": float32 scalar used to decode preferred_rate into a penalty,
#   "rate_horizon": int, max(1, T-1) periods used to encode preferred_rate,
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
# Dispatch decodes penalty = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods))
# if preferred_rate * future_periods > 0, otherwise penalty is zero.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

INF = 1e100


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


def _solve_order_assignment(items, j, c, b, lam, S, max_exact_items=12):
    """Exact or heuristic complete order assignment under variable, box, and lam penalties.

    For len(items) <= max_exact_items, this solves the fixed-charge partition formulation
    exactly by subset DP. It returns an assignment dict item->facility and its total objective
    value including lam[k,i] for real facilities.
    """
    items = list(items)
    n = len(items)
    K, I = S.shape
    if n == 0:
        return {}, 0.0

    full_mask = (1 << n) - 1

    # Useful candidate facilities only.
    candidates = [0]
    for k in range(1, K):
        if any(S[k, item] > 1e-12 for item in items):
            candidates.append(k)
    L = len(candidates)

    # Exact partition DP over item subsets.
    if n <= max_exact_items:
        best_fac_cost = np.full(1 << n, INF, dtype=np.float64)
        best_fac_k = np.zeros(1 << n, dtype=np.int32)

        for kk, k in enumerate(candidates):
            box = float(b[k, j])
            if k > 0:
                vals = []
                for it in items:
                    if S[k, it] <= 1e-12:
                        vals.append(INF)
                    else:
                        vals.append(float(c[k, it, j]) + float(lam[k, it]))
            else:
                vals = [float(c[0, it, j]) for it in items]

            fac_cost = np.full(1 << n, INF, dtype=np.float64)
            fac_cost[0] = 0.0
            for mask in range(1, 1 << n):
                lsb = mask & -mask
                idx = lsb.bit_length() - 1
                prev = mask ^ lsb
                if fac_cost[prev] < INF and vals[idx] < INF:
                    fac_cost[mask] = fac_cost[prev] + vals[idx]

            for mask in range(1, 1 << n):
                if fac_cost[mask] < INF:
                    total = fac_cost[mask] + box
                    if total < best_fac_cost[mask]:
                        best_fac_cost[mask] = total
                        best_fac_k[mask] = k

        dp = np.full(1 << n, INF, dtype=np.float64)
        parent = np.zeros(1 << n, dtype=np.int32)
        dp[0] = 0.0

        for mask in range(1, 1 << n):
            sub = mask
            best_val = INF
            best_sub = 0
            while sub:
                if best_fac_cost[sub] < INF and dp[mask ^ sub] < INF:
                    val = dp[mask ^ sub] + best_fac_cost[sub]
                    if val < best_val:
                        best_val = val
                        best_sub = sub
                sub = (sub - 1) & mask
            dp[mask] = best_val
            parent[mask] = best_sub

        if dp[full_mask] >= INF:
            return {it: 0 for it in items}, INF

        assign = {}
        mask = full_mask
        safety = 0
        while mask:
            sub = int(parent[mask])
            if sub == 0 or safety > n + 1:
                for idx in range(n):
                    if mask & (1 << idx):
                        assign[items[idx]] = 0
                break
            k = int(best_fac_k[sub])
            for idx in range(n):
                if sub & (1 << idx):
                    assign[items[idx]] = k
            mask ^= sub
            safety += 1

        return assign, dp[full_mask]

    # Large-order heuristic: keep bounded compute while preserving good consolidation.
    def _obj(a):
        used = set()
        total = 0.0
        for it in items:
            k = a[it]
            if k > 0 and S[k, it] <= 1e-12:
                return INF
            total += float(c[k, it, j])
            if k > 0:
                total += float(lam[k, it])
            used.add(k)
        for k in used:
            total += float(b[k, j])
        return total

    assign = {it: 0 for it in items}
    best_cost = _obj(assign)

    # Single-real-facility seeds.
    for k in candidates[1:50]:
        a = {}
        for it in items:
            a[it] = k if S[k, it] > 1e-12 else 0
        cost = _obj(a)
        if cost < best_cost:
            assign = a
            best_cost = cost

    improved = True
    passes = 0
    while improved and passes < 6:
        improved = False
        passes += 1

        # Single-item moves.
        for item in items:
            old = assign[item]
            for k in candidates:
                if k == old:
                    continue
                if k > 0 and S[k, item] <= 1e-12:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                new_cost = _obj(new_assign)
                if new_cost < best_cost - 1e-12:
                    assign = new_assign
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility block moves.
        used_facs = set(assign.values())
        for old_k in used_facs:
            old_items = [it for it, k in assign.items() if k == old_k]
            if not old_items:
                continue
            for new_k in candidates:
                if new_k == old_k:
                    continue
                if new_k > 0 and any(S[new_k, it] <= 1e-12 for it in old_items):
                    continue
                new_assign = assign.copy()
                for it in old_items:
                    new_assign[it] = new_k
                new_cost = _obj(new_assign)
                if new_cost < best_cost - 1e-12:
                    assign = new_assign
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break

    return assign, best_cost


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian-style fallback when scipy LP is unavailable."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = 1e-4 * shadow_cap
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    usage = np.zeros((K, I), dtype=np.float64)
    if not flow_orders:
        return usage, lam, 0

    for it in range(40):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign, _ = _solve_order_assignment(items, j, c, b, lam, S)
            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.3 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, shadow_cap)
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, 0


def _solve_flow_orders(flow_orders, S, c, b, K, I, shadow_cap, warm_columns=None):
    """Solve a full order-configuration column-generation LP.

    Each column is a complete assignment of an order type/region pair. Exact pricing is done
    with order-level assignment DP over all relevant facilities, not by enumerating facility
    subsets. Final duals returned for encoding are clipped by shadow_cap.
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
        pool.append({
            "r_key": r_key,
            "items": tuple(items_tuple),
            "assign": tuple(assign_tuple),
            "cost": cost,
        })
        pool_set.add(key)
        return True

    r_idx_by_key = {}
    for idx, (q, items, j, d) in enumerate(flow_orders):
        r_idx_by_key[(int(q), int(j), tuple(items))] = idx

    # Initial all-fallback columns and promising single-facility columns.
    for q, items, j, d in flow_orders:
        r_key = (int(q), int(j), tuple(items))
        _add_column(r_key, tuple(items), tuple([0] * len(items)), j)

        real_candidates = []
        for k in range(1, K):
            if all(S[k, item] > 1e-12 for item in items):
                real_candidates.append(k)

        if len(real_candidates) > 40:
            real_candidates.sort(
                key=lambda k: sum(float(c[k, item, j]) for item in items) + float(b[k, j])
            )
            real_candidates = real_candidates[:40]

        for k in real_candidates:
            _add_column(r_key, tuple(items), tuple([k] * len(items)), j)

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

        lam_master = np.zeros((K, I), dtype=np.float64)
        try:
            ineq_marg = res.ineqlin.marginals
            if ineq_marg is not None:
                for k in range(1, K):
                    for i in range(I):
                        idx = (k - 1) * I + int(i)
                        if idx < len(ineq_marg):
                            v = float(ineq_marg[idx])
                            if np.isfinite(v):
                                lam_master[k, i] = max(0.0, -v)
        except Exception:
            pass

        lam_clipped = np.minimum(lam_master, shadow_cap)

        usage = np.zeros((K, I), dtype=np.float64)
        for ci, col in enumerate(active_cols):
            z = x[ci]
            if z > 1e-12:
                for item_id, k in zip(col["items"], col["assign"]):
                    usage[k, item_id] += z

        return usage, lam_master, lam_clipped, alpha

    max_iter = 25
    for _ in range(max_iter):
        solved = _solve_master()
        if solved is None:
            return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

        usage_current, lam_master, lam_clipped, alpha = solved
        max_alpha = float(np.max(np.abs(alpha))) if n_r else 1.0
        tol = 1e-7 * max(1.0, max_alpha)

        new_added = 0
        for r_idx, (q, items, j, d) in enumerate(flow_orders):
            r_key = (int(q), int(j), tuple(items))
            alpha_r = alpha[r_idx]

            assign, reduced_total = _solve_order_assignment(
                items, j, c, b, lam_master, S
            )
            reduced = reduced_total - alpha_r

            if reduced < -tol:
                assign_tuple = tuple(int(assign[item]) for item in items)
                key = (r_key, assign_tuple)
                if key not in pool_set:
                    actual_cost = 0.0
                    used = set()
                    for item, k in zip(items, assign_tuple):
                        actual_cost += float(c[k, item, j])
                        used.add(k)
                    for k in used:
                        actual_cost += float(b[k, j])

                    pool.append({
                        "r_key": r_key,
                        "items": tuple(items),
                        "assign": assign_tuple,
                        "cost": actual_cost,
                    })
                    pool_set.add(key)
                    new_added += 1

        if new_added == 0:
            return usage_current, lam_clipped, len(pool)

    solved = _solve_master()
    if solved is None:
        return _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap)

    usage_current, _, lam_clipped, _ = solved
    return usage_current, lam_clipped, len(pool)


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert expected usage and capacity duals into per-period target rates.

    Dispatch decoder uses:
        future_periods = max(0, min(rate_horizon, T - 1) - t)
    Therefore we encode with rate_horizon = max(1, T - 1).
    """
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T_int = int(inst.T)
    rate_horizon = max(1, T_int - 1)
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0)
    dual_real = np.clip(dual_real, 0.0, shadow_cap)

    base_rate = usage_real / max(float(inst.T), 1.0)
    frac = np.clip(dual_real / shadow_cap, 0.0, 0.999999)
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = (dual_real > 1e-8) & (S_real > 1e-9)
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)

    zero_penalty_rate = np.where(S_real > 1e-9, S_real / H, 0.0)
    positive_floor = np.where(
        zero_penalty_rate > 0.0, np.minimum(1e-8, zero_penalty_rate), 0.0
    )
    real_rate = np.maximum(real_rate, positive_floor)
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
    T_int = int(inst.T)
    T_float = float(inst.T)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * T_float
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
            id="full_order_cg_shadow_rate",
            description=(
                "Capacity-aware expected per-period target rates for real facility-item pairs. "
                "No positive demand orders exist, so all rates are zero."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), shadow_cap float32, "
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
                flow_orders_scenario, S, c, b, K, I, shadow_cap, warm_columns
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
        id="full_order_cg_shadow_rate",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from shadow prices of a full order-configuration "
            "column-generation LP. Pricing is done exactly over complete order assignments "
            "via item-subset DP when orders are small, so duals capture per-used-facility "
            "box fees exactly. Horizon is max(1,T-1), matching dispatch's future-period decoder."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar used to "
            "decode preferred_rate into a scarcity penalty); rate_horizon (int, max(1,T-1) "
            "periods used to encode the rate); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero."
        ),
        data=data,
    )