# PRESOLVE_PURPOSE: Provide an expected per-period future demand rate for each
# real facility-item pair. The dispatcher should convert this rate into a
# Poisson pivotal penalty: penalty = shadow_cap * P(Poisson(demand_rate * rem)
# >= S). This directly approximates the marginal value of inventory and is a
# cleaner and more accurate policy signal than a linear-stock proxy.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "demand_rate": (K, I) float32 array; expected future usage rate per period
#                  for each facility-item pair. facility 0 row is always zero.
#   "shadow_cap": float32 scalar; tight one-unit opportunity-cost cap,
#                 decoded as the maximum cost saving of one real inventory unit
#                 in any single order.
#   "rate_horizon": int = max(0, T - 1); remaining future periods at t=0 after
#                   the current order is dispatched.
#   "item_ids": (I,) int32 array; canonical item indices.
#   "facility_ids": (K,) int32 array; canonical facility indices.
# }
#
# Dispatch decoding:
#   rem = max(0, rate_horizon - t)
#   lam = demand_rate[k, i] * rem
#   penalty = shadow_cap * P(Poisson(lam) >= S[k, i])
# Add this penalty to real-facility item costs when solving the order-level
# assignment. The convention is exactly T - t - 1 future periods after
# dispatching the current order.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """Tight upper bound on the value of one unit of real inventory."""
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
    base_cap = float(np.max(saving))

    J = b.shape[1]
    Q = len(inst.order_types)
    R = K - 1
    n_orders = 0
    m_max = 0

    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        m_max = max(m_max, len(items))
        for j in range(J):
            if float(inst.lam[q, j]) > 1e-12:
                n_orders += 1

    exact_cap = 0.0

    def _exact_one_order_cap(items, j):
        """Exact maximum value of one unit for a single order."""
        m = len(items)
        if R <= 0 or m == 0:
            return 0.0

        base_best = float("inf")
        without = np.full((m, R), float("inf"), dtype=np.float64)

        for mask in range(1 << R):
            for include0 in (0, 1):
                allowed = []
                if include0:
                    allowed.append(0)
                for r in range(R):
                    if mask & (1 << r):
                        allowed.append(r + 1)

                if not allowed:
                    continue

                top1_k = [None] * m
                top1_v = [float("inf")] * m
                top2_v = [float("inf")] * m

                for idx, item in enumerate(items):
                    best1 = float("inf")
                    best2 = float("inf")
                    best1k = -1

                    for k in allowed:
                        v = float(c[k, item, j])
                        if v < best1 - 1e-12:
                            best2 = best1
                            best1 = v
                            best1k = k
                        elif v < best2 - 1e-12:
                            best2 = v

                    top1_k[idx] = best1k
                    top1_v[idx] = best1
                    top2_v[idx] = best2

                if any(v >= float("inf") / 2 for v in top1_v):
                    continue

                box_sum = sum(float(b[k, j]) for k in allowed)
                base_cost_mask = float(sum(top1_v) + box_sum)

                if base_cost_mask < base_best - 1e-12:
                    base_best = base_cost_mask

                for idx in range(m):
                    for allowed_k in allowed:
                        if allowed_k == 0:
                            continue
                        r_idx = allowed_k - 1

                        if top1_k[idx] == allowed_k:
                            if top2_v[idx] >= float("inf") / 2:
                                cost = float("inf")
                            else:
                                cost = base_cost_mask - top1_v[idx] + top2_v[idx]
                        else:
                            cost = base_cost_mask

                        if cost < without[idx, r_idx]:
                            without[idx, r_idx] = cost

        if base_best >= float("inf") / 2:
            return 0.0

        cap = 0.0
        for idx in range(m):
            for r_idx in range(R):
                val = without[idx, r_idx]
                if val < float("inf") / 2:
                    diff = val - base_best
                    if diff > cap:
                        cap = diff

        return float(cap)

    if R <= 14 and n_orders > 0:
        est_ops = n_orders * (1 << (R + 1)) * max(1, m_max) * max(1, R)
        if est_ops <= 20_000_000:
            for q, items in enumerate(inst.order_types):
                if not items:
                    continue
                for j in range(J):
                    if float(inst.lam[q, j]) > 1e-12:
                        cap_order = _exact_one_order_cap(list(items), j)
                        exact_cap = max(exact_cap, cap_order)

    if exact_cap > 0.0:
        cap = min(base_cap, exact_cap)
    else:
        cap = base_cap

    return max(cap, 1e-6)


def _solve_flow_usage(flow_orders, S, c, b, K, I):
    """Solve a fluid LP for expected usage and return facility-item usage."""
    n_vars_est = sum(
        (len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12
    )

    def _fallback_usage():
        lam = np.zeros((K, I), dtype=np.float64)
        usage = np.zeros((K, I), dtype=np.float64)

        def greedy_assign(items, j):
            used = set()
            assign = {}
            for item in items:
                best_k = 0
                best_cost = float("inf")
                for k in range(K):
                    val = float(c[k, item, j])
                    if k > 0:
                        val += float(lam[k, item])
                    if k not in used:
                        val += float(b[k, j])
                    if val < best_cost - 1e-12:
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
            while improved and passes < 4:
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
            return assign

        for it in range(80):
            usage.fill(0.0)
            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
                a = greedy_assign(list(items), j)
                for item, k in a.items():
                    usage[k, item] += d

            if K <= 1:
                break

            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.0, 1.0)
            step = 0.5 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 0.0, 1e12)

        return usage

    if (not HAS_SCIPY) or n_vars_est > 100000:
        return _fallback_usage(), n_vars_est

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

    for k in range(1, K):
        for item in range(I):
            cap_row = len(ub_b)

            for q, items, j, d in flow_orders:
                if d <= 1e-12:
                    continue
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
        return _fallback_usage(), n_vars_est

    if res.status != 0 or res.x is None:
        return _fallback_usage(), n_vars_est

    usage = np.zeros((K, I), dtype=np.float64)
    for idx, k, item, d in x_records:
        val = float(res.x[idx])
        if val > 1e-12:
            usage[k, item] += val * d

    return usage, n_vars


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T = float(inst.T)
    T_int = int(inst.T)

    shadow_cap = _compute_shadow_cap(inst)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * T
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    zero_data = {
        "demand_rate": np.zeros((K, I), dtype=np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "rate_horizon": max(0, T_int - 1),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if not flow_orders_expected:
        return Artifact(
            id="poisson_pivotal_rate",
            description="Poisson pivotal demand-rate signal for real inventory. No positive demand order flows exist, so all rates are zero.",
            form="Top-level keys: demand_rate (K,I float32), shadow_cap float32, rate_horizon int, item_ids (I,), facility_ids (K,).",
            data=zero_data,
        )

    usage_expected, _ = _solve_flow_usage(
        flow_orders_expected, S, c, b, K, I
    )

    # Expected future per-period usage rate. Since usage_expected was built from
    # a T-period flow, dividing by T gives the unconditional per-period rate.
    demand_rate = np.zeros((K, I), dtype=np.float64)
    demand_rate[1:, :] = usage_expected[1:, :] / max(1.0, T)
    demand_rate = np.where(demand_rate < 1e-12, 0.0, demand_rate)

    rate_horizon = max(0, T_int - 1)

    data = {
        "demand_rate": demand_rate.astype(np.float32),
        "shadow_cap": float(np.float32(shadow_cap)),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="poisson_pivotal_rate",
        description=(
            "Expected per-period future demand rate for each real facility-item pair. "
            "Dispatch should convert rates into a Poisson pivotal penalty: "
            "penalty = shadow_cap * P(Poisson(demand_rate * rem) >= S). "
            "The stored horizon convention is rate_horizon = T - 1, so after a "
            "dispatch at time t the remaining future periods are T - t - 1."
        ),
        form=(
            "Artifact.data keys: demand_rate (float32 array shape (K,I), "
            "K=inst.n_facilities, I=number of items); shadow_cap (float32 scalar "
            "one-unit opportunity-cost cap); rate_horizon (int, max(0,T-1)); "
            "item_ids (int32 shape (I,)); facility_ids (int32 shape (K,)). "
            "demand_rate[0,:] is always zero."
        ),
        data=data,
    )