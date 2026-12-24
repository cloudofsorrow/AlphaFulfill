# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by real facility and item.
# The rates are produced from an order-level column-generation LP (or a Lagrangian fallback if
# column generation is too large). Every LP column is a complete item-to-facility assignment, so
# each order's box fees are charged exactly once per facility used by that column. Dispatch decodes
# each rate into a scarcity penalty using the same local per-unit opportunity cost cap that presolve
# used.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                     preferred_rate[0, :] is always zero.
#   "rate_horizon": int, the number of future periods used to encode preferred_rate (max(1, T-1)).
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + max(0, b[0, j] - b[k, j]) ]
#   future_periods = max(0, T - t - 1)
#   target = preferred_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)   (target > 0)
# At the initial state this reproduces the estimated shadow price for real inventory.

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

import numpy as np


def _compute_local_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _pricing_exact(items, j, c, b, q, K):
    """Solve an order-level pricing subproblem exactly for one order.

    The objective is:
        sum_i c[k_i, i, j] + sum_i q[k_i, i] + sum_{k used} b[k, j].
    q is zero for facility 0.  The returned assignment minimizes this adjusted
    cost over complete item-to-facility assignments.
    """
    import itertools

    m = len(items)
    if m == 0:
        return None, None, 0.0, 0.0, {}

    best_assignment = None
    best_used = None
    best_orig_cost = float("inf")
    best_adj_cost = float("inf")
    best_usage = None

    r_max = min(m, K)
    for r in range(1, r_max + 1):
        for combo in itertools.combinations(range(K), r):
            adj_assign = []
            adj_item_cost = 0.0

            for i in items:
                vals = [c[k, i, j] + q[k, i] for k in combo]
                min_val = min(vals)

                chosen = None
                for k, val in zip(combo, vals):
                    if val <= min_val + 1e-12:
                        chosen = k
                        break

                adj_assign.append(chosen)
                adj_item_cost += min_val

            used = set(adj_assign)
            if len(used) != len(combo):
                continue

            original_cost = 0.0
            usage = {}
            for i, k in zip(items, adj_assign):
                original_cost += c[k, i, j]
                usage[(k, i)] = 1.0

            for k in used:
                original_cost += b[k, j]
                adj_item_cost += b[k, j]

            assignment_tuple = tuple(adj_assign)
            if adj_item_cost < best_adj_cost - 1e-10:
                best_adj_cost = adj_item_cost
                best_orig_cost = original_cost
                best_assignment = assignment_tuple
                best_used = used
                best_usage = usage

    return best_assignment, best_used, best_orig_cost, best_adj_cost, best_usage


def _solve_column_lp(flow_orders, S, c, b, K, I, local_cap, max_iter=25, max_cols=160000):
    """Solve the fluid LP by column generation over complete order assignments.

    The master LP has one variable per complete assignment.  Equalities enforce
    that each order type/region uses one convex combination of its assignments;
    capacities link the usage of real facility-item resources.  Every generated
    column charges box fees exactly once per facility used, so no fractional
    facility-opening variable is ever used.
    """
    if not HAS_SCIPY:
        return None, None, 0

    orders = []
    for q, items, j, d in flow_orders:
        if d <= 1e-12:
            continue

        cols = []
        keys = set()

        # fallback-only column
        key0 = tuple([0] * len(items))
        cols.append({
            "assign": key0,
            "cost": sum(float(c[0, i, j]) for i in items) + float(b[0, j]),
            "usage": {},
        })
        keys.add(key0)

        # each real facility used alone
        for k in range(1, K):
            keyk = tuple([k] * len(items))
            if keyk in keys:
                continue
            col_k = {
                "assign": keyk,
                "cost": sum(float(c[k, i, j]) for i in items) + float(b[k, j]),
                "usage": {(k, i): 1.0 for i in items},
            }
            cols.append(col_k)
            keys.add(keyk)

        # initialize with the unconditionally best complete assignment too
        best_assign, _, best_cost, _, best_usage = _pricing_exact(
            items, j, c, b, np.zeros((K, I), dtype=np.float64), K
        )
        if best_assign is not None and best_assign not in keys:
            cols.append({
                "assign": best_assign,
                "cost": best_cost,
                "usage": best_usage,
            })
            keys.add(best_assign)

        orders.append({
            "items": items,
            "j": j,
            "d": float(d),
            "cols": cols,
            "keys": keys,
        })

    n_orders = len(orders)
    if n_orders == 0:
        return np.zeros((K, I)), np.zeros((K, I)), 0

    cap_rows = []
    cap_idx = {}
    for k in range(1, K):
        for i in range(I):
            cap_idx[(k, i)] = len(cap_rows)
            cap_rows.append((k, i, float(S[k, i])))
    n_cap = len(cap_rows)
    cap_b = np.asarray([S[k, i] for k, i, _ in cap_rows], dtype=np.float64)

    res = None
    marginals_ub = None
    y_eq = None

    for _ in range(max_iter):
        n_cols = sum(len(o["cols"]) for o in orders)
        if n_cols > max_cols:
            break

        obj = np.empty(n_cols, dtype=np.float64)
        eq_rows = []
        eq_cols = []
        eq_data = []
        ub_rows = []
        ub_cols = []
        ub_data = []

        var_idx = 0
        for oi, o in enumerate(orders):
            d = o["d"]
            for col in o["cols"]:
                obj[var_idx] = d * col["cost"]
                eq_rows.append(oi)
                eq_cols.append(var_idx)
                eq_data.append(1.0)

                for (k, i), val in col["usage"].items():
                    if k == 0:
                        continue
                    crow = cap_idx[(k, i)]
                    ub_rows.append(crow)
                    ub_cols.append(var_idx)
                    ub_data.append(d * float(val))

                var_idx += 1

        A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_orders, n_cols))
        if n_cap > 0:
            A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(n_cap, n_cols))
            b_ub = cap_b
        else:
            A_ub = None
            b_ub = None

        try:
            res = linprog(
                obj,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=np.ones(n_orders, dtype=np.float64),
                bounds=[(0.0, None)] * n_cols,
                method="highs",
            )
        except Exception:
            return None, None, n_cols

        if res.status != 0 or res.x is None:
            return None, None, n_cols

        try:
            y_eq = np.asarray(res.eqlin.marginals, dtype=np.float64).reshape(-1)
        except AttributeError:
            return None, None, n_cols

        try:
            marginals_ub = np.asarray(res.ineqlin.marginals, dtype=np.float64).reshape(-1)
        except AttributeError:
            return None, None, n_cols

        if y_eq.shape[0] < n_orders or (n_cap > 0 and marginals_ub.shape[0] < n_cap):
            return None, None, n_cols

        q = np.zeros((K, I), dtype=np.float64)
        for (k, i), idx in cap_idx.items():
            q[k, i] = max(0.0, float(marginals_ub[idx]))

        added = 0
        for oi, o in enumerate(orders):
            d = o["d"]
            items = o["items"]
            j = o["j"]

            best_assign, _, best_cost, best_adj_cost, best_usage = _pricing_exact(
                items, j, c, b, q, K
            )
            if best_assign is None or best_assign in o["keys"]:
                continue

            rc = d * best_adj_cost + float(y_eq[oi])
            tol = 1e-8 * max(1.0, abs(float(y_eq[oi])), abs(d * best_adj_cost))
            if rc < -tol:
                o["cols"].append({
                    "assign": best_assign,
                    "cost": best_cost,
                    "usage": best_usage,
                })
                o["keys"].add(best_assign)
                added += 1

        if added == 0:
            break

    # Use the last solved LP to extract usage and capacity duals.
    if res is None or res.x is None or marginals_ub is None or y_eq is None:
        return None, None, n_cols

    usage = np.zeros((K, I), dtype=np.float64)
    var_idx = 0
    for o in orders:
        d = o["d"]
        for col in o["cols"]:
            xv = res.x[var_idx]
            if xv > 1e-12:
                for (k, i), val in col["usage"].items():
                    usage[k, i] += d * xv * float(val)
            var_idx += 1

    dual = np.zeros((K, I), dtype=np.float64)
    for (k, i), idx in cap_idx.items():
        m = max(0.0, float(marginals_ub[idx]))
        if np.isfinite(m) and m > 0.0:
            dual[k, i] = min(m, float(local_cap[k, i]))

    return usage, dual, n_cols


def _lagrangian_fallback(flow_orders, S, c, b, K, I, local_cap):
    """Lagrangian heuristic for very large instances.

    This is only used when the exact column-generation LP is not practical.
    Subproblems are complete order-level assignments; box fees are charged
    exactly once per facility used inside each subproblem.
    """
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, local_cap[1:, :], 1e-4 * local_cap[1:, :])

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

    def total_cost(assign, j):
        total = sum(float(b[k, j]) for k in set(assign.values()))
        for item, k in assign.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(lam[k, item])
        return total

    def improve(items, j, assign):
        current = total_cost(assign, j)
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
                    cost = total_cost(new_assign, j)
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
                    cost = total_cost(new_assign, j)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break
        return assign

    usage = np.zeros((K, I), dtype=np.float64)
    n_orders = sum(1 for q, items, j, d in flow_orders if d > 1e-12)
    if n_orders == 0:
        return usage, lam, 0

    for it in range(120):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12:
                continue
            assign = improve(items, j, greedy_assign(items, j))
            used = set(assign.values())
            # If improve produced exactly this assignment, box fees in total_cost are exact.
            for item, k in assign.items():
                usage[k, item] += d

        if K <= 1:
            break

        violation = usage[1:, :] - S[1:, :]
        scale = np.maximum(S[1:, :], 1.0)
        rel = np.clip(violation / scale, -1.0, 1.0)
        step = 0.5 / np.sqrt(1.0 + it)
        lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-8, local_cap[1:, :])
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, local_cap[1:, :], lam[1:, :])

    slack = S[1:, :] - usage[1:, :]
    tol = 1e-6 * np.maximum(S[1:, :], 1.0)
    lam[1:, :] = np.where(slack > tol, 0.0, lam[1:, :])

    return usage, lam, n_orders


def _compute_preferred_rate(inst, usage_expected, dual_avg, local_cap, rate_horizon):
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    H = float(rate_horizon)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or H <= 0:
        return preferred

    S_real = S[1:, :]
    usage_real = np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    dual_real = np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=0.0, neginf=0.0)
    cap_real = np.nan_to_num(local_cap[1:, :], nan=1e-6, posinf=1e-6, neginf=1e-6)

    cap_real = np.maximum(cap_real, 1e-6)
    dual_real = np.clip(dual_real, 0.0, cap_real)

    frac = np.clip(dual_real / cap_real, 0.0, 0.999999)
    base_rate = usage_real / H
    scarcity_rate = S_real / np.maximum(1.0 - frac, 1e-6) / H

    use_scarcity = dual_real > 1e-8
    real_rate = np.where(use_scarcity, np.maximum(base_rate, scarcity_rate), base_rate)
    real_rate = np.where(S_real <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T_int = int(inst.T)

    local_cap = _compute_local_cap(inst)

    # The relevant future for the first dispatch is after the current arrival.
    rate_horizon = max(1, T_int - 1)

    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate_future",
            description=(
                "Zero rates because there are no periods after the current arrival. "
                "Dispatch will assign based on current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    H = float(rate_horizon)

    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(inst.lam[q, j]) * H
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="lp_shadow_rate_future",
            description="Zero rates: no positive expected future arrivals.",
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_cols = _solve_column_lp(
        flow_orders_expected, S, c, b, K, I, local_cap
    )

    if usage_expected is None or dual_expected is None:
        usage_expected, dual_expected, _ = _lagrangian_fallback(
            flow_orders_expected, S, c, b, K, I, local_cap
        )

    dual_avg = np.minimum(np.maximum(dual_expected, 0.0), local_cap)

    preferred_rate = _compute_preferred_rate(
        inst, usage_expected, dual_avg, local_cap, rate_horizon
    )

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lp_shadow_rate_future",
        description=(
            "Capacity-aware expected per-period target rates for real facility-item pairs. "
            "Rates are encoded from shadow prices of an order-level fluid LP whose columns are "
            "complete item-to-facility assignments; each column charges box fees exactly once per "
            "facility used. If column generation is unavailable or too large, a Lagrangian "
            "bid-price heuristic with exact order-level subproblems is used."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
            "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
            "Dispatch decodes: local_cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j])); "
            "future=max(0,T-t-1); penalty=local_cap[k,i]*max(0,1-S[k,i]/(preferred_rate[k,i]*future))."
        ),
        data=data,
    )