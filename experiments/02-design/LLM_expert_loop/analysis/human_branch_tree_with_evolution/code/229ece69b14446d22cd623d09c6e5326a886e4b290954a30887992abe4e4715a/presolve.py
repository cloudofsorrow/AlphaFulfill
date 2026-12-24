# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates for real
# facility-item pairs. The rates are decoded by dispatch as inventory reservation rates:
#   future = max(0, rate_horizon - t)
#   penalty_k_i = shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future))
# Rates are produced from a fluid assignment LP with per-order facility-use variables.
# This LP charges each facility's box fee once per order in the fluid expected-flow
# model and enforces aggregate inventory capacity exactly in that model.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items,
#                     in canonical facility/item order. preferred_rate[0, :] is zero.
#   "shadow_cap": float32 scalar used to decode preferred_rate into a scarcity penalty.
#   "rate_horizon": int, equal to max(0, T-1). The remaining future periods after
#                   the current order are max(0, rate_horizon - t).
# }

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """Upper bound on the marginal value of one unit of real inventory.

    A unit moved to real facility k can save at most the variable cost of the
    alternative facility a plus a box fee b[a] if a was otherwise used alone and
    k is already used for another item in the same order.
    """
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    max_saving = 1e-6
    for k in range(1, K):
        for a in range(K):
            if a == k:
                continue
            # c[a] - c[k] has shape (I, J), b[a] has shape (J,) and broadcasts.
            saving = c[a, :, :] - c[k, :, :] + b[a, :]
            max_saving = max(max_saving, float(np.max(saving)))
    return max(max_saving, 1e-6)


def _fallback_greedy_capacity(flow_orders, S, c, b, K, I, shadow_cap):
    """Capacity-respecting greedy fallback.

    This is only used when SciPy is unavailable or the LP fails. It never assigns
    more expected units to a real facility-item pair than the initial stock allows.
    """
    usage = np.zeros((K, I), dtype=np.float64)
    remaining = np.array(S, dtype=np.float64, copy=True)
    remaining[0, :] = np.inf

    for q, items, j, d in flow_orders:
        if d <= 1e-12 or not items:
            continue
        used = set()
        assign = []
        for item in items:
            best_k = 0
            best_inc = float(c[0, item, j]) + (float(b[0, j]) if 0 not in used else 0.0)
            for k in range(1, K):
                if remaining[k, item] + 1e-9 >= d:
                    inc = float(c[k, item, j]) + (float(b[k, j]) if k not in used else 0.0)
                    if inc < best_inc - 1e-12:
                        best_inc = inc
                        best_k = k
            assign.append(best_k)
            used.add(best_k)

        for item, k in zip(items, assign):
            if k > 0:
                amount = min(d, remaining[k, item])
                usage[k, item] += amount
                remaining[k, item] -= amount

    dual = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            if S[k, i] <= 1e-9:
                continue
            if usage[k, i] >= S[k, i] - 1e-9:
                dual[k, i] = shadow_cap
            elif usage[k, i] > 0.0:
                util = float(usage[k, i] / S[k, i])
                dual[k, i] = shadow_cap * util
    return usage, dual


def _solve_fluid_lp(flow_orders, S, c, b, K, I, shadow_cap):
    """Solve a fluid order-assignment LP with exact per-order facility-use fees.

    For each fluid order (q, items, j, d):
      x[r, a, k] = fraction of order r's item a assigned to facility k
      y[r, k]    = fraction of order r using facility k
    Constraints:
      sum_k x = 1 for every item
      x <= y for every item/facility
      total real usage <= initial stock
    Objective:
      d * (sum c * x + sum b * y)

    This exactly captures the per-order box fee in the fluid expected-flow model:
    facility k is charged b[k,j] once per order fraction that uses it.
    """
    active = []
    for q, items, j, d in flow_orders:
        if d > 1e-12 and items is not None and len(items) > 0:
            active.append((q, list(items), j, float(d)))

    if not active:
        return np.zeros((K, I), dtype=np.float64), np.zeros((K, I), dtype=np.float64), 0

    if not HAS_SCIPY:
        usage, dual = _fallback_greedy_capacity(active, S, c, b, K, I, shadow_cap)
        return usage, dual, 0

    total_x = sum(len(items) * K for _, items, _, _ in active)
    total_y = len(active) * K
    total_vars = total_x + total_y

    # Avoid memory blowups. The fallback is less precise but respects capacity.
    if total_vars > 600000:
        usage, dual = _fallback_greedy_capacity(active, S, c, b, K, I, shadow_cap)
        return usage, dual, total_vars

    y_vars = []
    x_vars = []
    obj = []
    bounds = []
    n_vars = 0

    # y variables first, then x variables for each order.
    for r, (q, items, j, d) in enumerate(active):
        yv = []
        for k in range(K):
            yv.append(n_vars)
            n_vars += 1
            obj.append(d * float(b[k, j]))
            bounds.append((0.0, 1.0))
        y_vars.append(yv)

        xv = []
        for a, item in enumerate(items):
            kv = []
            for k in range(K):
                kv.append(n_vars)
                n_vars += 1
                obj.append(d * float(c[k, item, j]))
                bounds.append((0.0, 1.0))
            xv.append(kv)
        x_vars.append(xv)

    # Assignment equality: each item of each order is fully assigned.
    eq_rows = []
    eq_cols = []
    eq_data = []
    row = 0
    for r, (q, items, j, d) in enumerate(active):
        for a in range(len(items)):
            for k in range(K):
                eq_rows.append(row)
                eq_cols.append(x_vars[r][a][k])
                eq_data.append(1.0)
            row += 1
    n_eq = row

    # Capacity constraints for real facilities.
    cap_map = []
    for k in range(1, K):
        for i in range(I):
            cap_map.append((k, i))
    n_cap = len(cap_map)

    ub_rows = []
    ub_cols = []
    ub_data = []
    ub_b = []

    for cap_idx, (k, i) in enumerate(cap_map):
        for r, (q, items, j, d) in enumerate(active):
            for a, item in enumerate(items):
                if item == i:
                    ub_rows.append(cap_idx)
                    ub_cols.append(x_vars[r][a][k])
                    ub_data.append(d)
        ub_b.append(float(S[k, i]))

    # Linking constraints: x <= y for each order/item/facility.
    link_row = n_cap
    for r, (q, items, j, d) in enumerate(active):
        for a in range(len(items)):
            for k in range(K):
                ub_rows.append(link_row)
                ub_cols.append(x_vars[r][a][k])
                ub_data.append(1.0)
                ub_rows.append(link_row)
                ub_cols.append(y_vars[r][k])
                ub_data.append(-1.0)
                ub_b.append(0.0)
                link_row += 1

    A_eq = csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_eq, n_vars))
    A_ub = csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(ub_b), n_vars))

    try:
        res = linprog(
            np.asarray(obj, dtype=np.float64),
            A_ub=A_ub,
            b_ub=np.asarray(ub_b, dtype=np.float64),
            A_eq=A_eq,
            b_eq=np.ones(n_eq, dtype=np.float64),
            bounds=bounds,
            method="highs",
        )
    except Exception:
        usage, dual = _fallback_greedy_capacity(active, S, c, b, K, I, shadow_cap)
        return usage, dual, 0

    if res.status != 0 or res.x is None:
        usage, dual = _fallback_greedy_capacity(active, S, c, b, K, I, shadow_cap)
        return usage, dual, 0

    usage = np.zeros((K, I), dtype=np.float64)
    for r, (q, items, j, d) in enumerate(active):
        for a, item in enumerate(items):
            for k in range(K):
                val = float(res.x[x_vars[r][a][k]])
                if val > 1e-12:
                    usage[k, item] += val * d

    dual = np.zeros((K, I), dtype=np.float64)
    try:
        marginals = res.ineqlin.marginals
    except Exception:
        marginals = None

    if marginals is not None and len(marginals) >= n_cap:
        for cap_idx, (k, i) in enumerate(cap_map):
            m = abs(float(marginals[cap_idx]))
            if np.isfinite(m) and m > 0.0:
                dual[k, i] = min(m, shadow_cap)
    else:
        # Pragmatic fallback for absent marginals: mark fully-used pairs as scarce.
        for k, i in cap_map:
            if S[k, i] > 1e-9 and usage[k, i] >= S[k, i] - 1e-9:
                dual[k, i] = shadow_cap

    return usage, dual, n_vars


def _compute_preferred_rate(inst, usage_expected, dual_avg, shadow_cap):
    """Convert fluid usage and capacity duals into per-period target rates.

    The target is base expected usage when a pair is not scarce. When a pair has
    a positive capacity shadow price, the target is inflated so stock is protected
    earlier than the raw fluid usage would suggest.
    """
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    T_int = max(1, int(inst.T))
    T_float = float(T_int)
    rate_horizon = max(0, T_int - 1)

    preferred = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return preferred, shadow_cap, rate_horizon

    usage_real = np.clip(
        np.nan_to_num(usage_expected[1:, :], nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
        None,
    )
    dual_real = np.clip(
        np.nan_to_num(dual_avg[1:, :], nan=0.0, posinf=shadow_cap, neginf=0.0),
        0.0,
        shadow_cap,
    )

    base_rate = usage_real / T_float

    frac = np.clip(dual_real / max(float(shadow_cap), 1e-12), 0.0, 0.999999)
    denom = np.maximum(1.0 - frac, 1e-6)

    scarcity_rate = np.where(
        (dual_real > 1e-8) & (base_rate <= 1e-12),
        1e-8 / denom,
        base_rate / denom,
    )

    real_rate = np.where(dual_real > 1e-8, scarcity_rate, base_rate)
    real_rate = np.where(S[1:, :] <= 1e-9, 0.0, real_rate)
    real_rate = np.clip(real_rate, 0.0, 1e9)

    preferred[1:, :] = real_rate
    return preferred, shadow_cap, rate_horizon


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam = np.asarray(inst.lam, dtype=np.float64)
    if lam.ndim == 1:
        lam = lam.reshape(-1, 1)
    J = lam.shape[1]

    T_int = max(1, int(inst.T))
    T_float = float(T_int)

    shadow_cap = _compute_shadow_cap(inst)

    # Expected fluid order list.
    flow_orders_expected = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * T_float
            if d > 1e-12:
                flow_orders_expected.append((q, list(items), j, d))

    if not flow_orders_expected:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "shadow_cap": np.float32(shadow_cap),
            "rate_horizon": max(0, T_int - 1),
        }
        return Artifact(
            id="fluid_scarcity_rate",
            description=(
                "Fluid capacity-aware target rates for real inventory. No positive "
                "expected demand exists, so all preferred rates are zero."
            ),
            form=(
                "keys: preferred_rate (K,I float32), shadow_cap (float32 scalar), "
                "rate_horizon (int); canonical facility/item order."
            ),
            data=data,
        )

    usage_expected, dual_expected, n_vars = _solve_fluid_lp(
        flow_orders_expected, S, c, b, K, I, shadow_cap
    )

    # Scenario counts. Smaller/larger problems get proportionally fewer solves.
    if n_vars <= 10000:
        n_scenarios = 8
    elif n_vars <= 50000:
        n_scenarios = 5
    elif n_vars <= 200000:
        n_scenarios = 3
    else:
        n_scenarios = 1

    probs = np.concatenate(([float(inst.lam0)], lam.ravel()))
    probs = np.clip(probs, 0.0, None)
    psum = probs.sum()
    if psum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / psum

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

            _, dual_scenario, _ = _solve_fluid_lp(
                flow_orders_scenario, S, c, b, K, I, shadow_cap
            )
            scenario_duals.append(dual_scenario)

    if scenario_duals:
        dual_avg = 0.5 * dual_expected + 0.5 * np.mean(
            np.stack(scenario_duals, axis=0), axis=0
        )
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
    }

    return Artifact(
        id="fluid_scarcity_rate",
        description=(
            "Fluid capacity-aware expected per-period target rates for real "
            "facility-item pairs. preferred_rate[k,i] is derived from a fluid "
            "assignment LP with per-order facility-use variables and sampled demand "
            "scenarios. Dispatch decodes future=max(0, rate_horizon-t) and adds "
            "penalty=shadow_cap*max(0,1-S_k_i/(preferred_rate_k_i*future)) to real "
            "facility costs."
        ),
        form=(
            "Artifact.data keys: preferred_rate (K,I float32 array in canonical "
            "facility/item order, row 0 zero); shadow_cap (float32 scalar used to "
            "decode preferred_rate into a penalty); rate_horizon (int, max(0,T-1), "
            "consumed as future=max(0, rate_horizon-t))."
        ),
        data=data,
    )