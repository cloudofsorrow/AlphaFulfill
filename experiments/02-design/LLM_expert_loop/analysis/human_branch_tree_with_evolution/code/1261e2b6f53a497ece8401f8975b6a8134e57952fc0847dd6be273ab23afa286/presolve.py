# PRESOLVE_PURPOSE: Provide time-indexed critical-stock targets for a stock-dependent
# scarcity penalty. The artifact stores target stock levels at several remaining-horizon
# anchors. Dispatch interpolates a target for the current remaining horizon and decodes
#     penalty = penalty_cap * max(0, 1 - S / target)
# for each real facility-item. This avoids the old restriction that the target be linear
# in remaining periods; the targets are calibrated from fluid LP duals along the expected
# inventory path and from stressed-stock LPs.
# ARTIFACT_DATA_SCHEMA:
# {
#   "scarcity_targets": float32 array shape (L, R, I), where L = len(anchor_rems),
#       R = K-1 real facilities. Layer a is the critical stock target at anchor_rems[a].
#   "penalty_cap": float32 array shape (R, I), maximum per-unit scarcity penalty.
#   "anchor_rems": float32 array shape (L,), remaining periods for each target layer.
#   "item_ids": int32 array shape (I,), indices of items.
#   "facility_ids": int32 array shape (R,), real facility indices.
# }
# Target semantics: for rem between anchors, use linear interpolation. If target <= eps,
# penalty = penalty_cap if S <= eps else 0.0.

import numpy as np

try:
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def _compute_shadow_cap(inst):
    """Upper bound on the marginal value of one unit of real inventory."""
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


def _build_flow_orders(inst, horizon):
    """Build deterministic fluid flow orders for a given remaining horizon."""
    flows = []
    lam = np.asarray(inst.lam)
    J = lam.shape[1]
    h = float(horizon)

    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            d = float(lam[q, j]) * h
            if d > 1e-12:
                flows.append((q, list(items), j, d))

    return flows


def _fallback_dual_usage(flow_orders, S, c, b, K, I, shadow_cap):
    """Compact Lagrangian fallback used when scipy is unavailable or LP is huge."""
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.where(S[1:, :] <= 1e-9, shadow_cap, 1e-4 * shadow_cap)

    def total_cost(assign, items, j):
        used = set(assign.values())
        cost = sum(float(b[k, j]) for k in used)
        for item, k in assign.items():
            cost += float(c[k, item, j])
            if k > 0:
                cost += float(lam[k, item])
        return cost

    def greedy_assign(items, j):
        assign = {}
        for item in items:
            best_k = 0
            best_val = float("inf")
            used = set(assign.values())
            for k in range(K):
                val = float(c[k, item, j])
                if k > 0:
                    val += float(lam[k, item])
                if k not in used:
                    val += float(b[k, j])
                if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                    best_val = val
                    best_k = k
            assign[item] = best_k
        return assign

    def improve(assign, items, j):
        current = total_cost(assign, items, j)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1

            for idx, item in enumerate(items):
                old = assign[item]
                for k in range(K):
                    if k == old:
                        continue
                    new_assign = assign.copy()
                    new_assign[item] = k
                    cost = total_cost(new_assign, items, j)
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
                    cost = total_cost(new_assign, items, j)
                    if cost < current - 1e-12:
                        assign = new_assign
                        current = cost
                        improved = True
                        break
                if improved:
                    break

        return assign

    usage = np.zeros((K, I), dtype=np.float64)
    n_vars_est = sum((len(items) + 1) * K for q, items, j, d in flow_orders if d > 1e-12)

    if n_vars_est == 0:
        return usage, lam, n_vars_est

    for it in range(120):
        usage.fill(0)
        for q, items, j, d in flow_orders:
            if d <= 1e-12 or not items:
                continue
            assign = greedy_assign(items, j)
            assign = improve(assign, items, j)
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
    """Solve a fluid LP and extract real-capacity duals."""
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
        if d <= 1e-12 or not items:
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
        if d <= 1e-12 or not items:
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
            cap_row = len(ub_b)
            cap_map.append((k, item))

            for q, items, j, d in flow_orders:
                if d <= 1e-12 or not items:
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

    return usage, dual, n_vars


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)

    K, I = S0.shape
    R = max(0, K - 1)
    H = float(inst.T)
    T_int = max(1, int(inst.T))
    internal_cap = _compute_shadow_cap(inst)

    if R == 0:
        curve = np.zeros((1, 0, I), dtype=np.float32) if I > 0 else np.zeros((1, 0, 0), dtype=np.float32)
        cap = np.zeros((0, I), dtype=np.float32)
        anchors = np.array([float(T_int)], dtype=np.float32)
        data = {
            "scarcity_targets": curve,
            "penalty_cap": cap,
            "anchor_rems": anchors,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(1, K, dtype=np.int32),
        }
        return Artifact(
            id="time_indexed_scarcity_targets",
            description="No real facilities: empty time-indexed scarcity targets.",
            form="scarcity_targets (L,R,I), penalty_cap (R,I), anchor_rems (L), item_ids (I), facility_ids (R).",
            data=data,
        )

    flow_T = _build_flow_orders(inst, H)
    if not flow_T:
        anchors = np.array([float(T_int), 0.0], dtype=np.float32)
        L = len(anchors)
        targets = np.zeros((L, R, I), dtype=np.float32)
        cap = np.zeros((R, I), dtype=np.float32)
        data = {
            "scarcity_targets": targets,
            "penalty_cap": cap,
            "anchor_rems": anchors,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(1, K, dtype=np.int32),
        }
        return Artifact(
            id="time_indexed_scarcity_targets",
            description="Zero-valued time-indexed scarcity targets; instance has no positive-demand orders.",
            form="scarcity_targets (L,R,I), penalty_cap (R,I), anchor_rems (L), item_ids (I), facility_ids (R).",
            data=data,
        )

    usage_T, dual_T, _ = _solve_flow_orders(flow_T, S0, c, b, K, I, internal_cap)

    usage_T = np.nan_to_num(usage_T, nan=0.0, posinf=0.0, neginf=0.0)
    dual_T = np.clip(
        np.nan_to_num(dual_T, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

    # Remaining-horizon anchors. The 0.0 layer gives penalty rolloff at the horizon end.
    anchor_list = [float(T_int)]
    for frac in (0.75, 0.5, 0.25, 0.1):
        rem = int(round(T_int * frac))
        if 1 <= rem < T_int:
            anchor_list.append(float(rem))
    anchor_list.append(0.0)
    anchor_rems = np.unique(np.array(anchor_list, dtype=np.float64))
    anchor_rems = np.sort(anchor_rems)[::-1]

    L = len(anchor_rems)
    S_anchor_real = []
    D_anchor_real = []

    for rem in anchor_rems:
        if rem <= 0.5:
            S_anchor_real.append(np.zeros((R, I), dtype=np.float64))
            D_anchor_real.append(np.zeros((R, I), dtype=np.float64))
            continue

        if abs(rem - H) < 0.5:
            S_a = S0.copy()
            dual_a = dual_T
        else:
            t_frac = 1.0 - rem / H
            S_a = S0.copy()
            S_a[1:, :] = np.maximum(0.0, S0[1:, :] - usage_T[1:, :] * t_frac)

            flow_a = _build_flow_orders(inst, rem)
            _, dual_a, _ = _solve_flow_orders(flow_a, S_a, c, b, K, I, internal_cap)

        dual_a = np.clip(
            np.nan_to_num(dual_a, nan=0.0, posinf=internal_cap, neginf=0.0),
            0.0,
            internal_cap,
        )

        S_anchor_real.append(S_a[1:, :])
        D_anchor_real.append(dual_a[1:, :])

    # Stressed-stock duals set the penalty cap.
    S_half = S0.copy()
    S_half[1:, :] *= 0.5
    _, dual_half, _ = _solve_flow_orders(flow_T, S_half, c, b, K, I, internal_cap)

    S_used = S0.copy()
    S_used[1:, :] = np.maximum(0.0, S0[1:, :] - usage_T[1:, :])
    _, dual_used, _ = _solve_flow_orders(flow_T, S_used, c, b, K, I, internal_cap)

    dual_half = np.clip(
        np.nan_to_num(dual_half, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )
    dual_used = np.clip(
        np.nan_to_num(dual_used, nan=0.0, posinf=internal_cap, neginf=0.0),
        0.0,
        internal_cap,
    )

    dual_stack = [dual_T[1:, :], dual_half[1:, :], dual_used[1:, :]]
    dual_stack.extend(D_anchor_real)
    cap_real = np.maximum.reduce(dual_stack)
    cap_real = np.clip(cap_real, 0.0, internal_cap)
    cap_real = np.where(S0[1:, :] > 1e-9, cap_real, 0.0)

    targets = np.zeros((L, R, I), dtype=np.float64)

    for a, rem in enumerate(anchor_rems):
        if rem <= 0.5:
            targets[a] = 0.0
            continue

        dual_a_real = D_anchor_real[a]
        S_a_real = S_anchor_real[a]

        safe_cap = np.where(cap_real > 1e-8, cap_real, 1.0)
        frac = np.where(
            cap_real > 1e-8,
            np.clip(dual_a_real / safe_cap, 0.0, 0.999999),
            0.0,
        )
        denom = np.maximum(1.0 - frac, 1e-6)
        target = S_a_real / denom
        target = np.where(S0[1:, :] > 1e-9, target, 0.0)
        targets[a] = np.clip(target, 0.0, 1e9)

    data = {
        "scarcity_targets": targets.astype(np.float32),
        "penalty_cap": cap_real.astype(np.float32),
        "anchor_rems": anchor_rems.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(1, K, dtype=np.int32),
    }

    return Artifact(
        id="time_indexed_scarcity_targets",
        description=(
            "Time-indexed critical-stock targets for real facility-item scarcity penalties. "
            "For remaining horizon rem, dispatch interpolates target from scarcity_targets "
            "over anchor_rems and decodes penalty = penalty_cap * max(0, 1 - S/target)."
        ),
        form=(
            "Artifact.data has keys: scarcity_targets (float32 array shape (L, R, I), "
            "R=K-1 real facilities); penalty_cap (float32 array shape (R, I)); "
            "anchor_rems (float32 array shape (L,)); item_ids (int32 shape (I,)); "
            "facility_ids (int32 shape (R,))."
        ),
        data=data,
    )