# DISPATCH_STRATEGY: Use the presolve artifact's preferred_rate as a per-period
# inventory-consumption target. Compare live inventory to
# preferred_rate * min(T-t, rate_horizon) and convert the deterministic
# shortfall into a scarcity penalty capped by shadow_cap. Then solve the
# current order-level facility-assignment problem exactly or heuristically,
# including the per-order box fee once for each used facility.

import numpy as np


def _default_cap(inst):
    """A conservative fallback penalty cap when the artifact is malformed."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return 1e-6

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]

    var_gap = np.maximum(0.0, c0 - cr)
    box_avoid = np.maximum(0.0, b0)
    saving = var_gap + box_avoid[None, None, :]
    cap = float(np.max(saving))
    return max(cap, 1e-6)


def _load_artifact(artifact, K, I, T):
    """Validate and return (preferred_rate, shadow_cap, rate_horizon)."""
    if artifact is None:
        return None, None, None

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return None, None, None

    if not isinstance(data, dict):
        return None, None, None

    pref = data.get('preferred_rate')
    cap = data.get('shadow_cap')
    horizon = data.get('rate_horizon')

    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None, None, None

    if pref.shape != (K, I):
        return None, None, None
    if not np.all(np.isfinite(pref)):
        return None, None, None

    pref = np.maximum(pref, 0.0)
    if pref.shape[0] > 0:
        pref[0, :] = 0.0

    try:
        cap_val = float(cap)
    except Exception:
        return None, None, None
    if not np.isfinite(cap_val) or cap_val <= 0.0:
        return None, None, None

    try:
        horizon_val = int(horizon)
    except Exception:
        horizon_val = max(1, int(T) - 1)
    if horizon_val <= 0:
        horizon_val = max(1, int(T) - 1)

    return pref, cap_val, horizon_val


def _compute_item_costs(inst, j, S, t, T, pref, cap, horizon):
    """Return per-item effective costs, including deterministic scarcity penalty."""
    c = np.asarray(inst.c, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    costs = np.empty((K, I), dtype=np.float64)
    costs[0, :] = c[0, :, j]

    if K <= 1:
        return costs

    H_rem = max(1.0, float(T) - float(t))
    H_eff = min(H_rem, float(horizon)) if horizon is not None and horizon > 0 else H_rem
    H_eff = max(1.0, H_eff)

    target = pref[1:, :] * H_eff
    real = S_arr[1:, :]

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = real / np.maximum(target, 1e-12)

    deterministic_pen = cap * np.clip(1.0 - ratio, 0.0, 1.0)
    pen = np.where((real > 0.0) & (target > 1e-9), deterministic_pen, 0.0)

    costs[1:, :] = c[1:, :, j] + pen
    costs[1:, :] = np.where(real <= 0.0, np.inf, costs[1:, :])

    return costs


def _solve_exact(items, K, b_j, costs_by_item):
    """Exact subset enumeration for small K."""
    m = len(items)
    n_masks = 1 << K

    fixed_cost = np.zeros(n_masks, dtype=np.float64)
    for mask in range(1, n_masks):
        lsb = mask & -mask
        k = (lsb.bit_length() - 1)
        fixed_cost[mask] = fixed_cost[mask ^ lsb] + b_j[k]

    best_val = np.inf
    best_assign = None

    for mask in range(1, n_masks):
        fixed = fixed_cost[mask]
        if fixed >= best_val:
            continue

        total = fixed
        assign = [0] * m
        valid = True

        for idx, costs in enumerate(costs_by_item):
            best_k = -1
            best_v = np.inf
            mm = mask

            while mm:
                lsb = mm & -mm
                k = (lsb.bit_length() - 1)
                val = costs[k]
                if val < best_v:
                    best_v = val
                    best_k = k
                mm ^= lsb

            if best_k < 0 or not np.isfinite(best_v):
                valid = False
                break

            total += best_v
            if total >= best_val:
                valid = False
                break

            assign[idx] = best_k

        if valid and total < best_val:
            best_val = total
            best_assign = assign

    if best_assign is None:
        best_assign = [0] * m

    return best_assign


def _solve_large(items, K, b_j, costs_by_item):
    """Heuristic order-level assignment for larger K."""
    m = len(items)

    def total(a):
        used = set(a)
        s = sum(costs_by_item[i][a[i]] for i in range(m))
        s += sum(b_j[k] for k in used)
        return s

    # Start with each item assigned to its individually cheapest facility.
    assign = []
    for costs in costs_by_item:
        best_k = 0
        best_v = np.inf
        for k, val in enumerate(costs):
            if val < best_v:
                best_v = val
                best_k = k
        assign.append(best_k)

    best_assign = assign.copy()
    best_val = total(best_assign)

    # Try using a single facility for the whole order.
    for k in range(K):
        val = b_j[k]
        ok = True
        for idx, costs in enumerate(costs_by_item):
            val += costs[k]
            if not np.isfinite(val) or val >= best_val:
                ok = False
                break
        if ok and val < best_val - 1e-9:
            best_assign = [k] * m
            best_val = val

    # Try all two-facility assignments when K is not too large.
    if K <= 30:
        for k in range(K):
            for l in range(k + 1, K):
                val = b_j[k] + b_j[l]
                if val >= best_val:
                    continue

                candidate = [0] * m
                ok = True
                for idx, costs in enumerate(costs_by_item):
                    vk = costs[k]
                    vl = costs[l]
                    if vk <= vl:
                        candidate[idx] = k
                        val += vk
                    else:
                        candidate[idx] = l
                        val += vl

                    if not np.isfinite(val) or val >= best_val:
                        ok = False
                        break

                if ok and val < best_val - 1e-9:
                    best_assign = candidate
                    best_val = val

    # Local search from the best current assignment.
    current_assign = best_assign.copy()
    current_val = total(current_assign)

    improved = True
    while improved:
        improved = False

        # Single-item reassignment.
        for idx in range(m):
            old_k = current_assign[idx]
            for new_k in range(K):
                if new_k == old_k:
                    continue

                candidate = current_assign.copy()
                candidate[idx] = new_k
                val = total(candidate)

                if val < current_val - 1e-9:
                    current_assign = candidate
                    current_val = val
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from one used facility to another.
        used_facs = set(current_assign)
        for old_k in used_facs:
            items_old = [i for i, k in enumerate(current_assign) if k == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                candidate = current_assign.copy()
                for i in items_old:
                    candidate[i] = new_k

                val = total(candidate)
                if val < current_val - 1e-9:
                    current_assign = candidate
                    current_val = val
                    improved = True
                    break
            if improved:
                break

    return current_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape

    pref, cap, horizon = _load_artifact(artifact, K, I, T)

    if pref is None:
        cap = _default_cap(inst)
        pref = np.zeros((K, I), dtype=np.float64)
        horizon = max(1, int(T) - 1)

    costs = _compute_item_costs(inst, j, S, t, T, pref, cap, horizon)
    costs_by_item = [costs[:, item] for item in items]
    b_j = np.asarray(inst.b[:, j], dtype=np.float64)

    if K <= 13:
        assign = _solve_exact(items, K, b_j, costs_by_item)
    else:
        assign = _solve_large(items, K, b_j, costs_by_item)

    return {int(item): int(k) for item, k in zip(items, assign)}