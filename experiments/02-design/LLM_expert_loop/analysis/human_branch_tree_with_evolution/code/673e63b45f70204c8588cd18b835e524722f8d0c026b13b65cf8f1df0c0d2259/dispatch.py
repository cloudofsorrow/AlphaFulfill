# DISPATCH_STRATEGY: Use the preferred_rate artifact as a per-facility, per-item consumption target.
# For each real facility-item, remaining target = preferred_rate*(T-t). If stock is below target,
# add a linear scarcity penalty shadow_cap*(1 - stock/target) to that facility's item cost, which
# inverts the fluid shadow-price calibration. Then solve the current order's facility-location
# problem exactly for K<=12 (subset enumeration) or greedily with local search for larger K,
# using item costs plus per-order box fees and current stock availability. If the artifact is
# missing/corrupt, the penalty is zero.

def _load_preferred_rate(artifact, K, I):
    if artifact is None:
        return None
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    if "preferred_rate" not in data:
        return None
    pr = data.get("preferred_rate")
    if pr is None:
        return None
    pr = np.asarray(pr, dtype=float)
    if pr.shape != (K, I):
        return None
    pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.maximum(pr, 0.0)
    return pr


def _shadow_cap_from_inst(inst):
    c_arr = np.asarray(inst.c, dtype=float)
    b_arr = np.asarray(inst.b, dtype=float)
    max_var_gap = 0.0
    if c_arr.ndim == 3 and c_arr.shape[0] > 1:
        min_real = c_arr[1:, :, :].min(axis=0)
        max_var_gap = float(np.maximum(0.0, c_arr[0, :, :] - min_real).max())
    max_box = float(np.max(b_arr)) if b_arr.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _compute_scarcity_penalty(pref, S, t, T, shadow_cap):
    penalty = np.zeros_like(S, dtype=float)
    if pref is None or S.shape[0] <= 1:
        return penalty
    remaining = float(max(T - t, 1))
    stock = S[1:, :]
    target = pref[1:, :] * remaining
    gap = np.zeros_like(stock, dtype=float)
    scarce = (stock > 1e-9) & (target > stock)
    gap[scarce] = 1.0 - stock[scarce] / np.maximum(target[scarce], 1e-9)
    penalty[1:, :] = shadow_cap * gap
    return penalty


def _exact_assignment(items, item_cost, boxes):
    K = item_cost.shape[0]
    n = item_cost.shape[1]
    limit = 1 << K
    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = 0.0
        m = mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            total += boxes[k]
            m ^= lsb

        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best_v = float("inf")
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                v = item_cost[k, idx]
                if v < best_v:
                    best_v = v
                mm ^= lsb

            if best_v >= float("inf") / 2:
                feasible = False
                break

            total += best_v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        best_mask = 1  # facility 0

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_v = float("inf")
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            v = item_cost[k, idx]
            if v < best_v - 1e-12:
                best_k = k
                best_v = v
            elif best_k == 0 and k > 0 and abs(v - best_v) <= 1e-12:
                best_k = k
            mm ^= lsb
        assign[item] = best_k
    return assign


def _large_assignment(items, item_cost, boxes):
    n = item_cost.shape[1]
    K = item_cost.shape[0]
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            v = item_cost[k, idx]
            if k not in used:
                v += boxes[k]
            if v < best_val - 1e-12 or (abs(v - best_val) <= 1e-12 and k > 0 and best_k == 0):
                best_val = v
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total(a):
        used_facs = set(a)
        tot = sum(boxes[k] for k in used_facs)
        for idx in range(n):
            tot += item_cost[a[idx], idx]
        return tot

    cur = total(assign)
    improved = True
    loops = 0

    while improved and loops < 3:
        improved = False
        loops += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if item_cost[k, idx] >= float("inf") / 2:
                    continue
                new = assign.copy()
                new[idx] = k
                nc = total(new)
                if nc < cur - 1e-12:
                    assign = new
                    cur = nc
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign)
        for old_k in used_facs:
            group = [idx for idx in range(n) if assign[idx] == old_k]
            if not group:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new = assign.copy()
                ok = True
                for idx in group:
                    if item_cost[new_k, idx] >= float("inf") / 2:
                        ok = False
                        break
                    new[idx] = new_k
                if not ok:
                    continue
                nc = total(new)
                if nc < cur - 1e-12:
                    assign = new
                    cur = nc
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=float)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    pref = _load_preferred_rate(artifact, K, I)
    shadow_cap = _shadow_cap_from_inst(inst)
    penalty = _compute_scarcity_penalty(pref, S_arr, t, T, shadow_cap)

    c_arr = np.asarray(inst.c, dtype=float)
    b_arr = np.asarray(inst.b, dtype=float)

    n = len(items)
    item_cost = np.full((K, n), float("inf"))

    for idx, item in enumerate(items):
        item_cost[0, idx] = float(c_arr[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 1e-9:
                item_cost[k, idx] = float(c_arr[k, item, j]) + float(penalty[k, item])

    boxes = [float(b_arr[k, j]) for k in range(K)]

    if K <= 12:
        assign = _exact_assignment(items, item_cost, boxes)
    else:
        assign = _large_assignment(items, item_cost, boxes)

    out = {}
    for idx, item in enumerate(items):
        k = assign.get(item, 0)
        if k != 0 and S_arr[k, item] <= 1e-9:
            k = 0
        out[item] = int(k)

    return out