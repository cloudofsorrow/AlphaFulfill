# DISPATCH_STRATEGY: Use the presolve artifact's preferred_rate as a per-period
# facility/item target. At dispatch time, convert it to remaining expected
# future demand with remaining = max(0, T - t - 1). The current observed order
# is not part of the future, and in the final period remaining is zero so all
# inventory opportunity costs are zero. If current inventory is below the
# future target, add a scarcity penalty to that real facility/item score.
# Then solve the current order-level assignment by minimizing item variable
# costs plus the one-per-order box fee, so the artifact is the primary
# inventory-protection signal while still allowing order-level box-fee savings.

def _tie_better(k, old):
    if old < 0:
        return True
    if k == old:
        return False
    if old == 0 and k > 0:
        return True
    if k == 0 and old > 0:
        return False
    return k < old


def _load_artifact(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, 0.0

    raw = data.get("preferred_rate", None)
    if raw is None:
        return None, 0.0

    try:
        p = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None, 0.0

    if p.ndim != 2 or p.shape[0] != K or p.shape[1] != I:
        return None, 0.0

    p = np.where(np.isfinite(p), p, 0.0)
    p = np.clip(p, 0.0, None)

    cap_raw = data.get("shadow_cap", None)
    cap = 0.0
    if isinstance(cap_raw, (int, float, np.integer, np.floating)):
        cap = float(cap_raw)
    else:
        try:
            cap = float(cap_raw)
        except (TypeError, ValueError):
            cap = 0.0

    if not np.isfinite(cap) or cap <= 0.0:
        return p, 0.0

    return p, cap


def _exact_assign(scores, box_fees, K, n):
    limit = 1 << K
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + float(box_fees[k])

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        cost = box_sum[mask]
        if cost >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best_item = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                v = float(scores[k, idx])
                if v < best_item:
                    best_item = v
                m -= lsb

            if not np.isfinite(best_item):
                feasible = False
                break
            cost += best_item
            if cost >= best_cost:
                feasible = False
                break

        if feasible and cost < best_cost - 1e-12:
            best_cost = cost
            best_mask = mask

    assign = {}
    m = best_mask if best_mask != 0 else 1
    for idx in range(n):
        best_k = -1
        best_v = float("inf")
        mm = m
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            v = float(scores[k, idx])
            if best_k < 0 or v < best_v - 1e-12 or (v <= best_v + 1e-12 and _tie_better(k, best_k)):
                best_v = v
                best_k = k
            mm -= lsb
        assign[idx] = best_k if best_k >= 0 else 0

    return assign


def _greedy_assign(scores, box_fees, K, n):
    assign = {}
    used = set()

    for idx in range(n):
        best_k = -1
        best_c = float("inf")
        for k in range(K):
            v = float(scores[k, idx])
            if not np.isfinite(v):
                continue
            cand = v + (0.0 if k in used else float(box_fees[k]))
            if best_k < 0 or cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and _tie_better(k, best_k)):
                best_c = cand
                best_k = k
        assign[idx] = best_k if best_k >= 0 else 0
        used.add(assign[idx])

    def total_cost(a):
        used_fac = set(a.values())
        total = 0.0
        for idx, k in a.items():
            total += float(scores[k, idx])
        for k in used_fac:
            total += float(box_fees[k])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(scores[k, idx]):
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
                cost = total_cost(new_assign)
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
            items_old = [idx for idx, k in assign.items() if k == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not np.isfinite(scores[new_k, idx]) for idx in items_old):
                    continue
                new_assign = assign.copy()
                for idx in items_old:
                    new_assign[idx] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    K = c_arr.shape[0]
    I = c_arr.shape[1]
    items = list(inst.order_types[q])
    n = len(items)

    if n == 0:
        return {}

    preferred_rate, shadow_cap = _load_artifact(artifact, K, I)

    # Future periods exclude the current observed order: after the current
    # arrival, there are T - t - 1 periods remaining. If this is the final
    # period, remaining is 0 and no future inventory-protection penalty is
    # applied.
    remaining = max(0.0, float(T) - float(t) - 1.0)

    target = None
    if preferred_rate is not None and shadow_cap > 0.0:
        target = preferred_rate * remaining

    scores = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        c0 = float(c_arr[0, item, j])
        if not np.isfinite(c0):
            c0 = 1e9
        scores[0, idx] = c0

        if target is None:
            continue

        for k in range(1, K):
            stock = float(S_arr[k, item])
            if not np.isfinite(stock) or stock <= 1e-9:
                continue

            base = float(c_arr[k, item, j])
            if not np.isfinite(base):
                continue

            tgt = float(target[k, item])
            penalty = 0.0
            if np.isfinite(tgt) and tgt > 1e-9 and stock < tgt:
                short = (tgt - stock) / tgt
                if short > 1.0:
                    short = 1.0
                penalty = shadow_cap * short

            scores[k, idx] = base + penalty

    box_fees = np.zeros(K, dtype=np.float64)
    for k in range(K):
        bv = float(b_arr[k, j])
        if not np.isfinite(bv):
            bv = 1e9
        box_fees[k] = bv

    if K <= 15:
        assign_by_idx = _exact_assign(scores, box_fees, K, n)
    else:
        assign_by_idx = _greedy_assign(scores, box_fees, K, n)

    return {int(item): int(assign_by_idx.get(idx, 0)) for idx, item in enumerate(items)}