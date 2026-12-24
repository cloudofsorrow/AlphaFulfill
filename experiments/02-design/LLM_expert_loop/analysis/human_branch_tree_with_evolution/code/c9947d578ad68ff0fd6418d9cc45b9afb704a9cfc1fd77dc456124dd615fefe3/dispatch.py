# DISPATCH_STRATEGY: Use the fixed presolve artifact to compute a scarcity penalty
# per real facility/item: penalty = value_cap[k,i] * max(0, 1 - S[k,i] / (target_rate[k,i] * rem)).
# Add this penalty to the immediate per-item cost c[k,i,j]. Then choose an
# order-level assignment minimizing item costs plus per-used-facility box fees
# b[k,j]. Exact subset enumeration is used when there are <= 12 candidate
# facilities; otherwise a greedy assignment with local improvement is used.
# If the artifact is missing/corrupt, all penalties are zero.

def _safe_artifact_penalties(artifact, S, K, I, rem):
    penalties = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return penalties

    ar = data.get("target_rate")
    ac = data.get("value_cap")
    if ar is None or ac is None:
        return penalties

    try:
        if not isinstance(ar, np.ndarray):
            ar = np.asarray(ar, dtype=np.float64)
        else:
            ar = ar.astype(np.float64, copy=False)

        if not isinstance(ac, np.ndarray):
            ac = np.asarray(ac, dtype=np.float64)
        else:
            ac = ac.astype(np.float64, copy=False)
    except Exception:
        return penalties

    if ar.shape != (K, I) or ac.shape != (K, I):
        return penalties

    ar = np.nan_to_num(ar, nan=0.0, posinf=0.0, neginf=0.0)
    ac = np.nan_to_num(ac, nan=0.0, posinf=0.0, neginf=0.0)

    if rem <= 0:
        rem = 1

    for k in range(1, K):
        for i in range(I):
            rate = float(ar[k, i])
            cap = float(ac[k, i])
            if cap <= 1e-9 or rate <= 1e-12:
                continue

            stock = float(S[k, i])
            if stock <= 1e-9:
                continue

            target_use = rate * rem
            if target_use <= 1e-12:
                continue

            scarcity = 1.0 - stock / target_use
            if scarcity > 0.0:
                penalties[k, i] = min(cap, max(0.0, cap * scarcity))

    return penalties


def _build_order_costs(inst, S, penalty, q, j):
    K = int(inst.n_facilities)
    items = [int(i) for i in inst.order_types[q]]

    cand_indices = [0]
    for k in range(1, K):
        has_stock = any(float(S[k, i]) > 1e-9 for i in items)
        if has_stock:
            cand_indices.append(k)

    item_costs = []
    for i in items:
        arr = []
        for k in cand_indices:
            if k == 0:
                arr.append(float(inst.c[0, i, j]))
            else:
                if float(S[k, i]) > 1e-9:
                    arr.append(float(inst.c[k, i, j]) + float(penalty[k, i]))
                else:
                    arr.append(np.inf)
        item_costs.append(arr)

    box_costs = [float(inst.b[k, j]) for k in cand_indices]
    return items, cand_indices, item_costs, box_costs


def _exact_assign(item_costs, box_costs, cand_indices, items):
    M = len(box_costs)
    limit = 1 << M

    best_for_item = []
    for arr in item_costs:
        bfi = [np.inf] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = arr[k]
            if bfi[prev] < val:
                val = bfi[prev]
            bfi[mask] = val
        best_for_item.append(bfi)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_costs[k]

    best_mask = 0
    best_cost = np.inf

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for bfi in best_for_item:
            total += bfi[mask]
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    assign = {}
    for idx, item in enumerate(items):
        arr = item_costs[idx]
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = arr[k]
            if np.isfinite(val) and (
                val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0)
            ):
                best_c = val
                best_k = k
            m ^= lsb
        assign[item] = int(cand_indices[best_k])

    return assign


def _greedy_assign(item_costs, box_costs, cand_indices, items):
    M = len(box_costs)
    n = len(items)
    assign_idx = [0] * n

    used = set()
    for idx in range(n):
        arr = item_costs[idx]
        best_k = 0
        best_cost = np.inf
        for k in range(M):
            if not np.isfinite(arr[k]):
                continue
            val = arr[k] + (0.0 if k in used else box_costs[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assign_idx[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a)
        total = sum(box_costs[k] for k in used_facs)
        for idx in range(n):
            total += item_costs[idx][a[idx]]
        return total

    current = total_cost(assign_idx)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(n):
            old_k = assign_idx[idx]
            for k in range(M):
                if k == old_k:
                    continue
                if not np.isfinite(item_costs[idx][k]):
                    continue
                new_assign = assign_idx.copy()
                new_assign[idx] = k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign_idx = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign_idx)
        for old_k in used_facs:
            ids = [idx for idx in range(n) if assign_idx[idx] == old_k]
            if not ids:
                continue

            for new_k in range(M):
                if new_k == old_k:
                    continue

                feasible = True
                for idx in ids:
                    if not np.isfinite(item_costs[idx][new_k]):
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign_idx.copy()
                for idx in ids:
                    new_assign[idx] = new_k

                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign_idx = new_assign
                    current = cost
                    improved = True
                    break

            if improved:
                break

    return {item: int(cand_indices[assign_idx[idx]]) for idx, item in enumerate(items)}


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S)
    K = S.shape[0]
    I = S.shape[1]

    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    rem = max(1, int(T - t))

    penalty = _safe_artifact_penalties(artifact, S, K, I, rem)
    items, cand_indices, item_costs, box_costs = _build_order_costs(
        inst, S, penalty, q, j
    )

    if len(cand_indices) <= 12:
        return _exact_assign(item_costs, box_costs, cand_indices, items)
    return _greedy_assign(item_costs, box_costs, cand_indices, items)