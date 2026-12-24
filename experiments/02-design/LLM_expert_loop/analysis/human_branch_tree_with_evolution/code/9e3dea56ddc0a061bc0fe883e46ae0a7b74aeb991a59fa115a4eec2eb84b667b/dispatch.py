# DISPATCH_STRATEGY:
# Use preferred_rate[k,i] as a per-period target.  At order time t the relevant future
# horizon after filling the current order is R = max(0, T - t - 1).  For each current
# item i and real facility k we form target = preferred_rate[k,i] * R.  If stock is below
# target we add an opportunity penalty item_saving * (1 - S/target), where item_saving is
# the best possible fallback-to-real saving for that item/facility across regions
# (c[0,i,j]-c[k,i,j]+b[0,j]).  This keeps penalties proportional to the item's own
# scarcity value instead of a single global cap, and disables rationing at end of horizon.
# Then exact/greedy order-level assignment minimizes augmented item costs plus per-order boxes.


def _extract_preferred_rate(artifact, S):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    arr = data.get("preferred_rate")
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return None

    K, I = int(S.shape[0]), int(S.shape[1])

    if arr.shape[0] == K and arr.shape[1] == I:
        pass
    else:
        item_ids = data.get("item_ids")
        facility_ids = data.get("facility_ids")
        if not (isinstance(item_ids, np.ndarray) and isinstance(facility_ids, np.ndarray)):
            return None
        item_ids = np.asarray(item_ids).reshape(-1)
        facility_ids = np.asarray(facility_ids).reshape(-1)
        if facility_ids.shape[0] != arr.shape[0] or item_ids.shape[0] != arr.shape[1]:
            return None

        mapped = np.zeros((K, I), dtype=float)
        for r, k in enumerate(facility_ids):
            kk = int(k)
            if kk < 0 or kk >= K:
                continue
            for c_, i in enumerate(item_ids):
                ii = int(i)
                if 0 <= ii < I:
                    mapped[kk, ii] = float(arr[r, c_])
        arr = mapped

    arr = np.asarray(arr, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, 0.0, None)


def _build_penalties(inst, preferred_rate, S, items, R):
    K, I = int(S.shape[0]), int(S.shape[1])
    n = len(items)
    penalties = np.zeros((K, n), dtype=float)

    if preferred_rate is None or K <= 1 or R <= 0:
        return penalties

    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)
    rate = np.asarray(preferred_rate, dtype=float)
    stock = np.asarray(S, dtype=float)

    for idx, item in enumerate(items):
        i = int(item)
        if i < 0 or i >= I:
            continue

        for k in range(1, K):
            st = stock[k, i]
            if st <= 1e-9:
                continue

            r = rate[k, i]
            if r <= 1e-10:
                continue

            target = r * float(R)
            if target <= 1e-10:
                continue

            coverage = st / target
            if coverage >= 1.0:
                continue

            factor = min(1.0, 1.0 - coverage)

            # Item-specific maximum saving: best possible fallback-to-real saving
            # across all regions for this (facility, item) pair.
            cap = float(np.max(c[0, i, :] - c[k, i, :] + b[0, :]))
            cap = max(0.0, cap)
            if cap <= 0.0:
                continue

            penalties[k, idx] = cap * factor

    return penalties


def _assignment_cost(assign, aug, box, item_to_idx):
    used = set(assign.values())
    total = sum(box[k] for k in used)
    for item, k in assign.items():
        idx = item_to_idx[item]
        val = aug[k][idx]
        if val >= float("inf"):
            return float("inf")
        total += val
    return total


def _solve_exact(items, aug, box):
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K
    pop = [0] * limit
    box_sum = [0.0] * limit

    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        pop[mask] = pop[mask ^ lsb] + 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_costs = []
    for idx in range(n):
        arr = [float("inf")] * limit
        arr[0] = float("inf")
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = aug[k][idx]
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if pop[mask] > n:
            continue
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            v = arr[mask]
            if v >= float("inf"):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    allocation = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = aug[k][idx]
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m -= lsb
        allocation[item] = int(best_k)

    return allocation


def _solve_greedy(items, aug, box):
    K = len(box)
    n = len(items)
    if n == 0:
        return {}

    item_to_idx = {item: idx for idx, item in enumerate(items)}
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = aug[k][idx]
            if val >= float("inf"):
                continue
            add_box = 0.0 if k in used else box[k]
            total = val + add_box
            if total < best_val - 1e-12 or (abs(total - best_val) <= 1e-12 and k > 0 and best_k == 0):
                best_val = total
                best_k = k
        assign[item] = int(best_k)
        used.add(best_k)

    current = _assignment_cost(assign, aug, box, item_to_idx)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        for item in items:
            old = assign[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[item] = k
                cost = _assignment_cost(new_assign, aug, box, item_to_idx)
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
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                changed = False
                for item, k in assign.items():
                    if k == old_k:
                        new_assign[item] = new_k
                        changed = True
                if not changed:
                    continue
                cost = _assignment_cost(new_assign, aug, box, item_to_idx)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {int(item): int(k) for item, k in assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    q = int(q)
    j = int(j)
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = int(S.shape[0])

    preferred_rate = _extract_preferred_rate(artifact, S)
    remaining_future = max(0, int(T) - int(t) - 1)
    penalties = _build_penalties(inst, preferred_rate, S, items, remaining_future)

    aug = [[float("inf")] * len(items) for _ in range(K)]
    box = [float(inst.b[k, j]) for k in range(K)]

    for idx, item in enumerate(items):
        aug[0][idx] = float(inst.c[0, item, j])
        for k in range(1, K):
            if float(S[k, item]) > 0:
                aug[k][idx] = float(inst.c[k, item, j]) + float(penalties[k, idx])

    if K <= 12:
        allocation = _solve_exact(items, aug, box)
    else:
        allocation = _solve_greedy(items, aug, box)

    for item in items:
        if item not in allocation:
            allocation[item] = 0
        else:
            allocation[item] = int(allocation[item])

    return allocation