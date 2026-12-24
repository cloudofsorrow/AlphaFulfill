# DISPATCH_STRATEGY: Use the presolve artifact as a stock-protection signal. For each
# remaining period, precomputed preferred_rate[k,i] defines a target stock. If live stock
# is below target, assigning an item to that real facility adds a scarcity penalty
# proportional to scarcity_price[k,i]. The allocation then minimizes current variable cost
# plus box fees plus that stock-protection penalty. For K <= 12 and small orders we use
# exact subset enumeration (equal-cost alternatives prefer fewer used facilities); otherwise
# we use greedy assignment followed by local search. Corrupt or missing artifacts degrade
# to zero penalties, while the true artifact remains the primary decision signal.

def _extract_artifact(artifact, K, I):
    zero = np.zeros((K, I), dtype=np.float64)
    try:
        data = artifact_data(artifact, None)
        if not isinstance(data, dict):
            return zero, zero.copy()

        pref = data.get("preferred_rate")
        scar = data.get("scarcity_price")
        if pref is None or scar is None:
            return zero, zero.copy()

        pref = np.asarray(pref, dtype=np.float64)
        scar = np.asarray(scar, dtype=np.float64)

        if pref.shape != (K, I):
            pref = zero
        else:
            pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
            pref = np.maximum(pref, 0.0)

        if scar.shape != (K, I):
            scar = zero.copy()
        else:
            scar = np.nan_to_num(scar, nan=0.0, posinf=0.0, neginf=0.0)
            scar = np.maximum(scar, 0.0)

        return pref, scar
    except Exception:
        return zero, zero.copy()


def _build_item_costs(c, items, j, S, pref, scarcity, T, t):
    K = c.shape[0]
    remaining = max(1.0, float(T - t))

    item_costs = []
    for item in items:
        row = []
        for k in range(K):
            val = float(c[k, item, j])

            if k == 0:
                row.append(val)
                continue

            stock = float(S[k, item])
            if stock <= 1e-9:
                row.append(float("inf"))
                continue

            target = float(pref[k, item]) * remaining
            if target > 1e-9 and scarcity[k, item] > 0.0:
                deficit_ratio = float(np.clip((target - stock) / target, 0.0, 1.0))
                val += float(scarcity[k, item]) * deficit_ratio

            row.append(val)

        item_costs.append(row)

    return item_costs


def _exact_assignment(item_costs, box, items):
    K = len(box)
    n = len(items)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    subset_min = []
    for idx in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = item_costs[idx][k]
            arr[mask] = v if v < arr[prev] else arr[prev]
        subset_min.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total > best_cost + 1e-12:
            continue

        feasible = True
        for arr in subset_min:
            v = arr[mask]
            if v >= float("inf") - 1:
                feasible = False
                break
            total += v
            if total > best_cost + 1e-12:
                feasible = False
                break

        if feasible:
            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and popcount[mask] < popcount[best_mask]
            ):
                best_cost = total
                best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = item_costs[idx][k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k

    return assign


def _greedy_assignment(item_costs, box, items):
    K = len(box)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = item_costs[idx][k]
            if val >= float("inf"):
                continue
            total = val + (0.0 if k in used else box[k])
            if total < best_cost - 1e-12 or (total <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = total
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = 0.0
        used_set = set()
        for idx, item in enumerate(items):
            k = a[item]
            used_set.add(k)
            total += item_costs[idx][k]
        for k in used_set:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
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

        if improved:
            continue

        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [item for item in items if assign[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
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
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    items = list(inst.order_types[q])
    if not items:
        return {}

    K = c.shape[0]
    I = c.shape[1]

    pref, scarcity = _extract_artifact(artifact, K, I)

    item_costs = _build_item_costs(c, items, j, S_arr, pref, scarcity, T, t)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12 and len(items) <= 60:
        allocation = _exact_assignment(item_costs, box, items)
    else:
        allocation = _greedy_assignment(item_costs, box, items)

    # Final safety check: complete and feasible, with infeasible real choices
    # repaired to fallback facility 0.
    for item in items:
        k = allocation.get(item)
        if isinstance(k, (int, np.integer)) and 0 <= int(k) < K:
            ki = int(k)
            if ki == 0 or S_arr[ki, item] > 1e-9:
                continue
        allocation[item] = 0

    return allocation