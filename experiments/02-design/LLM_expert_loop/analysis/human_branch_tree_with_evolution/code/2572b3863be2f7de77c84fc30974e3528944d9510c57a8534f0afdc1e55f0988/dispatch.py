# DISPATCH_STRATEGY: Convert the artifact's preferred_rate into per-unit scarcity
# penalties for the *future* periods after the current order. The penalty is
# capped by an item-specific fallback-gap upper bound so stock is never priced
# above the value of avoiding fallback. Then solve an order-level assignment
# with augmented variable costs plus per-order box fees. Small-K problems use
# exact subset enumeration; larger-K problems use bounded facility-subset
# enumeration when cheap, otherwise greedy local improvement.

def _artifact_rates(artifact, K, I):
    try:
        if artifact is None:
            return np.zeros((K, I), dtype=np.float64)
        data = artifact_data(artifact, default=None)
        if not isinstance(data, dict):
            return np.zeros((K, I), dtype=np.float64)
        arr = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
            return np.zeros((K, I), dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return np.maximum(arr, 0.0)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)


def _compute_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    max_box = float(np.max(b)) if b.size else 0.0

    max_var_gap = 0.0
    if c.ndim == 3 and c.shape[0] > 1 and c.shape[1] > 0 and c.shape[2] > 0:
        real_c = c[1:, :, :]
        if real_c.size > 0:
            min_real = real_c.min(axis=0)
            gap = np.maximum(0.0, c[0] - min_real)
            max_var_gap = float(np.max(gap)) if gap.size else 0.0

    return max(max_var_gap + max_box, 1e-6)


def _build_augmented_costs(inst, S, items, j, rates, remaining, shadow_cap):
    K = inst.n_facilities
    aug = {}
    b0 = float(inst.b[0, j]) if getattr(inst, "b", None) is not None else 0.0

    for item in items:
        row = []
        c0 = float(inst.c[0, item, j])
        for k in range(K):
            base = float(inst.c[k, item, j])
            if k == 0:
                row.append(base)
                continue

            stock = float(S[k, item])
            if stock <= 1e-12:
                row.append(float("inf"))
                continue

            target = rates[k, item] * max(0, remaining)
            if target <= 1e-12:
                penalty = 0.0
            else:
                coverage = stock / target
                penalty = shadow_cap * max(0.0, 1.0 - coverage)

            item_cap = max(0.0, c0 - base + max(0.0, b0))
            if penalty > item_cap:
                penalty = item_cap

            row.append(base + penalty)
        aug[item] = row
    return aug


def _exact_assignment(items, K, aug, box):
    n = len(items)
    if n == 0:
        return {}

    eps = 1e-12

    if K <= 12:
        limit = 1 << K

        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + box[k]

        item_costs = []
        for item in items:
            row_aug = aug[item]
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                val = row_aug[k]
                arr[mask] = val if val < arr[prev] else arr[prev]
            item_costs.append(arr)

        best_mask = 0
        best_cost = float("inf")
        for mask in range(1, limit):
            total = box_sum[mask]
            if total >= best_cost:
                continue
            feasible = True
            for arr in item_costs:
                val = arr[mask]
                if val >= float("inf"):
                    feasible = False
                    break
                total += val
                if total >= best_cost:
                    feasible = False
                    break
            if feasible and total < best_cost - eps:
                best_cost = total
                best_mask = mask

        assignment = {}
        for item in items:
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = aug[item][k]
                if val < best_c - eps or (val <= best_c + eps and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
                m ^= lsb
            assignment[item] = best_k
        return assignment

    # Large K: bounded exact enumeration over facility subsets actually used.
    candidates = []
    for k in range(K):
        for item in items:
            if aug[item][k] < float("inf"):
                candidates.append(k)
                break

    if 0 not in candidates:
        candidates.insert(0, 0)
    candidates.sort()

    max_m = min(n, len(candidates))
    total_comb = 0
    comb = 1
    comb_limit = 30000
    for m in range(1, max_m + 1):
        comb = comb * (len(candidates) - m + 1) // m
        total_comb += comb
        if total_comb > comb_limit:
            return None

    best_cost = float("inf")
    best_assign = None

    for m in range(1, max_m + 1):
        for subset in itertools.combinations(candidates, m):
            assign = {}
            used = set()
            total = 0.0
            feasible = True

            for item in items:
                best_k = None
                best_v = float("inf")
                for k in subset:
                    v = aug[item][k]
                    if v >= float("inf"):
                        continue
                    if best_k is None or v < best_v - eps or (v <= best_v + eps and k > 0 and best_k == 0):
                        best_v = v
                        best_k = k

                if best_k is None:
                    feasible = False
                    break

                assign[item] = best_k
                used.add(best_k)
                total += best_v
                if total >= best_cost:
                    feasible = False
                    break

            if not feasible:
                continue

            for k in used:
                total += box[k]

            if total < best_cost - eps:
                best_cost = total
                best_assign = assign

    if best_assign is None:
        return {item: 0 for item in items}
    return best_assign


def _greedy_assignment(items, K, aug, box):
    eps = 1e-12

    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for item in items:
            total += aug[item][assign[item]]
        return total

    assignment = {}
    used = set()

    for item in items:
        best_k = 0
        best_c = float("inf")
        for k in range(K):
            val = aug[item][k]
            if val >= float("inf"):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_c - eps or (cand <= best_c + eps and k > 0 and best_k == 0):
                best_c = cand
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        for item in items:
            old = assignment[item]
            for k in range(K):
                if k == old:
                    continue
                if aug[item][k] >= float("inf"):
                    continue
                new_assign = assignment.copy()
                new_assign[item] = k
                new_cost = total_cost(new_assign)
                if new_cost < current - eps:
                    assignment = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assignment.values())
        best_merge_assign = None
        best_merge_cost = current

        for old_k in used_facs:
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assignment.copy()
                ok = True
                for item, k in assignment.items():
                    if k == old_k:
                        if aug[item][new_k] >= float("inf"):
                            ok = False
                            break
                        new_assign[item] = new_k
                if not ok:
                    continue
                new_cost = total_cost(new_assign)
                if new_cost < best_merge_cost - eps:
                    best_merge_cost = new_cost
                    best_merge_assign = new_assign

        if best_merge_assign is not None:
            assignment = best_merge_assign
            current = best_merge_cost
            improved = True

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = inst.n_facilities
    I = S.shape[1]
    items = list(inst.order_types[q])

    if not items:
        return {}

    rates = _artifact_rates(artifact, K, I)
    remaining = max(0, T - t - 1)
    shadow_cap = _compute_shadow_cap(inst)

    aug = _build_augmented_costs(inst, S, items, j, rates, remaining, shadow_cap)
    box = [float(inst.b[k, j]) for k in range(K)]

    assignment = _exact_assignment(items, K, aug, box)
    if assignment is None:
        assignment = _greedy_assignment(items, K, aug, box)

    if assignment is None or any(item not in assignment for item in items):
        return {item: 0 for item in items}

    return assignment