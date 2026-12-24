# DISPATCH_STRATEGY: Convert the artifact's preferred_rate into per-unit scarcity
# penalties using the prescribed stock-coverage formula
#     penalty = shadow_cap * max(0, 1 - stock / (preferred_rate * (T - t))).
# Then solve the order-level assignment with these augmented variable costs plus
# the per-order box fees. For K <= 12 we use exact mask enumeration with a
# tie-break that prefers fewer opened facilities; for K > 12 we use a randomized
# multi-start greedy local search. The true artifact is the primary signal;
# malformed/missing artifacts fall back to zero rates, i.e. myopic cost+box.

def _load_rates(artifact, K, I):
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
            gap = np.maximum(0.0, c[0, :, :] - min_real)
            max_var_gap = float(np.max(gap)) if gap.size else 0.0

    return max(max_var_gap + max_box, 1e-6)


def _build_augmented_costs(inst, S, items, j, rates, remaining, shadow_cap):
    K = inst.n_facilities
    aug = {}
    for item in items:
        row = []
        for k in range(K):
            base = float(inst.c[k, item, j])
            if k == 0:
                row.append(base)
                continue

            stock = float(S[k, item])
            if stock <= 1e-12:
                row.append(float("inf"))
                continue

            target = rates[k, item] * max(remaining, 1)
            if target <= 1e-12:
                penalty = 0.0
            else:
                coverage = stock / target
                penalty = shadow_cap * max(0.0, 1.0 - coverage)
            row.append(base + penalty)
        aug[item] = row
    return aug


def _solve_assignment(items, K, aug, box, rng):
    if K <= 12:
        limit = 1 << K

        popcount = [0] * limit
        box_sum = [0.0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)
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
            if popcount[mask] > len(items):
                continue

            total = box_sum[mask]
            if total > best_cost + 1e-9:
                continue

            feasible = True
            for arr in item_costs:
                val = arr[mask]
                if val >= float("inf"):
                    feasible = False
                    break
                total += val
                if total > best_cost + 1e-9:
                    feasible = False
                    break

            if feasible:
                if total < best_cost - 1e-9 or (
                    total <= best_cost + 1e-9 and popcount[mask] < popcount[best_mask]
                ):
                    best_cost = total
                    best_mask = mask

        if best_mask == 0:
            return {item: 0 for item in items}

        assignment = {}
        for item in items:
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = aug[item][k]
                if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = val
                    best_k = k
                m ^= lsb
            assignment[item] = best_k
        return assignment

    # K > 12: randomized multi-start greedy local search.
    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for item in items:
            total += aug[item][assign[item]]
        return total

    def greedy_improve(order_items):
        assignment = {}
        used = set()
        for item in order_items:
            best_k = 0
            best_c = float("inf")
            for k in range(K):
                val = aug[item][k]
                if val >= float("inf"):
                    continue
                cand = val + (0.0 if k in used else box[k])
                if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                    best_c = cand
                    best_k = k
            assignment[item] = best_k
            used.add(best_k)

        current = total_cost(assignment)
        improved = True
        passes = 0

        while improved and passes < 10:
            improved = False
            passes += 1

            # single-item moves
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
                    if new_cost < current - 1e-12:
                        assignment = new_assign
                        current = new_cost
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            # facility-merge moves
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
                    if new_cost < best_merge_cost - 1e-12:
                        best_merge_cost = new_cost
                        best_merge_assign = new_assign

            if best_merge_assign is not None:
                assignment = best_merge_assign
                current = best_merge_cost
                improved = True

        return assignment, current

    best_assignment, best_cost = greedy_improve(items)
    for _ in range(3):
        shuffled = items[:]
        rng.shuffle(shuffled)
        cand, cand_cost = greedy_improve(shuffled)
        if cand_cost < best_cost - 1e-12:
            best_assignment = cand
            best_cost = cand_cost

    return best_assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = inst.n_facilities
    I = S.shape[1]
    items = list(inst.order_types[q])

    if not items:
        return {}

    rates = _load_rates(artifact, K, I)
    remaining = max(1, T - t)
    shadow_cap = _compute_shadow_cap(inst)

    aug = _build_augmented_costs(inst, S, items, j, rates, remaining, shadow_cap)
    box = [float(inst.b[k, j]) for k in range(K)]

    return _solve_assignment(items, K, aug, box, rng)