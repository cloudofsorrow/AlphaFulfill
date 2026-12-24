# DISPATCH_STRATEGY: Convert the artifact's preferred_rate into per-unit scarcity
# penalties. The expected future target is preferred_rate[k,i] * max(0, T-t-1),
# and the penalty is based on the stock remaining AFTER the current assignment.
# This avoids protecting stock when no future periods remain and prices the
# marginal unit consumed. We then solve an order-level assignment with augmented
# variable costs plus the per-order box fees. For small candidate facility sets
# we use exact subset enumeration; otherwise a merged local-search greedy is used.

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


def _build_augmented_costs(inst, S, items, j, rates, t, T, shadow_cap):
    K = inst.n_facilities
    future_periods = max(0, T - t - 1)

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

            penalty = 0.0
            if future_periods > 0:
                target = rates[k, item] * future_periods
                if target > 1e-12:
                    stock_after = max(0.0, stock - 1.0)
                    coverage = stock_after / target
                    penalty = shadow_cap * max(0.0, 1.0 - coverage)

            row.append(base + penalty)
        aug[item] = row
    return aug


def _exact_assignment(items, K, aug, box, candidate_facs=None):
    if candidate_facs is None:
        facs = list(range(K))
    else:
        facs = [k for k in candidate_facs if 0 <= k < K]

    if 0 not in facs:
        facs.append(0)
    facs = sorted(set(facs))

    M = len(facs)
    limit = 1 << M

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        local = lsb.bit_length() - 1
        k = facs[local]
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_costs = []
    for item in items:
        row_aug = aug[item]
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            local = lsb.bit_length() - 1
            k = facs[local]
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

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    assignment = {}
    for item in items:
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            local = lsb.bit_length() - 1
            k = facs[local]
            val = aug[item][k]
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m ^= lsb
        assignment[item] = best_k

    return assignment


def _greedy_assignment(items, K, aug, box):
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
            if cand < best_c - 1e-12 or (cand <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = cand
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves.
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

        # Try to remove each currently used facility by reassigning all of its
        # items to the best remaining destinations (which may be different).
        used_facs = set(assignment.values())
        for old_k in used_facs:
            temp_assign = assignment.copy()
            ok = True

            for item in items:
                if assignment[item] != old_k:
                    continue

                best_dest = None
                best_dest_cost = float("inf")

                for k in range(K):
                    if k == old_k:
                        continue
                    if aug[item][k] >= float("inf"):
                        continue

                    cand_assign = temp_assign.copy()
                    cand_assign[item] = k
                    cand_cost = total_cost(cand_assign)

                    if cand_cost < best_dest_cost - 1e-12 or (
                        cand_cost <= best_dest_cost + 1e-12 and k > 0 and best_dest == 0
                    ):
                        best_dest_cost = cand_cost
                        best_dest = k

                if best_dest is None:
                    ok = False
                    break
                temp_assign[item] = best_dest

            if not ok:
                continue

            new_cost = total_cost(temp_assign)
            if new_cost < current - 1e-12:
                assignment = temp_assign
                current = new_cost
                improved = True

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = inst.n_facilities
    I = S.shape[1]
    items = list(inst.order_types[q])

    if not items:
        return {}

    rates = _artifact_rates(artifact, K, I)
    shadow_cap = _compute_shadow_cap(inst)

    aug = _build_augmented_costs(inst, S, items, j, rates, t, T, shadow_cap)
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 16:
        assignment = _exact_assignment(items, K, aug, box)
    else:
        # For large K restrict exact search to promising facilities, otherwise
        # fall back to the improved local-search greedy.
        candidates = {0}
        for item in items:
            row = aug[item]
            promising = []
            for k in range(1, K):
                val = row[k]
                if val < float("inf"):
                    promising.append((val, k))
            promising.sort()
            for _, k in promising[:4]:
                candidates.add(k)

        if len(candidates) <= 16:
            assignment = _exact_assignment(items, K, aug, box, candidates)
        else:
            assignment = _greedy_assignment(items, K, aug, box)

    return assignment