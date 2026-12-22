# DISPATCH_STRATEGY: Use the preferred_rate Artifact as a per-period target for each
# real facility-item for the remaining *future* periods after the current arrival.
# Convert it into a per-unit stock-coverage penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# when remaining future target is positive. Then solve the current order-level
# assignment minimizing variable cost + coverage penalty + per-order box fee.
# Exact subset DP is used for K <= 12. For K > 12 a box-aware greedy with
# single moves, swaps, and facility-merge moves is used. Invalid artifacts fall
# back to the same box-aware assignment with zero coverage penalties.

def _get_artifact_rates(artifact, K, I):
    zeros = np.zeros((K, I), dtype=np.float64)
    if artifact is None:
        return zeros

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return zeros

    pr = data.get("preferred_rate")
    if pr is None:
        return zeros

    try:
        arr = np.array(pr, dtype=np.float64, copy=True)
    except Exception:
        return zeros

    if arr.shape != (K, I):
        return zeros

    # Whole-signal fallback: if any entry is non-finite or meaningfully negative,
    # treat the artifact as invalid and use zero penalties.
    if not np.all(np.isfinite(arr)):
        return zeros
    if np.any(arr < -1e-12):
        return zeros

    arr = np.clip(arr, 0.0, None)
    arr[0, :] = 0.0
    return arr


def _compute_shadow_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    K = c.shape[0]

    if K > 1:
        min_real = np.min(c[1:, :, :], axis=0)
        max_var_gap = float(np.max(np.maximum(0.0, c[0, :, :] - min_real)))
    else:
        max_var_gap = 0.0

    b = np.asarray(inst.b, dtype=np.float64)
    max_box = float(np.max(b)) if b.size else 0.0
    return max(max_var_gap + max_box, 1e-6)


def _build_item_costs(inst, q, j, S, rates, shadow_cap, t, T):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    items = list(inst.order_types[q])
    K = c.shape[0]
    n = len(items)

    box = [float(b[k, j]) for k in range(K)]
    item_costs = np.full((K, n), np.inf, dtype=np.float64)

    # The current order has already arrived, so future arrivals occur in the
    # periods after the current one.
    remaining = max(0, T - t - 1)

    for idx, item in enumerate(items):
        item_costs[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 1e-9:
                continue

            cost = float(c[k, item, j])
            rate = float(rates[k, item])

            if rate > 1e-12 and remaining > 0:
                target = rate * remaining
                if target > stock:
                    coverage = stock / target
                    if coverage < 1.0:
                        cost += shadow_cap * (1.0 - coverage)

            item_costs[k, idx] = cost

    return item_costs, box, items


def _solve_assignment(item_costs, box, K, n):
    if K <= 12:
        limit = 1 << K

        popcount = [0] * limit
        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            popcount[mask] = popcount[prev] + 1
            box_sum[mask] = box_sum[prev] + box[k]

        min_arrs = []
        for idx in range(n):
            arr = [np.inf] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                v = item_costs[k, idx]
                arr[mask] = v if v < arr[prev] else arr[prev]
            min_arrs.append(arr)

        best_mask = 0
        best_cost = np.inf

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue

            total = box_sum[mask]
            if total >= best_cost:
                continue

            feasible = True
            for arr in min_arrs:
                v = arr[mask]
                if v >= np.inf:
                    feasible = False
                    break
                total += v
                if total >= best_cost:
                    feasible = False
                    break

            if not feasible:
                continue

            better = best_mask == 0
            if not better:
                if total < best_cost - 1e-12:
                    better = True
                elif abs(total - best_cost) <= 1e-12:
                    if (best_mask & 1) != 0 and (mask & 1) == 0:
                        better = True
                    elif ((best_mask & 1) == (mask & 1)
                          and popcount[mask] < popcount[best_mask]):
                        better = True

            if better:
                best_cost = total
                best_mask = mask

        if best_mask == 0:
            return [0] * n

        assign = [0] * n
        for idx in range(n):
            best_k = 0
            best_c = np.inf
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                v = item_costs[k, idx]
                if (v < best_c - 1e-12
                        or (v <= best_c + 1e-12 and k > 0 and best_k == 0)):
                    best_c = v
                    best_k = k
                m ^= lsb
            assign[idx] = best_k

        return assign

    # K > 12: box-aware greedy/local-search.
    def total_cost(a):
        return sum(box[k] for k in set(a)) + sum(
            float(item_costs[a[idx], idx]) for idx in range(n)
        )

    def greedy_initial():
        a = [0] * n
        used = set()
        for idx in range(n):
            best_k = 0
            best_val = np.inf
            for k in range(K):
                val = float(item_costs[k, idx])
                if not np.isfinite(val):
                    continue
                val += 0.0 if k in used else box[k]
                if (val < best_val - 1e-12
                        or (val <= best_val + 1e-12 and k > 0 and best_k == 0)):
                    best_val = val
                    best_k = k
            a[idx] = best_k
            used.add(best_k)
        return a

    assign = greedy_initial()
    current = total_cost(assign)

    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Single-item relocation.
        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(float(item_costs[k, idx])):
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

        # Swap two items assigned to different facilities.
        for i in range(n):
            for l in range(i + 1, n):
                if assign[i] == assign[l]:
                    continue

                new_assign = assign.copy()
                new_assign[i], new_assign[l] = new_assign[l], new_assign[i]

                if (not np.isfinite(float(item_costs[new_assign[i], i]))
                        or not np.isfinite(float(item_costs[new_assign[l], l]))):
                    continue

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

        # Move all items currently using one facility to another facility.
        used_facs = set(assign)
        for old_k in used_facs:
            indices = [idx for idx in range(n) if assign[idx] == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for idx in indices:
                    if not np.isfinite(float(item_costs[new_k, idx])):
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for idx in indices:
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
    c = np.asarray(inst.c, dtype=np.float64)
    K = c.shape[0]
    I = c.shape[1]

    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)

    rates = _get_artifact_rates(artifact, K, I)
    shadow_cap = _compute_shadow_cap(inst)

    item_costs, box, items = _build_item_costs(
        inst, q, j, S_arr, rates, shadow_cap, t, T
    )

    K_actual = item_costs.shape[0]
    n = item_costs.shape[1]

    assign_list = _solve_assignment(item_costs, box, K_actual, n)

    return {items[idx]: int(assign_list[idx]) for idx in range(n)}