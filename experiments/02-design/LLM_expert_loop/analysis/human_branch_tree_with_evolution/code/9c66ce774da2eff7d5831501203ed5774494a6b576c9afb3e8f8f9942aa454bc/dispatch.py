# DISPATCH_STRATEGY: Use the preferred_rate Artifact as a per-period target rate for each real
# facility-item. For the current order, build an order-specific scale from the current
# fallback-to-real variable-cost gaps and region box fees. For each available real facility-item,
# compute a coverage penalty old = scale * max(0, 1 - S/(rate*max(T-t,0))). When the item is
# initially scarce under the planning rate, compute an initial-price-anchored normal-tail shortage
# probability and blend the current remaining-horizon shortage probability to form the final
# penalty: penalty = 0.5*old + 0.5*min(scale, price0*pc/max(p0,1e-6)). Facility 0 has no penalty.
# Then solve the exact/current box-aware order-level assignment minimizing variable cost + penalty
# + per-order box fees.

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

    if not np.all(np.isfinite(arr)):
        return zeros
    if np.any(arr < -1e-12):
        return zeros

    arr = np.clip(arr, 0.0, None)
    arr[0, :] = 0.0
    return arr


def _compute_order_scale(inst, items, j, S):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    scale = 1e-6

    for item in items:
        c0 = float(c[0, item, j])
        for k in range(1, K):
            if float(S[k, item]) > 1e-9:
                diff = c0 - float(c[k, item, j])
                if diff > scale:
                    scale = diff

    if b.ndim >= 2 and b.shape[1] > j:
        max_box = float(np.max(b[:, j])) if b.shape[0] > 0 else 0.0
    else:
        max_box = float(np.max(b)) if b.size else 0.0

    if max_box > scale:
        scale = max_box

    return max(scale, 1e-6)


def _build_item_costs(inst, q, j, S, rates, t, T):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    items = list(inst.order_types[q])
    K = c.shape[0]
    n = len(items)

    box = [float(b[k, j]) for k in range(K)]
    item_costs = np.full((K, n), np.inf, dtype=np.float64)

    scale = _compute_order_scale(inst, items, j, S)

    remaining_old = max(T - t, 0)
    remaining_future = max(T - t - 1, 0)
    T_float = float(T)
    T_for_u = max(T_float, 1.0)

    for idx, item in enumerate(items):
        item_costs[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            s = float(S[k, item])
            if s <= 1e-9:
                continue

            rate = float(rates[k, item])
            if rate <= 1e-12 or remaining_old <= 0:
                old = 0.0
            else:
                target_old = rate * float(remaining_old)
                coverage = s / target_old
                old = scale * max(0.0, 1.0 - coverage)

            penalty = old

            if rate > 1e-12:
                s0 = float(inst.S[k, item])
                u = min(rate, s0 / T_for_u)
                price0 = scale * max(0.0, 1.0 - s0 / max(rate * T_float, 1e-12))

                if price0 > 1e-9 and u > 1e-12:
                    mu0 = u * T_float
                    muc = u * float(remaining_future)

                    p0 = 0.5 * math.erfc(
                        (s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12))
                    )

                    if muc > 0.0:
                        pc = 0.5 * math.erfc(
                            (s - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12))
                        )
                    else:
                        pc = 0.0

                    hazard = min(scale, price0 * pc / max(p0, 1e-6))
                    penalty = 0.5 * old + 0.5 * hazard

            item_costs[k, idx] = float(c[k, item, j]) + penalty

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

    item_costs, box, items = _build_item_costs(
        inst, q, j, S_arr, rates, t, T
    )

    K_actual = item_costs.shape[0]
    n = item_costs.shape[1]

    assign_list = _solve_assignment(item_costs, box, K_actual, n)

    return {items[idx]: int(assign_list[idx]) for idx in range(n)}