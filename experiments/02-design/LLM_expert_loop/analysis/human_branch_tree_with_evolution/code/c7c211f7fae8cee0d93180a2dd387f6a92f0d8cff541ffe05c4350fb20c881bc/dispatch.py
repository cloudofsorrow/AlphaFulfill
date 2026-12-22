# DISPATCH_STRATEGY: Use the preferred_rate Artifact as a per-period target for each
# real facility-item. Convert it into a per-unit stock-coverage penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * (T - t)))
# when the remaining target is positive. Then solve the current order-level assignment
# minimizing variable cost + coverage penalty + per-order box fee. Exact subset DP is
# used for K <= 12, and greedy/local-search otherwise. Invalid artifacts fall back to
# the same box-aware assignment with zero coverage penalties.

def _get_artifact_rates(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    pr = data.get("preferred_rate")
    if pr is None:
        return np.zeros((K, I), dtype=np.float64)

    pr = np.array(pr, dtype=np.float64, copy=True)
    if pr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.clip(pr, 0.0, None)
    pr[0, :] = 0.0
    return pr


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

    remaining = T - t
    if remaining < 1:
        remaining = 1

    for idx, item in enumerate(items):
        item_costs[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            if S[k, item] <= 1e-9:
                continue

            cost = float(c[k, item, j])
            rate = float(rates[k, item])

            if rate > 1e-12:
                target = rate * remaining
                if target > 1e-9:
                    coverage = float(S[k, item]) / target
                    if coverage < 1.0:
                        cost += shadow_cap * (1.0 - coverage)

            item_costs[k, idx] = cost

    return item_costs, box, items


def _exact_assignment(item_costs, box, K, n):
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
            best_cost = total if total < best_cost else best_cost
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


def _greedy_assignment(item_costs, box, K, n):
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            val = item_costs[k, idx] + (0.0 if k in used else box[k])
            if (val < best_cost - 1e-12
                    or (val <= best_cost + 1e-12 and k > 0 and best_k == 0)):
                best_cost = val
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    used = set(assign)
    current = sum(box[k] for k in used) + sum(
        item_costs[assign[idx], idx] for idx in range(n)
    )

    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if item_costs[k, idx] >= np.inf:
                    continue

                new_assign = assign.copy()
                new_assign[idx] = k

                used_new = set(new_assign)
                cost = sum(box[f] for f in used_new) + sum(
                    item_costs[new_assign[i], i] for i in range(n)
                )

                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign)
        for old_k in used_facs:
            indices = [idx for idx in range(n) if assign[idx] == old_k]
            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for idx in indices:
                    if item_costs[new_k, idx] >= np.inf:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assign.copy()
                for idx in indices:
                    new_assign[idx] = new_k

                used_new = set(new_assign)
                cost = sum(box[f] for f in used_new) + sum(
                    item_costs[new_assign[i], i] for i in range(n)
                )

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

    if K_actual <= 12:
        assign_list = _exact_assignment(item_costs, box, K_actual, n)
    else:
        assign_list = _greedy_assignment(item_costs, box, K_actual, n)

    return {items[idx]: int(assign_list[idx]) for idx in range(n)}