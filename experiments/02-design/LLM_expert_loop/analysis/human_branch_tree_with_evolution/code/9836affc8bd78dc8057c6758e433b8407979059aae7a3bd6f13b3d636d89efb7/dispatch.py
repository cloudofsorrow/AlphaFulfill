# DISPATCH_STRATEGY: Use the preferred_rate Artifact as a per-period target for each
# real facility-item. For the current order and region, the local scarcity scale is
# max(0, largest fallback-to-real variable saving among in-stock options) + largest box fee.
# Future periods are T-t-1 (periods after the current arrival). The opportunity penalty is
# a 50/50 mix of:
#   (1) deterministic coverage ramp old = scale * clip(1 - S / (rate * future_periods), 0, 1)
#   (2) normal-tail shortage-probability hazard anchored to initial stock pressure,
#       with the expected arrival rate capped by the item's actual per-period arrival
#       probability from inst.lam.
# Then solve the order-level assignment minimizing variable cost + coverage penalties
# plus each used facility's per-order box fee. Exact subset DP for K<=12; otherwise
# greedy/local-search. Invalid artifacts fall back to zero coverage penalties as a whole signal.

def _get_artifact_rates(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    pr = data.get("preferred_rate")
    if pr is None:
        return np.zeros((K, I), dtype=np.float64)

    try:
        pr = np.array(pr, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError):
        return np.zeros((K, I), dtype=np.float64)

    if pr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    # Whole-signal fallback: any non-finite or negative value invalidates the artifact.
    if not np.all(np.isfinite(pr)) or np.any(pr < 0.0):
        return np.zeros((K, I), dtype=np.float64)

    pr = np.clip(pr, 0.0, None)
    pr[0, :] = 0.0
    return pr


def _item_arrival_rates(inst, items):
    lam = np.asarray(inst.lam, dtype=np.float64)

    if lam.ndim == 2:
        q_rate = np.sum(lam, axis=1)
    else:
        q_rate = lam

    rates = {}
    for i in items:
        total = 0.0
        for q, order_items in enumerate(inst.order_types):
            if i in order_items:
                total += float(q_rate[q])
        rates[i] = total
    return rates


def _compute_dynamic_penalties(inst, q, j, S, rates, t, T):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)

    K = c.shape[0]
    I = c.shape[1]
    items = list(inst.order_types[q])

    penalties = np.zeros((K, I), dtype=np.float64)

    # Periods after the current order can still have arrivals.
    future_periods = max(T - t - 1, 0)

    # Local scarcity scale for the current order and region.
    max_diff = 0.0
    for i in items:
        c0 = float(c[0, i, j])
        for k in range(1, K):
            if S[k, i] > 1e-9:
                diff = c0 - float(c[k, i, j])
                if diff > max_diff:
                    max_diff = diff

    max_box = 0.0
    for k in range(K):
        bk = float(b[k, j])
        if bk > max_box:
            max_box = bk

    scale = max_diff + max_box
    if scale < 1e-6:
        scale = 1e-6

    item_arrival = _item_arrival_rates(inst, items)
    Tf = float(T)

    for i in items:
        arrival_rate = item_arrival.get(i, 0.0)

        for k in range(1, K):
            if S[k, i] <= 1e-9:
                continue

            s = float(S[k, i])
            s0 = float(S0[k, i])
            r = float(rates[k, i])

            old = 0.0
            if future_periods > 0 and r > 1e-12:
                target = r * future_periods
                if target > 1e-9:
                    old = scale * max(0.0, 1.0 - s / target)
                    if old > scale:
                        old = scale

            penalty = old

            # Practical per-period expected usage for the normal tail. If the
            # presolve rate is an inflated scarcity signal, cap by the item's
            # actual maximum arrival probability per period.
            u = min(r, arrival_rate) if arrival_rate > 1e-12 else 0.0

            price0 = scale * max(0.0, 1.0 - s0 / max(r * Tf, 1e-12))

            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * Tf
                muc = u * future_periods

                if mu0 > 1e-12:
                    z0 = (s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12))
                    p0 = 0.5 * math.erfc(z0)
                else:
                    p0 = 0.0

                if muc > 1e-12:
                    zc = (s - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12))
                    pc = 0.5 * math.erfc(zc)
                else:
                    pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                if hazard < 0.0:
                    hazard = 0.0

                penalty = 0.5 * old + 0.5 * hazard

            penalties[k, i] = penalty

    return penalties


def _build_item_costs(inst, q, j, S, rates, t, T):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    items = list(inst.order_types[q])
    K = c.shape[0]
    n = len(items)

    box = [float(b[k, j]) for k in range(K)]
    item_costs = np.full((K, n), np.inf, dtype=np.float64)

    penalties = _compute_dynamic_penalties(inst, q, j, S, rates, t, T)

    for idx, item in enumerate(items):
        item_costs[0, idx] = float(c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 1e-9:
                item_costs[k, idx] = float(c[k, item, j]) + float(penalties[k, item])

    return item_costs, box, items


def _solve_order_assignment(item_costs, box):
    K, n = item_costs.shape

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

    # K > 12: greedy with local search.
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            if item_costs[k, idx] >= np.inf:
                continue
            val = item_costs[k, idx] + (0.0 if k in used else box[k])
            if (val < best_cost - 1e-12
                    or (val <= best_cost + 1e-12 and k > 0 and best_k == 0)):
                best_cost = val
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        return sum(box[k] for k in set(a)) + sum(
            item_costs[a[idx], idx] for idx in range(n)
        )

    current = total_cost(assign)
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

    assign_list = _solve_order_assignment(item_costs, box)

    return {items[idx]: int(assign_list[idx]) for idx in range(len(items))}