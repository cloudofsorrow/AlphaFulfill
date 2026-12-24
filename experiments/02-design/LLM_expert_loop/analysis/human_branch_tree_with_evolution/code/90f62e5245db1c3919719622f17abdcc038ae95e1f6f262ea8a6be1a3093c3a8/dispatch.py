# DISPATCH_STRATEGY: Build order-level adjusted per-item costs. For each real
# facility k and item i, add a protection penalty when current stock is below
# the artifact target target_params[0,k,i]*R + target_params[1,k,i]*sqrt(R),
# where R=max(0,T-t-1). The penalty is shadow_cap * max(0, target-stock)/target.
# Then solve the current order assignment minimizing adjusted variable costs
# plus per-order box fees, using exact subset enumeration when K<=12 and a
# greedy/local-search fallback otherwise.


def _extract_guidance(artifact, K, I):
    data = artifact_data(artifact, {})
    if not isinstance(data, dict):
        return np.zeros((2, K, I), dtype=np.float64), 0.0

    try:
        target_params = np.array(data.get("target_params"), dtype=np.float64)
        shadow_cap = float(data.get("shadow_cap"))
        if target_params.shape != (2, K, I):
            raise ValueError("bad target_params shape")
    except (TypeError, ValueError, AttributeError):
        return np.zeros((2, K, I), dtype=np.float64), 0.0

    if not np.all(np.isfinite(target_params)):
        target_params = np.nan_to_num(
            target_params, nan=0.0, posinf=0.0, neginf=0.0
        )

    target_params = np.maximum(target_params, 0.0)
    target_params[:, 0, :] = 0.0

    if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
        shadow_cap = 0.0

    return target_params, shadow_cap


def _protection_penalty(target_params, shadow_cap, S, R, k, item):
    if R <= 0 or k <= 0:
        return 0.0

    stock = float(S[k, item])
    if stock <= 1e-12:
        return 0.0

    base = float(target_params[0, k, item])
    safety = float(target_params[1, k, item])
    target = base * R + safety * np.sqrt(float(R))

    if not np.isfinite(target) or target <= 1e-12:
        return 0.0

    shortage = max(0.0, target - stock)
    return shadow_cap * shortage / target


def _exact_assignment(n, K, adj_cost, box):
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_best = []
    for pos in range(n):
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            v = adj_cost[k, pos]
            pv = arr[prev]
            arr[mask] = v if v < pv else pv
        item_best.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if box_sum[mask] >= best_cost:
            continue

        total = box_sum[mask]
        feasible = True

        for pos in range(n):
            v = item_best[pos][mask]
            if v >= float("inf") - 1.0:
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
        return {pos: 0 for pos in range(n)}

    assign = {}
    for pos in range(n):
        best_k = 0
        best_v = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            v = adj_cost[k, pos]
            if v < best_v - 1e-12 or (
                abs(v - best_v) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_v = v
                best_k = k
            m -= lsb
        assign[pos] = best_k

    return assign


def _greedy_assignment(n, K, adj_cost, box):
    assign = {}
    used = set()

    for pos in range(n):
        best_k = 0
        best_v = float("inf")
        for k in range(K):
            v = adj_cost[k, pos]
            if v >= float("inf") - 1.0:
                continue
            add = 0.0 if k in used else box[k]
            score = v + add
            if score < best_v - 1e-12 or (
                score <= best_v + 1e-12 and k > 0 and best_k == 0
            ):
                best_v = score
                best_k = k
        assign[pos] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = 0.0
        for pos, k in a.items():
            total += adj_cost[k, pos]
        for k in used_facs:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for pos in range(n):
            old = assign[pos]
            for k in range(K):
                if k == old:
                    continue
                if adj_cost[k, pos] >= float("inf") - 1.0:
                    continue
                cand = assign.copy()
                cand[pos] = k
                cost = total_cost(cand)
                if cost < current - 1e-12:
                    assign = cand
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign.values())
        for old_k in used_facs:
            positions = [pos for pos, k in assign.items() if k == old_k]
            if not positions:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                feasible = True
                for pos in positions:
                    if adj_cost[new_k, pos] >= float("inf") - 1.0:
                        feasible = False
                        break
                if not feasible:
                    continue
                cand = assign.copy()
                for pos in positions:
                    cand[pos] = new_k
                cost = total_cost(cand)
                if cost < current - 1e-12:
                    assign = cand
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def _solve_assignment(n, K, adj_cost, box):
    if n == 0:
        return {}
    if K <= 12:
        return _exact_assignment(n, K, adj_cost, box)
    return _greedy_assignment(n, K, adj_cost, box)


def dispatch(q, j, S, rng, artifact, t, T):
    K = int(inst.n_facilities)
    items = list(inst.order_types[q])
    n = len(items)

    if n == 0:
        return {}

    I = int(S.shape[1])
    target_params, shadow_cap = _extract_guidance(artifact, K, I)
    R = max(0, int(T) - int(t) - 1)

    adj_cost = np.full((K, n), float("inf"), dtype=np.float64)

    for pos, item in enumerate(items):
        adj_cost[0, pos] = float(inst.c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 1e-12:
                penalty = _protection_penalty(
                    target_params, shadow_cap, S, R, k, item
                )
                adj_cost[k, pos] = float(inst.c[k, item, j]) + penalty

    box = [float(inst.b[k, j]) for k in range(K)]
    assign_pos = _solve_assignment(n, K, adj_cost, box)

    return {items[pos]: int(k) for pos, k in assign_pos.items()}