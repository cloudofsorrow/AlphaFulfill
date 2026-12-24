# DISPATCH_STRATEGY:
# The artifact supplies preferred_rate[k,i], a per-period target usage rate for each
# real facility k and item i. At dispatch time we convert that rate into a remaining-
# horizon target preferred_rate[k,i] * (T - t). If current stock is below target, we
# charge an opportunity penalty up to a global shadow cap. The raw penalty is
# shadow_cap * (1 - S/target), but it is clipped by a per-facility/item opportunity
# cap estimated from c[0,i,j]-c[k,i,j] plus the fallback box fee, preventing over-
# penalisation of items with small real-vs-fallback savings. The augmented item costs
# plus per-order box fees are then solved by exact subset enumeration when the set of
# feasible candidate facilities is small, and by a greedy local-search assignment
# otherwise. If the artifact is missing or invalid, the policy degrades to immediate
# cost-and-stock order assignment.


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


def _compute_penalties(inst, preferred_rate, S, remaining):
    K, I = int(S.shape[0]), int(S.shape[1])
    penalties = np.zeros((K, I), dtype=float)

    if K <= 1 or preferred_rate is None:
        return penalties

    c = np.asarray(inst.c, dtype=float)
    b = np.asarray(inst.b, dtype=float)

    c_real_min = np.min(c[1:, :, :], axis=0)
    gap = np.maximum(0.0, c[0, :, :] - c_real_min)
    max_var_gap = float(np.max(gap)) if gap.size else 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    b0 = b[0, :] if b.shape[0] > 0 else np.array([0.0])
    max_b0 = float(np.max(b0)) if b0.size else 0.0

    rate = np.asarray(preferred_rate, dtype=float)
    target = rate * float(max(1, int(remaining)))
    stock = np.asarray(S, dtype=float)

    for k in range(1, K):
        for i in range(I):
            tgt = target[k, i]
            if tgt <= 1e-10:
                continue

            cov = stock[k, i] / tgt
            if cov >= 1.0:
                continue

            var_save = c[0, i, :] - c[k, i, :]
            max_var_save = float(np.max(np.maximum(var_save, 0.0)))
            value_cap = max(max_var_save + max_b0, 0.0)

            raw = shadow_cap * min(1.0, 1.0 - cov)
            penalties[k, i] = min(raw, value_cap)

    return penalties


def _solve_exact_subset(items, aug, box, candidates):
    L = len(candidates)
    n = len(items)
    if n == 0:
        return {}

    local_box = [box[orig] for orig in candidates]
    local_cost = []
    for orig in candidates:
        local_cost.append([aug[orig][idx] for idx in range(n)])

    limit = 1 << L
    pop = [0] * limit
    box_sum = [0.0] * limit

    for mask in range(1, limit):
        lsb = mask & -mask
        k_local = lsb.bit_length() - 1
        pop[mask] = pop[mask ^ lsb] + 1
        box_sum[mask] = box_sum[mask ^ lsb] + local_box[k_local]

    item_costs = []
    for idx in range(n):
        arr = [float("inf")] * limit
        arr[0] = float("inf")
        for mask in range(1, limit):
            lsb = mask & -mask
            k_local = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = local_cost[k_local][idx]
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
            k_local = lsb.bit_length() - 1
            val = local_cost[k_local][idx]
            orig = candidates[k_local]
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and orig > 0 and best_k == 0):
                best_val = val
                best_k = orig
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

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for item, k in a.items():
            idx = item_to_idx[item]
            val = aug[k][idx]
            if val >= float("inf"):
                return float("inf")
            total += val
        return total

    current = total_cost(assign)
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
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {int(item): int(k) for item, k in assign.items()}


def _solve_assignment(items, aug, box):
    K = len(box)
    n = len(items)

    candidates = set()
    for idx in range(n):
        for k in range(K):
            if aug[k][idx] < float("inf"):
                candidates.add(k)

    candidates = list(candidates)
    if len(candidates) <= 12:
        return _solve_exact_subset(items, aug, box, candidates)
    return _solve_greedy(items, aug, box)


def dispatch(q, j, S, rng, artifact, t, T):
    q = int(q)
    j = int(j)
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = int(S.shape[0])
    I = int(S.shape[1])

    preferred_rate = _extract_preferred_rate(artifact, S)
    remaining = max(1, int(T) - int(t))
    penalties = _compute_penalties(inst, preferred_rate, S, remaining)

    aug = [[float("inf")] * len(items) for _ in range(K)]
    box = [float(inst.b[k, j]) for k in range(K)]

    for idx, item in enumerate(items):
        for k in range(K):
            if k == 0:
                aug[k][idx] = float(inst.c[k, item, j])
            elif float(S[k, item]) > 0:
                aug[k][idx] = float(inst.c[k, item, j]) + float(penalties[k, item])

    allocation = _solve_assignment(items, aug, box)

    for item in items:
        if item not in allocation:
            allocation[item] = 0
        else:
            allocation[item] = int(allocation[item])

    return allocation