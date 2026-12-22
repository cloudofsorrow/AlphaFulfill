# PRESOLVE_PURPOSE: Provide a compact per-facility-item policy table containing:
#   - bid_price: estimated marginal value of one unit of real facility inventory
#   - target_rate: expected per-period use of real facility k for item i under a
#     capacity-aware deterministic fluid assignment
#   - safety_rate: one standard deviation of Bernoulli demand, so dispatch can use
#     target = target_rate*remaining + safety_rate*sqrt(remaining)
# This gives the online dispatcher a scarcity-adjusted cost signal without copying raw instance data.
# ARTIFACT_DATA_SCHEMA: {
#   "policy": (K, I, 3) float32 numpy array where K=inst.n_facilities, I=number of items.
#       policy[:, :, 0] = per-unit bid price for real facility stock (0 for fallback row).
#       policy[:, :, 1] = expected arrival-rate of usage per period for facility/item.
#       policy[:, :, 2] = safety_rate = sqrt(target_rate*(1-target_rate)) for Bernoulli demand.
#   "item_ids": (I,) int32 numpy array.
#   "facility_ids": (K,) int32 numpy array.
# }

def _compute_shadow_caps(c, b, K):
    I = c.shape[1]
    caps = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return caps

    b0 = np.asarray(b[0], dtype=np.float64)
    for k in range(1, K):
        bk = np.asarray(b[k], dtype=np.float64)
        box_effect = float(np.max(np.maximum(b0, bk)))

        var_gap = np.max(np.maximum(0.0, c[0] - c[k]), axis=1)
        caps[k, :] = var_gap + box_effect

    caps = np.maximum(caps, 1e-6)
    caps[0, :] = 0.0
    return caps


def _assign_exact(c, b, items, j, lam, popcount, box_sum_by_j):
    K = c.shape[0]
    n = len(items)
    if n == 0:
        return {}

    limit = 1 << K
    box_sum = np.asarray(box_sum_by_j[j], dtype=np.float64)

    item_costs = np.full((n, limit), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        arr = np.full(limit, np.inf, dtype=np.float64)
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb

            val = float(c[k, item, j])
            if k > 0:
                val += float(lam[k, item])

            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs[idx] = arr

    total = box_sum.copy()
    for arr in item_costs:
        total += arr

    for mask in range(1, limit):
        if popcount[mask] > n:
            total[mask] = np.inf

    best_mask = int(np.argmin(total))
    if not np.isfinite(total[best_mask]) or best_mask == 0:
        return {item: 0 for item in items}

    assign = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = np.inf
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1

            val = float(c[k, item, j])
            if k > 0:
                val += float(lam[k, item])

            if val < best_c:
                best_c = val
                best_k = k
            m -= lsb

        assign[item] = int(best_k)

    return assign


def _assign_greedy(c, b, items, j, lam):
    K = c.shape[0]
    n = len(items)

    eff = np.full((n, K), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            eff[idx, k] = float(c[k, item, j])
            if k > 0:
                eff[idx, k] += float(lam[k, item])

    box = [float(b[k, j]) for k in range(K)]

    assign = np.zeros(n, dtype=np.int64)
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = np.inf
        for k in range(K):
            val = eff[idx, k] + (box[k] if k not in used else 0.0)
            if val < best_cost:
                best_cost = val
                best_k = k
        assign[idx] = int(best_k)
        used.add(int(best_k))

    def total_cost(a):
        used_facs = set(int(x) for x in a)
        total = sum(box[k] for k in used_facs)
        for idx in range(n):
            total += eff[idx, a[idx]]
        return total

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
                new_a = assign.copy()
                new_a[idx] = k
                cost = total_cost(new_a)

                if cost < current - 1e-12:
                    assign = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = list(set(int(x) for x in assign))
        for old_k in used_facs:
            items_old = [idx for idx in range(n) if assign[idx] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_a = assign.copy()
                for idx in items_old:
                    new_a[idx] = new_k

                cost = total_cost(new_a)
                if cost < current - 1e-12:
                    assign = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: int(assign[idx]) for idx in range(n)}


def _solve_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    if popcount is not None and box_sum_by_j is not None:
        return _assign_exact(c, b, items, j, lam, popcount, box_sum_by_j)
    return _assign_greedy(c, b, items, j, lam)


def _compute_policy(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K, I = S.shape
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = float(lam_prob[q, j]) * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders:
        policy = np.zeros((K, I, 3), dtype=np.float32)
        return policy, np.arange(I, dtype=np.int32), np.arange(K, dtype=np.int32)

    popcount = None
    box_sum_by_j = None
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sum_by_j = []
        for j in range(J):
            box = [float(b[k, j]) for k in range(K)]
            bs = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                bs[mask] = bs[mask ^ lsb] + box[k]
            box_sum_by_j.append(bs)

    caps = _compute_shadow_caps(c, b, K)

    lam = np.zeros((K, I), dtype=np.float64)

    def compute_usage(lam_):
        usage = np.zeros_like(lam_)
        for items, j, d in orders:
            assign = _solve_assignment(c, b, items, j, lam_, popcount, box_sum_by_j)
            for item, k in assign.items():
                usage[k, item] += d
        return usage

    usage0 = compute_usage(lam)

    if K > 1:
        rel = np.clip(
            (usage0[1:, :] - S[1:, :]) / np.maximum(S[1:, :], 1.0),
            0.0,
            1.0,
        )
        lam[1:, :] = 0.5 * caps[1:, :] * rel

    avg_lam = np.zeros_like(lam)
    max_iter = 120
    burn = 50

    for it in range(max_iter):
        usage = compute_usage(lam)

        sub = usage - S
        sub[0, :] = 0.0

        step = 0.3 / (1.0 + 0.03 * it)

        if K > 1:
            grad = np.clip(sub[1:, :] / max(T, 1e-6), -1.0, 1.0)
            lam[1:, :] = np.clip(
                lam[1:, :] + step * caps[1:, :] * grad,
                0.0,
                caps[1:, :],
            )

        lam[0, :] = 0.0

        if it >= burn:
            avg_lam += lam

    count = max(1, max_iter - burn)
    lam_final = avg_lam / count
    lam_final[0, :] = 0.0

    usage_final = compute_usage(lam_final)

    target_rate = usage_final / max(T, 1e-6)
    target_rate = np.clip(target_rate, 0.0, 1.0)
    target_rate[0, :] = 0.0

    safety_rate = np.sqrt(np.maximum(target_rate * (1.0 - target_rate), 0.0))
    safety_rate[0, :] = 0.0

    policy = np.zeros((K, I, 3), dtype=np.float32)
    policy[:, :, 0] = lam_final
    policy[0, :, 0] = 0.0
    policy[:, :, 1] = target_rate
    policy[0, :, 1] = 0.0
    policy[:, :, 2] = safety_rate
    policy[0, :, 2] = 0.0

    return policy, np.arange(I, dtype=np.int32), np.arange(K, dtype=np.int32)


def presolve(inst):
    policy, item_ids, facility_ids = _compute_policy(inst)

    data = {
        "policy": policy,
        "item_ids": item_ids,
        "facility_ids": facility_ids,
    }

    return Artifact(
        id="policy_bidprice_target",
        description=(
            "Per-facility-item inventory policy table. channel 0 is an estimated bid price "
            "per unit of real stock, channel 1 is expected per-period usage, and channel 2 "
            "is a Bernoulli safety-rate so dispatch can form a remaining-horizon target "
            "target = rate*n + safety_rate*sqrt(n)."
        ),
        form=(
            "Artifact.data keys: policy float32 array shape (K,I,3), "
            "item_ids int32 array shape (I,), facility_ids int32 array shape (K,). "
            "policy[:,:,0] = bid price; policy[:,:,1] = expected usage rate; "
            "policy[:,:,2] = safety_rate. Fallback row 0 is all zeros."
        ),
        data=data,
    )