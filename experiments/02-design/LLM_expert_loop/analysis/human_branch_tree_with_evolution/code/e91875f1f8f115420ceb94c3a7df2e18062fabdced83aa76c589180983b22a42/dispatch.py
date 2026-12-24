# DISPATCH_STRATEGY: For the current order, choose facilities by minimizing
# immediate variable cost + per-order box fees plus an inventory protection
# penalty. The penalty for using a real facility's item is
# artifact protection[k,i,1] * Poisson-probability that remaining future demand
# for that facility-item is at least the current stock. Future horizon uses
# max(0, T - t - 1), so the observed current order is not counted and no
# inventory penalty is applied in the final period.
def _poisson_survival(mean, stock):
    if mean <= 1e-12:
        return 0.0
    stock = float(stock)
    if stock <= 0.0:
        return 1.0

    std = np.sqrt(mean)
    if stock > mean + 12.0 * std + 20.0:
        return 0.0

    if mean > 200.0:
        z = (stock - 0.5 - mean) / std

        def normal_cdf(x):
            ax = abs(x) / np.sqrt(2.0)
            t = 1.0 / (1.0 + 0.3275911 * ax)
            a1 = 0.254829592
            a2 = -0.284496736
            a3 = 1.421413741
            a4 = -1.453152027
            a5 = 1.061405429
            poly = a5 * t + a4
            poly = poly * t + a3
            poly = poly * t + a2
            poly = poly * t + a1
            poly *= t
            erf_abs = 1.0 - poly * np.exp(-ax * ax)
            cdf_abs = 0.5 * (1.0 + erf_abs)
            return cdf_abs if x >= 0 else 1.0 - cdf_abs

        return max(0.0, min(1.0, 1.0 - normal_cdf(z)))

    limit = int(np.floor(stock - 1.0))
    if limit < 0:
        return 1.0

    log_pmf = -mean
    pmf = np.exp(log_pmf)
    cdf = pmf
    for x in range(1, limit + 1):
        log_pmf += np.log(mean / x)
        pmf = np.exp(log_pmf)
        cdf += pmf
        if cdf > 1.0 - 1e-15:
            break
    return max(0.0, min(1.0, 1.0 - cdf))


def _valid_protection(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    prot = data.get("protection")
    if not isinstance(prot, np.ndarray):
        return None
    if prot.ndim != 3 or prot.shape[0] != K or prot.shape[1] != I or prot.shape[2] != 2:
        return None
    return prot


def _build_opportunity(S, prot, items, H):
    K = S.shape[0]
    I = S.shape[1]
    opp = np.zeros((K, I), dtype=np.float64)
    if prot is None or H <= 0.0:
        return opp

    for k in range(1, K):
        for i in items:
            stock = float(S[k, i])
            if stock <= 1e-9:
                continue

            rate = float(prot[k, i, 0])
            shortage = float(prot[k, i, 1])
            if not np.isfinite(rate) or rate <= 1e-12:
                continue
            if not np.isfinite(shortage) or shortage <= 1e-12:
                continue

            mean = rate * H
            p = _poisson_survival(mean, stock)
            if p > 1e-12:
                opp[k, i] = shortage * p

    return opp


def _exact_assignment(cost_by_k, box, n):
    K = len(cost_by_k)
    limit = 1 << K

    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            best_val = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = cost_by_k[k][idx]
                if val < best_val:
                    best_val = val
                m ^= lsb

            if not np.isfinite(best_val):
                feasible = False
                break

            total += best_val
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return [0] * n

    assign = [0] * n
    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = cost_by_k[k][idx]
            if val < best_val - 1e-12 or (val <= best_val + 1e-12 and k > 0 and best_k == 0):
                best_val = val
                best_k = k
            m ^= lsb
        assign[idx] = best_k

    return assign


def _greedy_assignment(cost_by_k, box, n):
    K = len(cost_by_k)
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = -1
        best_cost = float("inf")
        for k in range(K):
            val = cost_by_k[k][idx]
            if not np.isfinite(val):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        if best_k < 0:
            best_k = 0
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set()
        total = 0.0
        for idx, k in enumerate(a):
            used_facs.add(k)
            total += cost_by_k[k][idx]
        for k in used_facs:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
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
            idxs = [idx for idx, k in enumerate(assign) if k == old_k]
            if not idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for idx in idxs:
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
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = S.shape[1]

    future_periods = max(0.0, float(T) - float(t) - 1.0)

    prot = _valid_protection(artifact, K, I)
    opp = _build_opportunity(S, prot, items, future_periods)

    cost_by_k = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0:
                val = float(inst.c[k, item, j])
            elif float(S[k, item]) <= 1e-9:
                val = float("inf")
            else:
                val = float(inst.c[k, item, j]) + opp[k, item]
            row.append(val)
        cost_by_k.append(row)

    box = [float(inst.b[k, j]) for k in range(K)]
    n = len(items)

    if K <= 12:
        assign_idx = _exact_assignment(cost_by_k, box, n)
    else:
        assign_idx = _greedy_assignment(cost_by_k, box, n)

    return {item: int(assign_idx[idx]) for idx, item in enumerate(items)}