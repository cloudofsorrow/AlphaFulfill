# PRESOLVE_PURPOSE: Compute per-facility-item marginal inventory bid prices and the corresponding
# per-period Bernoulli usage probabilities under the fluid bid-price policy. The dispatch stage can
# use bid_price[k,i] as the value of one unit of stock and usage_prob[k,i] as the arrival probability
# for a finite-horizon Binomial stock-protection penalty. This representation avoids storing inflated
# target rates that can exceed one; usage probabilities are genuine probabilities.
# ARTIFACT_DATA_SCHEMA: {"bid_price": (K, I) float32 numpy array where K=inst.n_facilities and
# I=number of items; "usage_prob": (K, I) float32 numpy array with real-facility expected per-period
# Bernoulli usage probabilities; "shadow_cap": float auxiliary scale; "item_ids": (I,) int32;
# "facility_ids": (K,) int32. Facility 0 entries are zero.}


def _solve_order_assignment(c, b, items, j, lam, popcount=None, box_sum=None):
    K = c.shape[0]
    n = len(items)
    box = [float(b[k, j]) for k in range(K)]
    vc = [[float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0) for item in items]
          for k in range(K)]

    if popcount is not None and box_sum is not None:
        limit = 1 << K

        item_mins = []
        for idx in range(n):
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                val = vc[k][idx]
                arr[mask] = val if val < arr[prev] else arr[prev]
            item_mins.append(arr)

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
                v = item_mins[idx][mask]
                if not np.isfinite(v):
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

        assign = {}
        for idx, item in enumerate(items):
            best_k = 0
            best_v = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = vc[k][idx]
                if val < best_v - 1e-12 or (val <= best_v + 1e-12 and k > 0 and best_k == 0):
                    best_v = val
                    best_k = k
                m ^= lsb
            assign[item] = best_k
        return assign

    # Greedy with local search fallback.
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            if not np.isfinite(vc[k][idx]):
                continue
            cand = vc[k][idx] + (0.0 if k in used else box[k])
            if cand < best_cost - 1e-12 or (cand <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = cand
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_set = set()
        total = 0.0
        for idx in range(n):
            k = a[idx]
            used_set.add(k)
            total += vc[k][idx]
        for k in used_set:
            total += box[k]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 12:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                if not np.isfinite(vc[k][idx]):
                    continue
                new = list(assign)
                new[idx] = k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign)
        for old_k in used_facs:
            old_indices = [idx for idx, kk in enumerate(assign) if kk == old_k]
            if not old_indices:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(not np.isfinite(vc[new_k][idx]) for idx in old_indices):
                    continue
                new = list(assign)
                for idx in old_indices:
                    new[idx] = new_k
                cost = total_cost(new)
                if cost < current - 1e-12:
                    assign = new
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(n)}


def _binomial_survival(T, p, stock):
    """P(Binomial(round(T), p) >= stock), clipped to [0,1]."""
    if T <= 1e-12 or p <= 1e-12:
        return 0.0
    if stock <= 0.0:
        return 1.0

    n = int(round(float(T)))
    if n <= 0:
        return 0.0

    h = int(np.ceil(float(stock) - 1e-12))
    if h <= 0:
        return 1.0
    if h > n:
        return 0.0
    if p >= 1.0 - 1e-15:
        return 1.0 if h <= n else 0.0

    mean = n * p
    var = mean * (1.0 - p)

    if n <= 300:
        log1mp = np.log1p(-p)
        logp = np.log(p)
        logpmf = n * log1mp
        pmf = np.exp(logpmf)
        cdf = pmf
        for x in range(1, h):
            logpmf += np.log(n - x + 1) - np.log(x) + logp - log1mp
            pmf = np.exp(logpmf)
            cdf += pmf
            if cdf > 1.0 - 1e-15:
                break
        return max(0.0, min(1.0, 1.0 - cdf))

    if var <= 1e-12:
        return 1.0 if h <= int(round(mean)) else 0.0

    if h > mean + 12.0 * np.sqrt(var) + 20.0:
        return 0.0

    z = (h - 0.5 - mean) / np.sqrt(var)
    ax = abs(z) / np.sqrt(2.0)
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
    normal_cdf = cdf_abs if z >= 0 else 1.0 - cdf_abs
    return max(0.0, min(1.0, 1.0 - normal_cdf))


def _compute_bid_prices(inst, max_iter=360, tail_avg=90):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    shadow_cap = float(max(max_var_gap + max_box, 1e-6))

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = lam_prob[q, j] * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders:
        return (
            np.zeros((K, I), dtype=np.float32),
            np.zeros((K, I), dtype=np.float32),
            shadow_cap,
        )

    popcount = None
    box_sums = None
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sums = []
        for j in range(J):
            box = [float(b[k, j]) for k in range(K)]
            bs = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                bs[mask] = bs[mask ^ lsb] + box[k]
            box_sums.append(bs)

    # First-choice assignment and marginal replacement saving.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    prob_usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        p_order = d / T
        assign = _solve_order_assignment(
            c, b, items, j, lam_zero, popcount, box_sums[j] if box_sums is not None else None
        )
        used = set(assign.values())
        box_j = [float(b[k, j]) for k in range(K)]
        old_box = sum(box_j[k] for k in used)

        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            usage0[k, item] += d
            prob_usage0[k, item] += p_order
            if k <= 0:
                continue

            U_minus = set(used)
            if count_by_facility.get(k, 0) <= 1:
                U_minus.discard(k)

            best_increment = float("inf")
            for l in range(K):
                if l == k:
                    continue
                if l != 0 and S[l, item] <= 1e-12:
                    continue
                if not np.isfinite(c[l, item, j]):
                    continue

                cand_used = set(U_minus)
                cand_used.add(l)
                box_delta = sum(box_j[kk] for kk in cand_used) - old_box
                delta_l = float(c[l, item, j]) - float(c[k, item, j]) + box_delta
                if delta_l < best_increment:
                    best_increment = delta_l

            saving = max(0.0, float(best_increment)) if np.isfinite(best_increment) else 0.0
            value_sum[k, item] += d * saving
            value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)

    # Finite-period safety-stock bid prices.
    lam_stoch = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        for k in range(1, K):
            for i in range(I):
                p = prob_usage0[k, i]
                stock = S[k, i]
                val = resource_value[k, i]
                if p > 1e-12 and stock > 1e-9 and val > 1e-12:
                    tail = _binomial_survival(T, float(p), float(stock))
                    if tail > 1e-12:
                        lam_stoch[k, i] = min(val * tail, shadow_cap)

    # Lagrangian fluid iteration.
    lam = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        lam[1:, :] = np.clip(lam_stoch[1:, :], 1e-4 * shadow_cap, shadow_cap)
        lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap

    avg_usage = np.zeros((K, I), dtype=np.float64)
    avg_lam = np.zeros((K, I), dtype=np.float64)
    tail_start = max_iter - tail_avg

    for it in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for items, j, d in orders:
            assign = _solve_order_assignment(
                c, b, items, j, lam, popcount, box_sums[j] if box_sums is not None else None
            )
            for item, k in assign.items():
                usage[k, item] += d

        if K > 1:
            violation = usage[1:, :] - S[1:, :]
            scale = np.maximum(S[1:, :], 1.0)
            rel = np.clip(violation / scale, -1.5, 1.5)
            step = 0.7 / np.sqrt(1.0 + it)
            lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, shadow_cap)
            lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap

        if it >= tail_start:
            avg_usage += usage
            avg_lam += lam

    avg_usage /= tail_avg
    avg_lam /= tail_avg

    bid_price = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        bid_price[1:, :] = np.clip(
            np.maximum(avg_lam[1:, :], lam_stoch[1:, :]), 0.0, shadow_cap
        )

    usage_prob = avg_usage / T
    usage_prob = np.clip(usage_prob, 0.0, 1.0)
    usage_prob[0, :] = 0.0

    return (
        bid_price.astype(np.float32),
        usage_prob.astype(np.float32),
        shadow_cap,
    )


def presolve(inst):
    bid_price, usage_prob, shadow_cap = _compute_bid_prices(inst)

    K = bid_price.shape[0]
    I = bid_price.shape[1]

    data = {
        "bid_price": bid_price,
        "usage_prob": usage_prob,
        "shadow_cap": shadow_cap,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="g013_bidprice_usage_v1",
        description=(
            "Per-facility-item marginal inventory bid prices and their associated per-period "
            "Bernoulli usage probabilities under the fluid bid-price policy. bid_price[k,i] is the "
            "expected value of one unit of stock; usage_prob[k,i] is a valid per-period demand "
            "probability for a Binomial future-demand tail in dispatch. Facility 0 entries are zero."
        ),
        form=(
            "Artifact.data has keys: bid_price (float32 array shape (K, I), K=inst.n_facilities, "
            "I=number of items), usage_prob (float32 array shape (K, I)), shadow_cap (float), "
            "item_ids (int32 array shape (I,)), facility_ids (int32 array shape (K,)). "
            "bid_price and usage_prob use facility-major, item-minor ordering."
        ),
        data=data,
    )