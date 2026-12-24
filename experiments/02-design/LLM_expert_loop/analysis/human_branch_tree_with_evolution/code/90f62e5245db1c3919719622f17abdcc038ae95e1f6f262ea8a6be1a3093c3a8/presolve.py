# PRESOLVE_PURPOSE: Provide a two-parameter future target schedule for each real facility-item.
# The schedule T(R) = base_rate*R + safety_stock*sqrt(R) is used by dispatch to compute a
# remaining-horizon protection target. It is fitted to a stochastic marginal-value approximation
# that combines first-choice demand, Poisson arrival variance, and the distribution of the best
# fixed-other replacement cost savings.
# ARTIFACT_DATA_SCHEMA: {"target_params": (2, K, I) float32 numpy array where K=inst.n_facilities
# and I=number of items; target_params[0,k,i]=base_rate for real facility k item i;
# target_params[1,k,i]=safety_stock coefficient for real facility k item i. Facility 0 entries are zero.
# "shadow_cap": float scalar auxiliary used as the maximum protection penalty scale.}


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j, stock=None):
    K = c.shape[0]
    n = len(items)

    if popcount is not None and box_sum_by_j is not None:
        limit = 1 << K
        box_sum = box_sum_by_j[j]

        item_best = []
        for item in items:
            arr = [float("inf")] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                prev = mask ^ lsb
                if stock is not None and k > 0 and stock[k, item] <= 1e-12:
                    val = float("inf")
                else:
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                pv = arr[prev]
                arr[mask] = val if val < pv else pv
            item_best.append(arr)

        best_mask = 0
        best_cost = float("inf")

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue
            total = box_sum[mask]
            if total >= best_cost:
                continue

            feasible = True
            for arr in item_best:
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

        assign = {}
        for item in items:
            best_k = 0
            best_v = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                if stock is not None and k > 0 and stock[k, item] <= 1e-12:
                    val = float("inf")
                else:
                    val = float(c[k, item, j]) + (float(lam[k, item]) if k > 0 else 0.0)
                if val < best_v - 1e-12 or (val <= best_v + 1e-12 and k > 0 and best_k == 0):
                    best_v = val
                    best_k = k
                m -= lsb
            assign[item] = best_k
        return assign

    # Greedy + local-search fallback for larger K.
    box = [float(b[k, j]) for k in range(K)]
    item_cost = []
    for k in range(K):
        row = []
        lam_k = lam[k] if k > 0 else None
        for item in items:
            if stock is not None and k > 0 and stock[k, item] <= 1e-12:
                row.append(float("inf"))
            else:
                val = float(c[k, item, j])
                if lam_k is not None:
                    val += float(lam_k[item])
                row.append(val)
        item_cost.append(row)

    def total_cost(a):
        used = set()
        total = 0.0
        for idx, k in a.items():
            used.add(k)
            total += item_cost[k][idx]
        for k in used:
            total += box[k]
        return total

    assign = {}
    used = set()
    for idx in range(n):
        best_k = 0
        best_v = float("inf")
        for k in range(K):
            v = item_cost[k][idx] + (0.0 if k in used else box[k])
            if v < best_v - 1e-12 or (v <= best_v + 1e-12 and k > 0 and best_k == 0):
                best_v = v
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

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
                cand = assign.copy()
                cand[idx] = k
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
            inds = [idx for idx, k in assign.items() if k == old_k]
            if not inds:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                cand = assign.copy()
                for idx in inds:
                    cand[idx] = new_k
                cost = total_cost(cand)
                if cost < current - 1e-12:
                    assign = cand
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[idx]: k for idx, k in assign.items()}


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


def _target_match(R, S, rate, value, cap, max_target):
    if R <= 0.0 or S <= 0.0:
        return 0.0

    mean = rate * R
    tail = _poisson_survival(mean, S)
    bid = min(value * tail, cap * 0.999999)

    if bid <= 1e-12:
        target = S
    else:
        target = S * cap / (cap - bid)

    if target < S:
        target = S
    if target > max_target:
        target = max_target
    return target


def _compute_bid_schedule(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    lam_prob = np.asarray(inst.lam, dtype=np.float64)

    K = S.shape[0]
    I = S.shape[1]
    J = lam_prob.shape[1]
    Q = len(inst.order_types)
    T = float(inst.T)

    orders = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            d = lam_prob[q, j] * T
            if d > 1e-12:
                orders.append((items, j, d))

    if not orders or T <= 1.0:
        return (
            np.zeros((2, K, I), dtype=np.float32),
            float(1e-6),
        )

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

    if K > 1:
        max_var_gap = float(np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0))))
    else:
        max_var_gap = 0.0
    max_box = float(np.max(b)) if b.size else 0.0
    max_cost_bound = max(max_var_gap + max_box, 1e-6)

    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)
    value_sq_sum = np.zeros((K, I), dtype=np.float64)
    value_weight = np.zeros((K, I), dtype=np.float64)

    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j, stock=S)
        used = set(assign.values())
        old_box = sum(float(b[k, j]) for k in used)

        count_by_facility = {}
        for kk in assign.values():
            count_by_facility[kk] = count_by_facility.get(kk, 0) + 1

        for item, k in assign.items():
            usage0[k, item] += d
            if k <= 0:
                continue

            U_minus = set(used)
            if count_by_facility.get(k, 0) <= 1:
                U_minus.discard(k)

            best_delta = float("inf")
            for l in range(K):
                if l == k:
                    continue
                if l != 0 and S[l, item] <= 1e-12:
                    continue

                new_used = set(U_minus)
                new_used.add(l)
                new_box = sum(float(b[h, j]) for h in new_used)
                box_delta = new_box - old_box
                delta = float(c[l, item, j]) - float(c[k, item, j]) + box_delta
                if delta < best_delta:
                    best_delta = delta

            saving = max(0.0, min(best_delta, max_cost_bound))
            value_sum[k, item] += d * saving
            value_sq_sum[k, item] += d * saving * saving
            value_weight[k, item] += d

    resource_value = np.zeros((K, I), dtype=np.float64)
    resource_std = np.zeros((K, I), dtype=np.float64)
    np.divide(value_sum, value_weight, out=resource_value, where=value_weight > 1e-12)
    np.divide(value_sq_sum, value_weight, out=resource_std, where=value_weight > 1e-12)
    resource_std = np.sqrt(np.maximum(0.0, resource_std - resource_value * resource_value))

    real_mask = (S[1:, :] > 1e-9) & (usage0[1:, :] > 1e-12) & (resource_value[1:, :] > 1e-12)
    if np.any(real_mask):
        means = resource_value[1:, :][real_mask]
        stds = resource_std[1:, :][real_mask]
        cap_candidates = means + 2.0 * stds
        shadow_cap = float(
            min(
                max_cost_bound,
                max(
                    1e-6,
                    float(np.percentile(cap_candidates, 90)),
                    float(np.max(means)),
                ),
            )
        )
    else:
        shadow_cap = float(max_cost_bound)

    target_params = np.zeros((2, K, I), dtype=np.float64)
    R0 = max(0.0, T - 1.0)

    if R0 <= 0.0:
        return target_params.astype(np.float32), shadow_cap

    for k in range(1, K):
        for i in range(I):
            stock0 = float(S[k, i])
            mu = float(usage0[k, i])
            val = float(resource_value[k, i])
            if stock0 <= 1e-9 or mu <= 1e-12 or val <= 1e-8:
                continue

            rate = mu / T
            R0f = float(R0)
            Rm = max(1.0, R0f * 0.5)
            expected_consumed = rate * (R0f - Rm)
            Sm = max(1.0, stock0 - expected_consumed)

            max_target = stock0 + 200.0 * max(stock0, rate * R0f, 1e-6)

            M0 = _target_match(R0f, stock0, rate, val, shadow_cap, max_target)
            Mm = _target_match(Rm, Sm, rate, val, shadow_cap, max_target)

            x0 = np.sqrt(R0f)
            x1 = np.sqrt(Rm)

            if abs(x0 - x1) < 1e-12:
                a = M0 / max(R0f, 1e-12)
                b = 0.0
            else:
                y0 = M0 / x0
                y1 = Mm / x1
                a = (y1 - y0) / (x1 - x0)
                b = y0 - a * x0

            if a < 0.0:
                a = 0.0
                b = M0 / max(x0, 1e-12)
            if b < 0.0:
                b = 0.0
                a = M0 / max(R0f, 1e-12)

            target_params[0, k, i] = a
            target_params[1, k, i] = b

    return target_params.astype(np.float32), shadow_cap


def presolve(inst):
    target_params, shadow_cap = _compute_bid_schedule(inst)

    data = {
        "target_params": target_params,
        "shadow_cap": shadow_cap,
    }

    return Artifact(
        id="two_param_protection_v1",
        description=(
            "Two-parameter protection-target schedules for real facility-item pairs. "
            "For a future horizon of R periods, the target is base_rate*R + safety_stock*sqrt(R). "
            "The schedule is fitted from first-choice Poisson demand and the distribution of "
            "fixed-other replacement savings, so dispatch can apply a stock-protection penalty "
            "scaled by shadow_cap."
        ),
        form=(
            "Artifact.data has keys: target_params (float32 array shape (2, K, I)) where "
            "K=inst.n_facilities and I=number of items; target_params[0,k,i] is base_rate for "
            "real facility k item i, target_params[1,k,i] is safety_stock for real facility k item i. "
            "Facility 0 entries are zero. shadow_cap (float scalar) is the maximum penalty scale. "
            "Dispatch should compute R=max(0,T-t-1), TARGET=target_params[0,k,i]*R + "
            "target_params[1,k,i]*sqrt(R), and penalize real use when stock is below TARGET."
        ),
        data=data,
    )