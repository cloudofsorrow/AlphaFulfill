# DISPATCH_STRATEGY: Use the artifact's preferred_rate as expected per-period demand
# by facility/item. For each real facility/item, estimate the probability that consuming
# one unit now will cause a future shortage using a binomial-survival model. The future
# penalty is the order-level marginal cost of not having that unit, computed from static
# no-inventory assignments and including box-fee sharing exactly. The current order is
# then assigned at order level, including per-order box fees for used facilities.

def _get_preferred_rate(artifact, K, I):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    rate = data.get("preferred_rate")
    if rate is None:
        return np.zeros((K, I), dtype=np.float64)

    if not isinstance(rate, (list, tuple, np.ndarray)):
        return np.zeros((K, I), dtype=np.float64)

    try:
        arr = np.asarray(rate, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((K, I), dtype=np.float64)

    if arr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.maximum(arr, 0.0)
    arr = np.minimum(arr, 1.0)
    return arr


def _solve_order_assignment(inst, items, j, forbid_item=None, forbid_k=None):
    items = list(items)
    if not items:
        return {}

    K = inst.n_facilities
    c = inst.c
    b = inst.b
    n_items = len(items)

    item_costs = [[c[k][item][j] for item in items] for k in range(K)]
    box = [b[k][j] for k in range(K)]

    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for item in items:
            total += c[assign[item]][item][j]
        return total

    if K <= 12:
        limit = 1 << K
        best_cost = float("inf")
        best_assign = None

        for mask in range(1, limit):
            total = 0.0
            feasible = True
            assign = {}

            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                total += box[k]
                if total >= best_cost:
                    feasible = False
                    break
                m -= lsb

            if not feasible:
                continue

            for idx, item in enumerate(items):
                best_k = None
                best_c = float("inf")
                m = mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    if forbid_item is not None and item == forbid_item and k == forbid_k:
                        m -= lsb
                        continue
                    cv = item_costs[k][idx]
                    if cv < best_c:
                        best_c = cv
                        best_k = k
                    m -= lsb

                if best_k is None:
                    feasible = False
                    break

                total += best_c
                assign[item] = best_k
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost:
                best_cost = total
                best_assign = assign

        if best_assign is None:
            return {item: 0 for item in items}
        return best_assign

    # Greedy assignment for larger K.
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = None
        best_cost = float("inf")
        for k in range(K):
            if forbid_item is not None and item == forbid_item and k == forbid_k:
                continue
            cost = item_costs[k][idx] + (0.0 if k in used else box[k])
            if cost < best_cost:
                best_cost = cost
                best_k = k
        if best_k is None:
            best_k = 0
        assign[item] = best_k
        used.add(best_k)

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old_k = assign[item]
            for k in range(K):
                if k == old_k:
                    continue
                if forbid_item is not None and item == forbid_item and k == forbid_k:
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
            items_old = [i for i in items if assign[i] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                if any(forbid_item is not None and i == forbid_item and new_k == forbid_k
                       for i in items_old):
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign


def _compute_effective_costs(inst, S_arr, items, j, preferred_rate, remaining):
    K, I = S_arr.shape
    n = len(items)
    remaining = int(max(0, remaining))

    eff = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        eff[0, idx] = float(inst.c[0][item][j])

    if remaining <= 0:
        for idx, item in enumerate(items):
            for k in range(1, K):
                if S_arr[k, item] > 0:
                    eff[k, idx] = float(inst.c[k][item][j])
        return eff

    lam = np.asarray(inst.lam)
    Q = len(inst.order_types)
    J = lam.shape[1]
    order_items_cache = [list(inst.order_types[qq]) for qq in range(Q)]

    def _binomial_survival(n_trials, p, s):
        if s <= 0:
            return 1.0
        if n_trials <= 0 or p <= 1e-15:
            return 0.0
        if s > n_trials:
            return 0.0

        p = min(max(float(p), 0.0), 1.0)
        if p >= 1.0 - 1e-12:
            return 1.0

        mu = n_trials * p
        sigma = math.sqrt(n_trials * p * (1.0 - p))

        if sigma <= 1e-12:
            return 0.0 if s > mu else 1.0

        if s > mu + 12.0 * max(1.0, sigma):
            return 0.0
        if s < mu - 12.0 * max(1.0, sigma):
            return 1.0

        if s > 200 or sigma > 12.0:
            z = (s - 0.5 - mu) / sigma
            if z > 6.0:
                return 0.0
            if z < -6.0:
                return 1.0
            return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))

        q = 1.0 - p
        term = math.pow(q, n_trials)
        cdf = term
        for d in range(1, int(s)):
            term *= (n_trials - d + 1) * p / (d * q)
            cdf += term
            if term < 1e-15 and cdf > 1.0 - 1e-12:
                break

        if cdf > 1.0:
            cdf = 1.0
        return 1.0 - cdf

    def _marginal_delta(items_f, jj, orig, item, k_orig):
        used_others = set()
        for it in items_f:
            if it == item:
                continue
            used_others.add(orig[it])

        orig_item_cost = float(inst.c[k_orig][item][jj])
        if k_orig not in used_others:
            orig_item_cost += float(inst.b[k_orig][jj])

        best_new = float("inf")
        for l in range(K):
            if l == k_orig:
                continue
            cost = float(inst.c[l][item][jj])
            if l not in used_others:
                cost += float(inst.b[l][jj])
            if cost < best_new:
                best_new = cost

        return max(0.0, best_new - orig_item_cost)

    future_keys = set()
    for item in items:
        for qq, order_items in enumerate(order_items_cache):
            if item not in order_items:
                continue
            for jj in range(J):
                if lam[qq, jj] > 1e-15:
                    future_keys.add((qq, jj))

    orig_cache = {}
    for qq, jj in future_keys:
        orig_cache[(qq, jj)] = _solve_order_assignment(
            inst, order_items_cache[qq], jj
        )

    pen = np.zeros((K, n), dtype=np.float64)
    rate_sum = np.zeros((K, n), dtype=np.float64)

    for idx, item in enumerate(items):
        for (qq, jj), orig in orig_cache.items():
            if item not in order_items_cache[qq]:
                continue

            rate = float(lam[qq, jj])
            if rate <= 1e-15:
                continue

            k_orig = orig.get(item)
            if k_orig is None or k_orig == 0:
                continue
            if S_arr[k_orig, item] <= 0:
                continue

            delta = _marginal_delta(
                order_items_cache[qq], jj, orig, item, k_orig
            )
            pen[k_orig, idx] += rate * delta
            rate_sum[k_orig, idx] += rate

    for idx, item in enumerate(items):
        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            base = float(inst.c[k][item][j])
            lam_k = float(preferred_rate[k, item])

            sp = 0.0
            if lam_k > 1e-12:
                sp = _binomial_survival(
                    remaining, lam_k, int(S_arr[k, item])
                )

            if rate_sum[k, idx] > 1e-15:
                avg_pen = pen[k, idx] / rate_sum[k, idx]
            elif lam_k > 1e-12:
                avg_pen = max(
                    0.0,
                    float(inst.c[0][item][j])
                    + float(inst.b[0][j])
                    - base,
                )
            else:
                avg_pen = 0.0

            eff[k, idx] = base + sp * avg_pen

    return eff


def _assign_order(inst, items, j, eff, candidates):
    candidates = list(candidates)
    if 0 not in candidates:
        candidates.insert(0, 0)

    if len(candidates) <= 16:
        n_c = len(candidates)
        limit = 1 << n_c
        box_by_pos = [float(inst.b[k][j]) for k in candidates]
        best_mask = None
        best_cost = float("inf")
        n_items = len(items)

        for mask in range(1, limit):
            box_sum = 0.0
            m = mask
            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                box_sum += box_by_pos[pos]
                if box_sum >= best_cost:
                    break
                m -= lsb

            if box_sum >= best_cost:
                continue

            total = box_sum
            feasible = True

            for idx in range(n_items):
                best_c = float("inf")
                m = mask
                while m:
                    lsb = m & -m
                    pos = lsb.bit_length() - 1
                    cv = eff[candidates[pos], idx]
                    if cv < best_c:
                        best_c = cv
                    m -= lsb

                if best_c >= float("inf"):
                    feasible = False
                    break

                total += best_c
                if total >= best_cost:
                    feasible = False
                    break

            if feasible and total < best_cost:
                best_cost = total
                best_mask = mask

        if best_mask is None:
            return {item: 0 for item in items}

        allocation = {}
        for idx, item in enumerate(items):
            best_k = 0
            best_c = float("inf")
            m = best_mask
            while m:
                lsb = m & -m
                pos = lsb.bit_length() - 1
                k = candidates[pos]
                cv = eff[k, idx]
                if cv < best_c:
                    best_c = cv
                    best_k = k
                m -= lsb
            allocation[item] = int(best_k)

        return allocation

    # Greedy order-level improvement for larger candidate sets.
    cands = list(candidates)
    if 0 not in cands:
        cands.append(0)

    item_indices = {item: idx for idx, item in enumerate(items)}
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in cands:
            v = eff[k, idx]
            if not np.isfinite(v):
                continue
            add_box = 0.0 if k in used else float(inst.b[k][j])
            cost = v + add_box
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(float(inst.b[k][j]) for k in used_facs)
        for item in items:
            idx = item_indices[item]
            k = a[item]
            v = eff[k, idx]
            if not np.isfinite(v):
                return float("inf")
            total += v
        return total

    current = total_cost(assign)
    improved = True
    passes = 0
    max_passes = 5

    while improved and passes < max_passes:
        improved = False
        passes += 1

        for item in items:
            old_k = assign[item]
            idx = item_indices[item]
            for k in cands:
                if k == old_k:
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
            items_old = [i for i in items if assign[i] == old_k]
            if not items_old:
                continue
            for new_k in cands:
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for item in items_old:
                    new_assign[item] = new_k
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
    S_arr = np.asarray(S)
    K, I = S_arr.shape

    preferred_rate = _get_preferred_rate(artifact, K, I)
    items = list(inst.order_types[q])
    if not items:
        return {}

    remaining = max(0, T - t - 1)
    eff = _compute_effective_costs(
        inst, S_arr, items, j, preferred_rate, remaining
    )

    if K <= 14:
        candidates = list(range(K))
    else:
        candidates = {0}
        per_item_top = 8

        for idx in range(len(items)):
            vals = []
            for k in range(1, K):
                v = eff[k, idx]
                if np.isfinite(v):
                    vals.append((v, k))
            vals.sort(key=lambda x: x[0])
            for _, k in vals[:per_item_top]:
                candidates.add(k)

        group_vals = []
        for k in range(1, K):
            total = float(inst.b[k][j])
            ok = True
            for idx in range(len(items)):
                v = eff[k, idx]
                if not np.isfinite(v):
                    ok = False
                    break
                total += v
            if ok:
                group_vals.append((total, k))

        group_vals.sort(key=lambda x: x[0])
        for _, k in group_vals[:10]:
            candidates.add(k)

        candidates = list(candidates)
        if 0 not in candidates:
            candidates.insert(0, 0)

    return _assign_order(inst, items, j, eff, candidates)