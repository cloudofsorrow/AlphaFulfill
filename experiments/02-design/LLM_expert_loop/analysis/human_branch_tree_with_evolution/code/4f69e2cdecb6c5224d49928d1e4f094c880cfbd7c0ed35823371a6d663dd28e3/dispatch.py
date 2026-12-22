# DISPATCH_STRATEGY: For the current order, solve an order-level assignment that adds a future-shortage penalty to each real-facility item use. The penalty is shortage_cost[k,i] times the probability that future preferred demand for (k,i) over the remaining T-t periods reaches the current stock before consumption. This makes dispatch avoid consuming scarce units when the artifact indicates high future shortage cost. Assignment accounts for per-order box fees.

def _artifact_arrays(artifact, K, I):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    sc = data.get("shortage_cost")
    pr = data.get("preferred_rate")
    if sc is None or pr is None:
        return None

    try:
        sc = np.asarray(sc, dtype=np.float64)
        pr = np.asarray(pr, dtype=np.float64)
    except Exception:
        return None

    if sc.shape != (K, I) or pr.shape != (K, I):
        return None
    if not (np.isfinite(sc).all() and np.isfinite(pr).all()):
        return None

    # True artifact values are nonnegative and preferred_rate is a per-period probability.
    sc = np.maximum(sc, 0.0)
    pr = np.clip(pr, 0.0, 1.0)
    return sc, pr


def _binom_tail_ge(n, p, s):
    """P(Binomial(n, p) >= s), used as the shortage probability."""
    if s <= 0:
        return 1.0
    if n <= 0 or s > n:
        return 0.0

    p = min(max(float(p), 0.0), 1.0)
    if p <= 1e-15:
        return 0.0
    if p >= 1.0:
        return 1.0 if s <= n else 0.0

    if n <= 120:
        q = 1.0 - p
        cdf = 0.0
        term = math.exp(n * math.log(q))
        cdf += term

        if s == 1:
            return max(0.0, 1.0 - min(1.0, cdf))

        ratio = p / q
        for k in range(1, int(s)):
            term *= (n - k + 1) / k * ratio
            cdf += term
            if cdf >= 1.0:
                break

        return max(0.0, 1.0 - min(1.0, cdf))

    mu = n * p

    if mu <= 30.0:
        if s > mu + 15.0 * math.sqrt(max(mu, 1e-6)) + 10.0:
            return 0.0

        cdf = 0.0
        term = math.exp(-mu)
        cdf += term
        for k in range(1, int(s)):
            term *= mu / k
            cdf += term
            if term < 1e-15 and k > mu:
                break

        return max(0.0, 1.0 - min(1.0, cdf))

    sigma = math.sqrt(mu * (1.0 - p))
    z = (s - 0.5 - mu) / sigma
    if z > 8.0:
        return 0.0
    if z < -8.0:
        return 1.0
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _exact_order_assignment(inst, items, j, adj_costs):
    K = inst.n_facilities
    n_items = len(items)
    box = [float(inst.b[k][j]) for k in range(K)]

    best_cost = float("inf")
    best_idx_assign = None

    for mask in range(1, 1 << K):
        box_sum = 0.0
        for k in range(K):
            if mask & (1 << k):
                box_sum += box[k]
                if box_sum >= best_cost:
                    break

        if box_sum >= best_cost:
            continue

        total = box_sum
        feasible = True
        idx_assign = {}

        for idx in range(n_items):
            best_k = -1
            best_c = float("inf")

            for k in range(K):
                if mask & (1 << k):
                    cv = adj_costs[k][idx]
                    if cv < best_c:
                        best_c = cv
                        best_k = k

            if best_k < 0 or not np.isfinite(best_c):
                feasible = False
                break

            idx_assign[idx] = best_k
            total += best_c
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost:
            best_cost = total
            best_idx_assign = idx_assign

    if best_idx_assign is None:
        best_idx_assign = {idx: 0 for idx in range(n_items)}

    return {items[idx]: best_idx_assign[idx] for idx in range(n_items)}


def _greedy_order_assignment(inst, items, j, adj_costs):
    K = inst.n_facilities
    n = len(items)
    box = [float(inst.b[k][j]) for k in range(K)]

    assign = {}
    used = set()

    # Initial incremental greedy.
    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            cv = adj_costs[k][idx]
            if not np.isfinite(cv):
                continue
            add_box = 0.0 if k in used else box[k]
            cost = cv + add_box
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx in range(n):
            v = adj_costs[a[idx]][idx]
            if not np.isfinite(v):
                return float("inf")
            total += v
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 6:
        improved = False
        passes += 1

        # Single-item facility moves.
        for idx in range(n):
            old_k = assign[idx]
            for k in range(K):
                if k == old_k:
                    continue
                cv = adj_costs[k][idx]
                if not np.isfinite(cv):
                    continue

                new_assign = assign.copy()
                new_assign[idx] = k
                nc = total_cost(new_assign)
                if nc < current - 1e-9:
                    assign = new_assign
                    current = nc
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Reassign all items from one facility to another.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [idx for idx in range(n) if assign[idx] == old_k]
            if not items_old:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                new_assign = assign.copy()
                feasible = True
                for idx in items_old:
                    if not np.isfinite(adj_costs[new_k][idx]):
                        feasible = False
                        break
                    new_assign[idx] = new_k

                if not feasible:
                    continue

                nc = total_cost(new_assign)
                if nc < current - 1e-9:
                    assign = new_assign
                    current = nc
                    improved = True
                    break

            if improved:
                break

    return {items[idx]: assign[idx] for idx in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = inst.n_facilities
    Snp = np.asarray(S)
    I = Snp.shape[1]

    arrays = _artifact_arrays(artifact, K, I)
    remaining = max(0, int(T - t))

    adj_costs = []
    for k in range(K):
        row = []
        for i in items:
            c = float(inst.c[k][i][j])

            if k == 0:
                row.append(c)
                continue

            stock = int(Snp[k, i])
            if stock <= 0:
                row.append(float("inf"))
                continue

            penalty = 0.0
            if arrays is not None and remaining > 0:
                sc = float(arrays[0][k, i])
                pr = float(arrays[1][k, i])
                if sc > 0.0 and pr > 0.0:
                    penalty = sc * _binom_tail_ge(remaining, pr, stock)

            row.append(c + penalty)

        adj_costs.append(row)

    if K <= 12:
        return _exact_order_assignment(inst, items, j, adj_costs)
    return _greedy_order_assignment(inst, items, j, adj_costs)