# PRESOLVE_PURPOSE: Provide order-level marginal shortage costs per real facility and item, plus the static preferred arrival rate needed to turn those costs into a time- and stock-dependent inventory penalty.
# ARTIFACT_DATA_SCHEMA: {"shortage_cost": (K,I) float32 numpy array where K=inst.n_facilities, I=number of items; shortage_cost[k,i] is the expected cost increase if one future order that would have used facility k for item i must be served without that facility. "preferred_rate": (K,I) float32 numpy array; preferred_rate[k,i] is the expected number of arriving orders per period that use facility k for item i in the uncapacitated order-level cost-minimizing assignment. "item_ids": (I,) int32 numpy array. "facility_ids": (K,) int32 numpy array. Facility 0 shortage_cost is zero.}


def _exact_assignment(inst, items, j, item_costs):
    K = inst.n_facilities
    n_items = len(items)
    box = [float(inst.b[k][j]) for k in range(K)]

    best_mask = None
    best_cost = float("inf")

    limit = 1 << K
    for mask in range(1, limit):
        box_sum = 0.0
        m = mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            box_sum += box[k]
            if box_sum >= best_cost:
                break
            m -= lsb

        if box_sum >= best_cost:
            continue

        total = box_sum
        feasible = True

        for idx in range(n_items):
            min_c = float("inf")
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                cv = item_costs[k][idx]
                if cv < min_c:
                    min_c = cv
                m -= lsb

            if min_c >= float("inf"):
                feasible = False
                break

            total += min_c
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost:
            best_cost = total
            best_mask = mask

    if best_mask is None:
        assignment = {item: 0 for item in items}
        best_cost = box[0] + sum(item_costs[0][idx] for idx in range(n_items))
        return assignment, best_cost

    assignment = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            cv = item_costs[k][idx]
            if cv < best_c:
                best_c = cv
                best_k = k
            m -= lsb
        assignment[item] = int(best_k)

    return assignment, best_cost


def _greedy_assignment(inst, items, j, item_costs):
    K = inst.n_facilities
    n_items = len(items)

    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            v = item_costs[k][idx]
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
        total = float(sum(inst.b[k][j] for k in used_facs))
        for idx, item in enumerate(items):
            v = item_costs[a[item]][idx]
            if not np.isfinite(v):
                return float("inf")
            total += v
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old_k = assign[item]
            for k in range(K):
                if k == old_k:
                    continue
                v = item_costs[k][idx]
                if not np.isfinite(v):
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
            items_old = [it for it in items if assign[it] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for it in items_old:
                    new_assign[it] = new_k
                cost = total_cost(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign, current


def _solve_order_assignment(inst, items, j, item_costs=None):
    items = list(items)
    if not items:
        return {}, 0.0

    K = inst.n_facilities
    if item_costs is None:
        item_costs = [[float(inst.c[k][i][j]) for i in items] for k in range(K)]

    if K <= 12:
        return _exact_assignment(inst, items, j, item_costs)
    return _greedy_assignment(inst, items, j, item_costs)


def presolve(inst):
    Q = len(inst.order_types)
    lam = np.asarray(inst.lam, dtype=np.float64)
    J = lam.shape[1]

    S0 = np.asarray(inst.S)
    K = inst.n_facilities
    I = S0.shape[1]

    preferred_rate = np.zeros((K, I), dtype=np.float64)
    shortage_cost = np.zeros((K, I), dtype=np.float64)
    shortage_weight = np.zeros((K, I), dtype=np.float64)

    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue

        for j in range(J):
            rate = float(lam[q, j])
            if rate <= 1e-12:
                continue

            base_assign, base_cost = _solve_order_assignment(inst, items, j)

            for idx, item in enumerate(items):
                k = base_assign[item]
                preferred_rate[k, item] += rate

            for idx, item in enumerate(items):
                k = base_assign[item]
                if k == 0:
                    continue

                item_costs = [
                    [float(inst.c[fac][it][j]) for it in items]
                    for fac in range(K)
                ]
                item_costs[k][idx] = float("inf")

                _, new_cost = _solve_order_assignment(
                    inst, items, j, item_costs=item_costs
                )

                delta = new_cost - base_cost
                if delta < 0.0:
                    delta = 0.0

                shortage_cost[k, item] += rate * delta
                shortage_weight[k, item] += rate

    for k in range(K):
        for i in range(I):
            if shortage_weight[k, i] > 0:
                shortage_cost[k, i] /= shortage_weight[k, i]

    shortage_cost[0, :] = 0.0

    data = {
        "shortage_cost": np.asarray(shortage_cost, dtype=np.float32),
        "preferred_rate": np.asarray(preferred_rate, dtype=np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="order_level_shortage_cost_with_demand_rate",
        description=(
            "shortage_cost is the expected order-level marginal cost of not having "
            "one unit of item inventory at a facility when a future order would "
            "prefer to use it. preferred_rate is the mean per-period rate of such "
            "preferred demand. A dispatcher can use the two together to penalize "
            "current inventory consumption based on the probability that remaining "
            "preferred demand exceeds current stock."
        ),
        form=(
            "Artifact.data has keys: shortage_cost (numpy float32 array shape "
            "(K, I), K=inst.n_facilities, I=number of items), preferred_rate "
            "(numpy float32 array shape (K, I)), item_ids (int32 array shape "
            "(I,)), facility_ids (int32 array shape (K,)). preferred_rate[k,i] "
            "is the expected number of arriving orders per period that use "
            "facility k for item i in the uncapacitated order-level "
            "cost-minimizing assignment. shortage_cost[k,i] is the expected "
            "order-level cost increase if one such order must be served without "
            "facility k for item i. Row 0 of shortage_cost is zero."
        ),
        data=data,
    )