# PRESOLVE_PURPOSE: Provide expected per-period demand rates by facility and item under static cost-minimizing order assignment, so dispatch can compare live stock S[k,i] with preferred_rate[k,i] * (T - t) as a stock-coverage index.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected number of arriving orders per period that would use facility k for item i in the no-inventory-shortage order-level cost-minimizing assignment.}


def _exact_assignment(inst, items, j):
    K = inst.n_facilities
    c = inst.c
    b = inst.b
    n_items = len(items)

    item_costs = [[c[k][i][j] for i in items] for k in range(K)]
    box = [b[k][j] for k in range(K)]
    max_facilities = min(K, n_items)

    best_mask = None
    best_cost = float("inf")

    # Initialize with the best single facility.
    for k in range(K):
        cost = box[k] + sum(item_costs[k])
        if cost < best_cost:
            best_cost = cost
            best_mask = 1 << k

    limit = 1 << K
    popcount = [0] * limit
    for mask in range(1, limit):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    for mask in range(1, limit):
        if popcount[mask] > max_facilities:
            continue

        total = 0
        m = mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            total += box[k]
            if total >= best_cost:
                break
            m -= lsb
        if total >= best_cost:
            continue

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
            total += min_c
            if total >= best_cost:
                break

        if total < best_cost:
            best_cost = total
            best_mask = mask

    assignment = {}
    for idx, item in enumerate(items):
        best_k = None
        best_c = float("inf")
        for k in range(K):
            if (best_mask >> k) & 1:
                cv = item_costs[k][idx]
                if cv < best_c:
                    best_c = cv
                    best_k = k
        assignment[item] = best_k

    return assignment


def _greedy_assignment(inst, items, j):
    K = inst.n_facilities
    c = inst.c
    b = inst.b

    assign = {}
    used = set()

    # Sequential greedy opening.
    for item in items:
        best_k = None
        best_cost = float("inf")
        for k in range(K):
            cost = c[k][item][j] + (0.0 if k in used else b[k][j])
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(assign):
        used_facs = set(assign.values())
        return sum(b[k][j] for k in used_facs) + sum(
            c[k][i][j] for i, k in assign.items()
        )

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Move one item at a time.
        for item in items:
            old_k = assign[item]
            for k in range(K):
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

        # Try moving all items from one used facility to another facility.
        used_facs = set(assign.values())
        for old_k in used_facs:
            items_old = [i for i in items if assign[i] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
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


def _solve_order_assignment(inst, items, j):
    items = list(items)
    if not items:
        return {}
    if inst.n_facilities <= 12:
        return _exact_assignment(inst, items, j)
    return _greedy_assignment(inst, items, j)


def presolve(inst):
    Q = len(inst.order_types)
    lam = np.asarray(inst.lam)
    J = lam.shape[1]

    if hasattr(inst.S, "shape"):
        I = inst.S.shape[1]
    else:
        I = len(inst.S[0])

    K = inst.n_facilities
    preferred_rate = np.zeros((K, I), dtype=np.float32)

    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            rate_value = lam[q, j]
            if rate_value <= 1e-12:
                continue
            assignment = _solve_order_assignment(inst, items, j)
            for item in items:
                fac = assignment[item]
                preferred_rate[fac, item] += rate_value

    data = {
        "preferred_rate": preferred_rate,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="preferred_demand_rate_by_facility_item",
        description=(
            "Expected per-period baseline demand rates by facility and item under "
            "cost-minimizing order-level assignment ignoring inventory limits. "
            "Dispatch should compare current live stock to preferred_rate * (T - t) "
            "to form stock-coverage indices."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (numpy float32 array shape "
            "(K, I), K=inst.n_facilities, I=number of items), item_ids (int32 "
            "array shape (I,)), facility_ids (int32 array shape (K,)). "
            "preferred_rate[k,i] is the expected number of incoming orders per "
            "period that would use facility k for item i in the static "
            "cost-minimizing assignment."
        ),
        data=data,
    )