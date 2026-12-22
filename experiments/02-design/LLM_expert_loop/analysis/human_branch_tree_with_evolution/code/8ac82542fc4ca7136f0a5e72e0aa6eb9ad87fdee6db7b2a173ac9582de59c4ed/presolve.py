# PRESOLVE_PURPOSE: Provide expected per-period demand rates by facility and item after a deterministic capacity-feasible fluid reallocation of expected demand. Dispatch can compare current live stock S[k,i] with preferred_rate[k,i] * (T - t) as a stock-coverage index.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items; "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected number of arriving orders per period that would use facility k for item i after respecting initial inventories and order-level box fees in a fluid approximation.}


def _strategy_cost(inst, items, j, assign):
    """Return total order cost for an assignment, given as a dict or a sequence."""
    if isinstance(assign, dict):
        used = set(assign.values())
    else:
        used = set(assign)

    total = sum(inst.b[k][j] for k in used)
    for idx, item in enumerate(items):
        k = assign[item] if isinstance(assign, dict) else assign[idx]
        total += inst.c[k][item][j]
    return total


def _greedy_assignment_large(inst, items, j):
    """Fallback assignment heuristic for instances with many facilities."""
    K = inst.n_facilities
    assign = {}
    used = set()

    for item in items:
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            cost = inst.c[k][item][j] + (0.0 if k in used else inst.b[k][j])
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        return _strategy_cost(inst, items, j, a)

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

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

    return assign


def _generate_strategies(inst, items, j, max_keep=200):
    """Generate diverse, cost-sorted order-level strategies for one order type and region."""
    K = inst.n_facilities
    n = len(items)
    if n == 0:
        return []

    if K <= 14 and (1 << K) <= 20000:
        item_costs = [[inst.c[k][i][j] for i in items] for k in range(K)]
        box = [inst.b[k][j] for k in range(K)]

        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        strategies = []
        seen = set()

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue

            total = 0.0
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                total += box[k]
                m -= lsb

            assign = []
            feasible = True
            for idx in range(n):
                min_c = float("inf")
                best_k = -1
                m = mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    cv = item_costs[k][idx]
                    if cv < min_c:
                        min_c = cv
                        best_k = k
                    m -= lsb

                if best_k < 0:
                    feasible = False
                    break

                total += min_c
                assign.append(best_k)

            if not feasible:
                continue

            tup = tuple(assign)
            if tup in seen:
                continue
            seen.add(tup)

            res_set = set()
            for idx, k in enumerate(assign):
                if k > 0:
                    res_set.add((k, items[idx]))

            strategies.append({"cost": total, "assign": tup, "res_set": res_set})

        strategies.sort(key=lambda s: s["cost"])
        top = strategies[:max_keep]

        # Ensure an all-fallback assignment is present.
        if not any(all(k == 0 for k in s["assign"]) for s in top):
            for s in strategies:
                if all(k == 0 for k in s["assign"]):
                    top.append(s)
                    break

        # Add the cheapest partial-fallback assignment for each item, since this
        # is a common and useful repair option when one specific inventory is scarce.
        for idx in range(n):
            best_for_item = None
            best_cost = float("inf")
            for s in strategies:
                if s["assign"][idx] == 0 and s["cost"] < best_cost:
                    best_cost = s["cost"]
                    best_for_item = s
            if best_for_item is not None and best_for_item not in top:
                top.append(best_for_item)

        return top

    # Large-facility fallback: build a smaller set of plausible variants.
    greedy = _greedy_assignment_large(inst, items, j)
    base_assign = [greedy[item] for item in items]

    candidates = [tuple(base_assign), tuple([0] * n)]
    for pos, item in enumerate(items):
        for k in range(K):
            if k == base_assign[pos]:
                continue
            new = base_assign.copy()
            new[pos] = k
            candidates.append(tuple(new))

    strategies = []
    seen = set()

    for tup in candidates:
        if tup in seen:
            continue
        seen.add(tup)
        cost = _strategy_cost(inst, items, j, tup)
        res_set = set()
        for idx, k in enumerate(tup):
            if k > 0:
                res_set.add((k, items[idx]))
        strategies.append({"cost": cost, "assign": tup, "res_set": res_set})

    strategies.sort(key=lambda s: s["cost"])
    return strategies[:max_keep]


def _repair_allocations(tasks, S_arr, T):
    """Greedily shift expected demand from overloaded facility-items to costlier feasible strategies."""
    K, I = S_arr.shape
    rate = np.zeros((K, I), dtype=np.float32)

    if not tasks:
        return rate

    for task in tasks:
        x = np.zeros(len(task["strategies"]), dtype=np.float64)
        if task["strategies"]:
            x[0] = task["D"]
        task["x"] = x

    max_iter = 400
    for _ in range(max_iter):
        usage = np.zeros((K, I), dtype=np.float64)

        for task in tasks:
            strats = task["strategies"]
            x = task["x"]
            for s_idx, strat in enumerate(strats):
                if x[s_idx] > 1e-12:
                    for k, i in strat["res_set"]:
                        usage[k, i] += x[s_idx]

        overloads = []
        for k in range(1, K):
            for i in range(I):
                over = usage[k, i] - S_arr[k, i]
                if over > 1e-9:
                    overloads.append((over, k, i))

        if not overloads:
            break

        viol, rk, ri = max(overloads)

        best = None
        for task in tasks:
            strats = task["strategies"]
            x = task["x"]
            for s_idx, strat in enumerate(strats):
                if x[s_idx] <= 1e-12:
                    continue
                if (rk, ri) not in strat["res_set"]:
                    continue

                for a_idx, alt in enumerate(strats):
                    if a_idx == s_idx:
                        continue
                    if (rk, ri) in alt["res_set"]:
                        continue

                    penalty = 0.0
                    for k2, i2 in alt["res_set"]:
                        if usage[k2, i2] > S_arr[k2, i2] - 1e-9:
                            penalty += 1e12
                        elif usage[k2, i2] > 0.9 * S_arr[k2, i2]:
                            penalty += 1.0

                    ratio = (alt["cost"] - strat["cost"]) + penalty
                    if best is None or ratio < best["ratio"] - 1e-15:
                        best = {
                            "ratio": ratio,
                            "task": task,
                            "s_idx": s_idx,
                            "a_idx": a_idx,
                        }

        if best is None:
            break

        task = best["task"]
        s_idx = best["s_idx"]
        a_idx = best["a_idx"]
        x = task["x"]

        move = min(x[s_idx], viol)
        if move <= 1e-12:
            break

        x[s_idx] = max(0.0, x[s_idx] - move)
        x[a_idx] += move

    for task in tasks:
        strats = task["strategies"]
        x = task["x"]
        items = task["items"]
        for s_idx, strat in enumerate(strats):
            if x[s_idx] > 1e-12:
                for pos, item in enumerate(items):
                    k = strat["assign"][pos]
                    rate[k, item] += x[s_idx]

    rate /= T
    return rate


def presolve(inst):
    K = inst.n_facilities
    S_arr = np.asarray(inst.S)
    I = S_arr.shape[1]
    T = inst.T

    lam = np.asarray(inst.lam)
    Q = len(inst.order_types)
    J = lam.shape[1]

    tasks = []
    for q in range(Q):
        items = list(inst.order_types[q])
        if not items:
            continue
        for j in range(J):
            D = lam[q, j] * T
            if D <= 1e-12:
                continue
            strategies = _generate_strategies(inst, items, j, max_keep=200)
            if strategies:
                tasks.append({"items": items, "D": float(D), "strategies": strategies})

    preferred_rate = _repair_allocations(tasks, S_arr, T)

    data = {
        "preferred_rate": preferred_rate,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="capacity_aware_fluid_demand_rate",
        description=(
            "Expected per-period demand rates by facility and item after a "
            "deterministic capacity-feasible fluid reallocation of expected demand. "
            "The rates account for initial inventories, order-level box fees, and "
            "fallback alternatives, so dispatch can use them as a stock-coverage "
            "index for future demand."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (numpy float32 array shape "
            "(K, I), K=inst.n_facilities, I=number of items), item_ids (int32 "
            "array shape (I,)), facility_ids (int32 array shape (K,)). "
            "preferred_rate[k,i] is the expected number of arriving orders per "
            "period that would use facility k for item i in the capacity-aware "
            "fluid allocation."
        ),
        data=data,
    )