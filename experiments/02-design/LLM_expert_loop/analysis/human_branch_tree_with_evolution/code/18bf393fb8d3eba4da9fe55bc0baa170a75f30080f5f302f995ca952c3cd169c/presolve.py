# PRESOLVE_PURPOSE: Provide capacity-aware expected per-period target rates by facility and item.
# The rates are derived from a deterministic fluid LP of expected demand and inventory. When an
# exact LP dual is available, the target rate is calibrated so the dispatch-side stock-coverage
# penalty approximates the exact marginal capacity value. A Lagrangian fallback is used if COPT
# is unavailable or the LP is too large.
# ARTIFACT_DATA_SCHEMA: {"preferred_rate": (K, I) float32 numpy array where K=inst.n_facilities and I=number of items;
# "item_ids": (I,) int32 numpy array; "facility_ids": (K,) int32 numpy array. preferred_rate[k,i] is the expected
# number of arriving orders per period that should be used as a target for real facility k and item i.}


def _exact_assignment(c, items, j, lam, popcount, box_sum):
    K = c.shape[0]
    limit = len(box_sum)

    item_costs = []
    for item in items:
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = float(c[k][item][j]) + (float(lam[k, item]) if k > 0 else 0.0)
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if popcount[mask] > len(items):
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

    assign = {}
    for item in items:
        best_k = 0
        best_c = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = float(c[k][item][j]) + (float(lam[k, item]) if k > 0 else 0.0)
            if val < best_c - 1e-12 or (val <= best_c + 1e-12 and k > 0 and best_k == 0):
                best_c = val
                best_k = k
            m -= lsb
        assign[item] = best_k
    return assign


def _greedy_assignment(c, b, items, j, lam):
    K = c.shape[0]
    box = [float(b[k][j]) for k in range(K)]

    item_cost = []
    for k in range(K):
        row = []
        lam_k = lam[k] if k > 0 else None
        for item in items:
            val = float(c[k][item][j])
            if lam_k is not None:
                val += float(lam_k[item])
            row.append(val)
        item_cost.append(row)

    assign = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = item_cost[k][idx] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (val <= best_cost + 1e-12 and k > 0 and best_k == 0):
                best_cost = val
                best_k = k
        assign[item] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a.values()))
        for idx, item in enumerate(items):
            total += item_cost[a[item]][idx]
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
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
            items_old = [item for item in items if assign[item] == old_k]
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


def _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j):
    if popcount is not None and box_sum_by_j is not None:
        return _exact_assignment(c, items, j, lam, popcount, box_sum_by_j[j])
    return _greedy_assignment(c, b, items, j, lam)


def _solve_lp_dual_copt(inst, orders, S):
    coptpy = globals().get("coptpy") or globals().get("COPT")
    if coptpy is None:
        return None

    try:
        env = coptpy.Envr()
        model = env.createModel("fluid_lp")
        c = np.asarray(inst.c, dtype=np.float64)
        b = np.asarray(inst.b, dtype=np.float64)
        S_arr = np.asarray(S, dtype=np.float64)
        K = c.shape[0]
        I = c.shape[1]

        INF = getattr(coptpy, "INFINITY", 1e30)
        qs = getattr(coptpy, "quicksum", None)

        y = {}
        x = {}
        nvars = 0

        for o, (items, j, d) in enumerate(orders):
            for k in range(K):
                y[o, k] = model.addVar(lb=0.0, ub=INF, obj=float(b[k, j]), name=f"y_{o}_{k}")
                nvars += 1
            for item in items:
                for k in range(K):
                    x[o, item, k] = model.addVar(
                        lb=0.0, ub=INF, obj=float(c[k, item, j]), name=f"x_{o}_{item}_{k}"
                    )
                    nvars += 1

        if nvars > 80000:
            return None

        item_orders = [[] for _ in range(I)]
        for o, (items, j, d) in enumerate(orders):
            for item in items:
                item_orders[item].append(o)

        for o, (items, j, d) in enumerate(orders):
            for item in items:
                if qs is not None:
                    demand_expr = qs(x[o, item, k] for k in range(K))
                else:
                    demand_expr = None
                    for k in range(K):
                        demand_expr = x[o, item, k] if demand_expr is None else demand_expr + x[o, item, k]
                model.addConstr(demand_expr == d, name=f"demand_{o}_{item}")

                for k in range(K):
                    model.addConstr(x[o, item, k] <= y[o, k], name=f"link_{o}_{item}_{k}")

        inv_constr = {}
        for k in range(1, K):
            for i in range(I):
                if not item_orders[i]:
                    continue
                if qs is not None:
                    cap_expr = qs(x[o, item, k] for o in item_orders[i] for item in (i,))
                else:
                    cap_expr = None
                    for o in item_orders[i]:
                        cap_expr = x[o, i, k] if cap_expr is None else cap_expr + x[o, i, k]
                con = model.addConstr(cap_expr <= S_arr[k, i], name=f"cap_{k}_{i}")
                inv_constr[(k, i)] = con

        try:
            model.setParam("Logging", 0)
        except Exception:
            pass

        model.solve()

        dual = np.zeros((K, I), dtype=np.float64)
        for k in range(1, K):
            for i in range(I):
                if (k, i) not in inv_constr:
                    continue
                con = inv_constr[(k, i)]
                pi = None
                for attr in ("Pi", "pi"):
                    pi = getattr(con, attr, None)
                    if pi is not None:
                        break
                if pi is None:
                    try:
                        pi = con.getAttr("Pi")
                    except Exception:
                        pi = None
                if pi is not None:
                    dual[k, i] = max(0.0, -float(pi))

        return dual
    except Exception:
        return None


def _compute_fluid_preferred_rate(inst, max_iter=400, tail_avg=100):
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

    if not orders:
        return np.zeros((K, I), dtype=np.float32)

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
    shadow_cap = max(max_var_gap + max_box, 1e-6)

    # Unconstrained first-choice demand.
    lam_zero = np.zeros((K, I), dtype=np.float64)
    usage0 = np.zeros((K, I), dtype=np.float64)
    for items, j, d in orders:
        assign = _solve_order_assignment(c, b, items, j, lam_zero, popcount, box_sum_by_j)
        for item, k in assign.items():
            usage0[k, item] += d

    # Try exact deterministic fluid LP dual first.
    exact_dual = _solve_lp_dual_copt(inst, orders, S)
    if exact_dual is not None:
        avg_lam = exact_dual
        avg_usage = usage0
    else:
        lam = np.zeros((K, I), dtype=np.float64)
        if K > 1:
            lam[1:, :] = 1e-4 * shadow_cap
            lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap

        avg_usage = np.zeros((K, I), dtype=np.float64)
        avg_lam = np.zeros((K, I), dtype=np.float64)
        tail_start = max_iter - tail_avg

        for it in range(max_iter):
            usage = np.zeros((K, I), dtype=np.float64)

            for items, j, d in orders:
                assign = _solve_order_assignment(c, b, items, j, lam, popcount, box_sum_by_j)
                for item, k in assign.items():
                    usage[k, item] += d

            if K > 1:
                violation = usage[1:, :] - S[1:, :]
                scale = np.maximum(S[1:, :], 1.0)
                rel = np.clip(violation / scale, -1.0, 1.0)
                step = 0.6 / np.sqrt(1.0 + it)
                lam[1:, :] = np.clip(lam[1:, :] * np.exp(step * rel), 1e-6, shadow_cap)
                lam[1:, :][S[1:, :] <= 1e-9] = shadow_cap

            if it >= tail_start:
                avg_usage += usage
                avg_lam += lam

        avg_usage /= tail_avg
        avg_lam /= tail_avg

    # Convert shadow prices to per-period target rates for the dispatch-style
    # stock-coverage penalty. Facility-0 is not stored; dispatch uses fallback
    # cost directly.
    preferred_total = avg_usage.copy()
    if K > 1:
        S_real = S[1:, :]
        usage0_real = usage0[1:, :]
        lam_avg = avg_lam[1:, :]
        base = avg_usage[1:, :]

        excess = np.maximum(usage0_real - S_real, 0.0)
        frac = np.clip(lam_avg / shadow_cap, 0.0, 0.999999)

        target_from_lam = S_real / np.maximum(1.0 - frac, 1e-6)
        max_target = S_real + 100.0 * excess
        target_from_lam = np.minimum(target_from_lam, max_target)

        use_scarcity = (S_real > 1e-9) & (excess > 1e-12) & (lam_avg > 1e-8)
        chosen = np.where(use_scarcity, target_from_lam, base)
        chosen = np.maximum(chosen, base)
        chosen = np.where(use_scarcity, np.maximum(chosen, S_real), chosen)
        chosen = np.where(S_real <= 1e-9, 0.0, chosen)

        preferred_total[1:, :] = chosen

    preferred_total[0, :] = 0.0
    return (preferred_total / T).astype(np.float32)


def presolve(inst):
    S_arr = np.asarray(inst.S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]

    preferred_rate = _compute_fluid_preferred_rate(inst)

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="fluid_lp_shadow_price_rate",
        description=(
            "Capacity-aware expected per-period target rates by facility and item. Rates are "
            "computed from a deterministic expected-demand fluid LP when the COPT backend is "
            "available; otherwise a Lagrangian fluid relaxation is used. The rates are calibrated "
            "so the dispatch-side stock-coverage penalty approximates the per-unit marginal value "
            "of scarce inventory."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K, I), "
            "K=inst.n_facilities, I=number of items), item_ids (int32 array shape (I,)), "
            "facility_ids (int32 array shape (K,)). preferred_rate[k,i] is the expected number "
            "of incoming orders per period that should be used as the target for real facility k "
            "and item i. Facility 0 is zero."
        ),
        data=data,
    )