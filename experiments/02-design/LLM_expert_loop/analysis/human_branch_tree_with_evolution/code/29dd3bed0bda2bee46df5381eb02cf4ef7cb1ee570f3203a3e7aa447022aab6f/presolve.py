# PRESOLVE_PURPOSE: Compute capacity bid prices for each real facility-item inventory unit via Lagrangian relaxation of the deterministic fluid allocation problem. Adding a bid price to an item shipping cost estimates the future fallback/displaced cost of consuming one inventory unit.
# ARTIFACT_DATA_SCHEMA: {"bid_price": numpy float32 array shape (K,I), where K=inst.n_facilities and I=number of items; row 0 is zero. "total_demand": numpy float32 array shape (I,) giving expected total horizon orders that contain each item. "item_ids": int32 array shape (I,); "facility_ids": int32 array shape (K,).}


def _exact_assignment_lam(K, n, adj, box_sums, bit_lists):
    limit = 1 << K
    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sums[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            minc = float("inf")
            for k in bit_lists[mask]:
                v = adj[k, idx]
                if v < minc:
                    minc = v
            if not np.isfinite(minc):
                feasible = False
                break

            total += minc
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        best_mask = 1

    assignment = [0] * n
    for idx in range(n):
        best_k = 0
        best_v = float("inf")
        for k in bit_lists[best_mask]:
            v = adj[k, idx]
            if v < best_v:
                best_v = v
                best_k = k
        assignment[idx] = best_k

    return assignment, best_cost


def _greedy_assignment_lam(K, n, adj, boxes):
    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            v = adj[k, idx]
            if not np.isfinite(v):
                continue
            add_box = 0.0 if k in used else boxes[k]
            cost = v + add_box
            if cost < best_cost:
                best_cost = cost
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    def total(a):
        used_facs = set(a)
        total_cost = sum(boxes[k] for k in used_facs)
        for idx in range(n):
            v = adj[a[idx], idx]
            if not np.isfinite(v):
                return float("inf")
            total_cost += v
        return total_cost

    current = total(assign)
    improved = True
    passes = 0

    while improved and passes < 8:
        improved = False
        passes += 1

        for idx in range(n):
            old = assign[idx]
            for k in range(K):
                if k == old:
                    continue
                new_assign = assign.copy()
                new_assign[idx] = k
                cost = total(new_assign)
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
            old_items = [idx for idx, kk in enumerate(assign) if kk == old_k]
            if not old_items:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                for idx in old_items:
                    new_assign[idx] = new_k
                cost = total(new_assign)
                if cost < current - 1e-12:
                    assign = new_assign
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assign, current


def _solve_assignment_lam(K, n, adj, boxes, box_sums=None, bit_lists=None):
    if box_sums is not None and bit_lists is not None:
        return _exact_assignment_lam(K, n, adj, box_sums, bit_lists)
    return _greedy_assignment_lam(K, n, adj, boxes)


def presolve(inst):
    T = float(inst.T)
    lam = np.asarray(inst.lam, dtype=float)
    c_arr = np.asarray(inst.c, dtype=float)
    b_arr = np.asarray(inst.b, dtype=float)
    S0 = np.asarray(inst.S, dtype=float)

    K, I = S0.shape
    Q = len(inst.order_types)
    J = lam.shape[1]
    D = T * lam

    order_items = [list(inst.order_types[q]) for q in range(Q)]

    raw_entries = []
    total_demand_i = np.zeros(I, dtype=float)

    for q in range(Q):
        items = order_items[q]
        if not items:
            continue
        for j in range(J):
            d = float(D[q, j])
            if d > 1e-9:
                raw_entries.append((q, j, items, d))
                for it in items:
                    total_demand_i[it] += d

    if K <= 10:
        exact_max_entries = 500
    elif K <= 12:
        exact_max_entries = 200
    else:
        exact_max_entries = 0

    use_exact = exact_max_entries > 0 and len(raw_entries) <= exact_max_entries

    bit_lists = None
    if use_exact:
        limit = 1 << K
        bit_lists = [[] for _ in range(limit)]
        for mask in range(limit):
            bits = []
            m = mask
            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                bits.append(k)
                m -= lsb
            bit_lists[mask] = bits

    entries = []
    for q, j, items, d in raw_entries:
        n = len(items)
        base = np.ascontiguousarray(c_arr[:, items, j])
        boxes = b_arr[:, j]
        box_sums = None

        if use_exact:
            limit = 1 << K
            box_sums = np.zeros(limit, dtype=float)
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                box_sums[mask] = box_sums[mask ^ lsb] + boxes[k]

        entries.append(
            {
                "items": items,
                "base": base,
                "boxes": boxes,
                "box_sums": box_sums,
                "bit_lists": bit_lists if use_exact else None,
                "D": d,
            }
        )

    clip_gain = np.zeros((K, I), dtype=float)
    for i in range(I):
        c0 = c_arr[0, i, :] + b_arr[0, :]
        for k in range(1, K):
            gain = float(np.max(c0 - c_arr[k, i, :]))
            clip_gain[k, i] = max(0.0, gain)

    if K > 1:
        max_gain_per_item = np.max(clip_gain[1:, :], axis=0)
    else:
        max_gain_per_item = np.zeros(I, dtype=float)

    base_step = np.maximum(1.0, max_gain_per_item)

    finite_real = np.isfinite(S0)
    finite_real[0, :] = False

    n_iter = 70 if use_exact else 45
    lam = np.zeros((K, I), dtype=float)
    best_lam = lam.copy()
    best_dual = -np.inf
    denom = np.maximum(total_demand_i, 1.0)
    stall = 0

    for it in range(n_iter):
        usage = np.zeros((K, I), dtype=float)
        dual_obj = 0.0

        for e in entries:
            items = e["items"]
            adj = e["base"] + lam[:, items]
            assignment, cost = _solve_assignment_lam(
                K,
                len(items),
                adj,
                e["boxes"],
                e.get("box_sums"),
                e.get("bit_lists"),
            )

            dual_obj += e["D"] * cost

            for idx, fac in enumerate(assignment):
                if fac > 0:
                    usage[fac, items[idx]] += e["D"]

        dual_obj -= float(np.sum(lam[finite_real] * S0[finite_real]))

        if dual_obj > best_dual + 1e-9:
            best_dual = dual_obj
            best_lam = lam.copy()
            stall = 0
        else:
            stall += 1

        gap = usage - S0
        norm = gap / denom[None, :]
        norm[~finite_real] = 0.0
        norm[0, :] = 0.0

        alpha = 0.7 / (1.0 + it / 12.0)
        lam = lam + alpha * base_step[None, :] * norm
        lam[0, :] = 0.0
        lam = np.clip(lam, 0.0, clip_gain)

        if stall >= 20:
            break

    data = {
        "bid_price": best_lam.astype(np.float32),
        "total_demand": total_demand_i.astype(np.float32),
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="lagrangian_bid_price_inventory",
        description=(
            "Capacity bid prices for real facility-item inventory units. Each price is the "
            "approximate marginal expected cost of consuming one unit over the full horizon, "
            "obtained from a Lagrangian relaxation of the deterministic demand-capacity assignment "
            "problem. Dispatch should add bid_price[k,i] to the variable cost of shipping item i "
            "from real facility k; facility 0 remains priced at its actual cost only."
        ),
        form=(
            "Artifact.data has keys: bid_price (float32 array shape (K,I), K=inst.n_facilities, "
            "I=number of items; row 0 is zero), total_demand (float32 array shape (I,)), "
            "item_ids (int32 array shape (I,)), facility_ids (int32 array shape (K,)). "
            "bid_price[k,i] for k>0 is an additive opportunity cost per expected demand unit under "
            "the full-horizon deterministic fluid approximation. total_demand[i] can be used to "
            "adjust for remaining horizon when making dispatch decisions."
        ),
        data=data,
    )