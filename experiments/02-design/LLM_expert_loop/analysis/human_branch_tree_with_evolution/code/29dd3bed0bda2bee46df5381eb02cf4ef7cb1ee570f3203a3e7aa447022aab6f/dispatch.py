# DISPATCH_STRATEGY: At each arrival, compute per-item adjusted costs for real facilities
# as actual variable cost + scaled Lagrangian bid price. The scale approximates the
# remaining-horizon opportunity value by using the artifact total_demand, future periods
# (T - t - 1), and current stock. Facility 0 is priced at actual variable cost only.
# Then choose an order-level assignment minimizing adjusted item costs plus per-order box
# fees. Exact subset enumeration is used when the relevant facility set is small enough;
# otherwise a fast local-search heuristic with single-item and whole-facility moves is used.

def _compute_fallback_total_demand(inst):
    T = float(inst.T)
    lam = np.asarray(inst.lam, dtype=float)
    I = inst.S.shape[1]
    demand = np.zeros(I, dtype=float)

    for q in range(len(inst.order_types)):
        items = list(inst.order_types[q])
        if not items:
            continue
        q_total_rate = float(np.sum(lam[q, :]))
        q_demand = T * q_total_rate
        for it in items:
            demand[it] += q_demand

    return demand


def _safe_artifact(artifact, inst):
    K, I = inst.S.shape
    bid = None
    total_demand = None

    payload = artifact_data(artifact, default=None)
    if isinstance(payload, dict):
        bid_raw = payload.get("bid_price")
        td_raw = payload.get("total_demand")

        if bid_raw is not None:
            try:
                arr = np.asarray(bid_raw, dtype=float)
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.shape == (K, I):
                bid = arr.copy()
                bid[~np.isfinite(bid)] = 0.0
                bid = np.maximum(bid, 0.0)
                bid[0, :] = 0.0
            else:
                bid = None

        if td_raw is not None:
            try:
                arr = np.asarray(td_raw, dtype=float).flatten()
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.shape[0] == I:
                total_demand = arr.copy()
                total_demand[~np.isfinite(total_demand)] = 0.0
                total_demand = np.maximum(total_demand, 0.0)
            else:
                total_demand = None

    if bid is None:
        bid = np.zeros((K, I), dtype=float)
    if total_demand is None:
        total_demand = _compute_fallback_total_demand(inst)

    return bid, total_demand


def _build_candidates(inst, q, j, S, bid_prices, total_demand, t, T):
    items = list(inst.order_types[q])
    K, I = S.shape

    boxes_raw = np.asarray(inst.b[:, j], dtype=float)
    if boxes_raw.shape[0] != K:
        boxes = np.zeros(K, dtype=float)
    else:
        boxes = boxes_raw.copy()
    boxes[~np.isfinite(boxes)] = 0.0
    boxes = np.maximum(boxes, 0.0)

    future_periods = max(0, T - t - 1)
    rem_frac = future_periods / float(T) if T > 0 else 0.0

    cands = []
    for idx in items:
        item_cands = []

        fallback_c = float(inst.c[0, idx, j])
        if not np.isfinite(fallback_c):
            fallback_c = 1e12
        item_cands.append((0, fallback_c))

        for k in range(1, K):
            if float(S[k, idx]) <= 0.0:
                continue

            real_c = float(inst.c[k, idx, j])
            if not np.isfinite(real_c):
                continue

            stock_k = float(S[k, idx])
            rem_demand = float(total_demand[idx]) * rem_frac if total_demand is not None else 0.0

            # Deterministic residual value of one unit of capacity after consuming one unit now.
            if stock_k > 0:
                scale = min(1.0, max(0.0, rem_demand - (stock_k - 1.0)))
            else:
                scale = 1.0

            bid_k = float(bid_prices[k, idx]) if bid_prices is not None else 0.0
            if not np.isfinite(bid_k) or bid_k < 0.0:
                bid_k = 0.0

            adj = real_c + bid_k * scale
            if not np.isfinite(adj):
                adj = 1e12

            item_cands.append((k, adj))

        # Tie-break by preferring real facilities over fallback.
        item_cands.sort(key=lambda x: (x[1], 0 if x[0] != 0 else 1))
        cands.append(item_cands)

    return cands, boxes, items, K


def _exact_assignment(cands, boxes, relevant):
    n = len(cands)
    rel_list = list(relevant)
    rel_list.sort()
    rel_index = {k: pos for pos, k in enumerate(rel_list)}
    M = len(rel_list)

    opts = []
    for item_cands in cands:
        item_opts = []
        for k, adj in item_cands:
            if k in rel_index:
                item_opts.append((rel_index[k], adj))
        opts.append(item_opts)

    limit = 1 << M
    box_sums = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        pos = lsb.bit_length() - 1
        box_sums[mask] = box_sums[mask ^ lsb] + float(boxes[rel_list[pos]])

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sums[mask]
        if total >= best_cost:
            continue

        feasible = True
        for item_opts in opts:
            minc = float("inf")
            for pos, adj in item_opts:
                if (mask >> pos) & 1 and adj < minc:
                    minc = adj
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
    for idx, item_opts in enumerate(opts):
        best_k = 0
        best_adj = float("inf")
        for pos, adj in item_opts:
            if (best_mask >> pos) & 1:
                if adj < best_adj - 1e-12:
                    best_adj = adj
                    best_k = rel_list[pos]
                elif abs(adj - best_adj) <= 1e-12:
                    # Prefer a real facility over fallback if tied.
                    cand_real = 0 if rel_list[pos] == 0 else 1
                    cur_real = 0 if best_k == 0 else 1
                    if cand_real > cur_real:
                        best_adj = adj
                        best_k = rel_list[pos]
        assignment[idx] = best_k

    return assignment


def _greedy_assignment(cands, boxes, K):
    n = len(cands)
    if n == 0:
        return []

    cand_maps = []
    all_facs = set([0])
    for item_cands in cands:
        cmap = {k: adj for k, adj in item_cands}
        cand_maps.append(cmap)
        all_facs.update(cmap.keys())

    assignment = [0] * n
    for idx, item_cands in enumerate(cands):
        assignment[idx] = min(item_cands, key=lambda x: x[1])[0]

    def total_cost(assign):
        used = set(assign)
        cost = sum(float(boxes[k]) for k in used)
        for idx, k in enumerate(assign):
            cost += cand_maps[idx].get(k, 1e12)
        return cost

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 20:
        improved = False
        best_assign = None
        best_cost = current

        # Single-item moves
        for idx in range(n):
            old_k = assignment[idx]
            for k in cand_maps[idx]:
                if k == old_k:
                    continue
                new_assign = assignment.copy()
                new_assign[idx] = k
                c = total_cost(new_assign)
                if c < best_cost - 1e-12:
                    best_cost = c
                    best_assign = new_assign

        if best_assign is not None:
            assignment = best_assign
            current = best_cost
            improved = True
            passes += 1
            continue

        # Whole-facility moves
        used_facs = set(assignment)
        for old_k in list(used_facs):
            indices = [idx for idx, kk in enumerate(assignment) if kk == old_k]
            if not indices:
                continue

            for new_k in all_facs:
                if new_k == old_k:
                    continue

                feasible = True
                for idx in indices:
                    if new_k not in cand_maps[idx]:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = assignment.copy()
                for idx in indices:
                    new_assign[idx] = new_k

                c = total_cost(new_assign)
                if c < best_cost - 1e-12:
                    best_cost = c
                    best_assign = new_assign

        if best_assign is not None:
            assignment = best_assign
            current = best_cost
            improved = True
            passes += 1
        else:
            break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    bid_prices, total_demand = _safe_artifact(artifact, inst)
    cands, boxes, items, K = _build_candidates(inst, q, j, S, bid_prices, total_demand, t, T)

    if not items:
        return {}

    relevant = set([0])
    for item_cands in cands:
        for k, _ in item_cands:
            relevant.add(k)

    M = len(relevant)
    exact_work = (1 << M) * len(items) * max(1, M) if M <= 16 else 10**18

    if exact_work <= 300000:
        assignment = _exact_assignment(cands, boxes, relevant)
    else:
        assignment = _greedy_assignment(cands, boxes, K)

    return {int(items[i]): int(assignment[i]) for i in range(len(items))}