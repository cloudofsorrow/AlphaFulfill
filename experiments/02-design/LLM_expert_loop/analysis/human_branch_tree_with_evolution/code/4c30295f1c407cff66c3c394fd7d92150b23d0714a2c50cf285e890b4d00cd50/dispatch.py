# DISPATCH_STRATEGY:
# The Artifact preferred_rate[k,i] is a capacity-aware per-period target rate.
# For every real facility/item with positive stock we add a scarcity penalty to the
# variable cost before solving the current order. The penalty is a 50/50 blend of:
#   (a) deterministic coverage shortfall under the preferred rate; and
#   (b) a hazard-style term from a normal tail approximation.
# The scale of the penalty is local to the current order: max(current-item
# fallback-vs-real variable gaps, current-region box fees, 1e-6).
# Then an order-level assignment is solved with per-used-facility box fees.
# For K<=12 the assignment is exact by subset DP over used facilities. For K>12 it is a
# multi-start local-search heuristic followed by a bounded branch-and-bound refinement
# (node budget, not guaranteed exact).


def _valid_preferred_rate(artifact, K, I):
    """Return a cleaned K x I preferred_rate array, or None if invalid."""
    data = artifact_data(artifact, default=None)
    if data is None or not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref = np.array(pref, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        return None

    if pref.ndim != 2 or pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None

    pref = np.clip(pref, 0.0, None)
    pref[0, :] = 0.0
    return pref


def _compute_current_scale(inst, S, items, j):
    """Local shadow scale: max current-item fallback real gap and box fee."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    K = inst.n_facilities

    scale = 1e-6

    for item in items:
        fallback = float(c[0, item, j])
        if not np.isfinite(fallback):
            continue
        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 0.0:
                continue
            real = float(c[k, item, j])
            if not np.isfinite(real):
                continue
            gain = fallback - real
            if gain > scale:
                scale = gain

    for k in range(K):
        val = float(b[k, j])
        if np.isfinite(val) and val > scale:
            scale = val

    return max(scale, 1e-6)


def _scarcity_penalty(pref_rate, s0, s, t, T, scale):
    """Blended deterministic/hazard scarcity penalty for one real facility/item."""
    if pref_rate is None or pref_rate <= 0.0 or T <= t:
        return 0.0

    r = float(pref_rate)
    rem = max(float(T - t), 0.0)
    if rem <= 0.0:
        return 0.0

    # Deterministic coverage shortfall.
    old = 0.0
    if r > 0.0 and rem > 0.0:
        ratio = s / (r * rem) if r * rem > 0.0 else 0.0
        old = scale * min(max(1.0 - ratio, 0.0), 1.0)

    # Hazard-style term from a normal tail approximation.
    u = min(r, s0 / max(float(T), 1.0))
    price0 = scale * max(0.0, 1.0 - s0 / max(r * float(T), 1e-12))

    if price0 <= 1e-9 or u <= 1e-12:
        return old

    mu0 = u * float(T)
    muc = u * max(float(T - t - 1), 0.0)

    denom0 = max(2.0 * mu0, 1e-12)
    p0 = 0.5 * math.erfc((s0 - 0.5 - mu0) / np.sqrt(denom0))

    if muc > 0.0:
        denomc = max(2.0 * muc, 1e-12)
        pc = 0.5 * math.erfc((s - 0.5 - muc) / np.sqrt(denomc))
    else:
        pc = 0.0

    if p0 <= 1e-6:
        hazard = 0.0
    else:
        hazard = min(scale, price0 * pc / p0)

    return 0.5 * old + 0.5 * hazard


def _build_adjusted_cost(inst, S, items, j, pref, t, T, scale):
    """Build adjusted item costs and allowed facilities for the current order."""
    c = np.asarray(inst.c, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)
    K = inst.n_facilities
    n = len(items)

    adj = np.full((K, n), np.inf, dtype=np.float64)
    allowed = []

    for idx, item in enumerate(items):
        allowed_k = [0]

        fallback = float(c[0, item, j])
        if not np.isfinite(fallback):
            fallback = 1e12
        adj[0, idx] = fallback

        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 0.0:
                continue

            val = float(c[k, item, j])
            if not np.isfinite(val):
                continue

            if pref is not None:
                rate = float(pref[k, item])
                if rate > 0.0:
                    initial_stock = float(S0[k, item])
                    val += _scarcity_penalty(rate, initial_stock, stock, t, T, scale)

            adj[k, idx] = val
            allowed_k.append(k)

        allowed.append(allowed_k)

    return adj, allowed


def _solve_order_assignment(items, allowed, adj, box):
    """Solve the current order assignment with per-used-facility box fees."""
    K = adj.shape[0]
    n = len(items)
    if n == 0:
        return {}, 0.0

    # Exact subset DP for small K.
    if K <= 12:
        limit = 1 << K
        popcount = [0] * limit
        for mask in range(1, limit):
            popcount[mask] = popcount[mask >> 1] + (mask & 1)

        box_sum = [0.0] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            box_sum[mask] = box_sum[mask ^ lsb] + box[k]

        best_assign = None
        best_cost = np.inf
        best_real = -1

        for mask in range(1, limit):
            if popcount[mask] > n:
                continue
            total = box_sum[mask]
            if total > best_cost + 1e-12:
                continue

            assign = {}
            feasible = True

            for idx, item in enumerate(items):
                best_k = 0
                best_v = np.inf
                m = mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    v = adj[k, idx]
                    if np.isfinite(v):
                        if v < best_v - 1e-12 or (
                            abs(v - best_v) <= 1e-12 and k > 0 and best_k == 0
                        ):
                            best_v = v
                            best_k = k
                    m ^= lsb

                if not np.isfinite(best_v):
                    feasible = False
                    break

                total += best_v
                if total > best_cost + 1e-12:
                    feasible = False
                    break
                assign[item] = best_k

            if feasible:
                real_items = sum(1 for item in items if assign[item] > 0)
                if total < best_cost - 1e-12 or (
                    abs(total - best_cost) <= 1e-12 and real_items > best_real
                ):
                    best_cost = total
                    best_assign = assign
                    best_real = real_items

        if best_assign is None:
            best_assign = {item: 0 for item in items}
            best_cost = sum(adj[0, idx] for idx in range(n)) + box[0]

        return best_assign, best_cost

    # Heuristic assignment for large K.
    def real_count(assign):
        return sum(1 for item in items if assign[item] > 0)

    def total(assign):
        used = set(assign[item] for item in items)
        cost = sum(box[k] for k in used)
        for idx, item in enumerate(items):
            cost += adj[assign[item], idx]
        return cost

    def improve(start):
        assign = dict(start)
        current = total(assign)
        cur_real = real_count(assign)
        improved = True
        passes = 0

        while improved and passes < 20:
            improved = False
            passes += 1

            for idx, item in enumerate(items):
                old = assign[item]
                for k in allowed[idx]:
                    if k == old:
                        continue
                    assign[item] = k
                    cand = total(assign)
                    cand_real = real_count(assign)
                    if cand < current - 1e-12 or (
                        abs(cand - current) <= 1e-12 and cand_real > cur_real
                    ):
                        current = cand
                        cur_real = cand_real
                        improved = True
                        break
                    assign[item] = old
                if improved:
                    break

            if improved:
                continue

            used = set(assign[item] for item in items)
            for old_k in used:
                group = [idx for idx, item in enumerate(items) if assign[item] == old_k]
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if all(new_k in allowed[idx] for idx in group):
                        new_assign = dict(assign)
                        for idx in group:
                            new_assign[items[idx]] = new_k
                        cand = total(new_assign)
                        cand_real = real_count(new_assign)
                        if cand < current - 1e-12 or (
                            abs(cand - current) <= 1e-12 and cand_real > cur_real
                        ):
                            assign = new_assign
                            current = cand
                            cur_real = cand_real
                            improved = True
                            break
                if improved:
                    break

        return assign, current

    starts = []

    starts.append({item: 0 for item in items})

    start1 = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_val = adj[0, idx]
        for k in allowed[idx]:
            if k == 0:
                continue
            val = adj[k, idx]
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and best_k == 0):
                best_val = val
                best_k = k
        start1[item] = best_k
    starts.append(start1)

    start2 = {}
    used = set()
    for idx, item in enumerate(items):
        best_k = 0
        best_cost = np.inf
        for k in allowed[idx]:
            val = adj[k, idx] + (0.0 if k in used else box[k])
            if val < best_cost - 1e-12 or (
                abs(val - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = val
                best_k = k
        start2[item] = best_k
        used.add(best_k)
    starts.append(start2)

    best_assign = None
    best_cost = np.inf
    best_real = -1

    for st in starts:
        a, c = improve(st)
        r = real_count(a)
        if c < best_cost - 1e-12 or (abs(c - best_cost) <= 1e-12 and r > best_real):
            best_assign = a
            best_cost = c
            best_real = r

    # Bounded branch-and-bound refinement for small orders.
    if n <= 8:
        order = sorted(range(n), key=lambda i: len(allowed[i]))
        items_sorted = [items[i] for i in order]
        allowed_sorted = [allowed[i] for i in order]

        adj_sorted = np.empty_like(adj)
        for new_i, orig_i in enumerate(order):
            adj_sorted[:, new_i] = adj[:, orig_i]

        min_next = np.zeros(n + 1, dtype=np.float64)
        for i in range(n - 1, -1, -1):
            vals = [adj_sorted[k, i] for k in allowed_sorted[i]]
            min_next[i] = min_next[i + 1] + min(vals)

        assign = {}
        aborted = [False]
        max_nodes = 30000
        nodes = [0]

        def dfs(idx, cost, used):
            nonlocal best_assign, best_cost, best_real

            if aborted[0]:
                return
            if cost + min_next[idx] >= best_cost - 1e-12:
                return

            if idx == n:
                if cost < best_cost - 1e-12:
                    best_assign = assign.copy()
                    best_cost = cost
                    best_real = real_count(assign)
                elif abs(cost - best_cost) <= 1e-12:
                    r = real_count(assign)
                    if r > best_real:
                        best_assign = assign.copy()
                        best_real = r
                return

            facs = allowed_sorted[idx]
            facs = sorted(
                facs,
                key=lambda k: (
                    0 if k in used else 1,
                    adj_sorted[k, idx] + (0.0 if k in used else box[k]),
                ),
            )

            for k in facs:
                if aborted[0]:
                    return

                nodes[0] += 1
                if nodes[0] > max_nodes:
                    aborted[0] = True
                    return

                new_cost = cost + adj_sorted[k, idx]
                is_new = k not in used
                if is_new:
                    new_cost += box[k]

                if new_cost + min_next[idx + 1] >= best_cost - 1e-12:
                    continue

                assign[items_sorted[idx]] = k
                if is_new:
                    used.add(k)

                dfs(idx + 1, new_cost, used)

                if is_new:
                    used.remove(k)

        dfs(0, 0.0, set())

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = int(np.asarray(S).shape[1])

    pref = _valid_preferred_rate(artifact, K, I)
    scale = _compute_current_scale(inst, S, items, j)

    adj, allowed = _build_adjusted_cost(inst, S, items, j, pref, t, T, scale)

    box = [float(inst.b[k, j]) for k in range(K)]
    for idx in range(K):
        if not np.isfinite(box[idx]):
            box[idx] = 0.0

    best_assign, _ = _solve_order_assignment(items, allowed, adj, box)
    return {item: int(best_assign[item]) for item in items}