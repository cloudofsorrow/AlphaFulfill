# DISPATCH_STRATEGY: Validate the fixed preferred_rate artifact; if valid, convert it into
# per-(facility,item) opportunity-cost penalties using an initial-price-anchored mixture.
# For each real facility-item pair with positive stock: old is a linear shortage penalty
# relative to current coverage of preferred_rate*(T-t), and hazard is a normal-tail
# probability approximation anchored at the initial stock and initial price. The mixed
# penalty is added to variable cost per item. The order-level solver exactly minimizes
# augmented item costs plus per-used-facility box fees for K<=12, exact item-partition for
# small orders with many facilities, and greedy/local search otherwise. Missing/corrupt
# artifacts safely fall back to raw costs and box fees.

def _validate_preferred_rate(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    raw = data.get("preferred_rate")
    if raw is None or not isinstance(raw, np.ndarray):
        return None
    if raw.shape != (K, I):
        return None
    if not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        return None

    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        return None
    if np.any(arr < 0):
        return None
    if K > 0 and np.any(arr[0] != 0):
        return None

    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")
    if not isinstance(item_ids, np.ndarray) or item_ids.shape != (I,):
        return None
    if not isinstance(facility_ids, np.ndarray) or facility_ids.shape != (K,):
        return None

    return arr


def _compute_penalties(preferred_rate, S, items, j, c, b, t, T):
    K = S.shape[0]
    n = len(items)
    penalties = np.zeros((K, n), dtype=float)

    if preferred_rate is None:
        return penalties

    rem = max(0.0, float(T - t))
    if rem <= 0:
        return penalties

    # Scale is anchored by the current order's positive real-facility variable-cost gaps
    # and the largest box fee for the order's region.
    max_gap = 0.0
    for item in items:
        c0 = float(c[0, item, j])
        for k in range(1, K):
            if S[k, item] > 0:
                gap = c0 - float(c[k, item, j])
                if gap > max_gap:
                    max_gap = gap

    max_box = 0.0
    for k in range(K):
        val = float(b[k, j])
        if val > max_box:
            max_box = val

    scale = max(max_gap, max_box, 1e-6)

    Tf = float(T)

    for idx, item in enumerate(items):
        for k in range(1, K):
            stock = S[k, item]
            if stock <= 0:
                continue

            r = float(preferred_rate[k, item])

            # Old linear coverage penalty.
            if r <= 0.0 or rem <= 1e-12:
                old = 0.0
            else:
                need = r * rem
                if need <= 1e-12:
                    old = 0.0
                else:
                    coverage = float(stock) / need
                    shortage = min(1.0, max(0.0, 1.0 - coverage))
                    old = scale * shortage

            s0 = float(inst.S[k, item])
            u = min(r, s0 / max(Tf, 1.0))

            denom_price = max(r * Tf, 1e-12)
            price0 = scale * max(0.0, 1.0 - s0 / denom_price)

            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * Tf
                muc = u * max(Tf - float(t) - 1.0, 0.0)

                denom0 = max(2.0 * mu0, 1e-12)
                p0 = 0.5 * math.erfc((s0 - 0.5 - mu0) / math.sqrt(denom0))

                if muc > 0:
                    denomc = max(2.0 * muc, 1e-12)
                    pc = 0.5 * math.erfc((stock - 0.5 - muc) / math.sqrt(denomc))
                else:
                    pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalties[k, idx] = 0.5 * old + 0.5 * hazard
            else:
                penalties[k, idx] = old

    return penalties


def _solve_order_assignment(costs, box, items):
    K = costs.shape[0]
    n = costs.shape[1]
    if n == 0:
        return {}

    eps = 1e-12

    # Exact facility-subset DP when facility count is small enough.
    if K <= 12:
        limit = 1 << K
        if limit * n <= 500000:
            box_sum = [0.0] * limit
            for mask in range(1, limit):
                lsb = mask & -mask
                k = lsb.bit_length() - 1
                box_sum[mask] = box_sum[mask ^ lsb] + float(box[k])

            item_min = []
            for idx in range(n):
                arr = [float('inf')] * limit
                for mask in range(1, limit):
                    lsb = mask & -mask
                    k = lsb.bit_length() - 1
                    prev = mask ^ lsb
                    v = float(costs[k, idx])
                    arr[mask] = arr[prev] if arr[prev] < v else v
                item_min.append(arr)

            best_mask = 0
            best_total = float('inf')
            for mask in range(1, limit):
                total = box_sum[mask]
                if total >= best_total:
                    continue
                for idx in range(n):
                    v = item_min[idx][mask]
                    if v >= float('inf') or total + v >= best_total:
                        total = float('inf')
                        break
                    total += v
                if total < best_total - eps:
                    best_total = total
                    best_mask = mask

            if best_mask == 0:
                return {item: 0 for item in items}

            allocation = {}
            for idx, item in enumerate(items):
                best_k = 0
                best_c = float('inf')
                m = best_mask
                while m:
                    lsb = m & -m
                    k = lsb.bit_length() - 1
                    v = float(costs[k, idx])
                    if v < best_c - eps or (abs(v - best_c) <= eps and k > 0 and best_k == 0):
                        best_c = v
                        best_k = k
                    m ^= lsb
                allocation[item] = int(best_k)
            return allocation

    # Exact item-partition DP for small orders with many facilities.
    if n <= 8 and K * (1 << n) <= 300000:
        total_masks = 1 << n
        block_cost = [float('inf')] * total_masks
        block_fac = [-1] * total_masks

        for k in range(K):
            arr = [0.0] * total_masks
            for mask in range(1, total_masks):
                lsb = mask & -mask
                idx = lsb.bit_length() - 1
                prev = mask ^ lsb
                arr[mask] = arr[prev] + float(costs[k, idx])
                total = arr[mask] + float(box[k])
                if total < block_cost[mask] - eps or (
                    abs(total - block_cost[mask]) <= eps
                    and k > 0
                    and block_fac[mask] == 0
                ):
                    block_cost[mask] = total
                    block_fac[mask] = k

        dp = [float('inf')] * total_masks
        dp[0] = 0.0
        parent_sub = [0] * total_masks
        parent_fac = [-1] * total_masks

        for mask in range(1, total_masks):
            best_val = float('inf')
            best_sub = 0
            best_fac = -1
            sub = mask
            while sub:
                rem = mask ^ sub
                val = dp[rem] + block_cost[sub]
                if val < best_val - eps or (
                    abs(val - best_val) <= eps
                    and best_fac == 0
                    and block_fac[sub] > 0
                ):
                    best_val = val
                    best_sub = sub
                    best_fac = block_fac[sub]
                sub = (sub - 1) & mask
            dp[mask] = best_val
            parent_sub[mask] = best_sub
            parent_fac[mask] = best_fac

        allocation = {item: 0 for item in items}
        mask = total_masks - 1
        while mask:
            sub = parent_sub[mask]
            k = parent_fac[mask]
            if k < 0 or k >= K:
                k = 0
            m = sub
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                allocation[items[idx]] = int(k)
                m ^= lsb
            mask ^= sub
        return allocation

    # Large fallback: box-aware greedy with bounded local search.
    allocation = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_val = float('inf')
        for k in range(K):
            if not np.isfinite(costs[k, idx]):
                continue
            val = float(costs[k, idx]) + (0.0 if k in used else float(box[k]))
            if val < best_val - eps or (abs(val - best_val) <= eps and k > 0 and best_k == 0):
                best_val = val
                best_k = k
        allocation[item] = int(best_k)
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(float(box[k]) for k in used_facs)
        for idx, item in enumerate(items):
            total += float(costs[a[item], idx])
        return total

    current = total_cost(allocation)
    improved = True
    passes = 0

    while improved and passes < 6:
        improved = False
        passes += 1

        for idx, item in enumerate(items):
            old = allocation[item]
            for k in range(K):
                if k == old:
                    continue
                new_assign = allocation.copy()
                new_assign[item] = k
                val = total_cost(new_assign)
                if val < current - eps:
                    allocation = new_assign
                    current = val
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        for old_k in list(set(allocation.values())):
            items_old = [item for item in items if allocation[item] == old_k]
            if not items_old:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = allocation.copy()
                for item in items_old:
                    new_assign[item] = new_k
                val = total_cost(new_assign)
                if val < current - eps:
                    allocation = new_assign
                    current = val
                    improved = True
                    break
            if improved:
                break

    return allocation


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    K = S.shape[0]
    I = S.shape[1]

    preferred_rate = _validate_preferred_rate(artifact, K, I)

    n = len(items)
    if n == 0:
        return {}

    costs = np.full((K, n), np.inf, dtype=float)
    for idx, item in enumerate(items):
        costs[0, idx] = float(inst.c[0, item, j])

    penalties = _compute_penalties(
        preferred_rate, S, items, j, inst.c, inst.b, t, T
    )

    for k in range(1, K):
        for idx, item in enumerate(items):
            if S[k, item] > 0:
                costs[k, idx] = float(inst.c[k, item, j]) + float(penalties[k, idx])

    box = [float(inst.b[k, j]) for k in range(K)]

    allocation = _solve_order_assignment(costs, box, items)

    for item in items:
        if item not in allocation:
            allocation[item] = 0
        else:
            k = int(allocation[item])
            if k < 0 or k >= K:
                allocation[item] = 0

    return allocation