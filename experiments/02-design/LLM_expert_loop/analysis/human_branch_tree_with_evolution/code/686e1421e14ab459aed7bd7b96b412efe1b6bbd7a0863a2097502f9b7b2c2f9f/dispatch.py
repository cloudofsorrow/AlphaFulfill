# DISPATCH_STRATEGY: Reconstruct the presolve shadow price from the Artifact's
# preferred_rate and shadow_cap. For each real facility-item, add a future-stock
# penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(1, T-t)))
# Then solve the current order's facility-location problem using original box fees
# and the penalty-adjusted item costs. This makes the Artifact the primary signal:
# scarce real stock becomes expensive and is released smoothly over the horizon.

def _fallback_adjusted_costs(inst, j, items, S):
    K = inst.n_facilities
    adj = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0 or S[k, item] > 1e-12:
                row.append(float(inst.c[k, item, j]))
            else:
                row.append(float('inf'))
        adj.append(row)
    boxes = [float(inst.b[k, j]) for k in range(K)]
    return adj, boxes


def _build_adjusted_costs(inst, j, items, S, preferred_rate, shadow_cap, t, T):
    K = inst.n_facilities
    remaining_periods = max(1.0, float(T - t))
    adj = []

    for k in range(K):
        row = []
        for item in items:
            val = float(inst.c[k, item, j])

            if k == 0:
                row.append(val)
                continue

            stock = float(S[k, item])
            if stock <= 1e-12:
                row.append(float('inf'))
                continue

            rate = float(preferred_rate[k, item])
            if rate < 0.0:
                rate = 0.0

            target = rate * remaining_periods
            if target > 1e-12:
                coverage = stock / target
                if coverage < 1.0:
                    val += shadow_cap * (1.0 - coverage)

            row.append(val)

        adj.append(row)

    boxes = [float(inst.b[k, j]) for k in range(K)]
    return adj, boxes


def _solve_order_dp(adj, boxes):
    K = len(boxes)
    n = len(adj[0])
    if n == 0:
        return []

    size = 1 << n
    bit_to_idx = [0] * size
    for i in range(n):
        bit_to_idx[1 << i] = i

    # group[mask] = best cost to serve exactly the items in mask from one facility
    group = [float('inf')] * size
    for k in range(K):
        box = boxes[k]
        row = adj[k]

        sums = [0.0] * size
        for mask in range(1, size):
            lsb = mask & -mask
            idx = bit_to_idx[lsb]
            prev = sums[mask ^ lsb]
            val = row[idx]
            if prev < float('inf') and val < float('inf'):
                sums[mask] = prev + val
            else:
                sums[mask] = float('inf')

        for mask in range(1, size):
            total = sums[mask] + box
            if total < group[mask]:
                group[mask] = total

    # dp[mask] = best cost to serve item set mask, partitioning into facility groups
    dp = [float('inf')] * size
    dp[0] = 0.0
    for mask in range(1, size):
        sub = mask
        best = float('inf')
        while sub:
            val = dp[mask ^ sub] + group[sub]
            if val < best:
                best = val
            sub = (sub - 1) & mask
        dp[mask] = best

    # Backtrack
    assignment = [-1] * n
    mask = size - 1
    while mask:
        sub = mask
        chosen = 0
        tol = 1e-7 * max(1.0, abs(dp[mask]))
        while sub:
            if abs(dp[mask] - (dp[mask ^ sub] + group[sub])) < tol:
                chosen = sub
                break
            sub = (sub - 1) & mask

        if chosen == 0:
            chosen = mask & -mask

        best_k = 0
        best_cost = float('inf')
        for k in range(K):
            total = boxes[k]
            sub2 = chosen
            while sub2:
                lsb = sub2 & -sub2
                idx = bit_to_idx[lsb]
                total += adj[k][idx]
                sub2 ^= lsb

            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and k > 0 and best_k == 0
            ):
                best_cost = total
                best_k = k

        sub2 = chosen
        while sub2:
            lsb = sub2 & -sub2
            idx = bit_to_idx[lsb]
            assignment[idx] = best_k
            sub2 ^= lsb

        mask ^= chosen

    return assignment


def _solve_order_large(adj, boxes):
    K = len(boxes)
    n = len(adj[0])
    if n == 0:
        return []

    INF = float('inf')

    # Build a bounded candidate facility set: top 5 facilities for each item, plus 0.
    candidates = {0}
    for idx in range(n):
        order = sorted(range(K), key=lambda k, idx=idx: adj[k][idx])
        for k in order[:5]:
            candidates.add(k)
            if len(candidates) >= 60:
                break
        if len(candidates) >= 60:
            break

    cand_list = sorted(candidates)

    def eval_used(used):
        assignment = [-1] * n
        total = 0.0
        for k in used:
            total += boxes[k]

        for idx in range(n):
            best = INF
            best_k = 0
            for k in used:
                val = adj[k][idx]
                if val < best:
                    best = val
                    best_k = k

            if best >= INF / 2:
                return None, INF

            assignment[idx] = best_k
            total += best

        return assignment, total

    best_assignment = [0] * n
    best_used = {0}
    best_total = INF
    a, val = eval_used(best_used)
    if a is not None:
        best_assignment, best_total = a, val

    # Singletons
    for k in cand_list:
        a, val = eval_used({k})
        if a is not None and val < best_total - 1e-9:
            best_assignment, best_total, best_used = a, val, {k}

    # Greedy add
    improved = True
    while improved:
        improved = False
        for k in cand_list:
            if k in best_used:
                continue
            candidate = set(best_used)
            candidate.add(k)
            a, val = eval_used(candidate)
            if a is not None and val < best_total - 1e-9:
                best_assignment, best_total, best_used = a, val, candidate
                improved = True
                break

    # Greedy drop
    improved = True
    while improved:
        improved = False
        for k in list(best_used):
            if k == 0 and len(best_used) == 1:
                continue
            candidate = set(best_used)
            candidate.discard(k)
            a, val = eval_used(candidate)
            if a is not None and val < best_total - 1e-9:
                best_assignment, best_total, best_used = a, val, candidate
                improved = True
                break

    return best_assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = inst.n_facilities
    I = int(S.shape[1])

    data = artifact_data(artifact, default=None)

    adj = None
    boxes = None
    used_artifact = False

    if isinstance(data, dict):
        preferred_rate = data.get("preferred_rate")
        shadow_cap = data.get("shadow_cap")

        if isinstance(preferred_rate, np.ndarray) and preferred_rate.shape == (K, I):
            if isinstance(shadow_cap, (int, float, np.integer, np.floating)):
                cap = float(shadow_cap)
                if np.isfinite(cap) and cap > 0:
                    adj, boxes = _build_adjusted_costs(
                        inst, j, items, S, preferred_rate, cap, t, T
                    )
                    used_artifact = True

    if not used_artifact:
        adj, boxes = _fallback_adjusted_costs(inst, j, items, S)

    n = len(items)
    if n <= 13:
        assignment_idx = _solve_order_dp(adj, boxes)
    else:
        assignment_idx = _solve_order_large(adj, boxes)

    return {items[idx]: int(assignment_idx[idx]) for idx in range(n)}