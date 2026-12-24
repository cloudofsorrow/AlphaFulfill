# DISPATCH_STRATEGY:
#   Use the fixed presolve Artifact policy as the primary signal.
#   For each real facility/item candidate, compute an adjusted decision score:
#       score = c[k,i,j] + scarcity_penalty
#   where scarcity_penalty is based on the remaining *future* periods
#   n = max(0, T - t - 1). If n == 0 there is no future opportunity value,
#   so all real-facility penalties are forced to zero.
#   For n > 0 the existing bid/rate/safety rule is preserved:
#       target = rate*n + safety*sqrt(n)
#       coverage = clamp(target / stock_after, 0.25, 2.0)
#       penalty = bid*coverage, with fallback gap rule when bid == 0.
#   Then solve the whole-order facility-set problem exactly when small,
#   otherwise greedily, including per-order box fee b[k,j] once per used facility.
def _get_policy(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None
    pol = data.get("policy")
    if pol is None:
        return None
    try:
        pol = np.asarray(pol, dtype=np.float64)
    except Exception:
        return None
    if pol.shape != (K, I, 3):
        return None
    if not np.all(np.isfinite(pol)):
        return None
    return pol


def _build_candidates(inst, q, j, S, policy, t, T):
    items = list(inst.order_types[q])
    K, I = S.shape

    # Remaining periods AFTER the current order.
    n = max(0.0, float(T - t - 1))
    sqrt_n = float(np.sqrt(n))
    terminal = n <= 0.0

    candidates = []
    for item in items:
        opts = []

        # Real facilities first: if scores tie, prefer using real inventory
        # over the fictitious fallback facility.
        for k in range(1, K):
            if S[k, item] <= 0:
                continue

            base = float(inst.c[k, item, j])
            penalty = 0.0

            if not terminal and policy is not None:
                bid = max(0.0, float(policy[k, item, 0]))
                rate = min(1.0, max(0.0, float(policy[k, item, 1])))
                safety = max(0.0, float(policy[k, item, 2]))

                target = rate * n + safety * sqrt_n
                stock_after = float(S[k, item]) - 1.0

                if bid > 1e-12:
                    if target > 1e-12:
                        ratio = target / max(stock_after, 1e-12)
                        coverage = min(2.0, max(0.25, ratio))
                    else:
                        coverage = 1.0
                    penalty = bid * coverage
                elif target > 1e-12 and stock_after < target:
                    # Mild reservation signal when artifact target says stock
                    # is below its remaining-horizon target but bid price is zero.
                    gap = max(0.0, float(inst.c[0, item, j]) - base)
                    penalty = gap * 0.10

            opts.append((k, base + penalty))

        # Fallback facility 0 is always feasible.
        opts.append((0, float(inst.c[0, item, j])))
        candidates.append(opts)

    return candidates, items


def _solve_exact(items, candidates, box_fee):
    dp = {0: 0.0}

    for opts in candidates:
        ndp = {}
        for mask, cur_cost in dp.items():
            for k, v in opts:
                bit = 1 << k
                new_mask = mask | bit
                add = v if (mask & bit) else v + box_fee[k]
                val = cur_cost + add
                old = ndp.get(new_mask)
                if old is None or val < old - 1e-12:
                    ndp[new_mask] = val
        dp = ndp

    if not dp:
        return {item: 0 for item in items}

    best_mask = min(dp, key=lambda m: dp[m])

    alloc = {}
    for idx, opts in enumerate(candidates):
        best_k = None
        best_v = float("inf")
        for k, v in opts:
            if (best_mask & (1 << k)) and v < best_v:
                best_v = v
                best_k = k
        if best_k is None:
            best_k = 0
        alloc[items[idx]] = int(best_k)

    return alloc


def _solve_greedy(items, candidates, box_fee):
    n = len(items)

    cost_cache = []
    for opts in candidates:
        d = {}
        for k, v in opts:
            d[k] = v
        cost_cache.append(d)

    assign = [0] * n
    used = set()

    # Initial sequential choice including one-time box fee for newly used facilities.
    for idx in range(n):
        best_k = 0
        best_total = float("inf")
        for k, v in candidates[idx]:
            add = v + (box_fee[k] if k not in used else 0.0)
            if add < best_total - 1e-12:
                best_total = add
                best_k = k
        assign[idx] = int(best_k)
        used.add(int(best_k))

    def total_cost(vec):
        used_facs = set(vec)
        total = sum(box_fee[k] for k in used_facs)
        for idx in range(n):
            total += cost_cache[idx].get(vec[idx], float("inf"))
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 10:
        improved = False
        passes += 1

        # Single-item moves.
        for idx in range(n):
            old = assign[idx]
            for k, v in candidates[idx]:
                if k == old:
                    continue
                new_vec = list(assign)
                new_vec[idx] = k
                cost = total_cost(new_vec)
                if cost < current - 1e-10:
                    assign = new_vec
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items currently handled by one facility to another facility.
        used_facs = set(assign)
        for old_k in used_facs:
            idxs = [i for i, k in enumerate(assign) if k == old_k]
            if not idxs:
                continue

            for new_k in range(len(box_fee)):
                if new_k == old_k:
                    continue

                new_vec = list(assign)
                ok = True
                for idx in idxs:
                    if new_k not in cost_cache[idx]:
                        ok = False
                        break
                if not ok:
                    continue

                for idx in idxs:
                    new_vec[idx] = new_k

                cost = total_cost(new_vec)
                if cost < current - 1e-10:
                    assign = new_vec
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return {items[i]: int(assign[i]) for i in range(n)}


def dispatch(q, j, S, rng, artifact, t, T):
    K, I = S.shape
    items = list(inst.order_types[q])

    if not items:
        return {}

    policy = _get_policy(artifact, K, I)
    if policy is None:
        policy = np.zeros((K, I, 3), dtype=np.float64)

    candidates, items = _build_candidates(inst, q, j, S, policy, t, T)
    box_fee = [float(inst.b[k, j]) for k in range(K)]

    use_exact = False
    if K <= 16:
        states = 1 << K
        if states * len(items) <= 1000000:
            use_exact = True

    if use_exact:
        alloc = _solve_exact(items, candidates, box_fee)
    else:
        alloc = _solve_greedy(items, candidates, box_fee)

    # Ensure every item has a valid facility assignment.
    for item in items:
        k = alloc.get(item, 0)
        if not (0 <= int(k) < K):
            alloc[item] = 0
        else:
            alloc[item] = int(k)

    return alloc