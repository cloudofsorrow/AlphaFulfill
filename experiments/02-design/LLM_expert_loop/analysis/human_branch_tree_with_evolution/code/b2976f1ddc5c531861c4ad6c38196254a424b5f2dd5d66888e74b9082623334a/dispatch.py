# DISPATCH_STRATEGY: Use the presolve priority scores as opportunity-adjusted
# item-facility savings. For the current order, adjust the opportunity part by
# remaining periods (T-t-1)/(T-1), then make an order-level assignment that
# minimizes -sum(scores) + per-used-real-facility box fees, with a b0 rebate if
# fallback is not used. Small orders are solved exactly with subset partition DP;
# larger orders use greedy facility opening guided by the same scores.

def get_scores(q, j, S, t, T, artifact):
    I = S.shape[1]
    K = inst.n_facilities
    J = inst.lam.shape[1]
    items = list(inst.order_types[q])

    data = artifact_data(artifact, None)
    priority = None
    if isinstance(data, dict):
        arr = data.get('priority')
        if arr is not None:
            try:
                arr = np.asarray(arr, dtype=np.float64)
                if arr.shape == (I, K, J):
                    priority = arr
            except (TypeError, ValueError):
                priority = None

    scores = []
    for i in items:
        row = [0.0]  # fallback score relative to all-fallback baseline
        for k in range(1, K):
            if S[k, i] <= 0:
                row.append(-1e100)
                continue

            a = float(inst.c[0, i, j] - inst.c[k, i, j])
            score = a

            if priority is not None:
                try:
                    p_raw = float(priority[i, k, j])
                except (TypeError, ValueError, IndexError):
                    p_raw = a
                if not math.isfinite(p_raw):
                    p_raw = a

                # Priority = a - opportunity.  Scale the opportunity to the
                # remaining periods after this order.
                opp = a - p_raw
                if opp < 0.0:
                    opp = 0.0
                if T > 1:
                    remaining_mult = max(0, T - t - 1) / float(T - 1)
                else:
                    remaining_mult = 0.0
                score = a - opp * remaining_mult

            row.append(score)
        scores.append(row)
    return scores


def solve_exact(items, scores, b_fac, b0):
    n = len(items)
    if n == 0:
        return {}

    size = 1 << n
    full = size - 1
    INF = 1e100

    low_idx = [0] * size
    for mask in range(1, size):
        low_idx[mask] = (mask & -mask).bit_length() - 1

    # best_real_cost[mask] = min over real facilities:
    # b[k] - sum_{i in mask} score[i,k], subject to stock feasibility.
    best_real_cost = [INF] * size
    best_real_fac = [-1] * size

    K = len(scores[0])
    for k in range(1, K):
        pvals = [scores[idx][k] for idx in range(n)]
        sum_score = [0.0] * size
        for mask in range(1, size):
            lb = low_idx[mask]
            prev = mask ^ (1 << lb)
            sum_score[mask] = sum_score[prev] + pvals[lb]

            if sum_score[mask] < -1e90:
                continue

            cost = b_fac[k] - sum_score[mask]
            if cost < best_real_cost[mask]:
                best_real_cost[mask] = cost
                best_real_fac[mask] = k

    # Fallback-allowed block costs: fallback block costs 0.
    best_allowed_cost = [0.0] * size
    best_allowed_fac = [0] * size
    for mask in range(1, size):
        if best_real_cost[mask] < 0.0:
            best_allowed_cost[mask] = best_real_cost[mask]
            best_allowed_fac[mask] = best_real_fac[mask]
        else:
            best_allowed_cost[mask] = 0.0
            best_allowed_fac[mask] = 0

    # DP for fallback allowed.
    dp = [INF] * size
    dp_prev = [-1] * size
    dp_sub = [-1] * size
    dp[0] = 0.0
    for mask in range(1, size):
        sub = mask
        while sub:
            rem = mask ^ sub
            val = dp[rem] + best_allowed_cost[sub]
            if val < dp[mask]:
                dp[mask] = val
                dp_prev[mask] = rem
                dp_sub[mask] = sub
            sub = (sub - 1) & mask

    # DP for no-fallback: every block must be served by a real facility.
    dp2 = [INF] * size
    dp2_prev = [-1] * size
    dp2_sub = [-1] * size
    dp2[0] = 0.0
    for mask in range(1, size):
        sub = mask
        while sub:
            rem = mask ^ sub
            block_cost = best_real_cost[sub]
            if block_cost < INF and dp2[rem] + block_cost < dp2[mask]:
                dp2[mask] = dp2[rem] + block_cost
                dp2_prev[mask] = rem
                dp2_sub[mask] = sub
            sub = (sub - 1) & mask

    best_fallback_allowed_val = dp[full]
    best_no_fallback_val = INF
    if dp2[full] < INF * 0.5:
        best_no_fallback_val = dp2[full] - b0

    if best_no_fallback_val < best_fallback_allowed_val - 1e-12:
        prev_arr = dp2_prev
        sub_arr = dp2_sub
        fac_for = best_real_fac
    else:
        prev_arr = dp_prev
        sub_arr = dp_sub
        fac_for = best_allowed_fac

    allocation = {}
    mask = full
    while mask:
        rem = prev_arr[mask]
        sub = sub_arr[mask]
        fac = fac_for[sub]
        if fac < 0:
            fac = 0

        mm = sub
        while mm:
            lb = mm & -mm
            idx = lb.bit_length() - 1
            allocation[items[idx]] = fac
            mm ^= lb

        mask = rem

    return allocation


def evaluate_assignment(alloc, scores, b_fac, b0):
    total = 0.0
    used = set()
    for idx, fac in enumerate(alloc):
        total -= scores[idx][fac]
        used.add(fac)
    for fac in used:
        if fac > 0:
            total += b_fac[fac]
    if 0 not in used:
        total -= b0
    return total


def solve_greedy(items, scores, b_fac, b0):
    n = len(items)
    if n == 0:
        return {}

    K = len(scores[0])
    NEG = -1e100
    INF = 1e100

    # Greedy with fallback available.
    open_allowed = set()
    cur_allowed = [0.0] * n  # fallback score is 0
    while True:
        best_k = -1
        best_gain = 1e-12
        for k in range(1, K):
            if k in open_allowed:
                continue
            gain = -b_fac[k]
            for idx in range(n):
                sc = scores[idx][k]
                if sc > cur_allowed[idx]:
                    gain += sc - cur_allowed[idx]
            if gain > best_gain:
                best_gain = gain
                best_k = k

        if best_k < 0 or best_gain <= 1e-12:
            break

        open_allowed.add(best_k)
        for idx in range(n):
            sc = scores[idx][best_k]
            if sc > cur_allowed[idx]:
                cur_allowed[idx] = sc

    alloc_allowed = [0] * n
    for idx in range(n):
        best_fac = 0
        best_sc = 0.0
        for k in open_allowed:
            sc = scores[idx][k]
            if sc > best_sc:
                best_sc = sc
                best_fac = k
        alloc_allowed[idx] = best_fac

    cost_allowed = evaluate_assignment(alloc_allowed, scores, b_fac, b0)

    # Greedy no-fallback, only if every item has at least one real option.
    coverable = [False] * n
    for idx in range(n):
        for k in range(1, K):
            if scores[idx][k] > NEG / 2:
                coverable[idx] = True
                break

    if all(coverable):
        open_no = set()
        cur_no = [NEG] * n

        while True:
            all_covered = all(cur_no[idx] > NEG / 2 for idx in range(n))

            best_k = -1
            if all_covered:
                best_gain = 1e-12
            else:
                best_gain = -INF

            for k in range(1, K):
                if k in open_no:
                    continue
                gain = -b_fac[k]
                for idx in range(n):
                    sc = scores[idx][k]
                    if sc > cur_no[idx]:
                        gain += sc - cur_no[idx]
                if gain > best_gain:
                    best_gain = gain
                    best_k = k

            if all_covered and (best_k < 0 or best_gain <= 1e-12):
                break
            if best_k < 0:
                break

            open_no.add(best_k)
            for idx in range(n):
                sc = scores[idx][best_k]
                if sc > cur_no[idx]:
                    cur_no[idx] = sc

        alloc_no = [0] * n
        for idx in range(n):
            best_fac = 0
            best_sc = NEG
            for k in open_no:
                sc = scores[idx][k]
                if sc > best_sc:
                    best_sc = sc
                    best_fac = k
            if best_fac == 0:
                for k in open_no:
                    if scores[idx][k] > NEG / 2:
                        best_fac = k
                        break
            alloc_no[idx] = best_fac

        cost_no = evaluate_assignment(alloc_no, scores, b_fac, b0)
    else:
        cost_no = INF
        alloc_no = None

    if alloc_no is not None and cost_no < cost_allowed - 1e-12:
        return dict(zip(items, alloc_no))
    else:
        return dict(zip(items, alloc_allowed))


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    scores = get_scores(q, j, S, t, T, artifact)

    K = inst.n_facilities
    b_fac = [0.0] * K
    for k in range(K):
        b_fac[k] = float(inst.b[k, j])
    b0 = b_fac[0]

    n = len(items)
    # Exact subset DP is bounded by both item count and facility count.
    use_exact = (n <= 12) and ((K - 1) * (1 << n) <= 300000)

    if use_exact:
        allocation = solve_exact(items, scores, b_fac, b0)
    else:
        allocation = solve_greedy(items, scores, b_fac, b0)

    for i in items:
        if i not in allocation:
            allocation[i] = 0

    return allocation