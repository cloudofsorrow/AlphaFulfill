# DISPATCH_STRATEGY: Use the artifact's opportunity-adjusted priority scores as
# item-facility rewards. The opportunity term is rescaled by remaining periods
# (T - t - 1)/(T - 1) so inventory becomes less scarce near the horizon end.
# For each order, maximize sum of rewards minus the per-order box fees for each
# facility that ships at least one item. Small orders are solved by exact
# set-partition DP; larger orders use greedy facility opening followed by local
# item and whole-facility moves.

NEG = -1e15


def _get_priority(artifact):
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None
    P = data.get('priority', None)
    if not isinstance(P, np.ndarray):
        return None
    if P.ndim != 3:
        return None
    I = inst.S.shape[1]
    K = inst.n_facilities
    J = inst.lam.shape[1]
    if P.shape != (I, K, J):
        return None
    if P.dtype.kind not in ('f', 'i'):
        return None
    return P


def _item_weight(i, k, j, S, P_priority, t, T, inst):
    if k == 0:
        return 0.0
    if S[k, i] <= 0:
        return NEG

    # Immediate variable-cost saving of using real facility k rather than
    # fallback for this item and region.
    a = float(inst.c[0, i, j] - inst.c[k, i, j])

    if P_priority is None:
        return a

    p = float(P_priority[i, k, j])
    if not math.isfinite(p):
        p = a
    if p <= -1e8:
        # Artificial "no stock" sentinel in the true artifact. If live stock is
        # positive, the artifact is not meaningful here; use immediate saving.
        p = a

    # Artifact was computed with future_mult = T - 1 after a first arrival.
    opp = a - p
    if opp < 0.0:
        opp = 0.0

    if T > 1:
        rem = max(0, T - t - 1)
        scale = rem / float(T - 1)
    else:
        scale = 0.0
    scale = max(0.0, min(1.0, scale))

    w = a - opp * scale
    if not math.isfinite(w):
        w = a
    return float(w)


def _solve_exact(items, j, S, P_priority, t, T, inst):
    n = len(items)
    K = inst.n_facilities
    candidate_ks = [k for k in range(1, K) if any(S[k, item] > 0 for item in items)]

    w = [[NEG] * K for _ in range(n)]
    for idx, item in enumerate(items):
        w[idx][0] = 0.0
        for k in candidate_ks:
            w[idx][k] = _item_weight(item, k, j, S, P_priority, t, T, inst)

    N = 1 << n
    best_block = [0.0] * N
    best_fac_block = [0] * N
    b0 = float(inst.b[0, j])

    for mask in range(1, N):
        best = -b0
        best_f = 0
        for k in candidate_ks:
            score = -float(inst.b[k, j])
            feasible = True
            mm = mask
            while mm:
                lsb = mm & -mm
                idx = lsb.bit_length() - 1
                wk = w[idx][k]
                if wk <= NEG / 2:
                    feasible = False
                    break
                score += wk
                mm ^= lsb
            if feasible and score > best:
                best = score
                best_f = k
        best_block[mask] = best
        best_fac_block[mask] = best_f

    f = [NEG] * N
    f[0] = 0.0
    best_sub = [0] * N

    for mask in range(1, N):
        best_val = NEG
        sub = mask
        while sub:
            rest = mask ^ sub
            val = best_block[sub] + f[rest]
            if val > best_val:
                best_val = val
                best_sub[mask] = sub
            sub = (sub - 1) & mask
        f[mask] = best_val

    alloc = {}
    mask = N - 1
    while mask:
        sub = best_sub[mask]
        fac = best_fac_block[sub]
        mm = sub
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            alloc[items[idx]] = int(fac)
            mm ^= lsb
        mask ^= sub

    return alloc


def _solve_greedy(items, j, S, P_priority, t, T, inst):
    n = len(items)
    K = inst.n_facilities
    candidate_ks = [k for k in range(1, K) if any(S[k, item] > 0 for item in items)]

    w = [[NEG] * K for _ in range(n)]
    for idx, item in enumerate(items):
        w[idx][0] = 0.0
        for k in candidate_ks:
            w[idx][k] = _item_weight(item, k, j, S, P_priority, t, T, inst)

    b_j = [float(inst.b[k, j]) for k in range(K)]

    alloc = [0] * n
    used_count = [0] * K
    used_count[0] = n

    # Greedy facility opening. Moves items from fallback to the facility that
    # gives the best immediate score improvement, including possible fallback-box
    # savings when all remaining fallback items are moved.
    while True:
        fallback_idxs = [idx for idx in range(n) if alloc[idx] == 0]
        if not fallback_idxs:
            break

        best_k = -1
        best_items = []
        best_gain = 0.0

        for k in candidate_ks:
            fixed = 0.0 if used_count[k] > 0 else b_j[k]
            sum_pos = 0.0
            pos_items = []
            all_feasible = True
            sum_all = 0.0

            for idx in fallback_idxs:
                wk = w[idx][k]
                if wk <= NEG / 2:
                    all_feasible = False
                else:
                    sum_all += wk
                    if wk > 0.0:
                        sum_pos += wk
                        pos_items.append(idx)

            if sum_pos > 0.0 and sum_pos - fixed > best_gain + 1e-12:
                best_gain = sum_pos - fixed
                best_k = k
                best_items = pos_items

            if all_feasible and fallback_idxs:
                gain_all = sum_all - fixed + b_j[0]
                if gain_all > best_gain + 1e-12:
                    best_gain = gain_all
                    best_k = k
                    best_items = fallback_idxs

        if best_k < 0:
            break

        for idx in best_items:
            alloc[idx] = best_k
        used_count[0] -= len(best_items)
        used_count[best_k] += len(best_items)

    facilities = [0] + candidate_ks

    # Local search: individual item moves and whole-facility merges.
    for _ in range(6):
        improved = False

        for idx in range(n):
            old = alloc[idx]
            old_w = w[idx][old]
            for k in facilities:
                if k == old:
                    continue
                wk = w[idx][k]
                if wk <= NEG / 2:
                    continue

                delta = wk - old_w
                if used_count[old] == 1:
                    delta += b_j[old]
                if used_count[k] == 0:
                    delta -= b_j[k]

                if delta > 1e-12:
                    alloc[idx] = k
                    used_count[old] -= 1
                    used_count[k] += 1
                    improved = True
                    break

        merge_improved = False
        for k in facilities:
            items_k = [idx for idx in range(n) if alloc[idx] == k]
            if not items_k:
                continue

            for l in facilities:
                if l == k:
                    continue

                delta = 0.0
                ok = True
                for idx in items_k:
                    wl = w[idx][l]
                    if wl <= NEG / 2:
                        ok = False
                        break
                    delta += wl - w[idx][k]

                if not ok:
                    continue

                delta += b_j[k]
                if used_count[l] == 0:
                    delta -= b_j[l]

                if delta > 1e-12:
                    for idx in items_k:
                        alloc[idx] = l
                    used_count[k] = 0
                    used_count[l] += len(items_k)
                    merge_improved = True
                    break

            if merge_improved:
                break

        if not improved and not merge_improved:
            break

    allocation = {}
    for idx, item in enumerate(items):
        allocation[item] = int(alloc[idx])
    return allocation


def dispatch(q, j, S, rng, artifact, t, T):
    items = inst.order_types[q]
    if not items:
        return {}

    P_priority = _get_priority(artifact)

    if len(items) <= 10:
        alloc = _solve_exact(items, j, S, P_priority, t, T, inst)
    else:
        alloc = _solve_greedy(items, j, S, P_priority, t, T, inst)

    for i in items:
        if i not in alloc:
            alloc[i] = 0

    return alloc