# DISPATCH_STRATEGY: decode the presolved preferred_rate/shadow_cap artifact into scarcity
# penalties for real inventory, using only future periods after the current order. Then solve a
# per-order facility-location problem exactly when size permits, otherwise use a bounded
# multi-start local-search heuristic. The artifact is the primary scarcity signal; if malformed,
# the penalty contribution is zero.

import numpy as np


def _decode_artifact(artifact, K, I):
    """Sanitize preferred_rate, shadow_cap, and rate_horizon from the artifact."""
    data = None
    if artifact is not None:
        try:
            data = artifact_data(artifact, default=None)
        except Exception:
            data = None

    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64), 0.0, 1

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            pref = np.zeros((K, I), dtype=np.float64)
        else:
            pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
            pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        rate_horizon = int(data.get("rate_horizon", 1))
        if rate_horizon < 1:
            rate_horizon = 1

        return pref, shadow_cap, rate_horizon
    except Exception:
        return np.zeros((K, I), dtype=np.float64), 0.0, 1


def _build_costs(inst, q, j, S, pref, shadow_cap, rate_horizon, t, T):
    """Build effective variable costs with an artifact-based scarcity penalty.

    The penalty is based on future periods after the current order, capped by
    the encoded horizon. Facility 0 is never penalized.
    """
    K = int(inst.n_facilities)
    items = list(inst.order_types[q])
    m = len(items)

    future_after = int(T) - int(t) - 1
    future_after = max(0, future_after)
    future_after = min(future_after, int(rate_horizon))

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    V = np.zeros((m, K), dtype=np.float64)

    for idx, item in enumerate(items):
        item = int(item)
        jj = int(j)

        V[idx, 0] = c_arr[0, item, jj]

        for k in range(1, K):
            if S_arr[k, item] <= 0.0:
                V[idx, k] = 1e30
                continue

            v = float(c_arr[k, item, jj])

            rate = pref[k, item] if k < pref.shape[0] and item < pref.shape[1] else 0.0
            if future_after > 0 and rate > 1e-12:
                target = rate * future_after
                if target > 1e-12:
                    shortage = 1.0 - S_arr[k, item] / target
                    if shortage > 0.0:
                        v += shadow_cap * shortage

            V[idx, k] = v

    bvec = np.asarray(b_arr[:, jj], dtype=np.float64)
    return V, bvec, items


def _assignment_cost(V, bvec, assign):
    """Variable cost plus used-facility box fees only for facilities actually used."""
    total = 0.0
    used = set()
    for i, k in enumerate(assign):
        total += V[i, k]
        used.add(int(k))
    total += sum(bvec[k] for k in used)
    return float(total)


def _local_improve_assignment(V, bvec, assign):
    """Improve an assignment by single-item moves and full-facility merges."""
    m, K = V.shape
    current = list(assign)
    cur_cost = _assignment_cost(V, bvec, current)

    improved = True
    while improved:
        improved = False

        # Single-item move.
        for i in range(m):
            old = current[i]
            for k in range(K):
                if k == old or V[i, k] >= 1e30:
                    continue
                trial = current.copy()
                trial[i] = k
                trial_cost = _assignment_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Move all items from one used facility to another facility.
        used = set(current)
        for old in list(used):
            items_old = [i for i, k in enumerate(current) if k == old]
            for new in range(K):
                if new == old:
                    continue
                trial = current.copy()
                feasible = True
                for i in items_old:
                    if V[i, new] >= 1e30:
                        feasible = False
                        break
                    trial[i] = new
                if not feasible:
                    continue
                trial_cost = _assignment_cost(V, bvec, trial)
                if trial_cost < cur_cost - 1e-12:
                    current = trial
                    cur_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    return current


def _solve_order(V, bvec):
    """Solve the order-level assignment problem.

    - If the order is small (<= 12 items), use exact subset DP over items.
    - If the facility count is moderate (<= 14), enumerate facility subsets exactly,
      charging only facilities actually used.
    - Otherwise use a bounded multi-start local-search heuristic.
    """
    m, K = V.shape
    if m == 0:
        return []

    # Exact partition DP over item subsets.
    if m <= 12:
        size = 1 << m
        lsb_index = [0] * size
        for i in range(m):
            lsb_index[1 << i] = i

        F = np.full(size, 1e30, dtype=np.float64)
        block_fac = np.zeros(size, dtype=np.int64)

        for k in range(K):
            sums = np.zeros(size, dtype=np.float64)
            for mask in range(1, size):
                lsb = mask & -mask
                idx = lsb_index[lsb]
                s = sums[mask ^ lsb] + V[idx, k]
                sums[mask] = s
                if s < 1e30:
                    val = s + bvec[k]
                    if val < F[mask]:
                        F[mask] = val
                        block_fac[mask] = k

        dp = np.full(size, 1e30, dtype=np.float64)
        prev = np.zeros(size, dtype=np.int64)
        dp[0] = 0.0

        for mask in range(1, size):
            sub = mask
            best = 1e30
            best_sub = 0
            while sub:
                cand = dp[mask ^ sub] + F[sub]
                if cand < best:
                    best = cand
                    best_sub = sub
                sub = (sub - 1) & mask
            dp[mask] = best
            prev[mask] = best_sub

        if dp[size - 1] < 1e29:
            assign = [0] * m
            mask = size - 1
            while mask:
                sub = int(prev[mask])
                if sub == 0:
                    break
                k = int(block_fac[sub])
                s = sub
                while s:
                    lsb = s & -s
                    idx = lsb_index[lsb]
                    assign[idx] = k
                    s ^= lsb
                mask ^= sub
            return assign

    # Exact enumeration over used facility subsets when K is moderate.
    if K <= 14:
        best_assign = None
        best_cost = 1e30
        best_boxes = 10**9

        for mask in range(1, 1 << K):
            allowed = [k for k in range(K) if mask & (1 << k)]
            if not allowed:
                continue

            assign = []
            total_var = 0.0
            feasible = True

            for i in range(m):
                best_k = allowed[0]
                best_v = V[i, best_k]

                for k in allowed[1:]:
                    v = V[i, k]
                    if v < best_v - 1e-12:
                        best_k = k
                        best_v = v

                if best_v >= 1e30:
                    feasible = False
                    break

                assign.append(best_k)
                total_var += best_v

            if not feasible:
                continue

            used = set(assign)
            total = total_var + sum(bvec[k] for k in used)
            boxes = len(used)

            if total < best_cost - 1e-12 or (
                abs(total - best_cost) <= 1e-12 and boxes < best_boxes
            ):
                best_cost = total
                best_assign = assign
                best_boxes = boxes

        if best_assign is not None:
            return best_assign

    # Large-order / large-facility fallback: bounded diverse initials + local search.
    candidates = []

    # All items to fallback.
    candidates.append([0] * m)

    # Single real-facility candidates, capped to the 10 most promising feasible facilities.
    single_scores = []
    for k in range(1, K):
        feasible = True
        total_var = 0.0
        for i in range(m):
            v = V[i, k]
            if v >= 1e30:
                feasible = False
                break
            total_var += v
        if feasible:
            single_scores.append((total_var, k))
    single_scores.sort()
    for _, k in single_scores[:10]:
        candidates.append([k] * m)

    # Greedy sequential incremental opening.
    assign = []
    used = set()
    for i in range(m):
        best_k = 0
        best_inc = V[i, 0] + (bvec[0] if 0 not in used else 0.0)
        for k in range(1, K):
            if V[i, k] >= 1e30:
                continue
            inc = V[i, k] + (bvec[k] if k not in used else 0.0)
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k
        assign.append(best_k)
        used.add(best_k)
    candidates.append(assign)

    # Forward facility-opening heuristic.
    opened = {0}
    open_assign = [0] * m
    open_cost = _assignment_cost(V, bvec, open_assign)

    while len(opened) - 1 < 8:
        best_k = -1
        best_trial = None
        best_trial_cost = open_cost

        for k in range(1, K):
            if k in opened:
                continue

            cand_facs = list(opened) + [k]
            trial = []
            for i in range(m):
                chose_k = cand_facs[0]
                chose_v = V[i, chose_k]
                for kk in cand_facs[1:]:
                    v = V[i, kk]
                    if v < chose_v - 1e-12:
                        chose_k = kk
                        chose_v = v
                trial.append(chose_k)

            trial_cost = _assignment_cost(V, bvec, trial)
            if trial_cost < best_trial_cost - 1e-12:
                best_trial_cost = trial_cost
                best_k = k
                best_trial = trial

        if best_k < 0:
            break

        opened.add(best_k)
        open_assign = best_trial
        open_cost = best_trial_cost

    candidates.append(open_assign)

    # Per-item cheapest ignoring box fees, plus its used-set refinement.
    cheap = []
    for i in range(m):
        best_k = 0
        best_v = V[i, 0]
        for k in range(1, K):
            if V[i, k] < best_v - 1e-12:
                best_k = k
                best_v = V[i, k]
        cheap.append(best_k)
    candidates.append(cheap)

    used_cheap = set(cheap)
    refine = []
    for i in range(m):
        best_k = used_cheap.pop()  # dummy, replaced below
        # Need an element from the set to initialize.
        used_cheap.add(best_k)
        best_k = None
        best_v = 1e30
        for kk in used_cheap:
            v = V[i, kk]
            if v < best_v - 1e-12:
                best_v = v
                best_k = kk
        refine.append(best_k if best_k is not None else 0)
    candidates.append(refine)

    # Exact subset enumeration over a small union of top per-item facilities.
    top_union = []
    for i in range(m):
        order = np.argsort(V[i, :], kind="stable")
        for kk in order[:4]:
            if V[i, int(kk)] < 1e30:
                top_union.append(int(kk))

    freq = {}
    for k in top_union:
        freq[k] = freq.get(k, 0) + 1

    selected = [0]
    for k in sorted(freq, key=lambda x: (freq[x], -x), reverse=True)[:13]:
        if k != 0:
            selected.append(k)

    if len(selected) <= 14:
        best_trial = None
        best_trial_cost = 1e30
        best_trial_boxes = 10**9

        for mask in range(1, 1 << len(selected)):
            allowed = [selected[i] for i in range(len(selected)) if mask & (1 << i)]
            trial = []
            total_var = 0.0
            feasible = True

            for i in range(m):
                chose_k = allowed[0]
                chose_v = V[i, chose_k]
                for k in allowed[1:]:
                    v = V[i, k]
                    if v < chose_v - 1e-12:
                        chose_k = k
                        chose_v = v
                if chose_v >= 1e30:
                    feasible = False
                    break
                trial.append(chose_k)
                total_var += chose_v

            if not feasible:
                continue

            used_trial = set(trial)
            cost = total_var + sum(bvec[k] for k in used_trial)
            boxes = len(used_trial)
            if cost < best_trial_cost - 1e-12 or (
                abs(cost - best_trial_cost) <= 1e-12 and boxes < best_trial_boxes
            ):
                best_trial_cost = cost
                best_trial = trial
                best_trial_boxes = boxes

        if best_trial is not None:
            candidates.append(best_trial)

    # Local-improve every candidate and keep the best.
    best_assign = None
    best_cost = 1e30
    best_boxes = 10**9

    for cand in candidates:
        if cand is None:
            continue
        improved = _local_improve_assignment(V, bvec, cand)
        cost = _assignment_cost(V, bvec, improved)
        boxes = len(set(improved))
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and boxes < best_boxes
        ):
            best_cost = cost
            best_assign = improved
            best_boxes = boxes

    return best_assign if best_assign is not None else [0] * m


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for order type q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(np.asarray(S).shape[1])

    pref, shadow_cap, rate_horizon = _decode_artifact(artifact, K, I)
    V, bvec, items = _build_costs(
        inst, q, j, S, pref, shadow_cap, rate_horizon, t, T
    )

    assign = _solve_order(V, bvec)

    return {int(item): int(assign[i]) for i, item in enumerate(items)}