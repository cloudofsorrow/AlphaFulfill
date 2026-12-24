# DISPATCH_STRATEGY: Use the presolve Artifact's preferred_rate and shadow_cap to
# compute a per-unit scarcity penalty for each real facility-item pair. Compare
# remaining stock to remaining-horizon expected target usage =
# preferred_rate*(T-t). When stock is below target, add shadow_cap*(1 - stock/target)
# to the real facility-item cost. Then solve the current order's assignment
# problem with variable cost + scarcity penalty + per-order box fee. Small orders
# use an exact subset-DP over facility assignments; larger orders use a
# deterministic multi-start local-search heuristic.

import numpy as np


def _load_artifact(artifact, S):
    """Return (preferred_rate, shadow_cap) with robust validation."""
    pref = np.zeros_like(S, dtype=np.float64)
    cap = 0.0

    data = artifact_data(artifact, default=None)
    if data is None:
        return pref, cap

    raw_pref = data.get("preferred_rate")
    raw_cap = data.get("shadow_cap")

    if raw_pref is not None:
        try:
            pref_arr = np.asarray(raw_pref, dtype=np.float64)
        except Exception:
            pref_arr = None

        if pref_arr is not None and pref_arr.shape == S.shape:
            pref_arr = np.nan_to_num(pref_arr, nan=0.0, posinf=1e12, neginf=0.0)
            pref = np.clip(pref_arr, 0.0, 1e12)

    if raw_cap is not None:
        try:
            cap_arr = np.asarray(raw_cap, dtype=np.float64).reshape(-1)
            if cap_arr.size > 0:
                cap = float(cap_arr[0])
        except Exception:
            cap = 0.0

    if not np.isfinite(cap):
        cap = 0.0
    cap = max(0.0, min(cap, 1e12))

    return pref, cap


def _compute_penalty_matrix(S, pref, cap, t, T):
    """Convert target rates into a per-unit scarcity penalty for real facilities."""
    pen = np.zeros_like(S, dtype=np.float64)
    if cap <= 0.0:
        return pen

    remaining_horizon = max(1, int(T) - int(t))
    target = np.asarray(pref, dtype=np.float64) * remaining_horizon

    real_S = S[1:, :]
    real_target = target[1:, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(real_S, real_target)

    shortage = np.where(
        (real_target > 1e-12) & (real_S > 1e-12),
        np.clip(1.0 - ratio, 0.0, 1.0),
        0.0,
    )
    pen[1:, :] = cap * shortage
    return pen


def _solve_exact(order_items, j, S, c, b, penalty):
    """Exact subset-DP for small orders."""
    INF = 1e30
    m = len(order_items)
    if m == 0:
        return {}

    K = S.shape[0]
    A = np.full((K, m), INF, dtype=np.float64)
    B = np.asarray(b[:, j], dtype=np.float64)
    B = np.where(np.isfinite(B), B, INF)

    for f in range(K):
        Bf = float(B[f])
        for p, item in enumerate(order_items):
            vc = float(c[f, item, j])
            if not np.isfinite(vc):
                vc = INF
            if f == 0:
                A[f, p] = vc
            else:
                if S[f, item] > 1e-12:
                    vp = vc + float(penalty[f, item])
                    A[f, p] = vp if np.isfinite(vp) else INF

    size = 1 << m
    part_cost = np.full(size, INF, dtype=np.float64)
    part_fac = np.zeros(size, dtype=np.int32)

    for f in range(K):
        Bf = float(B[f])
        sums = np.zeros(size, dtype=np.float64)

        for mask in range(1, size):
            lsb = mask & -mask
            p = lsb.bit_length() - 1
            prev = mask ^ lsb

            if sums[prev] >= INF * 0.5 or A[f, p] >= INF * 0.5:
                sums[mask] = INF
            else:
                sums[mask] = sums[prev] + A[f, p]

        for mask in range(1, size):
            if sums[mask] >= INF * 0.5:
                cand = INF
            else:
                cand = sums[mask] + Bf

            if cand < part_cost[mask] - 1e-12:
                part_cost[mask] = cand
                part_fac[mask] = f

    dp = np.full(size, INF, dtype=np.float64)
    choice = np.zeros(size, dtype=np.int32)
    dp[0] = 0.0

    for mask in range(1, size):
        sub = mask
        best_val = INF
        best_sub = 0

        while sub:
            val = part_cost[sub] + dp[mask ^ sub]
            if val < best_val - 1e-12:
                best_val = val
                best_sub = sub
            sub = (sub - 1) & mask

        dp[mask] = best_val
        choice[mask] = best_sub

    assignment = {}
    mask = (1 << m) - 1

    while mask:
        sub = int(choice[mask])
        if sub == 0:
            sub = mask
            f = 0
        else:
            f = int(part_fac[sub])

        temp = sub
        while temp:
            lsb = temp & -temp
            p = lsb.bit_length() - 1
            assignment[order_items[p]] = f
            temp ^= lsb

        mask ^= sub

    return assignment


def _solve_greedy(order_items, j, S, c, b, penalty):
    """Deterministic multi-start local-search for larger orders."""
    INF = 1e30
    m = len(order_items)
    if m == 0:
        return {}

    K = S.shape[0]
    A = np.full((K, m), INF, dtype=np.float64)
    B = np.asarray(b[:, j], dtype=np.float64)
    B = np.where(np.isfinite(B), B, INF)

    for f in range(K):
        for p, item in enumerate(order_items):
            vc = float(c[f, item, j])
            if not np.isfinite(vc):
                vc = INF
            if f == 0:
                A[f, p] = vc
            else:
                if S[f, item] > 1e-12:
                    vp = vc + float(penalty[f, item])
                    A[f, p] = vp if np.isfinite(vp) else INF

    pos = {item: p for p, item in enumerate(order_items)}

    def cost_of(assignment):
        used = set(assignment.values())
        total = 0.0
        for item, k in assignment.items():
            total += float(A[k, pos[item]])
        for k in used:
            total += float(B[k])
        return total

    starts = []

    all_zero = {item: 0 for item in order_items}
    starts.append(all_zero)

    independent = {}
    for p, item in enumerate(order_items):
        feas = [f for f in range(K) if A[f, p] < INF * 0.5]
        best_f = min(feas, key=lambda x: (float(A[x, p]), 0 if x > 0 else 1))
        independent[item] = best_f
    starts.append(independent)

    sequential = {}
    used_seq = set()
    for p, item in enumerate(order_items):
        best_f = 0
        best_val = INF
        best_tie = 1
        for f in range(K):
            if A[f, p] >= INF * 0.5:
                continue
            extra = 0.0 if f in used_seq else float(B[f])
            val = float(A[f, p]) + extra
            tie = 0 if f > 0 else 1
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and tie < best_tie):
                best_val = val
                best_f = f
                best_tie = tie
        sequential[item] = best_f
        used_seq.add(best_f)
    starts.append(sequential)

    best_assignment = None
    best_cost = INF

    for start in starts:
        assignment = start.copy()
        cur_cost = cost_of(assignment)

        for _ in range(15):
            improved = False

            for item in order_items:
                old_f = assignment[item]
                for f in range(K):
                    if f == old_f or A[f, pos[item]] >= INF * 0.5:
                        continue
                    trial = assignment.copy()
                    trial[item] = f
                    trial_cost = cost_of(trial)
                    if trial_cost < cur_cost - 1e-12:
                        assignment = trial
                        cur_cost = trial_cost
                        improved = True

            used_facs = list(set(assignment.values()))
            for old_f in used_facs:
                items_old = [it for it, k in assignment.items() if k == old_f]
                for new_f in range(K):
                    if new_f == old_f:
                        continue
                    if any(A[new_f, pos[it]] >= INF * 0.5 for it in items_old):
                        continue
                    trial = assignment.copy()
                    for it in items_old:
                        trial[it] = new_f
                    trial_cost = cost_of(trial)
                    if trial_cost < cur_cost - 1e-12:
                        assignment = trial
                        cur_cost = trial_cost
                        improved = True

            if not improved:
                break

        if cur_cost < best_cost - 1e-12:
            best_cost = cur_cost
            best_assignment = assignment

    if best_assignment is None:
        best_assignment = {item: 0 for item in order_items}

    return best_assignment


def dispatch(q, j, S, rng, artifact, t, T):
    order_items = list(inst.order_types[q])
    if not order_items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    preferred_rate, shadow_cap = _load_artifact(artifact, S_arr)
    penalty = _compute_penalty_matrix(S_arr, preferred_rate, shadow_cap, t, T)

    if len(order_items) <= 12:
        return _solve_exact(order_items, j, S_arr, c, b, penalty)
    else:
        return _solve_greedy(order_items, j, S_arr, c, b, penalty)