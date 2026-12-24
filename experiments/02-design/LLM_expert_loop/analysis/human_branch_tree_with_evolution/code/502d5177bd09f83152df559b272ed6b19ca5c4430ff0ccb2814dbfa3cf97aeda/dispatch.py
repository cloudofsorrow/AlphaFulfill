# DISPATCH_STRATEGY:
# Decode the fixed-presolve Artifact's preferred_rate and shadow_cap into
# per-unit scarcity penalties for real facility-item pairs, using the remaining
# horizon T - t.  These penalties are added to variable costs, and the current
# order is then assigned to facilities as a fixed-charge facility-location
# problem: c[k,i,j] per item plus b[k,j] once for each facility used.
# For small orders/candidate sets the assignment is solved exactly with a
# set-partition DP; for large orders a local search is used.  Missing or
# corrupted artifacts degrade to zero penalties, but the true Artifact is the
# primary scarcity signal.

import numpy as np


def _load_artifact(artifact):
    try:
        data = artifact_data(artifact, default=None)
    except NameError:
        data = getattr(artifact, "data", None)
    return data if isinstance(data, dict) else {}


def _compute_penalty(data, S, K, I, future):
    """Return real-facility opportunity penalty matrix, shape (K, I)."""
    penalty = np.zeros((K, I), dtype=np.float64)

    if not isinstance(data, dict):
        return penalty

    pref_raw = data.get("preferred_rate", None)
    if not isinstance(pref_raw, np.ndarray):
        return penalty

    pref = np.asarray(pref_raw, dtype=np.float64)
    if pref.shape != (K, I):
        if pref.shape == (I, K):
            pref = pref.T
        else:
            return penalty

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        cap = float(data.get("shadow_cap", 0.0))
    except Exception:
        cap = 0.0

    if not np.isfinite(cap) or cap <= 0.0 or K <= 1:
        return penalty

    S_real = np.asarray(S, dtype=np.float64)[1:, :]
    pref_real = pref[1:, :]
    denom = pref_real * max(1, future)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(denom > 1e-12, S_real / np.where(denom > 1e-12, denom, 1.0), 1.0)

    shortage = np.maximum(0.0, 1.0 - ratio)
    penalty[1:, :] = cap * shortage
    penalty = np.clip(penalty, 0.0, cap)
    return penalty


def _build_candidates(cost_mat, b_col, K, m):
    """Return candidate facility indices for fixed-charge assignment."""
    candidates = {0}

    if K <= 80:
        return list(range(K))

    # Top facilities for each item individually.
    top_per_item = max(4, min(8, 20 // max(1, m)))
    for col in range(m):
        vals = cost_mat[:, col]
        finite = np.flatnonzero(np.isfinite(vals))
        if finite.size == 0:
            continue
        take = min(top_per_item, finite.size)
        if take < finite.size:
            part = np.argpartition(vals[finite], take - 1)[:take]
            candidates.update(finite[part].tolist())
        else:
            candidates.update(finite.tolist())

    # Facilities that are attractive when serving the whole order.
    all_finite = np.isfinite(cost_mat).all(axis=1)
    if all_finite.any():
        idx = np.flatnonzero(all_finite)
        scores = cost_mat[idx].sum(axis=1) + b_col[idx]
        take = min(10, idx.size)
        if take > 0:
            if take < idx.size:
                part = np.argpartition(scores, take - 1)[:take]
                candidates.update(idx[part].tolist())
            else:
                candidates.update(idx.tolist())

    return list(candidates)


def _solve_exact(cost_cand, b_cand):
    """Exact set-partition DP; returns candidate positions for each item."""
    Kc, m = cost_cand.shape
    N = 1 << m
    INF = 1e100

    best_single = np.full(N, INF, dtype=np.float64)
    best_fac = np.full(N, -1, dtype=np.int64)

    for k in range(Kc):
        bf = b_cand[k]
        sums = np.zeros(N, dtype=np.float64)
        for mask in range(1, N):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            s = sums[mask ^ lsb] + cost_cand[k, i]
            sums[mask] = s
            if np.isfinite(s):
                val = s + bf
                if val < best_single[mask]:
                    best_single[mask] = val
                    best_fac[mask] = k

    dp = np.full(N, INF, dtype=np.float64)
    choice = np.zeros(N, dtype=np.int64)
    dp[0] = 0.0

    for mask in range(1, N):
        sub = mask
        best_val = INF
        best_sub = 0
        while sub:
            rem = mask ^ sub
            if best_single[sub] < INF and dp[rem] < INF:
                val = dp[rem] + best_single[sub]
                if val < best_val:
                    best_val = val
                    best_sub = sub
            sub = (sub - 1) & mask

        if best_val >= INF:
            return None
        dp[mask] = best_val
        choice[mask] = best_sub

    if dp[N - 1] >= INF:
        return None

    assign_pos = [-1] * m
    mask = N - 1
    while mask:
        sub = int(choice[mask])
        fac = int(best_fac[sub])
        if fac < 0:
            return None
        s = sub
        while s:
            lsb = s & -s
            i = lsb.bit_length() - 1
            assign_pos[i] = fac
            s ^= lsb
        mask ^= sub

    return assign_pos


def _solve_local(cost_cand, b_cand):
    """Local search for larger orders; returns candidate positions."""
    Kc, m = cost_cand.shape
    INF = 1e100

    # Greedy opening assignment.
    assign = []
    used = set()
    for i in range(m):
        best_k = 0
        best_val = INF
        for k in range(Kc):
            if not np.isfinite(cost_cand[k, i]):
                continue
            val = cost_cand[k, i] + (b_cand[k] if k not in used else 0.0)
            if val < best_val:
                best_val = val
                best_k = k
        assign.append(int(best_k))
        used.add(best_k)

    def total_cost(a):
        u = set(a)
        total = float(sum(b_cand[k] for k in u))
        for i, k in enumerate(a):
            total += float(cost_cand[k, i])
        return total

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 25:
        improved = False
        passes += 1

        # Single-item moves.
        for i in range(m):
            old = assign[i]
            for k in range(Kc):
                if k == old or not np.isfinite(cost_cand[k, i]):
                    continue
                new_assign = assign.copy()
                new_assign[i] = k
                val = total_cost(new_assign)
                if val < current - 1e-12:
                    assign = new_assign
                    current = val
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge all items currently assigned to one facility into another.
        used_facs = set(assign)
        for old_k in used_facs:
            items_at = [i for i, k in enumerate(assign) if k == old_k]
            for new_k in range(Kc):
                if new_k == old_k:
                    continue
                new_assign = assign.copy()
                feasible = True
                for i in items_at:
                    if not np.isfinite(cost_cand[new_k, i]):
                        feasible = False
                        break
                    new_assign[i] = new_k
                if not feasible:
                    continue
                val = total_cost(new_assign)
                if val < current - 1e-12:
                    assign = new_assign
                    current = val
                    improved = True
                    break
            if improved:
                break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S, dtype=np.float64)
    K, I = S_np.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    future = max(1, int(T - t))
    data = _load_artifact(artifact)

    penalty = _compute_penalty(data, S_np, K, I, future)

    # Build per-item adjusted cost matrix for this order, shape (K, m).
    items_arr = np.asarray(items, dtype=np.int64)
    cost_mat = c[:, items_arr, j].astype(np.float64) + penalty[:, items_arr]

    if K > 1:
        real_infeasible = S_np[1:, items_arr] <= 0
        cost_mat[1:, :] = np.where(real_infeasible, np.inf, cost_mat[1:, :])

    b_col = b[:, j].astype(np.float64)

    candidates = _build_candidates(cost_mat, b_col, K, len(items))
    cost_cand = cost_mat[candidates, :]
    b_cand = b_col[candidates]

    if len(items) <= 12 and len(candidates) <= 100:
        assign_pos = _solve_exact(cost_cand, b_cand)
        if assign_pos is None:
            assign_pos = _solve_local(cost_cand, b_cand)
    else:
        assign_pos = _solve_local(cost_cand, b_cand)

    allocation = {
        items[i]: int(candidates[int(assign_pos[i])])
        for i in range(len(items))
    }
    return allocation