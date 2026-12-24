# DISPATCH_STRATEGY:
# Decode the fixed-presolve Artifact's preferred_rate and shadow_cap into
# per-unit scarcity penalties for real facility-item pairs using the remaining
# horizon.  The penalty is the prescribed linear decode
#     shadow_cap * max(0, 1 - S_k_i / (preferred_rate_k_i * future_periods)).
# Corrupted or mismatched artifacts are validated and degrade to zero penalties.
# For the current order we solve an order-level fixed-charge facility location
# problem: variable cost plus decoded penalty for each item, and per-order box
# fee b[k,j] once for each used facility.  Small orders use exact set-partition
# DP; larger orders use a deterministic multi-start local search with item moves,
# swaps, and facility-merge moves.

import numpy as np


def _get_penalty(artifact, S, K, I, future):
    """Return a (K, I) real-facility penalty matrix, never raising on bad artifacts."""
    penalty = np.zeros((K, I), dtype=np.float64)

    # Safely retrieve artifact data.
    data = None
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        try:
            data = getattr(artifact, "data", None)
        except Exception:
            data = None

    if not isinstance(data, dict):
        return penalty

    try:
        pref_raw = data.get("preferred_rate", None)
        pref = np.asarray(pref_raw, dtype=np.float64)
    except Exception:
        return penalty

    if pref.ndim != 2:
        return penalty
    if pref.shape != (K, I):
        if pref.shape == (I, K):
            pref = pref.T
        else:
            return penalty

    # The fixed artifact guarantees the fallback row is zero and rates are
    # nonnegative.  Treat violations as a mismatched/corrupted artifact.
    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    if K > 0 and np.any(np.abs(pref[0, :]) > 1e-9):
        return penalty
    if np.any(pref < -1e-9):
        return penalty

    try:
        cap = float(data.get("shadow_cap", 0.0))
    except Exception:
        cap = 0.0

    if not np.isfinite(cap) or cap <= 0.0 or K <= 1:
        return penalty

    S_real = np.asarray(S, dtype=np.float64)[1:, :]
    pref_real = pref[1:, :]
    denom = pref_real * max(1, int(future))

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(denom > 1e-12, S_real / np.maximum(denom, 1e-12), 1.0)

    shortage = np.maximum(0.0, 1.0 - ratio)
    penalty[1:, :] = cap * shortage
    penalty = np.clip(penalty, 0.0, cap)
    return penalty


def _build_candidates(cost_mat, b_col, K, m, force_all=False):
    """Return candidate facility indices for the fixed-charge assignment."""
    candidates = {0}

    if force_all and K <= 80:
        return list(range(K))

    # Top facilities for each item individually.
    top_per_item = max(2, min(5, 15 // max(1, m)))
    if m <= 4:
        top_per_item = max(4, top_per_item)

    for col in range(m):
        vals = cost_mat[:, col]
        finite = np.flatnonzero(np.isfinite(vals))
        if finite.size == 0:
            continue
        take = min(top_per_item, int(finite.size))
        if take < int(finite.size):
            part = finite[np.argpartition(vals[finite], take - 1)[:take]]
            candidates.update(part.tolist())
        else:
            candidates.update(finite.tolist())

    # Facilities that are attractive when serving the whole order.
    all_finite = np.isfinite(cost_mat).all(axis=1)
    if all_finite.any():
        idx = np.flatnonzero(all_finite)
        scores = cost_mat[idx].sum(axis=1) + b_col[idx]
        take = min(10, int(idx.size))
        if take > 0:
            if take < int(idx.size):
                part = idx[np.argpartition(scores, take - 1)[:take]]
                candidates.update(part.tolist())
            else:
                candidates.update(idx.tolist())

    # If still small, add a few facilities with low item-level adjusted cost.
    if len(candidates) < 8:
        flat_size = cost_mat.size
        top_n = min(8, flat_size)
        flat_idx = np.argpartition(cost_mat.ravel(), top_n - 1)[:top_n]
        candidates.update((flat_idx // m).tolist())

    # Cap candidate set for large orders so local search stays bounded.
    max_candidates = 60
    if len(candidates) > max_candidates:
        scored = []
        for k in candidates:
            row = cost_mat[k]
            finite_mask = np.isfinite(row)
            n_fin = int(finite_mask.sum())
            if n_fin == m:
                score = float(row.sum()) + float(b_col[k])
            else:
                score = float(row[finite_mask].sum()) + float(b_col[k]) + 1e9 * (m - n_fin)
            scored.append((score, int(k)))
        scored.sort(key=lambda x: x[0])
        candidates = {k for _, k in scored[:max_candidates]}
        candidates.add(0)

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
    """Deterministic multi-start local search for larger orders."""
    Kc, m = cost_cand.shape
    INF = 1e100

    def total_cost(a):
        total = 0.0
        used = set()
        for i, k in enumerate(a):
            val = float(cost_cand[k, i])
            if not np.isfinite(val):
                return INF
            total += val
            if k not in used:
                total += float(b_cand[k])
                used.add(k)
        return total

    starts = []

    # Start 1: greedy item-by-item opening.
    assign = []
    used = set()
    for i in range(m):
        col = cost_cand[:, i]
        finite = np.flatnonzero(np.isfinite(col))
        if finite.size == 0:
            assign.append(0)
            used.add(0)
            continue
        best_k = int(finite[0])
        best_val = INF
        for k in finite:
            val = float(col[k]) + (float(b_cand[k]) if int(k) not in used else 0.0)
            if val < best_val - 1e-12:
                best_val = val
                best_k = int(k)
        assign.append(best_k)
        used.add(best_k)
    starts.append(assign)

    # Start 2: best single facility for the whole order.
    best_single_k = None
    best_single_val = INF
    for k in range(Kc):
        row = cost_cand[k]
        if np.isfinite(row).all():
            val = float(row.sum()) + float(b_cand[k])
            if val < best_single_val:
                best_single_val = val
                best_single_k = int(k)
    if best_single_k is not None:
        starts.append([best_single_k] * m)

    # Start 3: independently cheapest item assignment.
    assign = []
    for i in range(m):
        col = cost_cand[:, i]
        finite = np.flatnonzero(np.isfinite(col))
        if finite.size == 0:
            assign.append(0)
        else:
            assign.append(int(finite[np.argmin(col[finite])]))
    starts.append(assign)

    # Deduplicate starts.
    seen = set()
    unique_starts = []
    for a in starts:
        key = tuple(a)
        if key not in seen:
            seen.add(key)
            unique_starts.append(a)

    best_assignment = None
    best_cost = INF

    for start in unique_starts:
        assign = start.copy()
        current = total_cost(assign)
        if not np.isfinite(current):
            continue

        improved = True
        passes = 0
        while improved and passes < 30:
            improved = False
            passes += 1

            # Single-item moves.
            for i in range(m):
                old = assign[i]
                col = cost_cand[:, i]
                finite = np.flatnonzero(np.isfinite(col))
                for k in finite:
                    k = int(k)
                    if k == old:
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

            # Swap two items assigned to different facilities.
            for i in range(m):
                for l in range(i + 1, m):
                    if assign[i] == assign[l]:
                        continue
                    new_assign = assign.copy()
                    new_assign[i], new_assign[l] = new_assign[l], new_assign[i]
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

            # Move all items currently at one facility to another facility.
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

        if current < best_cost:
            best_cost = current
            best_assignment = assign.copy()

    if best_assignment is None:
        return [0] * m
    return best_assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S, dtype=np.float64)
    K, I = S_np.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    future = max(1, int(T - t))
    penalty = _get_penalty(artifact, S_np, K, I, future)

    items_arr = np.asarray(items, dtype=np.int64)
    cost_mat = c[:, items_arr, j].astype(np.float64) + penalty[:, items_arr]

    # Mark real facilities with zero stock as infeasible.
    if K > 1:
        real_infeasible = S_np[1:, items_arr] <= 0
        cost_mat[1:, :] = np.where(real_infeasible, np.inf, cost_mat[1:, :])

    b_col = b[:, j].astype(np.float64)

    # For small K and not-too-large orders, enumerate all facilities.
    force_all = (K <= 80) and (len(items) <= 30)
    candidates = _build_candidates(cost_mat, b_col, K, len(items), force_all=force_all)

    cost_cand = cost_mat[candidates, :]
    b_cand = b_col[candidates]

    if len(items) <= 12 and len(candidates) <= 100:
        assign_pos = _solve_exact(cost_cand, b_cand)
        if assign_pos is None:
            assign_pos = _solve_local(cost_cand, b_cand)
    else:
        assign_pos = _solve_local(cost_cand, b_cand)

    # Final tie/small-error cleanup: if one facility can serve the whole order
    # no worse than the solver result, prefer it.
    cur_cost = 0.0
    used_set = set()
    for i, k in enumerate(assign_pos):
        cur_cost += float(cost_cand[k, i])
        if k not in used_set:
            cur_cost += float(b_cand[k])
            used_set.add(k)

    for k in range(len(candidates)):
        row = cost_cand[k]
        if np.isfinite(row).all():
            val = float(row.sum()) + float(b_cand[k])
            if val < cur_cost - 1e-12:
                cur_cost = val
                assign_pos = [k] * len(items)

    allocation = {
        items[i]: int(candidates[int(assign_pos[i])])
        for i in range(len(items))
    }
    return allocation