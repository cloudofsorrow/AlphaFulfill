# DISPATCH_STRATEGY:
# Use the fixed presolve Artifact to decode per-unit scarcity penalties for real facility-item
# pairs with the same local_cap and T-t-1 future-horizon formula as presolve. Then choose an
# order-level assignment by minimizing current variable costs, per-order box fees, and the
# artifact-derived scarcity penalties. Candidate real facilities are selected with a simple
# savings score and capped at 10; the best assignment over those candidates is found with a
# small exact DP over used-facility masks. Missing/malformed artifacts fall back to myopic
# order-level cost minimization.

import numpy as np


def _load_artifact(inst, artifact):
    """Load and validate the presolve artifact, returning (rate, rate_horizon) or (None, 0)."""
    K, I = inst.S.shape
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, 0

    try:
        rate = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        horizon = int(data.get("rate_horizon", 0))
    except Exception:
        return None, 0

    if rate.ndim != 2 or rate.shape != (K, I):
        return None, 0
    if not np.all(np.isfinite(rate)):
        return None, 0
    if horizon <= 0:
        return None, 0

    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")
    if item_ids is None and facility_ids is None:
        return rate, horizon

    try:
        item_ids = np.asarray(item_ids, dtype=np.int64)
        facility_ids = np.asarray(facility_ids, dtype=np.int64)
    except Exception:
        return None, 0

    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return None, 0
    if np.any(item_ids < 0) or np.any(item_ids >= I):
        return None, 0
    if np.any(facility_ids < 0) or np.any(facility_ids >= K):
        return None, 0
    if len(np.unique(item_ids)) != I or len(np.unique(facility_ids)) != K:
        return None, 0

    if np.array_equal(item_ids, np.arange(I)) and np.array_equal(facility_ids, np.arange(K)):
        return rate, horizon

    # Explicitly map non-canonical id arrays to canonical positional indices.
    row_of_fac = {int(fid): r for r, fid in enumerate(facility_ids)}
    col_of_item = {int(iid): c for c, iid in enumerate(item_ids)}
    mapped = np.zeros((K, I), dtype=np.float64)
    for k in range(K):
        r = row_of_fac.get(k)
        if r is None:
            return None, 0
        for i in range(I):
            cpos = col_of_item.get(i)
            if cpos is None:
                return None, 0
            mapped[k, i] = rate[r, cpos]
    return mapped, horizon


def _local_cap(inst, c, b, k, i):
    """Decode the same per-unit local opportunity-cost cap used by presolve."""
    if k == 0:
        return 0.0
    gap = c[0, i, :] - c[k, i, :] + np.maximum(0.0, b[0, :] - b[k, :])
    if not np.all(np.isfinite(gap)):
        return 1e-6
    return max(float(np.max(gap)), 1e-6)


def _build_penalty_for_items(inst, S, rate, rate_horizon, t, T, items):
    """Build scarcity penalties for real facility-item pairs relevant to this order."""
    if rate is None or rate_horizon <= 0:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    future = max(0, T - t - 1)
    if future <= 0:
        return {}

    penalty = {}
    K = S.shape[0]
    for i in items:
        i_int = int(i)
        for k in range(1, K):
            if S[k, i_int] > 0 and rate[k, i_int] > 0:
                target = float(rate[k, i_int]) * future
                if target > 0:
                    cap = _local_cap(inst, c, b, k, i_int)
                    scarcity = max(0.0, 1.0 - float(S[k, i_int]) / target)
                    pen = cap * scarcity
                    if pen > 0:
                        penalty[(k, i_int)] = pen
    return penalty


def _choose_candidates(inst, items, j, S, c, b, penalty, max_candidates):
    """Choose up to max_candidates real facilities via a simple interpretable savings score."""
    K = S.shape[0]
    scored = []
    for k in range(1, K):
        feasible_items = []
        for i in items:
            i_int = int(i)
            if S[k, i_int] > 0:
                feasible_items.append(i_int)

        if not feasible_items:
            continue

        total_saving = 0.0
        add_saving = 0.0
        for i_int in feasible_items:
            saving = float(c[0, i_int, j]) - (
                float(c[k, i_int, j]) + penalty.get((k, i_int), 0.0)
            )
            total_saving += saving
            if saving > 0:
                add_saving += saving

        score = add_saving - float(b[k, j])

        # If every item can move to this facility, this facility may replace fallback entirely.
        all_feasible = len(feasible_items) == len(items)
        if all_feasible:
            replace_score = total_saving - float(b[k, j]) + float(b[0, j])
            if replace_score > score:
                score = replace_score

        scored.append((score, k))

    if len(scored) <= max_candidates:
        return [k for _, k in scored]

    scored.sort(key=lambda x: x[0], reverse=True)
    return [k for _, k in scored[:max_candidates]]


def _exact_assignment(inst, items, j, S, c, b, penalty, candidates):
    """Exact order-level assignment over a small set of candidate real facilities."""
    items = [int(i) for i in items]
    F = len(candidates)
    N = 1 << F
    INF = 1e100

    dp0 = [INF] * N
    dp1 = [INF] * N
    dp0[0] = 0.0
    parents = []

    for i in items:
        ndp0 = [INF] * N
        ndp1 = [INF] * N
        par0 = [None] * N
        par1 = [None] * N

        for mask in range(N):
            # State with fallback not used yet.
            val0 = dp0[mask]
            if val0 < INF:
                # Assign this item to a real facility.
                for p, k in enumerate(candidates):
                    if S[k, i] > 0:
                        bit = 1 << p
                        nmask = mask | bit
                        add = float(c[k, i, j]) + penalty.get((k, i), 0.0)
                        if (mask & bit) == 0:
                            add += float(b[k, j])
                        nv = val0 + add
                        if nv < ndp0[nmask]:
                            ndp0[nmask] = nv
                            par0[nmask] = (mask, 0, k)

                # Assign this item to fallback, opening fallback.
                nv = val0 + float(c[0, i, j]) + float(b[0, j])
                if nv < ndp1[mask]:
                    ndp1[mask] = nv
                    par1[mask] = (mask, 0, 0)

            # State with fallback already used.
            val1 = dp1[mask]
            if val1 < INF:
                # Assign this item to a real facility.
                for p, k in enumerate(candidates):
                    if S[k, i] > 0:
                        bit = 1 << p
                        nmask = mask | bit
                        add = float(c[k, i, j]) + penalty.get((k, i), 0.0)
                        if (mask & bit) == 0:
                            add += float(b[k, j])
                        nv = val1 + add
                        if nv < ndp1[nmask]:
                            ndp1[nmask] = nv
                            par1[nmask] = (mask, 1, k)

                # Assign this item to fallback without another box fee.
                nv = val1 + float(c[0, i, j])
                if nv < ndp1[mask]:
                    ndp1[mask] = nv
                    par1[mask] = (mask, 1, 0)

        dp0, dp1 = ndp0, ndp1
        parents.append((par0, par1))

    best_cost = INF
    best_mask = 0
    best_fb = 0
    for mask in range(N):
        if dp0[mask] < best_cost:
            best_cost = dp0[mask]
            best_mask = mask
            best_fb = 0
        if dp1[mask] < best_cost:
            best_cost = dp1[mask]
            best_mask = mask
            best_fb = 1

    assign = {}
    cur_mask = best_mask
    cur_fb = best_fb

    for idx in range(len(items) - 1, -1, -1):
        par0, par1 = parents[idx]
        if cur_fb == 0:
            prev = par0[cur_mask]
        else:
            prev = par1[cur_mask]

        if prev is None:
            assign[items[idx]] = 0
            prev_mask, prev_fb, k = cur_mask, cur_fb, 0
        else:
            prev_mask, prev_fb, k = prev
            assign[items[idx]] = int(k)

        cur_mask = prev_mask
        cur_fb = prev_fb

    return {i: k for i, k in assign.items()}


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[int(q)]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    rate, rate_horizon = _load_artifact(inst, artifact)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    penalty = _build_penalty_for_items(inst, S_arr, rate, rate_horizon, t, T, items)

    max_candidates = 10
    candidates = _choose_candidates(
        inst, items, int(j), S_arr, c, b, penalty, max_candidates
    )

    allocation = _exact_assignment(
        inst, items, int(j), S_arr, c, b, penalty, candidates
    )

    return allocation