# DISPATCH_STRATEGY:
# Use the presolve Artifact to build a scarcity penalty for each real
# facility/item pair:
#   target = preferred_rate[k,i] * max(1, T - t)
#   penalty = capacity_value_cap[k,i] * max(0, 1 - S[k,i]/target)
# Then choose an order-level assignment minimizing adjusted per-order cost:
#   variable cost + scarcity penalty + per-used-facility box fee.
# Real facilities are given a tiny tie-break preference over fallback.

import numpy as np


def _load_artifact_arrays(artifact, K, I):
    """Return (preferred_rate, capacity_value_cap) with safe zero fallback."""
    pref = np.zeros((K, I), dtype=np.float64)
    cap = np.zeros((K, I), dtype=np.float64)

    try:
        data = artifact_data(artifact, None)
    except Exception:
        return pref, cap

    if not isinstance(data, dict):
        return pref, cap

    p = data.get("preferred_rate")
    c = data.get("capacity_value_cap")

    if p is not None:
        arr = np.asarray(p, dtype=np.float64)
        if arr.shape == (K, I):
            pref = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if c is not None:
        arr = np.asarray(c, dtype=np.float64)
        if arr.shape == (K, I):
            cap = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    return np.maximum(pref, 0.0), np.maximum(cap, 0.0)


def _decode_penalty(pref, cap, S, H):
    """Decode preferred_rate into a per-unit scarcity penalty."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if H <= 0:
        return penalty

    target = pref * H
    valid = (S > 0) & (pref > 0) & (cap > 0) & (target > 0) & (S < target)
    if np.any(valid):
        penalty[valid] = cap[valid] * (1.0 - S[valid] / target[valid])

    return penalty


def _exact_allocate(items, cand, var, box):
    """DP over used-facility masks. Used for small candidate sets."""
    m = len(items)
    states = {0: 0.0}
    traces = []

    for p in range(m):
        new_states = {}
        new_trace = {}

        for mask, cost in states.items():
            for idx in range(len(cand)):
                v = var[p, idx]
                if not np.isfinite(v):
                    continue

                bit = 1 << idx
                add = v
                if (mask & bit) == 0:
                    add += box[idx]

                nm = mask | bit
                nc = cost + add

                old = new_states.get(nm)
                if old is None or nc < old - 1e-9:
                    new_states[nm] = nc
                    new_trace[nm] = (mask, idx)

        states = new_states
        traces.append(new_trace)

    if not states:
        return {item: 0 for item in items}

    best_mask = min(states, key=states.get)
    alloc = {}
    mask = best_mask

    for p in range(m - 1, -1, -1):
        prev_mask, idx = traces[p][mask]
        alloc[items[p]] = int(cand[idx])
        mask = prev_mask

    return alloc


def _heuristic_allocate(items, cand, var, box):
    """Local-search order-level heuristic for larger candidate sets."""
    m = len(items)

    feasible = []
    for p in range(m):
        lst = [idx for idx in range(len(cand)) if np.isfinite(var[p, idx])]
        if not lst:
            lst = [0]
        feasible.append(lst)

    assign = []
    for p in range(m):
        assign.append(min(feasible[p], key=lambda idx: var[p, idx] + box[idx]))

    def cost_of(a):
        used = set(a)
        return sum(var[p, a[p]] for p in range(m)) + sum(box[idx] for idx in used)

    current = cost_of(assign)

    # Try assigning all items to a single facility.
    for idx in range(len(cand)):
        if all(idx in feasible[p] for p in range(m)):
            a = [idx] * m
            nc = cost_of(a)
            if nc < current - 1e-12:
                assign, current = a, nc

    # Local search: single-item moves and facility-merge moves.
    for _ in range(8):
        improved = False

        for p in range(m):
            old = assign[p]
            for idx in feasible[p]:
                if idx == old:
                    continue
                a = assign.copy()
                a[p] = idx
                nc = cost_of(a)
                if nc < current - 1e-12:
                    assign, current, improved = a, nc, True
                    break
            if improved:
                break

        if improved:
            continue

        used_idxs = set(assign)
        for old_idx in list(used_idxs):
            old_items = [p for p in range(m) if assign[p] == old_idx]
            if not old_items:
                continue

            for new_idx in range(len(cand)):
                if new_idx == old_idx:
                    continue
                if all(new_idx in feasible[p] for p in old_items):
                    a = assign.copy()
                    for p in old_items:
                        a[p] = new_idx
                    nc = cost_of(a)
                    if nc < current - 1e-12:
                        assign, current, improved = a, nc, True
                        break
            if improved:
                break

        if not improved:
            break

    return {items[p]: int(cand[assign[p]]) for p in range(m)}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    H = max(1, int(T) - int(t))

    pref, cap = _load_artifact_arrays(artifact, K, I)
    penalty = _decode_penalty(pref, cap, S_arr, H)

    c_arr = np.asarray(inst.c, dtype=np.float64)
    b_arr = np.asarray(inst.b, dtype=np.float64)

    cand = [0]
    for k in range(1, K):
        if any(S_arr[k, item] > 0 for item in items):
            cand.append(k)

    m = len(items)
    n_cand = len(cand)

    var = np.full((m, n_cand), np.inf, dtype=np.float64)
    box = np.empty(n_cand, dtype=np.float64)

    REAL_TIE = 1e-8

    for idx, k in enumerate(cand):
        box[idx] = b_arr[k, j]
        for p, item in enumerate(items):
            if k == 0:
                var[p, idx] = c_arr[0, item, j]
            elif S_arr[k, item] > 0:
                var[p, idx] = c_arr[k, item, j] + penalty[k, item] - REAL_TIE

    if n_cand <= 14:
        allocation = _exact_allocate(items, cand, var, box)
    else:
        allocation = _heuristic_allocate(items, cand, var, box)

    # Ensure a complete, valid mapping.
    for item in items:
        if item not in allocation:
            allocation[item] = 0
        else:
            k = int(allocation[item])
            if k < 0 or k >= K:
                allocation[item] = 0

    return allocation