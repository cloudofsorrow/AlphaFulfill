# DISPATCH_STRATEGY: Decode the artifact's preferred_rate into scarcity penalties exactly as
# prescribed by the fixed presolve: future=max(0,T-t-1), target=preferred_rate*future,
# penalty=local_cap*max(0,1-S/target). Build adjusted item costs c[k,i,j]+penalty[k,i] for
# available real stock, then make an order-level assignment minimizing adjusted item costs plus
# per-used-facility box fees b[k,j]. For small orders we enumerate used-facility subsets exactly;
# for larger orders we use multi-start local search with single-item and whole-facility moves.
# Fallback is only used when the artifact is missing/corrupt, and then penalties are zero.
import math
import itertools

import numpy as np


def _compute_local_cap(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _artifact_rates(inst, artifact):
    static_S = np.asarray(inst.S, dtype=np.float64)
    K, I = static_S.shape

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None, None

    pref_raw = data.get("preferred_rate")
    if pref_raw is None:
        return None, None
    if not isinstance(pref_raw, (np.ndarray, list, tuple)):
        return None, None

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
    except Exception:
        return None, None

    if pref.shape != (K, I):
        return None, None

    try:
        horizon = int(data.get("rate_horizon"))
    except Exception:
        return None, None

    expected_horizon = max(1, int(inst.T) - 1)
    if horizon != expected_horizon:
        return None, None

    item_raw = data.get("item_ids")
    fac_raw = data.get("facility_ids")

    try:
        item_ids = np.asarray(item_raw, dtype=np.int64).reshape(-1)
    except Exception:
        item_ids = np.arange(I, dtype=np.int64)

    try:
        fac_ids = np.asarray(fac_raw, dtype=np.int64).reshape(-1)
    except Exception:
        fac_ids = np.arange(K, dtype=np.int64)

    if item_ids.shape != (I,) or np.min(item_ids) < 0 or np.max(item_ids) >= I or len(np.unique(item_ids)) != I:
        item_ids = np.arange(I, dtype=np.int64)

    if fac_ids.shape != (K,) or np.min(fac_ids) < 0 or np.max(fac_ids) >= K or len(np.unique(fac_ids)) != K:
        fac_ids = np.arange(K, dtype=np.int64)

    if np.array_equal(item_ids, np.arange(I, dtype=np.int64)) and np.array_equal(
        fac_ids, np.arange(K, dtype=np.int64)
    ):
        pref_canon = pref.copy()
    else:
        pref_canon = np.zeros((K, I), dtype=np.float64)
        for r, fid in enumerate(fac_ids):
            k = int(fid)
            if k < 0 or k >= K:
                continue
            for c, iid in enumerate(item_ids):
                i = int(iid)
                if i < 0 or i >= I:
                    continue
                pref_canon[k, i] = pref[r, c]

    pref_canon[0, :] = 0.0
    pref_canon = np.nan_to_num(pref_canon, nan=0.0, posinf=0.0, neginf=0.0)
    pref_canon = np.clip(pref_canon, 0.0, None)
    return pref_canon, horizon


def _decode_penalty(inst, S, local_cap, pref, horizon, t, T):
    K, I = np.asarray(S, dtype=np.float64).shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if pref is None or horizon is None or horizon <= 0:
        return penalty

    future = max(0, int(T) - int(t) - 1)
    if future <= 0:
        return penalty

    if K <= 1:
        return penalty

    Sf = np.asarray(S, dtype=np.float64)
    target = pref[1:, :] * float(future)
    ratio = np.zeros_like(target)
    mask = target > 1e-12

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio[mask] = np.maximum(0.0, 1.0 - Sf[1:, :][mask] / target[mask])

    penalty[1:, :] = local_cap[1:, :] * ratio
    penalty = np.clip(penalty, 0.0, local_cap)
    return penalty


def _order_cost(assign, items, w, f):
    total = 0.0
    used = set()
    for it in items:
        k = assign[it]
        used.add(k)
        total += w[it][k]
    for k in used:
        total += f[k]
    return total


def _optimize_assignment(items, w, f):
    m = len(items)
    if m == 0:
        return {}

    K = w.shape[1]
    local_items = list(range(m))
    INF = 1e100

    best_assign = {it: 0 for it in local_items}
    best_cost = _order_cost(best_assign, local_items, w, f)

    # Exact enumeration over used-facility subsets when it is bounded.
    rmax = min(m, K)
    comb_total = 0
    exact = True
    for r in range(1, rmax + 1):
        comb_total += math.comb(K, r)
        if comb_total > 20000:
            exact = False
            break

    if exact:
        for r in range(1, rmax + 1):
            for combo in itertools.combinations(range(K), r):
                assign = {}
                used = set()
                total = 0.0
                feasible = True

                for it in local_items:
                    best_k = 0
                    best_val = INF
                    for k in combo:
                        val = w[it, k]
                        if val < best_val - 1e-12 or (
                            val <= best_val + 1e-12 and k > 0 and best_k == 0
                        ):
                            best_val = val
                            best_k = k

                    if best_val >= INF / 2:
                        feasible = False
                        break

                    assign[it] = best_k
                    used.add(best_k)
                    total += best_val

                if not feasible:
                    continue

                total += sum(float(f[k]) for k in used)
                if total < best_cost - 1e-9:
                    best_cost = total
                    best_assign = assign

        return {it: int(best_assign[it]) for it in local_items}

    # Multi-start local search for larger problems.
    starts = [best_assign.copy()]

    scores = []
    for k in range(1, K):
        s = float(f[k])
        feasible = True
        for it in local_items:
            if w[it, k] >= INF / 2:
                feasible = False
                break
            s += w[it, k]
        if feasible:
            scores.append((s, k))
    scores.sort()

    top_n = 8 if m <= 100 else 2
    for _, k in scores[:top_n]:
        starts.append({it: k for it in local_items})

    # Greedy order-level start that accounts for shared box fees.
    greedy = {}
    used = set()
    for it in local_items:
        best_k = 0
        best_add = w[it, 0]
        if 0 not in used:
            best_add += f[0]

        for k in range(K):
            add = w[it, k]
            if k not in used:
                add += f[k]
            if add < best_add - 1e-9 or (add <= best_add + 1e-9 and k > 0 and best_k == 0):
                best_add = add
                best_k = k

        greedy[it] = best_k
        used.add(best_k)
    starts.append(greedy)

    max_passes = 20 if m <= 100 else 3

    for start in starts:
        assign = start.copy()
        current = _order_cost(assign, local_items, w, f)
        changed = True
        passes = 0

        while changed and passes < max_passes:
            changed = False
            passes += 1

            # Single-item moves.
            for it in local_items:
                old = assign[it]
                for k in range(K):
                    if k == old:
                        continue
                    if k != 0 and w[it, k] >= INF / 2:
                        continue

                    new_assign = assign.copy()
                    new_assign[it] = k
                    nc = _order_cost(new_assign, local_items, w, f)

                    if nc < current - 1e-9:
                        assign = new_assign
                        current = nc
                        changed = True
                        break
                if changed:
                    break

            if changed:
                continue

            # Merge all items from one facility into another.
            used_facs = list(set(assign.values()))
            for old_k in used_facs:
                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    new_assign = assign.copy()
                    moved = False
                    feasible = True

                    for it in local_items:
                        if assign[it] == old_k:
                            new_assign[it] = new_k
                            moved = True
                            if new_k != 0 and w[it, new_k] >= INF / 2:
                                feasible = False
                                break

                    if not moved or not feasible:
                        continue

                    nc = _order_cost(new_assign, local_items, w, f)
                    if nc < current - 1e-9:
                        assign = new_assign
                        current = nc
                        changed = True
                        break
                if changed:
                    break

        c = _order_cost(assign, local_items, w, f)
        if c < best_cost - 1e-9:
            best_cost = c
            best_assign = assign

    return {it: int(best_assign[it]) for it in local_items}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    local_cap = _compute_local_cap(inst)
    pref, horizon = _artifact_rates(inst, artifact)

    if pref is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        penalty = _decode_penalty(inst, S, local_cap, pref, horizon, t, T)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    INF = 1e100
    w = np.full((len(items), K), INF, dtype=np.float64)

    for local_idx, item in enumerate(items):
        w[local_idx, 0] = float(c[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 1e-12:
                w[local_idx, k] = float(c[k, item, j]) + float(penalty[k, item])

    f = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    local_assignment = _optimize_assignment(items, w, f)

    return {items[local_idx]: int(local_assignment[local_idx]) for local_idx in range(len(items))}