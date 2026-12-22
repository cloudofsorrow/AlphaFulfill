# DISPATCH_STRATEGY: Use the presolve preferred_rate/shadow_cap artifact as a future-scarcity penalty.
# For the current order (q,j), decode future = max(1, rate_horizon - t) exactly as presolve encoded.
# For each real facility k and item i, penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i]*future)),
# with zero penalty if preferred_rate is zero. Item cost = c[k,i,j] + penalty. Then choose an order-level
# assignment minimizing sum item costs plus per-order box fees b[k,j] for used facilities. Candidate patterns
# are enumerated exactly when bounded; otherwise a greedy + local-search order-level assignment is used.
# If the artifact is missing/corrupted, the same assignment engine is used with immediate costs only.
import itertools
import numpy as np


def _assignment_cost(items, assign, item_cost, b_j):
    used = set()
    total = 0.0
    for i in items:
        k = assign[i]
        total += float(item_cost[k, i])
        used.add(k)
    for k in used:
        total += float(b_j[k])
    return total


def _candidate_lists(items, S, item_cost, b_j, max_patterns):
    K, I = S.shape
    m = len(items)

    full_candidates = []
    full_product = 1
    for i in items:
        real = [k for k in range(1, K) if S[k, i] > 0]
        cand = [0] + real
        full_candidates.append((i, real, cand))
        full_product *= len(cand)

    if full_product <= max_patterns:
        return [cand for _, _, cand in full_candidates]

    max_real = 1
    while (max_real + 2) ** m <= max_patterns:
        max_real += 1

    if (max_real + 1) ** m > max_patterns:
        return None

    pruned = []
    for i, real, _ in full_candidates:
        if len(real) <= max_real:
            pruned.append([0] + real)
            continue

        selected = set()
        selected.update(sorted(real, key=lambda k: (item_cost[k, i], k))[:max_real])
        selected.update(sorted(real, key=lambda k: (item_cost[k, i] + b_j[k], k))[:max_real])
        selected.update(sorted(real, key=lambda k: (b_j[k], k))[:max(1, max_real // 2)])
        selected_real = sorted(selected, key=lambda k: (item_cost[k, i] + b_j[k], k))[:max_real]
        pruned.append([0] + selected_real)

    return pruned


def _greedy_allocate(items, S, item_cost, b_j):
    K, I = S.shape
    assign = {}
    used = set()

    # Sequential order-level greedy: pay a box fee only if the facility is newly used.
    for i in items:
        best_k = 0
        best_inc = item_cost[0, i] + (b_j[0] if 0 not in used else 0.0)
        for k in range(1, K):
            if S[k, i] <= 0:
                continue
            inc = item_cost[k, i] + (b_j[k] if k not in used else 0.0)
            if inc < best_inc - 1e-12:
                best_inc = inc
                best_k = k
        assign[i] = best_k
        used.add(best_k)

    # Local search passes: move one item at a time to any feasible facility.
    passes = 0
    changed = True
    while changed and passes < 3:
        changed = False
        for i in items:
            old_k = assign[i]
            current_cost = _assignment_cost(items, assign, item_cost, b_j)
            best_k = old_k
            best_cost = current_cost

            for k in range(0, K):
                if k == old_k:
                    continue
                if k > 0 and S[k, i] <= 0:
                    continue
                new_assign = assign.copy()
                new_assign[i] = k
                new_cost = _assignment_cost(items, new_assign, item_cost, b_j)
                if new_cost < best_cost - 1e-12:
                    best_cost = new_cost
                    best_k = k

            if best_k != old_k:
                assign = {**assign, i: best_k}
                changed = True
        passes += 1

    return assign


def _allocate_from_costs(items, S, item_cost, b_j, max_patterns=20000):
    m = len(items)
    if m == 0:
        return {}
    if m == 1:
        i = items[0]
        K = S.shape[0]
        best_k = 0
        best_cost = item_cost[0, i] + b_j[0]
        for k in range(1, K):
            if S[k, i] > 0:
                cost = item_cost[k, i] + b_j[k]
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_k = k
        return {i: int(best_k)}

    cand_lists = _candidate_lists(items, S, item_cost, b_j, max_patterns)
    if cand_lists is None:
        return _greedy_allocate(items, S, item_cost, b_j)

    best_assign = None
    best_cost = np.inf
    for combo in itertools.product(*cand_lists):
        assign = {items[idx]: combo[idx] for idx in range(m)}
        cost = _assignment_cost(items, assign, item_cost, b_j)
        if best_assign is None or cost < best_cost - 1e-12:
            best_assign = assign
            best_cost = cost
    return best_assign


def _parse_artifact(artifact, inst, t, S, j):
    payload = artifact_data(artifact, None)
    if not isinstance(payload, dict):
        return None

    try:
        K, I = S.shape
        c_all = np.asarray(inst.c, dtype=float)
        b_all = np.asarray(inst.b, dtype=float)
        if c_all.ndim != 3 or c_all.shape[0] != K or c_all.shape[1] != I:
            return None
        if b_all.ndim != 2 or b_all.shape[0] != K:
            return None
        J = c_all.shape[2]
        if int(j) < 0 or int(j) >= J:
            return None

        pref_raw = payload.get("preferred_rate")
        if pref_raw is None:
            return None
        P_art = np.asarray(pref_raw, dtype=float)
        if P_art.ndim != 2:
            return None

        shadow = float(payload.get("shadow_cap"))
        rh = int(payload.get("rate_horizon"))
        if not np.isfinite(shadow) or shadow <= 0.0:
            return None
        if not np.isfinite(rh) or rh <= 0:
            return None

        item_ids = payload.get("item_ids")
        fac_ids = payload.get("facility_ids")

        if item_ids is None or fac_ids is None:
            if P_art.shape != (K, I):
                return None
            P = P_art
        else:
            item_ids = np.asarray(item_ids, dtype=int)
            fac_ids = np.asarray(fac_ids, dtype=int)
            if item_ids.ndim != 1 or fac_ids.ndim != 1:
                return None
            if item_ids.shape[0] != I or fac_ids.shape[0] != K:
                return None
            if P_art.shape != (K, I):
                return None
            if not np.all((item_ids >= 0) & (item_ids < I)) or not np.all((fac_ids >= 0) & (fac_ids < K)):
                return None
            if len(np.unique(item_ids)) != I or len(np.unique(fac_ids)) != K:
                return None

            if np.array_equal(item_ids, np.arange(I)) and np.array_equal(fac_ids, np.arange(K)):
                P = P_art
            else:
                P = np.zeros((K, I), dtype=float)
                for rr, k in enumerate(fac_ids):
                    for cc, i in enumerate(item_ids):
                        P[int(k), int(i)] = P_art[rr, cc]

        if not np.all(np.isfinite(P)):
            return None
        if np.any(P < -1e-9) or np.any(P > 1.0 + 1e-9):
            return None

        future = max(1, int(rh) - int(t))
        c_j = c_all[:, :, int(j)].copy()
        b_j = b_all[:, int(j)].copy()
        item_cost = c_j

        if K > 1:
            P_real = P[1:, :]
            S_real = np.asarray(S[1:, :], dtype=float)
            target = P_real * future
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(target > 1e-12, S_real / np.maximum(target, 1e-12), 0.0)
                penalty = np.where(target > 1e-12, shadow * np.maximum(0.0, 1.0 - ratio), 0.0)
            item_cost[1:, :] = item_cost[1:, :] + np.clip(penalty, 0.0, shadow)

        return item_cost, b_j, float(future), P, float(shadow)
    except Exception:
        return None


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S)
    if S_arr.ndim != 2:
        S_arr = np.zeros((inst.n_facilities, len(inst.c[0])), dtype=float)

    parsed = _parse_artifact(artifact, inst, t, S_arr, j)
    if parsed is None:
        c_all = np.asarray(inst.c, dtype=float)
        b_all = np.asarray(inst.b, dtype=float)
        c_j = c_all[:, :, int(j)]
        b_j = b_all[:, int(j)]
        return _allocate_from_costs(items, S_arr, c_j, b_j, max_patterns=20000)

    item_cost, b_j, future, P, shadow = parsed
    return _allocate_from_costs(items, S_arr, item_cost, b_j, max_patterns=20000)