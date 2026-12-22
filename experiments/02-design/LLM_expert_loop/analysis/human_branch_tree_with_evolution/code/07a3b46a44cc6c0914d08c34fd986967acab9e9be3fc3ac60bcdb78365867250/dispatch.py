# DISPATCH_STRATEGY:
#
# Decode the fixed presolve Artifact into per-facility-item scarcity penalties.
# The artifact stores preferred_rate as a per-period target rate over rate_horizon.
# Dispatch decodes:
#     penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# where remaining = max(1, rate_horizon - t), consuming the stored rate_horizon
# directly so the penalty convention matches presolve.
#
# The penalties are added to real-facility variable costs.  Then an order-level
# facility-location problem is solved exactly for small K.  For larger K, we
# build a restricted exact candidate set from the best real facilities, then
# improve with deterministic and randomized greedy restarts plus local search.
# Real facilities are preferred on close ties to reduce unnecessary fallback.

import numpy as np


def _decode_penalties(inst, S, artifact, t, T):
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return penalty

    pref_raw = data.get("preferred_rate")
    shadow_raw = data.get("shadow_cap")
    if pref_raw is None or shadow_raw is None:
        return penalty

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
        shadow_cap = float(shadow_raw)
    except Exception:
        return penalty

    if pref.ndim != 2 or not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        return penalty

    rate_horizon_raw = data.get("rate_horizon", max(1, int(T)))
    try:
        rate_horizon = int(rate_horizon_raw)
    except Exception:
        rate_horizon = max(1, int(T))

    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if facility_ids is None:
        if pref.shape[0] != K:
            return penalty
        row_of_facility = {k: k for k in range(K)}
    else:
        try:
            fid = np.asarray(facility_ids).ravel()
        except Exception:
            return penalty
        if len(fid) != pref.shape[0]:
            return penalty
        row_of_facility = {int(k): r for r, k in enumerate(fid)}

    if item_ids is None:
        if pref.shape[1] != I:
            return penalty
        col_of_item = {i: i for i in range(I)}
    else:
        try:
            iid = np.asarray(item_ids).ravel()
        except Exception:
            return penalty
        if len(iid) != pref.shape[1]:
            return penalty
        col_of_item = {int(i): c for c, i in enumerate(iid)}

    remaining = max(1.0, float(rate_horizon) - float(t))

    for k in range(1, K):
        row = row_of_facility.get(k)
        if row is None or row < 0 or row >= pref.shape[0]:
            continue
        for i in range(I):
            col = col_of_item.get(i)
            if col is None or col < 0 or col >= pref.shape[1]:
                continue
            rate = pref[row, col]
            if not np.isfinite(rate) or rate <= 0.0:
                continue
            target = float(rate) * remaining
            if target <= 0.0:
                continue

            stock = float(S[k, i])
            if stock <= 0.0:
                penalty[k, i] = shadow_cap
            else:
                ratio = stock / target
                if ratio < 1.0:
                    penalty[k, i] = shadow_cap * (1.0 - ratio)

    return penalty


def _build_adj(inst, S, penalty, q, j):
    order_items = list(inst.order_types[q])
    K = int(S.shape[0])
    adj = np.full((len(order_items), K), np.inf, dtype=np.float64)

    for idx, item in enumerate(order_items):
        adj[idx, 0] = float(inst.c[0, item, j])
        for k in range(1, K):
            if float(S[k, item]) > 0.0:
                v = float(inst.c[k, item, j]) + float(penalty[k, item])
                if np.isfinite(v):
                    adj[idx, k] = v

    return order_items, adj


def _assignment_cost(assign, adj, b_j):
    total = 0.0
    used = set()
    for idx, k in assign.items():
        total += float(adj[idx, k])
        used.add(int(k))
    for k in used:
        total += float(b_j[k])
    return total


def _local_search(assign0, adj, b_j):
    assign = {int(k): int(v) for k, v in assign0.items()}
    current = _assignment_cost(assign, adj, b_j)
    m, K = adj.shape

    improved = True
    while improved:
        improved = False

        # Move one item to another facility.
        for idx in range(m):
            old = assign[idx]
            for k in range(K):
                if k == old or not np.isfinite(adj[idx, k]):
                    continue
                cand = assign.copy()
                cand[idx] = k
                c = _assignment_cost(cand, adj, b_j)
                if c < current - 1e-12:
                    assign = cand
                    current = c
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Consolidate all items from one used facility into another.
        for old_k in list(set(assign.values())):
            old_items = [idx for idx, k in assign.items() if k == old_k]
            if not old_items:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                cand = assign.copy()
                feasible = True
                for idx in old_items:
                    if not np.isfinite(adj[idx, new_k]):
                        feasible = False
                        break
                    cand[idx] = new_k
                if feasible:
                    c = _assignment_cost(cand, adj, b_j)
                    if c < current - 1e-12:
                        assign = cand
                        current = c
                        improved = True
                        break
            if improved:
                break

    return assign, current


def _solve_order_assignment(adj, b_j, rng=None):
    m, K = adj.shape
    if m == 0:
        return {}, 0.0

    # Only facility 0 exists.
    if K == 1:
        assign = {idx: 0 for idx in range(m)}
        if all(np.isfinite(adj[idx, 0]) for idx in range(m)):
            return assign, _assignment_cost(assign, adj, b_j)
        return assign, np.inf

    R = K - 1
    best_assign = None
    best_cost = np.inf

    # Restricted exact search for small K, and for large K using top candidates.
    exact_lists = []
    exact_only = False

    if R <= 12:
        exact_lists.append(list(range(1, K)))
        exact_only = True
    else:
        # Build a candidate set of up to 12 real facilities based on adjusted
        # item costs.  This keeps the exact subset search bounded for larger K.
        cand_score = {}
        for idx in range(m):
            terms = []
            for k in range(1, K):
                if np.isfinite(adj[idx, k]):
                    terms.append((float(adj[idx, k]), k))
            terms.sort(key=lambda x: x[0])
            for rank, (_, k) in enumerate(terms[:4]):
                cand_score[k] = cand_score.get(k, 0) + (4 - rank)

        for k in range(1, K):
            total = 0.0
            any_finite = False
            for idx in range(m):
                v = adj[idx, k]
                if np.isfinite(v):
                    total += float(v)
                    any_finite = True
            if any_finite:
                cand_score[k] = cand_score.get(k, 0) + min(3.0, 100.0 / (1.0 + total))

        if cand_score:
            candidate_reals = sorted(
                cand_score, key=lambda k: cand_score[k], reverse=True
            )[:12]
            if candidate_reals:
                exact_lists.append(candidate_reals)

    # Exact subset enumeration over the selected real-facility list(s).
    for real_list in exact_lists:
        L = len(real_list)
        for mask in range(1 << L):
            open_reals = [real_list[r] for r in range(L) if mask & (1 << r)]
            real_box = sum(float(b_j[k]) for k in open_reals)

            for include0 in (False, True):
                if (not include0) and (not open_reals):
                    continue

                total = real_box + (float(b_j[0]) if include0 else 0.0)
                assign = {}
                feasible = True

                for idx in range(m):
                    best_k = -1
                    best_v = np.inf

                    if include0:
                        v = adj[idx, 0]
                        if np.isfinite(v):
                            best_v = v
                            best_k = 0

                    for k in open_reals:
                        v = adj[idx, k]
                        if not np.isfinite(v):
                            continue
                        # Prefer a real facility over facility 0 on close ties.
                        if v < best_v - 1e-12 or (
                            v <= best_v + 1e-12 and k > 0 and best_k == 0
                        ):
                            best_v = v
                            best_k = k

                    if best_k < 0:
                        feasible = False
                        break

                    total += best_v
                    assign[idx] = best_k

                if feasible and total < best_cost - 1e-12:
                    best_cost = total
                    best_assign = dict(assign)

    if exact_only:
        if best_assign is not None and np.isfinite(best_cost):
            return best_assign, best_cost
        best_assign = {idx: 0 for idx in range(m)}
        return best_assign, _assignment_cost(best_assign, adj, b_j)

    # Candidate 1: independent cheapest adjusted facility per item.
    cand = {}
    feasible = True
    for idx in range(m):
        best_k = -1
        best_v = np.inf
        for k in range(K):
            v = adj[idx, k]
            if not np.isfinite(v):
                continue
            if v < best_v - 1e-12 or (
                v <= best_v + 1e-12 and k > 0 and best_k == 0
            ):
                best_v = v
                best_k = k
        if best_k < 0:
            feasible = False
            break
        cand[idx] = best_k
    if feasible:
        cand, c = _local_search(cand, adj, b_j)
        if c < best_cost - 1e-12:
            best_assign, best_cost = cand, c

    # Candidate 2: best all-to-one-facility starts, with local search.
    single_candidates = []
    for k in range(K):
        cand = {}
        feasible = True
        total = float(b_j[k])
        for idx in range(m):
            if not np.isfinite(adj[idx, k]):
                feasible = False
                break
            cand[idx] = k
            total += float(adj[idx, k])
        if feasible:
            single_candidates.append((total, cand))

    single_candidates.sort(key=lambda x: x[0])
    for _, cand in single_candidates[: min(6, len(single_candidates))]:
        cand, c = _local_search(cand, adj, b_j)
        if c < best_cost - 1e-12:
            best_assign, best_cost = cand, c

    # Candidate 3: greedy forward, backward, and randomized orderings.
    orderings = [list(range(m)), list(reversed(range(m)))]
    if rng is not None:
        try:
            for _ in range(3):
                ordering = list(range(m))
                rng.shuffle(ordering)
                orderings.append(ordering)
        except Exception:
            pass

    for ordering in orderings:
        cand = {}
        used = set()
        feasible = True

        for idx in ordering:
            best_k = -1
            best_v = np.inf
            for k in range(K):
                if not np.isfinite(adj[idx, k]):
                    continue
                v = float(adj[idx, k]) + (float(b_j[k]) if k not in used else 0.0)
                if v < best_v - 1e-12 or (
                    v <= best_v + 1e-12 and k > 0 and best_k == 0
                ):
                    best_v = v
                    best_k = k

            if best_k < 0:
                feasible = False
                break

            cand[idx] = best_k
            used.add(best_k)

        if feasible:
            cand, c = _local_search(cand, adj, b_j)
            if c < best_cost - 1e-12:
                best_assign, best_cost = cand, c

    # Complete fallback, preferring any available real facility over facility 0.
    if best_assign is None:
        best_assign = {}
        for idx in range(m):
            chosen = 0
            for k in range(1, K):
                if np.isfinite(adj[idx, k]):
                    chosen = k
                    break
            best_assign[idx] = chosen
        best_cost = _assignment_cost(best_assign, adj, b_j)

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    penalty = _decode_penalties(inst, S, artifact, t, T)
    order_items, adj = _build_adj(inst, S, penalty, q, j)

    if not order_items:
        return {}

    b_arr = np.asarray(inst.b, dtype=np.float64)
    b_j = b_arr[:, j]

    pos_assign, _ = _solve_order_assignment(adj, b_j, rng)

    if pos_assign is None or len(pos_assign) != len(order_items):
        pos_assign = {idx: 0 for idx in range(len(order_items))}

    return {int(item): int(pos_assign[idx]) for idx, item in enumerate(order_items)}