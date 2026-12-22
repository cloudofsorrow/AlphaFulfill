# DISPATCH_STRATEGY:
# Decode the fixed presolve Artifact into per-facility-item scarcity penalties.
# The stored preferred_rate is a per-period target rate encoded over rate_horizon.
# Because consuming one unit now cannot serve future orders, dispatch uses
# future_periods = max(0, rate_horizon - t - 1) when decoding the penalty,
# while still consuming the stored rate_horizon directly. This phases the
# reservation benefit to zero on the last possible order and avoids the
# end-of-horizon over-reservation caused by including the current order in
# remaining demand.
#
# The decoded penalty is added to variable shipping costs for real facilities
# with positive current inventory. An order-level assignment is then solved
# exactly whenever the enumeration budget permits, otherwise a local search
# with randomized restarts is used. Box fees are included in every candidate.

import numpy as np


def _decode_penalties(inst, S, artifact, t, T, order_items):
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
    except (TypeError, ValueError):
        return penalty

    if pref.ndim != 2 or not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        return penalty

    rate_horizon_raw = data.get("rate_horizon", max(1, int(T)))
    try:
        rate_horizon = int(rate_horizon_raw)
    except (TypeError, ValueError, OverflowError):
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
        except (TypeError, ValueError):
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
        except (TypeError, ValueError):
            return penalty
        if len(iid) != pref.shape[1]:
            return penalty
        col_of_item = {int(i): c for c, i in enumerate(iid)}

    # Future periods exclude the current order because inventory consumed now
    # cannot serve future arrivals.
    future_periods = max(0.0, float(rate_horizon) - float(t) - 1.0)
    if future_periods <= 0.0:
        return penalty

    for k in range(1, K):
        row = row_of_facility.get(k)
        if row is None or row < 0 or row >= pref.shape[0]:
            continue

        for i in order_items:
            col = col_of_item.get(i)
            if col is None or col < 0 or col >= pref.shape[1]:
                continue

            rate = pref[row, col]
            if not np.isfinite(rate) or rate <= 0.0:
                continue

            target = float(rate) * future_periods
            if target <= 0.0:
                continue

            stock = float(S[k, i])
            if stock <= 0.0:
                # The assignment builder will not allow this real facility for
                # this item anyway, so no penalty is needed here.
                continue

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

        # Single-item moves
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

        # Pair swaps
        for i in range(m):
            for j2 in range(i + 1, m):
                ki = assign[i]
                kj = assign[j2]
                if ki == kj:
                    continue
                if not np.isfinite(adj[i, kj]) or not np.isfinite(adj[j2, ki]):
                    continue
                cand = assign.copy()
                cand[i] = kj
                cand[j2] = ki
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

        # Consolidate all items from one used facility into another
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

    if K == 1:
        assign = {idx: 0 for idx in range(m)}
        if all(np.isfinite(adj[idx, 0]) for idx in range(m)):
            return assign, _assignment_cost(assign, adj, b_j)
        return assign, np.inf

    R = K - 1

    # Exact subset enumeration when the implied operation count is bounded.
    # For each possible set of used real facilities (and optionally fallback),
    # items independently choose their cheapest allowed facility. This gives
    # the exact optimal order-level solution under the adjusted costs.
    exact_ops = (1 << R) * max(1, m) * max(1, R)
    if exact_ops <= 1_500_000:
        best_assign = None
        best_cost = np.inf

        for mask in range(1 << R):
            open_reals = []
            real_box = 0.0
            for r in range(R):
                if mask & (1 << r):
                    k = r + 1
                    open_reals.append(k)
                    real_box += float(b_j[k])

            for include0 in (False, True):
                if not include0 and not open_reals:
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
                        if np.isfinite(v):
                            if v < best_v - 1e-12 or best_k == -1:
                                best_v = v
                                best_k = k

                    if best_k < 0:
                        feasible = False
                        break

                    total += best_v
                    assign[idx] = best_k

                if feasible and total < best_cost - 1e-12:
                    best_cost = total
                    best_assign = assign

        if best_assign is not None and np.isfinite(best_cost):
            return best_assign, best_cost

    # Heuristic for larger K
    best_assign = None
    best_cost = np.inf

    # Candidate 1: independent cheapest adjusted facility per item
    cand = {}
    feasible = True
    for idx in range(m):
        best_k = -1
        best_v = np.inf
        for k in range(K):
            v = adj[idx, k]
            if np.isfinite(v) and v < best_v - 1e-12:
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

    # Candidate 2: all-to-one-facility starts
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

    # Candidate 3: greedy forward and backward starts
    for ordering in (list(range(m)), list(reversed(range(m)))):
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
                if v < best_v - 1e-12:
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

    # Candidate 4: randomized starts for larger K
    if rng is not None:
        n_rand = int(min(12, max(3, (K + 1) // 2)))
        for _ in range(n_rand):
            cand = {}
            feasible = True
            for idx in range(m):
                fins = [k for k in range(K) if np.isfinite(adj[idx, k])]
                if not fins:
                    feasible = False
                    break
                pick = int(rng.integers(0, len(fins)))
                cand[idx] = fins[pick]

            if not feasible:
                continue

            cand, c = _local_search(cand, adj, b_j)
            if c < best_cost - 1e-12:
                best_assign, best_cost = cand, c

    # Safe complete fallback
    if best_assign is None:
        best_assign = {}
        for idx in range(m):
            chosen = 0
            for k in range(K):
                if np.isfinite(adj[idx, k]):
                    chosen = k
                    break
            best_assign[idx] = chosen
        best_cost = _assignment_cost(best_assign, adj, b_j)

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    order_items = list(inst.order_types[q])
    if not order_items:
        return {}

    penalty = _decode_penalties(inst, S, artifact, t, T, order_items)
    order_items, adj = _build_adj(inst, S, penalty, q, j)

    b_j = np.asarray(inst.b, dtype=np.float64)[:, j]
    pos_assign, _ = _solve_order_assignment(adj, b_j, rng)

    if pos_assign is None or len(pos_assign) != len(order_items):
        pos_assign = {idx: 0 for idx in range(len(order_items))}

    return {int(item): int(pos_assign[idx]) for idx, item in enumerate(order_items)}