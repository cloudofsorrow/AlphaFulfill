# DISPATCH_STRATEGY:
# Use the fixed presolve artifact's preferred_rate and shadow_cap to compute
# an opportunity-cost penalty only for the items in the current order.
# Future periods are decoded with the stored rate_horizon and the interface t/T:
#   future = max(0, min(rate_horizon - t, T - t - 1))
# If future == 0 or T <= 1, all real-facility penalties are zero.
# Penalty for a real facility/item pair with positive stock is:
#   shadow_cap * max(0, 1 - S[k, i] / (preferred_rate[k, i] * future))
# preferred_rate <= 0 or missing ID mappings are treated as zero penalty.
# The allocation minimizes variable cost + per-order box fees + penalties.
# Small orders are solved exactly; larger orders use box-aware greedy
# multi-start followed by bounded local improvement.

import itertools

import numpy as np


def _load_artifact_maps(artifact, K, I):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    cap = data.get("shadow_cap")
    rate_horizon = data.get("rate_horizon")
    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if pref is None or cap is None or rate_horizon is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
        if pref.shape != (K, I):
            return None
        if not np.all(np.isfinite(pref)):
            return None

        cap = float(cap)
        if not np.isfinite(cap) or cap < 0.0:
            return None

        rate_horizon = int(rate_horizon)
        if rate_horizon <= 0:
            return None

        item_ids = np.asarray(item_ids)
        facility_ids = np.asarray(facility_ids)
        if item_ids.shape != (I,) or facility_ids.shape != (K,):
            return None

        row_for_k = np.full(K, -1, dtype=np.int64)
        for idx, fid in enumerate(facility_ids):
            fid = int(fid)
            if 0 <= fid < K:
                row_for_k[fid] = idx

        col_for_i = np.full(I, -1, dtype=np.int64)
        for idx, iid in enumerate(item_ids):
            iid = int(iid)
            if 0 <= iid < I:
                col_for_i[iid] = idx

        return pref, cap, rate_horizon, row_for_k, col_for_i
    except Exception:
        return None


def _compute_future(t, T, rate_horizon):
    if T <= 1:
        return 0
    future = min(int(rate_horizon) - int(t), int(T) - int(t) - 1)
    return max(0, future)


def _compute_penalty_matrix(order_items, S, pref, cap, future, row_for_k, col_for_i):
    K, I = S.shape
    m = len(order_items)
    pen = np.zeros((K, m), dtype=np.float64)

    if pref is None or future <= 0 or cap <= 0:
        return pen

    for pos, i in enumerate(order_items):
        if i < 0 or i >= len(col_for_i):
            continue
        col = int(col_for_i[i])
        if col < 0:
            continue

        for k in range(1, K):
            if S[k, i] <= 1e-12:
                continue

            row = int(row_for_k[k])
            if row < 0:
                continue

            rate = float(pref[row, col])
            if not np.isfinite(rate) or rate <= 1e-12:
                continue

            target = float(rate * future)
            if target <= 1e-12:
                continue

            shortage = 1.0 - float(S[k, i]) / target
            if shortage > 0.0:
                pen[k, pos] = float(cap * shortage)

    return pen


def _assignment_cost(order_items, assign, S, c, b, j, pen):
    used = set()
    total = 0.0

    for pos, i in enumerate(order_items):
        k = int(assign[pos])

        # Candidate lists exclude exhausted real stock.  If an assignment
        # still contains one (should not happen), account for the simulator's
        # repair to fallback.
        if k != 0 and S[k, i] <= 1e-12:
            k = 0

        total += float(c[k, i, j])
        if k != 0:
            total += float(pen[k, pos])
        used.add(k)

    for k in used:
        total += float(b[k, j])

    return total


def _choose_assignment(order_items, S, c, b, j, pen):
    K = S.shape[0]
    m = len(order_items)
    if m == 0:
        return []

    # Candidate real facilities with positive stock.
    valid = []
    total_comb = 1
    for pos, i in enumerate(order_items):
        cand = [0]
        for k in range(1, K):
            if S[k, i] > 1e-12:
                cand.append(k)
        valid.append(cand)
        total_comb *= len(cand)

    # Exact enumeration when small enough.  This fully captures box-fee
    # sharing opportunities for small order types.
    if total_comb <= 20000:
        best_assign = None
        best_cost = float("inf")

        for combo in itertools.product(*valid):
            used = set()
            total = 0.0
            for pos, k in enumerate(combo):
                i = order_items[pos]
                total += float(c[k, i, j])
                if k != 0:
                    total += float(pen[k, pos])
                used.add(k)
            for k in used:
                total += float(b[k, j])

            if total < best_cost - 1e-12:
                best_cost = total
                best_assign = list(combo)

        if best_assign is None:
            best_assign = [0] * m
        return best_assign

    # Larger orders: greedy with several item orderings, then bounded local search.
    scores = []
    for pos, i in enumerate(order_items):
        fallback = float(c[0, i, j])
        best_real = float("inf")
        for k in range(1, K):
            if S[k, i] > 1e-12:
                adj = float(c[k, i, j]) + float(pen[k, pos])
                if adj < best_real:
                    best_real = adj
        if best_real == float("inf"):
            best_real = fallback
        scores.append((pos, fallback, best_real, fallback - best_real))

    perms = [
        list(range(m)),
        list(range(m - 1, -1, -1)),
        [p for p, _, _, _ in sorted(scores, key=lambda x: -x[3])],
        [p for p, _, _, _ in sorted(scores, key=lambda x: -x[1])],
        [p for p, _, _, _ in sorted(scores, key=lambda x: x[2])],
    ]

    best_assign = None
    best_cost = float("inf")

    for perm in perms:
        used = set()
        assign = [0] * m

        for pos in perm:
            i = order_items[pos]
            best_k = 0
            best_inc = float(c[0, i, j])
            if 0 not in used:
                best_inc += float(b[0, j])

            for k in range(1, K):
                if S[k, i] <= 1e-12:
                    continue
                inc = float(c[k, i, j]) + float(pen[k, pos])
                if k not in used:
                    inc += float(b[k, j])
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k

            assign[pos] = int(best_k)
            used.add(best_k)

        total = _assignment_cost(order_items, assign, S, c, b, j, pen)
        if total < best_cost - 1e-12:
            best_cost = total
            best_assign = assign

    if best_assign is None:
        best_assign = [0] * m

    # Bounded local improvement.  Candidate facilities per item are only the
    # current used facilities plus the cheapest 12 real facilities by adjusted
    # item cost, which keeps this step small.
    local_cands = []
    for pos, i in enumerate(order_items):
        cand_set = {0}

        for k in best_assign:
            if k != 0 and S[k, i] > 1e-12:
                cand_set.add(int(k))

        top = []
        for k in range(1, K):
            if S[k, i] > 1e-12:
                top.append((float(c[k, i, j]) + float(pen[k, pos]), k))
        top.sort(key=lambda x: x[0])

        for _, k in top[:12]:
            cand_set.add(k)

        local_cands.append(list(cand_set))

    for _ in range(5):
        improved = False
        for pos, i in enumerate(order_items):
            old_k = int(best_assign[pos])
            for k in local_cands[pos]:
                if k == old_k:
                    continue
                trial = list(best_assign)
                trial[pos] = k
                trial_cost = _assignment_cost(order_items, trial, S, c, b, j, pen)
                if trial_cost < best_cost - 1e-12:
                    best_assign = trial
                    best_cost = trial_cost
                    improved = True
        if not improved:
            break

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    K, I = S.shape
    order_items = list(inst.order_types[q])
    if not order_items:
        return {}

    loaded = _load_artifact_maps(artifact, K, I)

    if loaded is None:
        pref = None
        cap = 0.0
        future = 0
        row_for_k = np.full(K, -1, dtype=np.int64)
        col_for_i = np.full(I, -1, dtype=np.int64)
    else:
        pref, cap, rate_horizon, row_for_k, col_for_i = loaded
        future = _compute_future(t, T, rate_horizon)

    pen = _compute_penalty_matrix(order_items, S, pref, cap, future, row_for_k, col_for_i)

    assignment = _choose_assignment(order_items, S, inst.c, inst.b, j, pen)

    return {int(item): int(k) for item, k in zip(order_items, assignment)}