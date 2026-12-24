# DISPATCH_STRATEGY: Convert the presolved expected per-period facility-item rates into
# marginal inventory-opportunity penalties for real facilities. For each arriving order,
# choose a complete order-level assignment by minimizing shipping cost + scarcity penalty
# + exact per-used-facility box fees. If the artifact is missing/corrupt, fall back to
# the same order-level assignment without scarcity penalties.

import numpy as np


def _extract_artifact_data(inst, artifact):
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    S_static = np.asarray(inst.S, dtype=np.float64)
    K = inst.n_facilities
    I = S_static.shape[1]

    pref_arr = np.asarray(pref, dtype=np.float64)

    # Allow a remapped artifact if ids are provided and shapes differ.
    if pref_arr.shape != (K, I):
        facility_ids = data.get("facility_ids")
        item_ids = data.get("item_ids")
        if facility_ids is None or item_ids is None:
            return None

        facility_ids = np.asarray(facility_ids).ravel()
        item_ids = np.asarray(item_ids).ravel()

        if facility_ids.shape[0] != pref_arr.shape[0]:
            return None
        if item_ids.shape[0] != pref_arr.shape[1]:
            return None

        remap = np.zeros((K, I), dtype=np.float64)
        for kk in range(facility_ids.shape[0]):
            kid = int(facility_ids[kk])
            if kid < 0 or kid >= K:
                return None
            for ii in range(item_ids.shape[0]):
                iid = int(item_ids[ii])
                if iid < 0 or iid >= I:
                    return None
                remap[kid, iid] = pref_arr[kk, ii]
        pref_arr = remap

    shadow_raw = data.get("shadow_cap", 0.0)
    if isinstance(shadow_raw, (int, float, np.integer, np.floating)):
        shadow_cap = float(shadow_raw)
    else:
        shadow_cap = 0.0

    rate_raw = data.get("rate_horizon", max(1, int(inst.T) - 1))
    if isinstance(rate_raw, (int, float, np.integer, np.floating)):
        rate_horizon = int(rate_raw)
    else:
        rate_horizon = max(1, int(inst.T) - 1)

    if rate_horizon <= 0:
        rate_horizon = max(1, int(inst.T) - 1)

    return {
        "preferred_rate": pref_arr,
        "shadow_cap": shadow_cap,
        "rate_horizon": rate_horizon,
    }


def _compute_scarcity_penalties(pref, shadow_cap, rate_horizon, S, t, T):
    K, I = pref.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if K <= 1 or shadow_cap <= 0:
        return penalty

    # Match the dispatcher's future-period decoder.
    future_periods = max(0, min(int(rate_horizon), int(T) - 1) - int(t))
    if future_periods <= 0:
        return penalty

    target = pref * future_periods

    # Zero preferred rate -> zero future target usage -> no scarcity penalty.
    positive = target > 1e-12
    safe_target = np.where(positive, target, 1.0)

    ratio = S / safe_target
    deficit = np.clip(1.0 - ratio, 0.0, 1.0)

    penalty = np.where(positive, shadow_cap * deficit, 0.0)
    penalty[0, :] = 0.0
    return penalty


def _exact_assign(item_costs, box_costs, cand_ids):
    m = item_costs.shape[1]
    full = (1 << m) - 1
    INF = np.inf

    dp = [INF] * (1 << m)
    dp[0] = 0.0
    parent = [None] * (1 << m)

    for k in cand_ids:
        arr = item_costs[k, :]
        box = box_costs[k]

        subcost = [INF] * (1 << m)
        subcost[0] = 0.0

        for sub in range(1, full + 1):
            lsb = sub & -sub
            idx = int(lsb.bit_length() - 1)
            prev = sub ^ lsb

            bc = subcost[prev]
            if bc < INF and arr[idx] < INF:
                add = arr[idx]
                if prev == 0:
                    add += box
                subcost[sub] = bc + add

        new_dp = dp[:]
        new_parent = parent[:]

        for mask in range(full + 1):
            if dp[mask] >= INF:
                continue

            rem = full ^ mask
            sub = rem
            while sub:
                sc = subcost[sub]
                if sc < INF:
                    nm = mask | sub
                    nd = dp[mask] + sc
                    if nd < new_dp[nm]:
                        new_dp[nm] = nd
                        new_parent[nm] = (mask, k)
                sub = (sub - 1) & rem

        dp, parent = new_dp, new_parent

    if dp[full] >= INF:
        return None

    assign = [0] * m
    mask = full
    while mask:
        prev, k = parent[mask]
        diff = mask ^ prev
        for i in range(m):
            if diff & (1 << i):
                assign[i] = int(k)
        mask = prev

    return assign


def _greedy_assign(item_costs, box_costs, K):
    m = item_costs.shape[1]
    INF = np.inf

    used = set()
    current = [0] * m

    for idx in range(m):
        best_k = 0
        best_cost = INF

        for k in range(K):
            if item_costs[k, idx] >= INF:
                continue

            extra_box = box_costs[k] if k not in used else 0.0
            cost = item_costs[k, idx] + extra_box

            if cost < best_cost - 1e-12 or (
                abs(cost - best_cost) <= 1e-12 and best_k == 0 and k > 0
            ):
                best_cost = cost
                best_k = k

        if best_cost >= INF:
            best_k = 0

        current[idx] = int(best_k)
        used.add(best_k)

    # Light local search: try single-facility moves while considering exact box fees.
    used = set(current)
    cur_cost = sum(float(box_costs[k]) for k in used)
    for i, k in enumerate(current):
        cur_cost += item_costs[k, i]

    for _ in range(2):
        improved = False
        for i in range(m):
            old_k = current[i]

            for k in range(K):
                if k == old_k:
                    continue
                if item_costs[k, i] >= INF:
                    continue

                cand = current[:]
                cand[i] = k

                cand_used = set(cand)
                nc = sum(float(box_costs[kk]) for kk in cand_used)
                for ii, kk in enumerate(cand):
                    nc += item_costs[kk, ii]

                if nc < cur_cost - 1e-10:
                    current = cand
                    cur_cost = nc
                    improved = True

        if not improved:
            break

    return current


def _optimize_order_assignment(item_costs, box_costs, K):
    m = item_costs.shape[1]

    if m <= 10:
        cand = list(range(K))

        # Exact subset DP becomes expensive for very large K. When necessary,
        # restrict to fallback plus the most promising real facilities.
        if K * (3 ** m) > 2_500_000:
            cand = [0]
            rows = []
            for k in range(1, K):
                row = item_costs[k]
                finite = np.isfinite(row)
                if not finite.any():
                    continue
                score = float(np.min(row[finite]) + box_costs[k] / max(1, m))
                rows.append((score, k))

            rows.sort(key=lambda x: x[0])
            for _, k in rows[:39]:
                cand.append(k)

        exact = _exact_assign(item_costs, box_costs, cand)
        if exact is not None:
            return exact

    return _greedy_assign(item_costs, box_costs, K)


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    K = inst.n_facilities
    S_arr = np.asarray(S, dtype=np.float64)
    I = S_arr.shape[1] if S_arr.ndim == 2 else len(S_arr)

    artifact_info = _extract_artifact_data(inst, artifact)

    if artifact_info is None:
        penalty = np.zeros((K, I), dtype=np.float64)
    else:
        penalty = _compute_scarcity_penalties(
            artifact_info["preferred_rate"],
            artifact_info["shadow_cap"],
            artifact_info["rate_horizon"],
            S_arr,
            t,
            T,
        )

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    m = len(items)
    item_costs = np.full((K, m), np.inf, dtype=np.float64)
    box_costs = np.zeros(K, dtype=np.float64)

    for k in range(K):
        box_costs[k] = float(b[k, j])

        if k == 0:
            for idx, item in enumerate(items):
                item_costs[0, idx] = float(c[0, item, j])
        else:
            for idx, item in enumerate(items):
                if S_arr[k, item] > 0:
                    item_costs[k, idx] = float(c[k, item, j]) + penalty[k, item]

    assign = _optimize_order_assignment(item_costs, box_costs, K)

    return {items[i]: int(assign[i]) for i in range(m)}