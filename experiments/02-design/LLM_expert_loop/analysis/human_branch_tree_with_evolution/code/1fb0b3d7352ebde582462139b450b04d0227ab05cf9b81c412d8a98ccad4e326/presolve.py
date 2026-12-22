# PRESOLVE_PURPOSE: Provide a distribution-aware scarcity signal for real facility-item pairs.
# For each pair we estimate (1) the per-period probability that a future order would use
# that pair under a deterministic no-scarcity order-level cost minimizer, and (2) the mean
# incremental saving of assigning that item to that facility instead of the fallback.
# Dispatch converts this into a binomial-tail opportunity penalty:
#   value[k,i] * P(Binomial(future_periods, base_rate[k,i]) >= S[k,i]).
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "base_rate": (K, I) float32 array.  base_rate[0, :] = 0.
#                 For k>=1, base_rate[k,i] is the per-period probability that item i would
#                 naturally use real facility k under the unconstrained base assignment.
#   "value": (K, I) float32 array.  value[0, :] = 0.
#            For k>=1 and base_rate[k,i] > 0, value[k,i] is the mean incremental saving
#            (compared with fallback) of that use, clipped to the item-region fallback cap.
#   "rate_horizon": int, max(1, T-1).  Presolve convention: future periods after the
#                   current arrival are T - t - 1.
#   "item_ids": (I,) int32 canonical item indices.
#   "facility_ids": (K,) int32 canonical facility indices.
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   future_periods = max(0, T - t - 1)
#   For a real facility k and item i:
#       p = clip(base_rate[k, i], 0.0, 1.0)
#       penalty = value[k, i] * P(Binomial(future_periods, p) >= S[k, i])
#   If p == 0 or future_periods == 0, penalty = 0.

import numpy as np


def _compute_local_cap(inst, item_region_mask):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, J = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K <= 1:
        return cap

    b0 = b[0:1, :]
    for k in range(1, K):
        gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
        masked = np.where(item_region_mask, gap, -np.inf)
        cap[k, :] = np.max(masked, axis=1)

    cap[1:, :] = np.maximum(cap[1:, :], 0.0)
    return cap


def _solve_exact_base(items, K, c, b, j):
    """Exact order-level unconstrained assignment by facility-by-facility subset DP."""
    m = len(items)
    full = (1 << m) - 1
    INF = 1e100

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [None] * K

    for k in range(1, K):
        new_dp = dp.copy()
        choice_k = {}

        for mask in range(1 << m):
            base = dp[mask]
            if base >= INF:
                continue

            sub = mask
            while True:
                item_cost = 0.0
                ss = sub
                while ss:
                    lsb = ss & -ss
                    p = lsb.bit_length() - 1
                    item_cost += c[k, items[p], j]
                    ss ^= lsb

                box_cost = b[k, j] if sub else 0.0
                new_mask = mask ^ sub
                cost = base + box_cost + item_cost

                if cost < new_dp[new_mask] - 1e-12:
                    new_dp[new_mask] = cost
                    choice_k[new_mask] = (mask, sub)

                if sub == 0:
                    break
                sub = (sub - 1) & mask

        dp = new_dp
        choices[k] = choice_k

    best_cost = INF
    best_mask = full

    for mask in range(1 << m):
        if dp[mask] >= INF:
            continue

        cost = dp[mask]
        rem = mask
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            cost += c[0, items[p], j]
            rem ^= lsb

        if mask:
            cost += b[0, j]

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_mask = mask

    assign = [0] * m
    mask = best_mask

    for k in range(K - 1, 0, -1):
        choice = choices[k].get(mask)
        if choice is not None:
            prev, sub = choice
            ss = sub
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                assign[p] = k
                ss ^= lsb
            mask = prev

    return assign


def _solve_greedy_base(items, K, c, b, j):
    """Bounded local-search assignment for larger order types in presolve."""
    m = len(items)

    def var_cost(p, k):
        return c[k, items[p], j]

    def total_cost(assign):
        used = set(assign)
        cost = sum(var_cost(p, assign[p]) for p in range(m))
        for k in used:
            cost += b[k, j]
        return cost

    starts = []
    for k in range(K):
        starts.append([k] * m)

    per_item = []
    for p in range(m):
        best_k = min(range(K), key=lambda k: var_cost(p, k) + b[k, j])
        per_item.append(best_k)
    starts.append(per_item)

    best_assign = None
    best_cost = 1e100

    for st in starts:
        assign = st.copy()
        counts = {}
        for k in assign:
            counts[k] = counts.get(k, 0) + 1

        for _ in range(6):
            improved = False

            for p in range(m):
                old = assign[p]

                for new in range(K):
                    if new == old:
                        continue

                    delta = var_cost(p, new) - var_cost(p, old)

                    if counts.get(old, 0) == 1:
                        delta -= b[old, j]
                    if counts.get(new, 0) == 0:
                        delta += b[new, j]

                    if delta < -1e-12:
                        counts[old] -= 1
                        if counts[old] <= 0:
                            counts.pop(old, None)
                        counts[new] = counts.get(new, 0) + 1
                        assign[p] = new
                        improved = True
                        break

                if improved:
                    break

            if not improved:
                break

        cost = total_cost(assign)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign.copy()

    return best_assign


def _base_assignment_unconstrained(items, K, c, b, j):
    m = len(items)
    if m == 0:
        return []

    if m <= 12 and K * (3 ** m) <= 2_000_000:
        return _solve_exact_base(items, K, c, b, j)

    return _solve_greedy_base(items, K, c, b, j)


def _compute_base_rates(inst, c, b, lam_arr, K, I, J, local_cap):
    base_rate = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)

    for q, items in enumerate(inst.order_types):
        if not items:
            continue

        for j in range(J):
            rate = lam_arr[q, j]
            if rate <= 1e-12:
                continue

            assign = _base_assignment_unconstrained(list(items), K, c, b, j)

            counts = {}
            for kk in assign:
                counts[kk] = counts.get(kk, 0) + 1

            for idx, item in enumerate(items):
                k = assign[idx]
                if k == 0:
                    continue

                base_rate[k, item] += rate

                # Incremental saving if this item were forced to fallback.
                delta = c[0, item, j] - c[k, item, j]
                if counts.get(k, 0) == 1:
                    delta -= b[k, j]
                if counts.get(0, 0) == 0:
                    delta += b[0, j]

                if delta < 0.0:
                    delta = 0.0

                value_sum[k, item] += rate * delta

    mean_value = np.zeros((K, I), dtype=np.float64)
    for k in range(1, K):
        for i in range(I):
            if base_rate[k, i] > 1e-12:
                mean_value[k, i] = min(
                    value_sum[k, i] / base_rate[k, i],
                    local_cap[k, i],
                )
            else:
                mean_value[k, i] = 0.0

    base_rate[0, :] = 0.0
    mean_value[0, :] = 0.0

    return base_rate, mean_value


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    Q, J = lam_arr.shape

    T_int = int(inst.T)
    rate_horizon = max(1, T_int - 1)

    item_ids = np.arange(I, dtype=np.int32)
    facility_ids = np.arange(K, dtype=np.int32)

    zero_data = {
        "base_rate": np.zeros((K, I), dtype=np.float32),
        "value": np.zeros((K, I), dtype=np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": item_ids,
        "facility_ids": facility_ids,
    }

    if T_int <= 1:
        return Artifact(
            id="binomial_base_rate_future",
            description=(
                "Zero base rates and values because there are no periods after the "
                "current arrival. Dispatch will assign based on current costs only."
            ),
            form=(
                "Top-level keys: base_rate (K,I float32), value (K,I float32), "
                "rate_horizon int, item_ids (I,), facility_ids (K,)."
            ),
            data=zero_data,
        )

    item_region_mask = np.zeros((I, J), dtype=bool)
    for q, items in enumerate(inst.order_types):
        for j in range(J):
            if lam_arr[q, j] > 1e-12:
                for item in items:
                    item_region_mask[item, j] = True

    local_cap = _compute_local_cap(inst, item_region_mask)

    base_rate, mean_value = _compute_base_rates(
        inst, c, b, lam_arr, K, I, J, local_cap
    )

    data = {
        "base_rate": base_rate.astype(np.float32),
        "value": mean_value.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": item_ids,
        "facility_ids": facility_ids,
    }

    return Artifact(
        id="binomial_base_rate_future",
        description=(
            "Real facility-item base demand rates from a no-scarcity order-level cost "
            "minimizer, plus mean incremental fallback savings per use. Dispatch consumes "
            "them as a binomial-tail scarcity penalty: value * P(Bin(future, base_rate) >= S)."
        ),
        form=(
            "Artifact.data keys: base_rate (float32 shape (K,I)), value (float32 shape "
            "(K,I)), rate_horizon (int, max(1,T-1)), item_ids (int32 shape (I,)), "
            "facility_ids (int32 shape (K,)). base_rate[0,:] and value[0,:] are zero. "
            "Decode: future=max(0,T-t-1); for k>=1, penalty = value[k,i] * "
            "P(Binomial(future, min(1,base_rate[k,i])) >= S[k,i])."
        ),
        data=data,
    )