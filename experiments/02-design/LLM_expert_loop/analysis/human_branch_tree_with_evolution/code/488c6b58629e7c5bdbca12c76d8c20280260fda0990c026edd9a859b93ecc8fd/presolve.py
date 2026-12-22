# PRESOLVE_PURPOSE: Provide a distribution-aware scarcity signal for real facility-item pairs.
# For each pair we estimate (1) the per-period probability that a future order would use
# that pair under an exact no-scarcity order-level cost minimizer, and (2) the mean
# incremental saving of assigning that item to that facility instead of the fallback.
# Dispatch converts this into a binomial-tail opportunity penalty:
#   value[k,i] * P(Binomial(future_periods, base_rate[k,i]) >= S[k,i]).
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "base_rate": (K, I) float32 array.  base_rate[0, :] = 0.
#                 For k>=1, base_rate[k,i] is the per-period probability that item i would
#                 naturally use real facility k under the exact no-scarcity assignment.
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
        # Use 0.0 as the baseline instead of -inf, so items with no positive
        # demand in any region get a clean nonnegative cap.
        best = np.max(np.where(item_region_mask, gap, 0.0), axis=1)
        cap[k, :] = best

    cap[1:, :] = np.maximum(cap[1:, :], 0.0)
    return cap


def _solve_exact_base(items, K, c, b, j):
    """Exact no-scarcity order-level assignment via facility-subset enumeration.

    For a fixed set of used facilities F, the optimal item assignment is simply to
    choose the cheapest facility in F for each item.  Thus the order-level optimum is
    min over nonempty F of sum_k in F b[k,j] + sum_i min_k in F c[k,i,j].
    """
    m = len(items)
    if m == 0:
        return []

    cmat = np.asarray(c[:, list(items), j], dtype=np.float64)
    if K == 1:
        return [0] * m

    n_masks = 1 << K
    b_j = np.asarray(b[:, j], dtype=np.float64)

    box_cost = np.zeros(n_masks, dtype=np.float64)
    for mask in range(1, n_masks):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        box_cost[mask] = box_cost[prev] + b_j[k]

    item_cost = np.zeros(n_masks, dtype=np.float64)
    for p in range(m):
        min_cost = np.full(n_masks, np.inf, dtype=np.float64)
        for mask in range(1, n_masks):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev_val = min_cost[mask ^ lsb]
            val = cmat[k, p]
            min_cost[mask] = val if val < prev_val else prev_val
        item_cost += min_cost

    total = box_cost + item_cost
    total[0] = np.inf
    best_mask = int(np.argmin(total))

    assign = []
    for p in range(m):
        best_k = 0
        best_c = np.inf
        mask = best_mask
        while mask:
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            val = cmat[k, p]
            if val < best_c:
                best_c = val
                best_k = k
            mask ^= lsb
        assign.append(best_k)

    return assign


def _compute_base_rates(inst, c, b, lam_arr, K, I, J, local_cap):
    base_rate = np.zeros((K, I), dtype=np.float64)
    value_sum = np.zeros((K, I), dtype=np.float64)

    for q, items in enumerate(inst.order_types):
        if not items:
            continue

        item_list = list(items)
        for j in range(J):
            rate = lam_arr[q, j]
            if rate <= 1e-12:
                continue

            assign = _solve_exact_base(item_list, K, c, b, j)

            counts = {}
            for kk in assign:
                counts[kk] = counts.get(kk, 0) + 1

            for idx, item in enumerate(item_list):
                k = assign[idx]
                if k == 0:
                    continue

                base_rate[k, item] += rate

                # Incremental saving if this item were forced to fallback,
                # holding the rest of the base assignment fixed.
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
            id="exact_base_rate_future",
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

    # Pairs with no initial real inventory can never be used in the future.
    has_stock = np.ones((K, I), dtype=np.float32)
    if K > 1:
        has_stock[1:, :] = (S[1:, :] > 0.0).astype(np.float32)
    base_rate *= has_stock
    mean_value *= has_stock

    base_rate[0, :] = 0.0
    mean_value[0, :] = 0.0

    data = {
        "base_rate": base_rate.astype(np.float32),
        "value": mean_value.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": item_ids,
        "facility_ids": facility_ids,
    }

    return Artifact(
        id="exact_base_rate_future",
        description=(
            "Real facility-item base demand rates from an exact no-scarcity order-level "
            "cost minimization over facility subsets, plus mean incremental fallback "
            "savings per use clipped to a local cap. Dispatch consumes them as a "
            "binomial-tail scarcity penalty: value * P(Bin(future, base_rate) >= S)."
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