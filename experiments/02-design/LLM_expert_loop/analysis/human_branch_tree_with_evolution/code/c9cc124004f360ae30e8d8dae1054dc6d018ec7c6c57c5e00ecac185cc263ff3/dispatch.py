# DISPATCH_STRATEGY: Decode the presolved preferred_rate table into a per-unit
# scarcity penalty for each real facility-item pair:
#   target = preferred_rate * min(rate_horizon, max(1, T-t))
#   penalty = shadow_cap * clip(1 - S[k,i]/target, 0, 1)
# (zero for fallback and zero when a real pair has no stock). Then choose the
# complete order assignment minimizing immediate variable cost plus decoded
# scarcity penalty plus the exact per-order box fee for each used facility.
# The assignment is solved exactly over all facilities when K<=15, and over a
# bounded candidate set otherwise. The artifact penalty is the primary
# scarcity signal; if the artifact is missing/corrupt, penalty is zero and the
# rule reduces to box-aware stock-constrained assignment.

import numpy as np

MAX_FAC_FOR_DP = 15


def _extract_artifact(artifact, K, I, T):
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64), 0.0, max(1, T - 1)

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64), 0.0, max(1, T - 1)

    pref = None
    pref_obj = data.get("preferred_rate")
    if pref_obj is not None:
        try:
            arr = np.asarray(pref_obj, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] == K and arr.shape[1] == I:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                pref = arr
        except Exception:
            pref = None

    if pref is None:
        pref = np.zeros((K, I), dtype=np.float64)

    try:
        shadow = float(data.get("shadow_cap", 0.0))
    except Exception:
        shadow = 0.0
    if not np.isfinite(shadow) or shadow < 0.0:
        shadow = 0.0

    try:
        rate_h = int(data.get("rate_horizon", max(1, T - 1)))
    except Exception:
        rate_h = max(1, T - 1)
    if rate_h < 1:
        rate_h = max(1, T - 1)

    return pref, shadow, rate_h


def _compute_penalty(preferred, shadow_cap, rate_horizon, S, t, T):
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if K <= 1 or shadow_cap <= 0.0:
        return penalty

    remaining = max(1, T - t)
    horizon = max(1, min(rate_horizon, remaining))

    real_pref = preferred[1:, :]
    real_S = S[1:, :]

    target = real_pref * horizon
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = real_S / np.maximum(target, 1e-12)

    deficit = np.clip(1.0 - ratio, 0.0, 1.0)
    penalty[1:, :] = shadow_cap * deficit
    return penalty


def _build_base_costs(inst, items, j, S, penalty):
    K, I = S.shape
    m = len(items)
    base = np.full((m, K), np.inf, dtype=np.float64)

    for p, i in enumerate(items):
        base[p, 0] = float(inst.c[0, i, j])
        for k in range(1, K):
            if S[k, i] > 0:
                base[p, k] = float(inst.c[k, i, j]) + float(penalty[k, i])

    return base


def _select_candidates(base, box_fee, K, m):
    if K <= MAX_FAC_FOR_DP:
        return list(range(K))

    max_real = MAX_FAC_FOR_DP - 1
    selected_real = set()

    # Per-item best real facility, even if it is only useful after box fees.
    per_item_best = []
    for p in range(m):
        best_k = None
        best_v = np.inf
        for k in range(1, K):
            v = base[p, k]
            if np.isfinite(v) and v < best_v:
                best_v = v
                best_k = k
        if best_k is not None:
            per_item_best.append((best_k, base[p, 0] - best_v))

    # Score real facilities by variable savings vs fallback plus box savings.
    score = {}
    fallback_costs = base[:, 0]
    for k in range(1, K):
        s = 0.0
        has_finite = False
        for p in range(m):
            v = base[p, k]
            if np.isfinite(v):
                has_finite = True
                s += max(0.0, fallback_costs[p] - v)
        if not has_finite:
            continue
        s += max(0.0, box_fee[0] - box_fee[k])
        score[k] = s

    # Keep the best per-item winners first.
    for k, imp in sorted(per_item_best, key=lambda x: x[1], reverse=True):
        if len(selected_real) >= max_real:
            break
        selected_real.add(k)

    # Fill remaining slots with globally promising real facilities.
    for k, _ in sorted(score.items(), key=lambda kv: kv[1], reverse=True):
        if len(selected_real) >= max_real:
            break
        selected_real.add(k)

    return [0] + sorted(selected_real)


def _exact_assign(base_original, box_fee_original, candidates, m):
    F = len(candidates)

    base_local = np.full((m, F), np.inf, dtype=np.float64)
    box_local = np.zeros(F, dtype=np.float64)

    for idx, k in enumerate(candidates):
        box_local[idx] = box_fee_original[k]
        base_local[:, idx] = base_original[:, k]

    n_masks = 1 << F
    INF = 1e100
    masks = np.arange(n_masks)

    dp = np.full(n_masks, INF, dtype=np.float64)
    dp[0] = 0.0

    choices = []
    prevs = []

    for p in range(m):
        new_dp = np.full(n_masks, INF, dtype=np.float64)

        for k in range(F):
            val = base_local[p, k]
            if not np.isfinite(val):
                continue
            next_mask = masks | (1 << k)
            candidate = dp + val
            np.minimum.at(new_dp, next_mask, candidate)

        choice = np.full(n_masks, -1, dtype=np.int32)
        prev = np.full(n_masks, -1, dtype=np.int32)

        for k in range(F):
            val = base_local[p, k]
            if not np.isfinite(val):
                continue
            next_mask = masks | (1 << k)
            candidate = dp + val
            final_for_next = new_dp[next_mask]

            good = (
                np.isfinite(final_for_next)
                & np.isfinite(candidate)
                & np.isclose(candidate, final_for_next, rtol=1e-10, atol=1e-9)
            )
            if np.any(good):
                idx = next_mask[good]
                choice[idx] = k
                prev[idx] = masks[good]

        dp = new_dp
        choices.append(choice)
        prevs.append(prev)

    box_sum = np.zeros(n_masks, dtype=np.float64)
    for mask in range(1, n_masks):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box_local[k]

    totals = dp + box_sum

    if not np.isfinite(totals).any():
        return [0] * m

    best_mask = int(np.argmin(totals))

    assign = [-1] * m
    mask = best_mask
    for p in range(m - 1, -1, -1):
        k = choices[p][mask]
        if k < 0:
            k = 0
        assign[p] = int(k)
        mask = prevs[p][mask]
        if mask < 0:
            break

    for p in range(m):
        if assign[p] < 0:
            assign[p] = 0

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = inst.order_types[q]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    preferred, shadow_cap, rate_horizon = _extract_artifact(artifact, K, I, T)
    penalty = _compute_penalty(preferred, shadow_cap, rate_horizon, S_arr, t, T)

    base = _build_base_costs(inst, items, j, S_arr, penalty)
    box_fee = np.asarray(inst.b[:, j], dtype=np.float64)

    m = len(items)
    candidates = _select_candidates(base, box_fee, K, m)
    local_assign = _exact_assign(base, box_fee, candidates, m)

    allocation = {}
    for p, item in enumerate(items):
        allocation[item] = int(candidates[local_assign[p]])

    return allocation