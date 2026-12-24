# PRESOLVE_PURPOSE: Provide per-period target usage rates for real facility-item pairs.
# The rates are calibrated from sampled future arrivals under an order-level
# cost-minimizing assignment without inventory limits. The documented decode
# formula turns each rate into a scarcity penalty whose initial value is
# local_cap * estimated shortage_probability. This is a heuristic scarcity
# target, not an LP shadow price.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                     preferred_rate[0, :] is always zero.
#   "rate_horizon": int, max(1, T-1).
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + max(0, b[0, j] - b[k, j]) ]
#   future_periods = max(0, T - t - 1)
#   target = preferred_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)   (target > 0)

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


def _assign_order_unlimited(inst, q, j):
    """Exact/heuristic assignment for one order type/region with no stock limits."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    items = list(inst.order_types[q])
    m = len(items)
    K = c.shape[0]

    if m == 0:
        return {}

    # Exact facility-by-facility subset DP for small orders.
    if m <= 10 and K * (3 ** m) <= 2_000_000:
        full = (1 << m) - 1
        INF = 1e100

        sub_costs = []
        for k in range(K):
            sc = np.zeros(1 << m, dtype=np.float64)
            for sub in range(1, 1 << m):
                lsb = sub & -sub
                p = lsb.bit_length() - 1
                sc[sub] = sc[sub ^ lsb] + float(c[k, items[p], j])
            sub_costs.append(sc)

        dp = [INF] * (1 << m)
        dp[full] = 0.0
        choices = []

        for k in range(K):
            new_dp = dp.copy()
            ch_k = {}
            sc = sub_costs[k]
            box_k = float(b[k, j])

            for mask in range(1 << m):
                base = dp[mask]
                if base >= INF:
                    continue

                sub = mask
                while True:
                    val = base + sc[sub] + (box_k if sub else 0.0)
                    new_mask = mask ^ sub
                    if val < new_dp[new_mask] - 1e-12:
                        new_dp[new_mask] = val
                        ch_k[new_mask] = (mask, sub)

                    if sub == 0:
                        break
                    sub = (sub - 1) & mask

            dp = new_dp
            choices.append(ch_k)

        assignment = [0] * m
        mask = 0
        for k in range(K - 1, -1, -1):
            ch = choices[k]
            if mask in ch:
                prev, sub = ch[mask]
                ss = sub
                while ss:
                    lsb = ss & -ss
                    p = lsb.bit_length() - 1
                    assignment[p] = k
                    ss ^= lsb
                mask = prev

        return {items[p]: assignment[p] for p in range(m)}

    # Local-search heuristic for larger orders.
    assignment = [0] * m
    counts = {k: 0 for k in range(K)}
    for p, item in enumerate(items):
        k = int(np.argmin(c[:, item, j]))
        assignment[p] = k
        counts[k] = counts.get(k, 0) + 1

    def var_cost(p, k):
        return float(c[k, items[p], j])

    for _ in range(10):
        improved = False

        # Single-item moves.
        for p in range(m):
            old = assignment[p]
            for new in range(K):
                if new == old:
                    continue

                delta = var_cost(p, new) - var_cost(p, old)
                if counts[old] == 1:
                    delta -= float(b[old, j])
                if counts.get(new, 0) == 0:
                    delta += float(b[new, j])

                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] <= 0:
                        counts.pop(old, None)
                    counts[new] = counts.get(new, 0) + 1
                    assignment[p] = new
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # Group moves: move every item currently assigned to one facility to
        # another facility. This captures savings that require eliminating a
        # facility's box fee entirely.
        used = [k for k, cnt in counts.items() if cnt > 0]
        for old_k in used:
            old_items = [p for p in range(m) if assignment[p] == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                delta = 0.0
                for p in old_items:
                    delta += var_cost(p, new_k) - var_cost(p, old_k)

                delta -= float(b[old_k, j])
                if counts.get(new_k, 0) == 0:
                    delta += float(b[new_k, j])

                if delta < -1e-12:
                    for p in old_items:
                        assignment[p] = new_k

                    counts[old_k] -= len(old_items)
                    if counts[old_k] <= 0:
                        counts.pop(old_k, None)
                    counts[new_k] = counts.get(new_k, 0) + len(old_items)

                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return {items[p]: assignment[p] for p in range(m)}


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape
    J = np.asarray(inst.lam).shape[1]
    T_int = int(inst.T)

    local_cap = _compute_local_cap(inst)

    rate_horizon = max(1, T_int - 1)

    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="sampled_scarcity_rate",
            description=(
                "Zero rates because there are no periods after the current arrival. "
                "Dispatch will assign based on current costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,)."
            ),
            data=data,
        )

    H = float(rate_horizon)

    # Precompute unrestricted order-level assignments per active order type/region.
    active_orders = []
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            if float(inst.lam[q, j]) <= 1e-12:
                continue

            assign = _assign_order_unlimited(inst, q, j)
            usage_vec = np.zeros((K, I), dtype=np.float64)
            for item, k in assign.items():
                if k > 0:
                    usage_vec[k, item] += 1.0
            active_orders.append((q, j, usage_vec))

    # Sample future arrival totals. Since assignment is unrestricted, only
    # the total number of arrivals of each order type/region matters.
    probs = np.concatenate(
        ([float(inst.lam0)], np.asarray(inst.lam, dtype=np.float64).ravel())
    )
    probs = np.clip(probs, 0.0, None)
    prob_sum = probs.sum()
    if prob_sum <= 0:
        probs = np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    else:
        probs = probs / prob_sum

    rng = np.random.default_rng(20250701)
    M = 100

    total_usage = np.zeros((K, I), dtype=np.float64)
    short_count = np.zeros((K, I), dtype=np.float64)

    for _ in range(M):
        counts = rng.multinomial(int(rate_horizon), probs)
        scenario_usage = np.zeros((K, I), dtype=np.float64)

        for q, j, usage_vec in active_orders:
            cnt = counts[1 + q * J + j]
            if cnt > 0:
                scenario_usage += usage_vec * float(cnt)

        total_usage += scenario_usage
        short_count[1:, :] += (scenario_usage[1:, :] > S[1:, :])

    preferred = np.zeros((K, I), dtype=np.float64)
    M_f = float(M)

    for k in range(1, K):
        for i in range(I):
            if S[k, i] <= 1e-12:
                preferred[k, i] = 0.0
                continue

            usage_rate = total_usage[k, i] / M_f / H
            if total_usage[k, i] <= 1e-12:
                preferred[k, i] = 0.0
                continue

            cnt = short_count[k, i]
            if cnt > 0:
                frac = min(cnt / M_f, 0.999999)
                # Calibrate so the initial decoded penalty equals local_cap * frac.
                target_rate = S[k, i] / max(1.0 - frac, 1e-6) / H
                preferred[k, i] = target_rate
            else:
                preferred[k, i] = usage_rate

    preferred[1:, :] = np.clip(preferred[1:, :], 0.0, 1e20)

    data = {
        "preferred_rate": preferred.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="sampled_scarcity_rate",
        description=(
            "Per-period target usage rates for real facility-item pairs. Rates are "
            "calibrated from sampled future orders under an unrestricted order-level "
            "cost-minimizing assignment. For each real facility-item, if sampled "
            "demand is short relative to initial stock, the rate encodes a scarcity "
            "target that makes the documented decode penalty equal to local_cap times "
            "the empirical shortage probability at the initial stock. Otherwise the "
            "rate is the average unrestricted usage rate. This is a heuristic scarcity "
            "target, not an LP shadow price."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
            "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
            "Dispatch decodes: future=max(0,T-t-1); target=preferred_rate*future; "
            "penalty=local_cap*max(0,1-S/target)."
        ),
        data=data,
    )