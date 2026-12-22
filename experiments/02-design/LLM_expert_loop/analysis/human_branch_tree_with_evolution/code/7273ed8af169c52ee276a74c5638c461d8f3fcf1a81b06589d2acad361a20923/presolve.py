# PRESOLVE_PURPOSE: Provide capacity-aware preferred per-period target rates for real facility-item pairs.
# The rates are derived from an exact base allocation of each order type/region (ignoring capacity),
# a per-order fixed marginal benefit of each facility-item pair, and a binomial tail model for future
# demand. Dispatch decodes the rates with the same local fallback opportunity-cost cap as before.
#
# ARTIFACT_DATA_SCHEMA:
# {
#   "preferred_rate": (K, I) float32 array, K=inst.n_facilities, I=number of items.
#                     preferred_rate[0, :] is always zero.
#   "rate_horizon": int, the number of future periods used to encode preferred_rate (max(1, T-1)).
#   "item_ids": (I,) int32 array,
#   "facility_ids": (K,) int32 array
# }
#
# DISPATCH DECODE FORMULA (must be matched):
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + max(0, b[0, j] - b[k, j]) ]
#   future_periods = max(0, T - t - 1)
#   target = preferred_rate[k, i] * future_periods
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)   (target > 0)
# At the initial state this reproduces the estimated marginal value for real inventory.

import math
import numpy as np

try:
    from scipy.stats import binom as _binom
    _HAS_BINOM = True
except Exception:
    _HAS_BINOM = False


def _compute_local_cap(inst):
    """Fallback-based per-unit opportunity cost cap used by dispatch."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, _ = c.shape

    cap = np.zeros((K, I), dtype=np.float64)
    if K > 1:
        b0 = b[0:1, :]
        for k in range(1, K):
            gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k:k + 1, :])
            cap[k, :] = np.max(gap, axis=1)
    cap[1:, :] = np.maximum(cap[1:, :], 1e-6)
    return cap


def _binom_tail(n, p, s):
    """P(Bin(n, p) >= s)."""
    n = int(n)
    s = int(s)
    p = float(p)

    if s <= 0:
        return 1.0
    if s > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0

    if _HAS_BINOM:
        return float(_binom.sf(s - 1, n, p))

    # Normal approximation with continuity correction, used only if scipy is unavailable.
    mean = n * p
    sd = math.sqrt(n * p * (1.0 - p))
    if sd < 1e-12:
        return 1.0 if mean >= s else 0.0
    z = (s - 0.5 - mean) / sd
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _assignment_cost(items, assign, j, c, b):
    """Order-level cost for a complete item->facility assignment."""
    used = set(assign.values())
    cost = sum(b[k, j] for k in used)
    for item in items:
        cost += c[assign[item], item, j]
    return cost


def _solve_order_dp(items, j, c, b, S, K):
    """Exact order-level base assignment by facility subset DP (capacity-insensitive)."""
    m = len(items)
    full = (1 << m) - 1
    INF = 1e100

    dp = [INF] * (1 << m)
    dp[full] = 0.0
    choices = [None] * K

    for k in range(1, K):
        avail = 0
        for p, item in enumerate(items):
            if S[k, item] > 1e-12:
                avail |= (1 << p)
        if avail == 0:
            continue

        # Precompute variable cost of every submask of items assigned to this facility.
        cost_sub = [0.0] * (1 << m)
        for mask in range(1 << m):
            ss = mask
            total = 0.0
            while ss:
                lsb = ss & -ss
                p = lsb.bit_length() - 1
                total += c[k, items[p], j]
                ss ^= lsb
            cost_sub[mask] = total

        new_dp = dp.copy()
        choice = {}

        for mask in range(1 << m):
            base = dp[mask]
            if base >= INF:
                continue
            ok = avail & mask
            if ok == 0:
                continue
            sub = ok
            while sub:
                val = base + b[k, j] + cost_sub[sub]
                new_mask = mask ^ sub
                if val < new_dp[new_mask] - 1e-12:
                    new_dp[new_mask] = val
                    choice[new_mask] = (mask, sub)
                sub = (sub - 1) & ok

        dp = new_dp
        choices[k] = choice

    # Fallback facility handles the remaining mask.
    best_cost = INF
    best_mask = full
    for mask in range(1 << m):
        base = dp[mask]
        if base >= INF:
            continue
        cost = base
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

    assign = {items[p]: 0 for p in range(m)}
    mask = best_mask
    for k in range(K - 1, 0, -1):
        if choices[k] is None or mask not in choices[k]:
            continue
        prev, sub = choices[k][mask]
        ss = sub
        while ss:
            lsb = ss & -ss
            p = lsb.bit_length() - 1
            assign[items[p]] = k
            ss ^= lsb
        mask = prev

    return assign, best_cost


def _solve_order_greedy(items, j, c, b, S, K):
    """Fast bounded local-search heuristic for larger orders."""
    m = len(items)
    assign = {item: 0 for item in items}
    counts = {0: m}

    def allowed(item, k):
        return k == 0 or S[k, item] > 1e-12

    def var_cost(item, k):
        return c[k, item, j]

    for _ in range(5):
        improved = False

        # Single-item improving moves.
        for item in items:
            old = assign[item]
            for new in range(K):
                if new == old or not allowed(item, new):
                    continue

                delta = var_cost(item, new) - var_cost(item, old)

                if counts.get(old, 0) == 1:
                    delta -= b[old, j]
                if counts.get(new, 0) == 0:
                    delta += b[new, j]

                if delta < -1e-12:
                    c_old = counts.get(old, 0) - 1
                    if c_old <= 0:
                        counts.pop(old, None)
                    else:
                        counts[old] = c_old
                    counts[new] = counts.get(new, 0) + 1
                    assign[item] = new
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Try moving every item currently assigned to one facility to the same new facility.
        used_real = sorted([k for k, cnt in counts.items() if k != 0 and cnt > 0])
        for old_k in used_real:
            old_items = [it for it in items if assign[it] == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue
                if not all(allowed(it, new_k) for it in old_items):
                    continue

                delta = 0.0
                for it in old_items:
                    delta += var_cost(it, new_k) - var_cost(it, old_k)

                delta -= b[old_k, j]
                if counts.get(new_k, 0) == 0:
                    delta += b[new_k, j]

                if delta < -1e-12:
                    for it in old_items:
                        assign[it] = new_k
                    counts[old_k] = counts.get(old_k, 0) - len(old_items)
                    if counts[old_k] <= 0:
                        counts.pop(old_k, None)
                    counts[new_k] = counts.get(new_k, 0) + len(old_items)
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    cost = _assignment_cost(items, assign, j, c, b)
    return assign, cost


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    if lam_arr.ndim > 1:
        J = lam_arr.shape[1]
    else:
        J = 1

    T_int = int(inst.T)
    rate_horizon = max(1, T_int - 1)

    if T_int <= 1:
        data = {
            "preferred_rate": np.zeros((K, I), dtype=np.float32),
            "rate_horizon": rate_horizon,
            "item_ids": np.arange(I, dtype=np.int32),
            "facility_ids": np.arange(K, dtype=np.int32),
        }
        return Artifact(
            id="binomial_base_bid_rate",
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
    local_cap = _compute_local_cap(inst)

    arrival_rate = np.zeros((K, I), dtype=np.float64)
    value_weighted = np.zeros((K, I), dtype=np.float64)

    # Build a capacity-insensitive base policy and per-item fixed marginal values.
    for q, items in enumerate(inst.order_types):
        if not items:
            continue
        for j in range(J):
            lam = float(lam_arr[q, j])
            if lam <= 1e-12:
                continue

            m = len(items)
            if m <= 10 and K * (3 ** m) <= 2_000_000:
                assign, _ = _solve_order_dp(items, j, c, b, S, K)
            else:
                assign, _ = _solve_order_greedy(items, j, c, b, S, K)

            if not assign:
                continue

            base_cost = _assignment_cost(items, assign, j, c, b)

            for item in items:
                old_k = assign[item]
                if old_k <= 0:
                    continue

                arrival_rate[old_k, item] += lam

                # Fixed marginal cost of losing this item's ability to use old_k,
                # while leaving all other items in the base assignment unchanged.
                best_alt_cost = float("inf")
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    if new_k > 0 and S[new_k, item] <= 1e-12:
                        continue
                    temp = assign.copy()
                    temp[item] = new_k
                    val = _assignment_cost(items, temp, j, c, b)
                    if val < best_alt_cost:
                        best_alt_cost = val

                delta = max(0.0, best_alt_cost - base_cost)
                if delta > 1e-12:
                    value_weighted[old_k, item] += lam * delta

    preferred_rate = np.zeros((K, I), dtype=np.float64)

    for k in range(1, K):
        for i in range(I):
            s0 = float(S[k, i])
            if s0 <= 1e-12:
                continue

            lam = float(arrival_rate[k, i])
            if lam <= 1e-12:
                continue

            cap_eff = value_weighted[k, i] / lam
            if cap_eff <= 1e-12:
                continue

            tail = _binom_tail(H, min(1.0, lam), int(np.rint(s0)))
            p0 = cap_eff * tail

            disp_cap = float(local_cap[k, i])
            if p0 > disp_cap:
                p0 = disp_cap
            if p0 <= 1e-12:
                continue

            frac = min(0.999999, p0 / disp_cap)
            preferred_rate[k, i] = s0 / (H * (1.0 - frac))

    data = {
        "preferred_rate": preferred_rate.astype(np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    return Artifact(
        id="binomial_base_bid_rate",
        description=(
            "Capacity-aware preferred per-period target rates for real facility-item pairs. "
            "Estimated initial marginal values are computed from base-policy demand rates and "
            "per-item fixed substitution benefits, then converted to the fixed linear decode "
            "target-rate representation. Facility 0 is always zero."
        ),
        form=(
            "Artifact.data has keys: preferred_rate (float32 array shape (K,I)); "
            "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
            "Dispatch decodes: local_cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+max(0,b[0,j]-b[k,j])); "
            "future=max(0,T-t-1); penalty=local_cap[k,i]*max(0,1-S[k,i]/(preferred_rate[k,i]*future))."
        ),
        data=data,
    )