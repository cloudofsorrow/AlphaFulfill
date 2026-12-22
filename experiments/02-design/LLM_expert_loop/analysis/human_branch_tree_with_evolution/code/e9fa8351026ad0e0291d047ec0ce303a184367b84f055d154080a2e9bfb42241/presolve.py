# PRESOLVE_PURPOSE: Provide one compact marginal-scarcity signal for real facility-item pairs.
# Each real facility-item pair gets a preferred per-period target rate. The dispatcher converts
# it into a future penalty using a fixed per-unit opportunity-cost cap that is the same cap used
# here. Rates are derived from a capacity-insensitive base allocation, single-item substitution
# benefits, and a binomial tail model for future demand.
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
#   local_cap[k, i] = max_j [ c[0, i, j] - c[k, i, j] + b[0, j] ]
#   future_periods = max(0, T - t - 1)
#   target_horizon = min(future_periods, rate_horizon)
#   target = preferred_rate[k, i] * target_horizon
#   penalty = local_cap[k, i] * max(0, 1 - S[k, i] / target)  (target > 0)

import math
import numpy as np

try:
    from scipy.stats import binom as _binom
except Exception:
    _binom = None


def _compute_local_cap(inst):
    """Per-unit fallback opportunity cap for every real facility-item pair."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K, I, _ = c.shape

    cap = np.zeros((K, I), dtype=np.float64)

    if K <= 1:
        return cap

    b0 = b[0:1, :]
    for k in range(1, K):
        # Hard-rule cap: full fallback box fee b[0, j], never subtract b[k, j].
        gap = c[0] - c[k] + b0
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

    if _binom is not None:
        return float(_binom.sf(s - 1, n, p))

    mean = n * p
    sd = math.sqrt(n * p * (1.0 - p))
    if sd < 1e-12:
        return 1.0 if mean >= s else 0.0
    z = (s - 0.5 - mean) / sd
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _base_assignment(items, j, c, b, K):
    """Capacity-insensitive order-level base assignment by bounded local search."""
    assign = {item: 0 for item in items}
    counts = {0: len(items)}

    def move_delta(item, new, old, counts):
        delta = c[new, item, j] - c[old, item, j]
        if counts.get(old, 0) == 1:
            delta -= b[old, j]
        if counts.get(new, 0) == 0:
            delta += b[new, j]
        return delta

    for _ in range(6):
        improved = False

        # Single-item improving moves.
        for item in items:
            old = assign[item]
            for new in range(K):
                if new == old:
                    continue
                delta = move_delta(item, new, old, counts)
                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] <= 0:
                        del counts[old]
                    counts[new] = counts.get(new, 0) + 1
                    assign[item] = new
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Whole-facility group moves, which are needed to capture box-fee consolidation.
        for old_k in sorted(counts.keys()):
            positions = [it for it in items if assign[it] == old_k]
            if not positions:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                delta = 0.0
                for it in positions:
                    delta += c[new_k, it, j] - c[old_k, it, j]

                delta -= b[old_k, j]
                if counts.get(new_k, 0) == 0:
                    delta += b[new_k, j]

                if delta < -1e-12:
                    for it in positions:
                        assign[it] = new_k

                    counts[old_k] -= len(positions)
                    if counts[old_k] <= 0:
                        del counts[old_k]
                    counts[new_k] = counts.get(new_k, 0) + len(positions)
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    cost = sum(c[assign[it], it, j] for it in items) + sum(b[k, j] for k in counts)
    return assign, counts, cost


def presolve(inst):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S = np.asarray(inst.S, dtype=np.float64)
    K, I = S.shape

    lam_arr = np.asarray(inst.lam, dtype=np.float64)
    if lam_arr.ndim == 1:
        lam_arr = lam_arr.reshape(-1, 1)
    Q, J = lam_arr.shape

    T_int = int(inst.T)
    rate_horizon = max(1, T_int - 1)

    data = {
        "preferred_rate": np.zeros((K, I), dtype=np.float32),
        "rate_horizon": rate_horizon,
        "item_ids": np.arange(I, dtype=np.int32),
        "facility_ids": np.arange(K, dtype=np.int32),
    }

    if T_int <= 1:
        return Artifact(
            id="binomial_base_bid_rate",
            description=(
                "Zero rates because there are no periods after the current arrival. "
                "Dispatch assigns based on immediate costs only."
            ),
            form=(
                "Top-level keys: preferred_rate (K,I float32), rate_horizon int, "
                "item_ids (I,), facility_ids (K,). preferred_rate[0,:] is zero."
            ),
            data=data,
        )

    H = float(rate_horizon)
    local_cap = _compute_local_cap(inst)

    arrival_rate = np.zeros((K, I), dtype=np.float64)
    value_weighted = np.zeros((K, I), dtype=np.float64)

    for q, items in enumerate(inst.order_types):
        if not items:
            continue

        for j in range(J):
            lam = float(lam_arr[q, j])
            if lam <= 1e-12:
                continue

            assign, counts, _ = _base_assignment(items, j, c, b, K)

            for item in items:
                old_k = assign[item]
                if old_k <= 0:
                    continue

                arrival_rate[old_k, item] += lam

                old_count = counts[old_k]
                best_delta = float("inf")

                # Fixed marginal cost of losing this item's use of old_k,
                # holding all other base-assignment positions fixed.
                for new_k in range(K):
                    if new_k == old_k:
                        continue

                    delta = c[new_k, item, j] - c[old_k, item, j]

                    if old_count == 1:
                        delta -= b[old_k, j]
                    if counts.get(new_k, 0) == 0:
                        delta += b[new_k, j]

                    if delta < best_delta:
                        best_delta = delta

                if best_delta > 1e-12:
                    value_weighted[old_k, item] += lam * best_delta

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

    data["preferred_rate"] = preferred_rate.astype(np.float32)

    return Artifact(
        id="binomial_base_bid_rate",
        description=(
            "Capacity-aware preferred per-period target rates for real facility-item pairs. "
            "Estimated initial marginal values are computed from a capacity-insensitive base "
            "policy and single-item substitution benefits, then encoded into the fixed linear "
            "target-rate representation used by dispatch. Facility 0 is always zero."
        ),
        form=(
            "Artifact.data keys: preferred_rate (float32 array shape (K,I)); "
            "rate_horizon (int, max(1,T-1)); item_ids (int32 array shape (I,)); "
            "facility_ids (int32 array shape (K,)). preferred_rate[0,:] is always zero. "
            "Dispatch decodes: local_cap[k,i]=max_j(c[0,i,j]-c[k,i,j]+b[0,j]); "
            "future=max(0,T-t-1); target_horizon=min(future,rate_horizon); "
            "penalty=local_cap[k,i]*max(0,1-S[k,i]/(preferred_rate[k,i]*target_horizon))."
        ),
        data=data,
    )