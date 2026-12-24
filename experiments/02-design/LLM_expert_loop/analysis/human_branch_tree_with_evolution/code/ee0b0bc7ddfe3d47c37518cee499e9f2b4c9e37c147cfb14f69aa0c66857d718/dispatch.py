# DISPATCH_STRATEGY:
# Use the presolve preferred_rate as the primary scarcity signal. For each real
# facility-item pair, compute expected remaining target usage as
# preferred_rate * max(0, T - t - 1). A deterministic stockout penalty
# (shadow_cap * max(0, 1 - S/need)) and a Poisson safety-stock penalty
# (shadow_cap * max(0, 1 - S/(need + 0.5*sqrt(need+1)))) are added, with the
# sum clipped to shadow_cap. These penalties are added to real-facility item
# costs for the current order; then an order-level assignment minimizes the
# adjusted variable cost plus per-order box fees (b[k,j] once per used
# facility). Exact DP is used when K <= 15, otherwise a beam search maintains
# order-level feasibility at bounded cost. Fallback facility 0 is never
# penalized and is always available.
import numpy as np


def _decode_artifact(artifact, K, I, T):
    """Return (preferred_rate, shadow_cap, rate_horizon, valid)."""
    default_rate = np.zeros((K, I), dtype=np.float64)
    default_cap = 1.0
    default_horizon = max(1, int(T) - 1)

    if artifact is None:
        return default_rate, default_cap, default_horizon, False

    try:
        raw = artifact_data(artifact, default=None)
        if not isinstance(raw, dict):
            return default_rate, default_cap, default_horizon, False

        rate = np.asarray(raw.get("preferred_rate"), dtype=np.float64)
        if rate.shape == (K, I):
            pass
        elif rate.ndim == 1 and rate.size == K * I:
            rate = rate.reshape(K, I)
        else:
            return default_rate, default_cap, default_horizon, False

        rate = np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)
        rate[0, :] = 0.0

        cap = float(raw.get("shadow_cap", default_cap))
        if not np.isfinite(cap) or cap <= 0:
            cap = default_cap

        horizon = int(raw.get("rate_horizon", default_horizon))
        if not np.isfinite(horizon) or horizon <= 0:
            horizon = default_horizon

        return rate, cap, horizon, True
    except (TypeError, ValueError, OverflowError, AttributeError):
        return default_rate, default_cap, default_horizon, False


def _compute_penalties(preferred_rate, shadow_cap, S, t, T):
    """Decode preferred_rate into additive deterministic + Poisson safety-stock penalties."""
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0.0, float(T) - float(t) - 1.0)
    if future_periods <= 0.0 or K <= 1:
        return penalties

    rate = preferred_rate[1:, :]
    S_real = S[1:, :]
    need = rate * future_periods

    active = need > 1e-12
    if not np.any(active):
        return penalties

    det = np.zeros_like(S_real)
    stoch = np.zeros_like(S_real)

    det[active] = shadow_cap * np.maximum(
        0.0, 1.0 - S_real[active] / need[active]
    )

    safety_need = need[active] + 0.5 * np.sqrt(need[active] + 1.0)
    stoch[active] = shadow_cap * np.maximum(
        0.0, 1.0 - S_real[active] / safety_need
    )

    combined = np.clip(det + 0.35 * stoch, 0.0, shadow_cap)
    penalties[1:, :] = combined
    return penalties


def _beam_search_assignment(item_list, j, S, c, b, penalties, K, I, beam_width=3000):
    """Beam search over complete order assignments for larger facility counts."""
    candidates = []
    for item in item_list:
        ks = [0]
        for k in range(1, K):
            if S[k, item] > 1e-12:
                ks.append(k)
        candidates.append(ks)

    # state: (assignment_tuple, used_facility_frozenset, adjusted_cost)
    states = [(tuple(), frozenset(), 0.0)]

    for idx, item in enumerate(item_list):
        new_states = []
        for assign_tuple, used, cost in states:
            for k in candidates[idx]:
                k = int(k)
                add = float(c[k, item, j])
                if k > 0:
                    add += float(penalties[k, item])

                new_used = used | {k}
                if k not in used:
                    add += float(b[k, j])

                new_states.append((assign_tuple + (k,), new_used, cost + add))

        if not new_states:
            break

        if len(new_states) > beam_width:
            new_states.sort(key=lambda x: x[2])
            new_states = new_states[:beam_width]

        states = new_states

    if not states:
        return {item: 0 for item in item_list}

    best = min(states, key=lambda x: x[2])
    return {item: k for item, k in zip(item_list, best[0])}


def _solve_order_assignment(items, j, S, c, b, penalties):
    """Exact DP for small K, otherwise order-aware beam search."""
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape
    item_list = [int(i) for i in items]
    m = len(item_list)

    if m == 0:
        return {}

    if K <= 15:
        candidates = []
        for item in item_list:
            ks = [0]
            for k in range(1, K):
                if S[k, item] > 1e-12:
                    ks.append(k)
            candidates.append(ks)

        INF = float("inf")
        dp = {0: 0.0}
        parents = []

        for idx, item in enumerate(item_list):
            new_dp = {}
            new_parent = {}
            for mask, base_cost in dp.items():
                for k in candidates[idx]:
                    new_mask = mask | (1 << k)
                    add = float(c[k, item, j])
                    if k > 0:
                        add += float(penalties[k, item])
                    if not (mask & (1 << k)):
                        add += float(b[k, j])

                    val = base_cost + add
                    if val < new_dp.get(new_mask, INF):
                        new_dp[new_mask] = val
                        new_parent[new_mask] = (mask, k)
            dp = new_dp
            parents.append(new_parent)

        if not dp:
            return {item: 0 for item in item_list}

        best_mask = min(dp, key=dp.get)
        assign = {}
        for idx in range(m - 1, -1, -1):
            prev_mask, k = parents[idx][best_mask]
            assign[item_list[idx]] = int(k)
            best_mask = prev_mask
        return assign

    return _beam_search_assignment(
        item_list, j, S, c, b, penalties, K, I
    )


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape
    items = list(inst.order_types[q])

    preferred_rate, shadow_cap, _rate_horizon, _valid = _decode_artifact(
        artifact, K, I, T
    )
    penalties = _compute_penalties(preferred_rate, shadow_cap, S, t, T)

    allocation = _solve_order_assignment(
        items, j, S, inst.c, inst.b, penalties
    )

    return allocation