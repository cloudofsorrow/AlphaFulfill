# DISPATCH_STRATEGY:
# The artifact provides preferred per-period real inventory rates (preferred_rate)
# and a shadow_cap scalar.  For each real facility/item pair, we convert those
# rates into a scarcity penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future_periods))
# where future_periods are the periods after the current allocation:
#   future_periods = max(0, min(rate_horizon, T - 1) - t).
# This avoids penalizing inventory on the final period and respects the
# artifact's rate_horizon.  The penalty is added to item variable costs and the
# resulting order-level assignment is optimized with exact enumeration when
# small, otherwise with greedy construction plus local search.  Box fees are
# charged exactly once per facility used by the order.
import numpy as np
from itertools import product


def _safe_decode_artifact(artifact, K, I, T):
    """Decode and validate artifact. Return (preferred_rate, shadow_cap, rate_horizon)."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64), 0.0, max(1, T)

    try:
        pref_raw = data.get("preferred_rate")
        if pref_raw is None:
            pref = np.zeros((K, I), dtype=np.float64)
        else:
            pref = np.array(pref_raw, dtype=np.float64)
            if pref.shape != (K, I):
                pref = np.zeros((K, I), dtype=np.float64)
        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        cap_raw = data.get("shadow_cap", 0.0)
        cap = float(cap_raw) if cap_raw is not None else 0.0
        if not np.isfinite(cap) or cap < 0.0:
            cap = 0.0

        rate_h_raw = data.get("rate_horizon", max(1, T))
        rate_h = int(rate_h_raw) if rate_h_raw is not None else max(1, T)
        if rate_h < 1 or not np.isfinite(float(rate_h)):
            rate_h = max(1, T)

        return pref, cap, rate_h
    except Exception:
        return np.zeros((K, I), dtype=np.float64), 0.0, max(1, T)


def _compute_scarcity_penalties(pref, cap, S, t, T, rate_horizon):
    """Convert preferred rates into current scarcity penalties for real facilities."""
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    if cap <= 0.0:
        return penalties

    future_periods = max(0, min(rate_horizon, T - 1) - t)
    if future_periods <= 0:
        return penalties

    denom = pref * float(future_periods)
    mask = denom > 1e-12
    ratios = np.zeros_like(denom)
    ratios[mask] = S[mask] / denom[mask]

    penalties = cap * np.maximum(0.0, 1.0 - ratios)
    penalties = np.clip(penalties, 0.0, cap)
    penalties[0, :] = 0.0
    return penalties


def _compute_adjusted_costs(inst, j, S, penalties):
    """Variable item costs plus scarcity penalties; real facilities without stock are infeasible."""
    S = np.asarray(S, dtype=np.float64)
    K, I = S.shape
    c_j = np.asarray(inst.c[:, :, j], dtype=np.float64)

    ac = np.full((K, I), np.inf, dtype=np.float64)
    fallback = np.nan_to_num(c_j[0, :], nan=1e12, posinf=1e12, neginf=1e12)
    ac[0, :] = fallback

    for k in range(1, K):
        for i in range(I):
            if S[k, i] > 0:
                val = c_j[k, i] + penalties[k, i]
                if np.isfinite(val):
                    ac[k, i] = val
    return ac


def _assignment_cost(assign, items, ac, box):
    """Exact cost of a complete assignment, including per-used-facility box fees."""
    used = set()
    total = 0.0
    for it in items:
        k = int(assign[it])
        total += float(ac[k, it])
        used.add(k)
    for k in used:
        k = int(k)
        total += float(box[k])
    return total


def _solve_order_assignment(items, ac, box):
    """Order-level assignment: exact for small choices, otherwise greedy + local search."""
    K, _ = ac.shape
    m = len(items)
    if m == 0:
        return {}

    # Build feasible choices per item and use exact enumeration when bounded.
    choices = []
    total_choices = 1
    exact_ok = True
    for it in items:
        ch = [int(k) for k in range(K) if np.isfinite(ac[k, it])]
        if not ch:
            ch = [0]
        choices.append(ch)
        total_choices *= len(ch)
        if total_choices > 200000:
            exact_ok = False
            break

    if exact_ok:
        best_cost = float("inf")
        best_combo = None
        for combo in product(*choices):
            used = set()
            cost = 0.0
            for it, k in zip(items, combo):
                cost += float(ac[k, it])
                used.add(int(k))
            for k in used:
                cost += float(box[int(k)])
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_combo = combo
        if best_combo is not None:
            return {int(it): int(best_combo[i]) for i, it in enumerate(items)}

    # Greedy construction.
    assign = {}
    used = set()
    for it in items:
        best_k = None
        best_incr = float("inf")
        for k in range(K):
            if not np.isfinite(ac[k, it]):
                continue
            incr = float(ac[k, it]) + (float(box[k]) if k not in used else 0.0)
            if incr < best_incr - 1e-12 or (
                abs(incr - best_incr) <= 1e-12 and best_k is not None and k > 0 and best_k == 0
            ):
                best_k = k
                best_incr = incr
        if best_k is None:
            best_k = 0
        assign[int(it)] = int(best_k)
        used.add(int(best_k))

    current_cost = _assignment_cost(assign, items, ac, box)

    # Local search: single-item moves and whole-facility merges.
    improved = True
    passes = 0
    while improved and passes < 8:
        improved = False
        passes += 1

        # Single-item moves.
        for it in items:
            old = assign[it]
            for k in range(K):
                if k == old or not np.isfinite(ac[k, it]):
                    continue
                new_assign = assign.copy()
                new_assign[it] = int(k)
                new_cost = _assignment_cost(new_assign, items, ac, box)
                if new_cost < current_cost - 1e-12:
                    assign = new_assign
                    current_cost = new_cost
                    improved = True

        # Merge all items from one facility into another.
        used_facs = set(assign.values())
        for old_k in list(used_facs):
            for new_k in range(K):
                if old_k == new_k:
                    continue
                feasible = True
                for it in items:
                    if assign[it] == old_k and not np.isfinite(ac[new_k, it]):
                        feasible = False
                        break
                if not feasible:
                    continue
                new_assign = assign.copy()
                for it in items:
                    if new_assign[it] == old_k:
                        new_assign[it] = int(new_k)
                new_cost = _assignment_cost(new_assign, items, ac, box)
                if new_cost < current_cost - 1e-12:
                    assign = new_assign
                    current_cost = new_cost
                    improved = True

    return {int(it): int(assign[it]) for it in items}


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for order type q in region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = np.asarray(S).shape
    pref, cap, rate_horizon = _safe_decode_artifact(artifact, K, I, T)
    penalties = _compute_scarcity_penalties(pref, cap, S, t, T, rate_horizon)
    ac = _compute_adjusted_costs(inst, j, S, penalties)
    box = np.asarray(inst.b[:, j], dtype=np.float64)

    allocation = _solve_order_assignment(items, ac, box)

    # Guarantee complete and valid allocation.
    for it in items:
        if it not in allocation:
            allocation[int(it)] = 0
        else:
            k = int(allocation[it])
            if k < 0 or k >= K:
                allocation[int(it)] = 0
    return allocation