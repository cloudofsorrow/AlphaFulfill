# DISPATCH_STRATEGY:
# Decode the artifact's preferred_rate into a per-unit scarcity penalty for real
# facility-item pairs:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
#   future = max(1, rate_horizon - t)
# Then choose an order-level allocation minimizing immediate variable cost +
# per-order box cost + scarcity penalty. Exact enumeration is used when the
# number of assignment patterns is small; otherwise a bounded multi-start local
# search is used. The artifact is the primary signal through preferred_rate,
# shadow_cap, and rate_horizon, even though immediate c/b costs still matter.

import numpy as np

_EXACT_MAX_STATES = 20000


def _load_artifact_data(artifact, inst, S, T_horizon):
    """Return cleaned artifact data, or a zero-rate fallback if invalid."""
    K, I = S.shape
    fallback = {
        "preferred_rate": np.zeros((K, I), dtype=np.float64),
        "shadow_cap": 0.0,
        "rate_horizon": max(1, int(T_horizon)),
    }

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return fallback

    raw_rate = data.get("preferred_rate")
    if raw_rate is None:
        return fallback

    try:
        pref_art = np.asarray(raw_rate, dtype=np.float64)
    except (TypeError, ValueError):
        return fallback

    if pref_art.ndim != 2 or pref_art.shape[0] < 1 or pref_art.shape[1] < 1:
        return fallback

    item_ids = data.get("item_ids")
    facility_ids = data.get("facility_ids")

    if item_ids is None or facility_ids is None:
        if pref_art.shape == (K, I):
            pref = pref_art
        else:
            return fallback
    else:
        try:
            item_ids = np.asarray(item_ids).astype(np.int64).ravel()
            facility_ids = np.asarray(facility_ids).astype(np.int64).ravel()
        except (TypeError, ValueError):
            if pref_art.shape == (K, I):
                pref = pref_art
            else:
                return fallback
        else:
            if len(item_ids) != pref_art.shape[1] or len(facility_ids) != pref_art.shape[0]:
                if pref_art.shape == (K, I):
                    pref = pref_art
                else:
                    return fallback
            else:
                if pref_art.shape == (K, I) and np.array_equal(
                    item_ids, np.arange(I)
                ) and np.array_equal(facility_ids, np.arange(K)):
                    pref = pref_art
                else:
                    pref = np.zeros((K, I), dtype=np.float64)
                    for row_idx, fid in enumerate(facility_ids):
                        if 0 <= fid < K:
                            for col_idx, iid in enumerate(item_ids):
                                if 0 <= iid < I:
                                    pref[fid, iid] = pref_art[row_idx, col_idx]

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)
    if pref.shape != (K, I):
        return fallback
    pref[0, :] = 0.0

    shadow_cap = data.get("shadow_cap", 0.0)
    try:
        shadow_cap = float(shadow_cap)
    except (TypeError, ValueError):
        shadow_cap = 0.0
    if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
        shadow_cap = 0.0

    rate_horizon = data.get("rate_horizon", max(1, int(T_horizon)))
    try:
        rate_horizon = int(rate_horizon)
    except (TypeError, ValueError):
        rate_horizon = max(1, int(T_horizon))
    if rate_horizon <= 0:
        rate_horizon = max(1, int(T_horizon))

    return {
        "preferred_rate": pref,
        "shadow_cap": shadow_cap,
        "rate_horizon": rate_horizon,
    }


def _compute_scarcity_penalty(pref, shadow_cap, rate_horizon, t, S, K, I):
    """Return additive per-unit scarcity penalty for real inventory."""
    penalty = np.zeros((K, I), dtype=np.float64)
    if shadow_cap <= 0.0:
        return penalty

    future = max(1, int(rate_horizon) - int(t))
    target = pref * float(future)
    pos = target > 0.0

    ratio = np.zeros_like(pref)
    np.divide(S, target, out=ratio, where=pos)

    shortage = np.maximum(0.0, 1.0 - ratio)
    penalty = shadow_cap * shortage
    penalty[~pos] = 0.0
    penalty[0, :] = 0.0

    return np.clip(penalty, 0.0, shadow_cap)


def _build_allowed_lists(items, S, c, b, penalty, j, K):
    """Build allowed facility options for each current order item.

    Facility 0 is always allowed. Real facility k is allowed for item i only
    when S[k, i] > 0. Options are sorted by a rough immediate cost.
    """
    allowed = []
    for i in items:
        opts = [0]
        for k in range(1, K):
            if S[k, i] > 0:
                opts.append(k)
        opts.sort(
            key=lambda k: float(c[k, i, j]) + float(penalty[k, i]) + float(b[k, j])
        )
        allowed.append(opts)
    return allowed


def _exact_order_assignment(items, allowed, c, b, penalty, j, K):
    """Exact branch-and-bound assignment for small pattern counts."""
    best_alloc = None
    best_cost = float("inf")
    used = [False] * K
    current = {}

    def rec(pos, cost):
        nonlocal best_alloc, best_cost
        if cost >= best_cost:
            return
        if pos == len(items):
            best_alloc = current.copy()
            best_cost = cost
            return

        item = items[pos]
        for k in allowed[pos]:
            delta = float(c[k, item, j]) + float(penalty[k, item])
            was_used = used[k]
            if not was_used:
                delta += float(b[k, j])

            used[k] = True
            current[item] = int(k)
            rec(pos + 1, cost + delta)
            used[k] = was_used

    rec(0, 0.0)
    return best_alloc


def _local_search_assignment(items, allowed, c, b, penalty, j, K):
    """Multi-start coordinate descent for larger order decision problems."""
    def total_cost(alloc):
        used = set()
        cost = 0.0
        for i in items:
            k = alloc[i]
            cost += float(c[k, i, j]) + float(penalty[k, i])
            used.add(k)
        for k in used:
            cost += float(b[k, j])
        return cost

    starts = []

    # All items from fallback.
    starts.append({i: 0 for i in items})

    # Each item independently chooses its best real facility (or fallback).
    per_item = {}
    for i in items:
        best_k = 0
        best_val = float(c[0, i, j]) + float(b[0, j]) + float(penalty[0, i])
        for k in allowed[i][1:]:
            val = float(c[k, i, j]) + float(b[k, j]) + float(penalty[k, i])
            if val < best_val - 1e-12:
                best_val = val
                best_k = k
        per_item[i] = best_k
    starts.append(per_item)

    # Try assigning the whole order to a single real facility when possible.
    for k in range(1, K):
        if all(k in allowed[i] for i in items):
            starts.append({i: k for i in items})

    best_alloc = None
    best_cost = float("inf")
    max_passes = max(6, len(items) * 2)

    for alloc0 in starts:
        alloc = alloc0.copy()
        improved = True
        passes = 0

        while improved and passes < max_passes:
            improved = False
            passes += 1

            for i in items:
                current_k = alloc[i]
                current_cost = total_cost(alloc)
                best_move_k = current_k
                best_move_cost = current_cost

                for k in allowed[i]:
                    if k == current_k:
                        continue
                    trial = alloc.copy()
                    trial[i] = k
                    trial_cost = total_cost(trial)
                    if trial_cost < best_move_cost - 1e-12:
                        best_move_k = k
                        best_move_cost = trial_cost

                if best_move_k != current_k:
                    alloc[i] = best_move_k
                    improved = True

        final_alloc = alloc.copy()
        final_cost = total_cost(final_alloc)
        if final_cost < best_cost - 1e-12:
            best_cost = final_cost
            best_alloc = final_alloc

    return best_alloc if best_alloc is not None else {i: 0 for i in items}


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape
    c = inst.c
    b = inst.b

    art = _load_artifact_data(artifact, inst, S, T)
    penalty = _compute_scarcity_penalty(
        art["preferred_rate"],
        art["shadow_cap"],
        art["rate_horizon"],
        t,
        S,
        K,
        I,
    )

    allowed = _build_allowed_lists(items, S, c, b, penalty, j, K)

    total_patterns = 1
    exact_ok = True
    for opts in allowed:
        total_patterns *= len(opts)
        if total_patterns > _EXACT_MAX_STATES:
            exact_ok = False
            break

    if exact_ok:
        exact_alloc = _exact_order_assignment(items, allowed, c, b, penalty, j, K)
        if exact_alloc is not None:
            return exact_alloc

    return _local_search_assignment(items, allowed, c, b, penalty, j, K)