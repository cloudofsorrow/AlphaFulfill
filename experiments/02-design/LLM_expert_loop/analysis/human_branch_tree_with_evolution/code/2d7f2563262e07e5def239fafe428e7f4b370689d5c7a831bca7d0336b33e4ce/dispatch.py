# DISPATCH_STRATEGY:
# Decode the artifact's preferred_rate into a per-unit scarcity penalty for real
# facility-item pairs:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
#   future = max(1, rate_horizon - t)
# using the stored rate_horizon directly, so the horizon convention matches presolve.
#
# Then choose an order-level allocation minimizing immediate variable cost +
# per-order box cost + scarcity penalty. Small assignment-pattern counts are
# solved exactly with a branch-and-bound search that uses a greedy upper bound
# and a suffix lower bound. Larger pattern counts use a randomized multi-start
# local search. The artifact's preferred_rate/shadow_cap/rate_horizon are the
# primary control for inventory scarcity; immediate c/b costs still capture
# current order economics.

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
            item_ids_arr = np.asarray(item_ids).astype(np.int64).ravel()
            facility_ids_arr = np.asarray(facility_ids).astype(np.int64).ravel()
        except (TypeError, ValueError):
            if pref_art.shape == (K, I):
                pref = pref_art
            else:
                return fallback
        else:
            if len(item_ids_arr) != pref_art.shape[1] or len(facility_ids_arr) != pref_art.shape[0]:
                if pref_art.shape == (K, I):
                    pref = pref_art
                else:
                    return fallback
            else:
                if pref_art.shape == (K, I) and np.array_equal(
                    item_ids_arr, np.arange(I)
                ) and np.array_equal(facility_ids_arr, np.arange(K)):
                    pref = pref_art
                else:
                    pref = np.zeros((K, I), dtype=np.float64)
                    for row_idx, fid in enumerate(facility_ids_arr):
                        if 0 <= fid < K:
                            for col_idx, iid in enumerate(item_ids_arr):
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
    """Build allowed facility options for each current order item."""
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
    """Exact branch-and-bound assignment for small pattern counts.

    Uses a greedy feasible assignment as an initial upper bound and a
    suffix lower bound that ignores nonnegative box fees.
    """
    best_alloc = None
    best_cost = float("inf")
    used = [False] * K
    current = {}
    m = len(items)

    # Initial feasible upper bound: greedy sequential assignment.
    greedy_alloc = {}
    greedy_used = set()
    greedy_cost = 0.0
    for pos, item in enumerate(items):
        best_k = 0
        best_delta = float("inf")
        for k in allowed[pos]:
            delta = float(c[k, item, j]) + float(penalty[k, item])
            if k not in greedy_used:
                delta += float(b[k, j])
            if delta < best_delta - 1e-12:
                best_delta = delta
                best_k = k
        greedy_alloc[item] = int(best_k)
        greedy_used.add(best_k)
        greedy_cost += best_delta

    best_alloc = greedy_alloc
    best_cost = greedy_cost

    # Suffix lower bound: sum of cheapest item-variable costs, ignoring box fees.
    min_suffix = [0.0] * (m + 1)
    for pos in range(m - 1, -1, -1):
        item = items[pos]
        min_c = min(
            float(c[k, item, j]) + float(penalty[k, item])
            for k in allowed[pos]
        )
        min_suffix[pos] = min_suffix[pos + 1] + min_c

    def rec(pos, cost):
        nonlocal best_alloc, best_cost
        if cost + min_suffix[pos] >= best_cost:
            return
        if pos == m:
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


def _local_search_assignment(items, allowed, c, b, penalty, j, K, rng):
    """Randomized multi-start coordinate descent for larger order decisions."""
    item_index = {item: idx for idx, item in enumerate(items)}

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

    # Greedy sequential starts in both item orders.
    for order in (list(items), list(reversed(items))):
        alloc = {}
        used = set()
        for i in order:
            idx = item_index[i]
            best_k = 0
            best_delta = float("inf")
            for k in allowed[idx]:
                delta = float(c[k, i, j]) + float(penalty[k, i])
                if k not in used:
                    delta += float(b[k, j])
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_k = k
            alloc[i] = best_k
            used.add(best_k)
        starts.append(alloc)

    # Single-facility starts when feasible.
    for k in range(1, K):
        if all(k in allowed[item_index[i]] for i in items):
            starts.append({i: k for i in items})

    # Randomized greedy starts.
    if rng is not None:
        n_random = min(3, max(1, len(items) // 2))
        for _ in range(n_random):
            order = list(items)
            rng.shuffle(order)
            alloc = {}
            used = set()
            for i in order:
                idx = item_index[i]
                best_k = 0
                best_delta = float("inf")
                for k in allowed[idx]:
                    delta = float(c[k, i, j]) + float(penalty[k, i])
                    if k not in used:
                        delta += float(b[k, j])
                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_k = k
                alloc[i] = best_k
                used.add(best_k)
            starts.append(alloc)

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

                for k in allowed[item_index[i]]:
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

    return _local_search_assignment(items, allowed, c, b, penalty, j, K, rng)