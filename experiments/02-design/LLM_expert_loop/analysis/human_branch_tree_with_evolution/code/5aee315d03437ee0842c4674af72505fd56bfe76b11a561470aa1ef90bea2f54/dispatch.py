# DISPATCH_STRATEGY: Decode the presolved target-rate artifact into an item-level
# scarcity penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i]/(preferred_rate[k,i]*max(1, rate_horizon-t)))
# Then make an order-level assignment with a beam search over facilities.
# The beam search charges variable costs plus the decoded penalty per item, and
# charges each facility/region box fee once per order when that facility is used.
# Candidate generation is improved by first selecting a global candidate facility
# list that is good for the whole order, then adding item-specific cheap facilities.
# Artifact penalties remain the primary signal preserving scarce future inventory.

import numpy as np


def _read_artifact(artifact, K, I, T):
    """Return preferred_rate, shadow_cap, rate_horizon from artifact, or safe fallbacks."""
    try:
        data = artifact_data(artifact, {}) if artifact is not None else {}
    except Exception:
        data = {}

    if not isinstance(data, dict):
        data = {}

    preferred = data.get("preferred_rate")
    shadow_cap = data.get("shadow_cap")
    rate_horizon = data.get("rate_horizon")

    try:
        preferred = np.asarray(preferred, dtype=np.float64)
    except Exception:
        preferred = np.zeros((K, I), dtype=np.float64)

    if preferred.shape != (K, I):
        preferred = np.zeros((K, I), dtype=np.float64)

    preferred = np.nan_to_num(preferred, nan=0.0, posinf=0.0, neginf=0.0)
    preferred = np.maximum(preferred, 0.0)

    if shadow_cap is None:
        shadow_cap = 0.0
    else:
        try:
            shadow_cap = float(shadow_cap)
        except Exception:
            shadow_cap = 0.0

    if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
        shadow_cap = 0.0

    if rate_horizon is None:
        rate_horizon = max(1, int(T) - 1)
    else:
        try:
            rate_horizon = int(rate_horizon)
        except Exception:
            rate_horizon = max(1, int(T) - 1)

    if rate_horizon <= 0:
        rate_horizon = max(1, int(T) - 1)

    return preferred, shadow_cap, rate_horizon


def _scarcity_penalty(k, item, S, preferred, shadow_cap, future):
    """Decode the artifact's preferred_rate into a nonnegative scarcity penalty."""
    if shadow_cap <= 0.0:
        return 0.0

    pref = preferred[k, item]
    if pref <= 0.0:
        return 0.0

    denom = pref * float(future)
    if denom <= 0.0:
        return 0.0

    stock = float(S[k, item])
    ratio = stock / denom
    return shadow_cap * max(0.0, 1.0 - ratio)


def _build_candidates(items, j, inst, S, preferred, shadow_cap, future, max_candidates=16):
    """Build candidate facilities with a global order-aware candidate set."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    K = S_arr.shape[0]
    per_item_count = 6

    if K <= 1:
        return [[(0, float(c[0, item, j]), float(b[0, j]))] for item in items]

    entries_by_item = {}
    global_score = {}
    item_top_adj = {}
    item_top_box = {}

    for item in items:
        feasible = []
        by_k = {}

        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            var = float(c[k, item, j])
            pen = _scarcity_penalty(k, item, S_arr, preferred, shadow_cap, future)
            adj_var = var + pen
            box = float(b[k, j])

            entry = (k, adj_var, box)
            feasible.append(entry)
            by_k[k] = entry
            global_score[k] = global_score.get(k, 0.0) + adj_var

        entries_by_item[item] = by_k
        item_top_adj[item] = sorted(feasible, key=lambda x: (x[1], x[0]))[:per_item_count]
        item_top_box[item] = sorted(feasible, key=lambda x: (x[1] + x[2], x[1], x[0]))[:per_item_count]

    # Global score is the sum of adjusted item costs for this order plus one box fee.
    for k in global_score:
        global_score[k] += float(b[k, j])

    scored = sorted(global_score.items(), key=lambda kv: (kv[1], kv[0]))
    global_candidates = [k for k, _ in scored[:max_candidates]]

    all_candidates = []

    for item in items:
        fallback = (0, float(c[0, item, j]), float(b[0, j]))
        cand = [fallback]
        seen = {0}
        by_k = entries_by_item[item]

        for k in global_candidates:
            if k in by_k and k not in seen:
                cand.append(by_k[k])
                seen.add(k)

        for entry in item_top_adj[item] + item_top_box[item]:
            k = entry[0]
            if k in by_k and k not in seen:
                cand.append(by_k[k])
                seen.add(k)

        all_candidates.append(cand)

    return all_candidates


def _prune_states(new_states, beam_width):
    """Keep the best state for each used-facility set, then top beam_width by cost."""
    best_by_used = {}

    for used, cost, assigns in new_states:
        prev = best_by_used.get(used)
        if prev is None or cost < prev[1]:
            best_by_used[used] = (used, cost, assigns)

    if len(best_by_used) <= beam_width:
        return list(best_by_used.values())

    return sorted(best_by_used.values(), key=lambda x: x[1])[:beam_width]


def _beam_search(items, candidates, beam_width=160):
    """Approximate order-level assignment with explicit per-order facility box fees."""
    states = [(frozenset(), 0.0, ())]

    for item_candidates in candidates:
        new_states = []

        for used, cost, assigns in states:
            for k, adj_var, box in item_candidates:
                new_used = used | {k}
                add_box = box if k not in used else 0.0
                new_states.append((new_used, cost + adj_var + add_box, assigns + (k,)))

        states = _prune_states(new_states, beam_width)

    if not states:
        return {}

    best = min(states, key=lambda x: x[1])
    return dict(zip(items, best[2]))


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])

    if not items:
        return {}

    K, I = S.shape
    preferred, shadow_cap, rate_horizon = _read_artifact(artifact, K, I, T)

    # Match the fixed presolve convention: rate_horizon = T-1, so future = T-t-1.
    # max(1, ...) keeps the denominator safe when t == T-1.
    future = max(1, int(rate_horizon) - int(t))

    candidates = _build_candidates(
        items, j, inst, S, preferred, shadow_cap, future, max_candidates=16
    )

    return _beam_search(items, candidates, beam_width=160)