# DISPATCH_STRATEGY: For each arriving order, decode the presolved target-rate
# artifact into an item-level scarcity penalty:
#   penalty = shadow_cap * max(0, 1 - S[k,i]/(preferred_rate[k,i]*max(1, rate_horizon-t)))
# Then make an order-level assignment with a small beam search over facilities.
# The beam search charges variable costs plus the decoded penalty per item, and
# charges each facility/region box fee once per order when that facility is used.
# Artifact penalties are the primary signal preserving scarce future inventory.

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
    """Build a small candidate facility list for each item using artifact penalties."""
    c = inst.c
    b = inst.b
    K = S.shape[0]

    all_candidates = []

    for item in items:
        # Facility 0 is always feasible.
        item_candidates = [(0, float(c[0, item, j]), float(b[0, j]))]

        feasible_real = []
        for k in range(1, K):
            if S[k, item] <= 0:
                continue

            var = float(c[k, item, j])
            pen = _scarcity_penalty(k, item, S, preferred, shadow_cap, future)
            adj_var = var + pen
            box = float(b[k, j])
            feasible_real.append((k, adj_var, var, box))

        if len(feasible_real) <= max_candidates:
            selected = feasible_real
        else:
            # Keep facilities that are cheap per item and facilities that may be
            # worth opening after considering their per-order box fee.
            by_adj = sorted(feasible_real, key=lambda x: (x[1], x[0]))[:max_candidates]
            by_total = sorted(feasible_real, key=lambda x: (x[1] + x[3], x[0]))[:max_candidates]

            union = {}
            for entry in by_adj + by_total:
                union[entry[0]] = entry

            selected = list(union.values())
            if len(selected) > max_candidates:
                selected = sorted(selected, key=lambda x: (x[1] + x[3], x[1], x[0]))[:max_candidates]

        for k, adj_var, _var, box in selected:
            item_candidates.append((k, adj_var, box))

        item_candidates.sort(key=lambda x: (x[1], x[0]))
        all_candidates.append(item_candidates)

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


def _beam_search(items, candidates, beam_width=128):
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
    future = max(1, int(rate_horizon) - int(t))

    candidates = _build_candidates(items, j, inst, S, preferred, shadow_cap, future)
    return _beam_search(items, candidates)