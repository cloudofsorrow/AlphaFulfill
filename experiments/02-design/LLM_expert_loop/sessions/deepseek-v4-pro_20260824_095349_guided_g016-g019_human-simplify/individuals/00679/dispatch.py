# DISPATCH_STRATEGY: Order-level bounded beam search guided by the fluid-target-rate artifact.
# For each candidate real facility k, the item adjusted cost is c[k,i,j] plus the artifact
# scarcity penalty shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(1, rate_horizon - t))).
# Fallback adjusted cost is c[0,i,j]. The beam extends partial assignments item-by-item,
# adding the exact per-order box fee b[k,j] whenever a facility is newly used, and keeps
# the top states by total adjusted cost. This uses the artifact as the primary signal and
# accounts for per-order box fees exactly.

import heapq

import numpy as np

MAX_CANDIDATES_PER_ITEM = 12
BEAM_WIDTH = 14


def _default_shadow_cap(inst):
    """Fallback cap used only when artifact data is missing/corrupted."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]
    if K <= 1 or c.shape[1] == 0:
        return max(float(np.max(b)) if b.size else 0.0, 1e-6)

    c0 = c[0:1, :, :]
    cr = c[1:, :, :]
    b0 = b[0, :]
    saving = c0 - cr + b0[None, None, :]
    return max(float(np.max(saving)), 1e-6)


def _load_artifact(artifact, inst):
    """Read and validate the presolve artifact.

    The artifact is the primary decision input in normal operation.
    """
    data = artifact_data(artifact, default=None)

    K, I = inst.S.shape
    T_int = max(1, int(inst.T))

    preferred = np.zeros((K, I), dtype=np.float64)
    shadow_cap = _default_shadow_cap(inst)
    rate_horizon = max(1, T_int - 1)

    if isinstance(data, dict):
        raw_pref = data.get("preferred_rate")
        raw_cap = data.get("shadow_cap")
        raw_horizon = data.get("rate_horizon")

        if isinstance(raw_pref, np.ndarray) and raw_pref.shape == (K, I):
            preferred = raw_pref.astype(np.float64, copy=False)

        if isinstance(raw_cap, (int, float, np.integer, np.floating)):
            cap_float = float(raw_cap)
            if np.isfinite(cap_float) and cap_float > 0:
                shadow_cap = cap_float

        if isinstance(raw_horizon, (int, float, np.integer, np.floating)):
            rate_horizon = max(1, int(raw_horizon))
            # Keep the same horizon convention as the fixed presolve: T-1.
            rate_horizon = min(rate_horizon, max(1, T_int - 1))

    return preferred, shadow_cap, rate_horizon


def _scarcity_penalty(k, item, S, preferred, shadow_cap, future):
    """Artifact-derived opportunity penalty for using one real inventory unit."""
    if k == 0:
        return 0.0

    stock = float(S[k, item])
    if stock <= 0.0:
        return 1e30

    rate = float(preferred[k, item])
    if rate <= 0.0:
        return 0.0

    target = rate * future
    if target <= 0.0:
        return 0.0

    ratio = stock / target
    if ratio >= 1.0:
        return 0.0

    return shadow_cap * (1.0 - ratio)


def _build_candidates(items, j, inst, S, preferred, shadow_cap, future):
    """Build bounded candidate facility lists per item using adjusted costs."""
    c = np.asarray(inst.c, dtype=np.float64)
    K = c.shape[0]
    candidates = []

    for item in items:
        fallback_adj = float(c[0, item, j])
        cand = [(0, fallback_adj)]

        real_candidates = []
        for k in range(1, K):
            if float(S[k, item]) <= 0.0:
                continue

            penalty = _scarcity_penalty(k, item, S, preferred, shadow_cap, future)
            if penalty >= 1e30 or not np.isfinite(penalty):
                continue

            adj = float(c[k, item, j]) + penalty
            if np.isfinite(adj):
                real_candidates.append((adj, k))

        top_real = heapq.nsmallest(MAX_CANDIDATES_PER_ITEM - 1, real_candidates)
        for adj, k in top_real:
            cand.append((k, adj))

        candidates.append(cand)

    return candidates


def _beam_search(items, j, inst, S, preferred, shadow_cap, future):
    """Bounded beam search over facility assignments for the current order."""
    b = np.asarray(inst.b, dtype=np.float64)
    candidates = _build_candidates(items, j, inst, S, preferred, shadow_cap, future)

    # states: used_facilities -> (total_adjusted_cost, assignment)
    states = {frozenset(): (0.0, {})}

    for item, cand_list in zip(items, candidates):
        new_states = {}

        for used, (cost_so_far, assignment) in states.items():
            for k, adj in cand_list:
                opening_box = float(b[k, j]) if k not in used else 0.0
                new_cost = cost_so_far + adj + opening_box
                new_used = used | {k}

                previous = new_states.get(new_used)
                if previous is None or new_cost < previous[0]:
                    new_assignment = assignment.copy()
                    new_assignment[item] = k
                    new_states[new_used] = (new_cost, new_assignment)

        if len(new_states) > BEAM_WIDTH:
            best_states = sorted(new_states.items(), key=lambda kv: kv[1][0])[:BEAM_WIDTH]
            new_states = dict(best_states)

        states = new_states

    best_state = min(states.items(), key=lambda kv: kv[1][0])[1]
    return best_state[1]


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    preferred, shadow_cap, rate_horizon = _load_artifact(artifact, inst)
    future = max(1.0, float(rate_horizon) - float(t))

    allocation = _beam_search(items, j, inst, S, preferred, shadow_cap, future)

    # Safety: never return an incomplete allocation.
    for item in items:
        if item not in allocation:
            allocation[item] = 0

    return allocation