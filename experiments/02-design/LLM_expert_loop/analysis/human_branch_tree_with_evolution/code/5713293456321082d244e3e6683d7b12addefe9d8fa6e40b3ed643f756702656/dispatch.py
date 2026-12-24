# DISPATCH_STRATEGY:
# The artifact stores capacity-aware expected per-period target rates for real
# facility-item pairs.  We decode a scarcity penalty from preferred_rate and
# shadow_cap: if current stock is below the remaining expected target usage, a
# real facility-item pair is penalized.  The order-level decision minimizes
# (current variable cost + decoded scarcity penalty + exact per-order box fee)
# using a bounded beam search over facility subsets plus a local-search polish.
# The artifact is the primary signal through the decoded penalties.  If it is
# missing or corrupt, penalties are zero and the same bounded box-fee-aware
# order-level assignment heuristic is used (myopic).

import numpy as np


def _load_artifact(artifact, K, I):
    """Return (preferred_rate, shadow_cap). Zero/empty if artifact is bad."""
    zero = np.zeros((K, I), dtype=np.float64)
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zero, 0.0

    if not isinstance(data, dict):
        return zero, 0.0

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return zero, 0.0

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        return pref, shadow_cap
    except Exception:
        return zero, 0.0


def _decode_penalties(S, pref, shadow_cap, t, T):
    """Decode preferred_rate into unit scarcity penalties for real facilities."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0, int(T) - int(t) - 1)
    if future_periods <= 0 or shadow_cap <= 0.0:
        return penalties

    target = pref * float(future_periods)
    denom = np.maximum(target, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        shortage = np.maximum(0.0, 1.0 - S / denom)

    shortage = np.nan_to_num(shortage, nan=0.0, posinf=0.0, neginf=0.0)
    penalties = shadow_cap * shortage
    penalties[0, :] = 0.0
    penalties = np.clip(penalties, 0.0, shadow_cap)
    return penalties


def _build_candidates(S, items, j, c, b, penalties, K):
    """Build per-item facility candidate lists and a small local bit-map."""
    if K <= 15:
        candidates = {}
        for item in items:
            cand = [0]
            for k in range(1, K):
                if S[k, item] > 0.5:
                    cand.append(k)
            candidates[item] = cand
    else:
        top_per_item = 8
        max_global = 40

        item_tops = []
        union_counter = {}

        for item in items:
            scored = []
            for k in range(1, K):
                if S[k, item] > 0.5:
                    score = float(c[k, item, j]) + float(penalties[k, item]) + float(b[k, j])
                    scored.append((score, k))
            scored.sort(key=lambda x: (x[0], x[1]))
            top = [k for _, k in scored[:top_per_item]]
            item_tops.append(top)
            for k in top:
                union_counter[k] = union_counter.get(k, 0) + 1

        # Facilities that are useful for several items get priority in the
        # shared candidate set for box-fee sharing.
        sorted_union = sorted(union_counter.keys(), key=lambda k: (-union_counter[k], k))
        global_set = set(sorted_union[:max_global])

        candidates = {}
        for item, top in zip(items, item_tops):
            cand_set = {0}
            for k in top:
                cand_set.add(k)
            for k in global_set:
                if S[k, item] > 0.5:
                    cand_set.add(k)
            candidates[item] = list(cand_set)

    fac_to_bit = {0: 0}
    next_bit = 1
    for item in items:
        for k in candidates[item]:
            if k not in fac_to_bit:
                fac_to_bit[k] = next_bit
                next_bit += 1

    return candidates, fac_to_bit


def _beam_search_assign(items, j, S, c, b, penalties, candidates, fac_to_bit, K, beam_width):
    """Beam search over used-facility masks. Exact for small candidate sets."""
    ordered = sorted(items, key=lambda it: (len(candidates[it]), it))

    states = {0: (0.0, ())}  # mask -> (cost, assignment_tuple)

    for item in ordered:
        new_states = {}
        cands = candidates[item]

        for mask, (cost, assign) in states.items():
            for k in cands:
                if k > 0 and S[k, item] < 0.5:
                    continue

                bit = fac_to_bit[k]
                inc = float(c[k, item, j])
                if k > 0:
                    inc += float(penalties[k, item])

                if not (mask & (1 << bit)):
                    inc += float(b[k, j])

                new_mask = mask | (1 << bit)
                new_cost = cost + inc
                old = new_states.get(new_mask)

                if old is None or new_cost < old[0] - 1e-12:
                    new_states[new_mask] = (new_cost, assign + (k,))

        if len(new_states) > beam_width:
            top = sorted(new_states.items(), key=lambda kv: (kv[1][0], kv[0]))[:beam_width]
            states = dict(top)
        else:
            states = new_states

    best_mask = min(states, key=lambda m: states[m][0])
    assignment = {}
    for item, k in zip(ordered, states[best_mask][1]):
        assignment[item] = k
    return assignment


def _local_search(assign, items, j, S, c, b, penalties, candidates, K):
    """Order-level improvement moves: single moves, swaps, and facility merges."""
    def total_cost(a):
        used = set(a.values())
        total = sum(float(b[k, j]) for k in used)
        for it, k in a.items():
            total += float(c[k, it, j])
            if k > 0:
                total += float(penalties[k, it])
        return total

    current = {it: assign[it] for it in items}
    cur_cost = total_cost(current)

    for _pass in range(8):
        improved = False

        # Single-item moves.
        for it in items:
            old_k = current[it]
            for k in candidates[it]:
                if k == old_k:
                    continue
                if k > 0 and S[k, it] < 0.5:
                    continue

                new_assign = current.copy()
                new_assign[it] = k
                new_cost = total_cost(new_assign)

                if new_cost < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = new_cost
                    improved = True

        if improved:
            continue

        # Pairwise swaps.
        n = len(items)
        for idx in range(n):
            for jdx in range(idx + 1, n):
                it1, it2 = items[idx], items[jdx]
                k1, k2 = current[it1], current[it2]

                if k1 == k2:
                    continue
                if k1 not in candidates[it2] or k2 not in candidates[it1]:
                    continue
                if k1 > 0 and S[k1, it2] < 0.5:
                    continue
                if k2 > 0 and S[k2, it1] < 0.5:
                    continue

                new_assign = current.copy()
                new_assign[it1] = k2
                new_assign[it2] = k1
                new_cost = total_cost(new_assign)

                if new_cost < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = new_cost
                    improved = True

        if improved:
            continue

        # Merge all items currently at one facility into another feasible facility.
        used_facs = list(set(current.values()))
        for old_k in used_facs:
            old_items = [it for it, k in current.items() if k == old_k]
            if not old_items:
                continue

            for new_k in candidates[old_items[0]]:
                if new_k == old_k:
                    continue

                feasible = True
                for it in old_items:
                    if new_k not in candidates[it]:
                        feasible = False
                        break
                    if new_k > 0 and S[new_k, it] < 0.5:
                        feasible = False
                        break

                if not feasible:
                    continue

                new_assign = current.copy()
                for it in old_items:
                    new_assign[it] = new_k

                new_cost = total_cost(new_assign)
                if new_cost < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = new_cost
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return current


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    pref, shadow_cap = _load_artifact(artifact, K, I)
    penalties = _decode_penalties(S_arr, pref, shadow_cap, t, T)

    candidates, fac_to_bit = _build_candidates(S_arr, items, j, c, b, penalties, K)

    F = len(fac_to_bit)
    if F <= 12:
        beam_width = 100000
    elif F <= 20:
        beam_width = 6000
    else:
        beam_width = 1500

    # Beam search is exact for small F because every used-facility mask is kept.
    assign = _beam_search_assign(
        items, j, S_arr, c, b, penalties, candidates, fac_to_bit, K, beam_width
    )

    assign = _local_search(assign, items, j, S_arr, c, b, penalties, candidates, K)

    return assign