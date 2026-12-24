# DISPATCH_STRATEGY:
# Decode Artifact preferred_rate into future scarcity penalties for real inventory.
# penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * max(0, T-t-1))).
# This penalty is added to the current c[k,i,j] for real facilities.  Then solve the
# current order-level fixed-charge assignment problem: item-to-facility variable costs
# plus the per-order box fee b[k,j] for every facility actually used.  Candidate sets
# are kept small; exact subset search for small candidate sets, otherwise multi-start
# local search with add/remove/swap.  Corrupted artifacts degrade gracefully to zero
# penalties, but valid artifacts are the primary signal.
import numpy as np


def _decode_artifact(artifact, K, I):
    """Return (pref, cap) if artifact is a usable dict-like object, else None."""
    if artifact is None:
        return None
    try:
        data = artifact_data(artifact, None)
    except Exception:
        return None

    if data is None and isinstance(artifact, dict):
        data = artifact.get("data", artifact)

    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        cap = float(data.get("shadow_cap", 0.0))
    except Exception:
        cap = 0.0

    try:
        pref_arr = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref_arr.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref_arr)):
        return None

    pref_arr = np.clip(pref_arr, 0.0, None)
    if not np.isfinite(cap) or cap < 0.0:
        cap = 0.0

    return pref_arr, cap


def _compute_future_penalty(pref, cap, S, t, T):
    """Convert preferred rates to per-unit future penalties using live stock and remaining horizon."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)
    if pref is None or K <= 1 or cap <= 0.0:
        return penalty

    remaining_future_periods = max(0, int(T) - int(t) - 1)
    if remaining_future_periods <= 0:
        return penalty

    target = pref[1:, :] * float(remaining_future_periods)
    stock = S[1:, :].astype(np.float64)

    ratio = np.ones_like(target)
    positive = target > 1e-12
    ratio[positive] = stock[positive] / target[positive]

    frac = np.clip(1.0 - ratio, 0.0, 1.0)
    penalty[1:, :] = cap * frac
    return penalty


def _eval_open(open_set, w, box, items):
    """Compute actual cost for an allowed facility set.

    The used facilities are charged box fee only if at least one item uses them.
    Returns (cost, used_set, assignment).  If infeasible, cost = inf.
    """
    total = 0.0
    used = set()
    assign = {}

    for idx, item in enumerate(items):
        best_k = None
        best_v = np.inf
        best_box = np.inf

        for k in open_set:
            v = w[k, idx]
            if not np.isfinite(v):
                continue

            if best_k is None or v < best_v - 1e-12 or (
                abs(v - best_v) <= 1e-12
                and (box[k] < best_box - 1e-12 or (abs(box[k] - best_box) <= 1e-12 and k < best_k))
            ):
                best_k = k
                best_v = v
                best_box = box[k]

        if best_k is None or not np.isfinite(best_v):
            return np.inf, set(), {}

        total += best_v
        used.add(best_k)
        assign[item] = best_k

    for k in used:
        total += box[k]

    return total, used, assign


def _exact_candidates(cand, items, w, box):
    """Exact subset search over a small candidate set."""
    cand_list = sorted(cand)
    n = len(cand_list)

    best_cost = np.inf
    best_assign = None

    for mask in range(1 << n):
        open_set = set()
        for idx, k in enumerate(cand_list):
            if mask & (1 << idx):
                open_set.add(k)

        cost, used, assign = _eval_open(open_set, w, box, items)
        if np.isfinite(cost) and cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    if best_assign is None:
        _, _, best_assign = _eval_open({0}, w, box, items)

    return best_assign, best_cost


def _local_search(cand, items, K, w, box):
    """Multi-start local search over allowed-facility sets."""
    cand = set(cand)
    cand.add(0)
    n_items = len(items)

    starts = []
    starts.append({0})

    independent = set()
    for idx in range(n_items):
        k_best = int(np.argmin(w[:, idx]))
        if np.isfinite(w[k_best, idx]):
            independent.add(k_best)
    starts.append(independent)

    for k in cand:
        if k != 0:
            starts.append({k})
            starts.append({0, k})

    best_cost = np.inf
    best_assign = None
    best_open = {0}

    for st in starts:
        cost, used, assign = _eval_open(st, w, box, items)
        if np.isfinite(cost) and cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign
            best_open = st

    improved = True
    passes = 0
    while improved and passes < 3:
        improved = False

        # Add one candidate facility.
        for k in cand:
            if k in best_open:
                continue
            new_open = best_open | {k}
            cost, used, assign = _eval_open(new_open, w, box, items)
            if np.isfinite(cost) and cost + 1e-12 < best_cost:
                best_open = new_open
                best_cost = cost
                best_assign = assign
                improved = True

        # Remove one facility.  Removing 0 is allowed if real facilities cover the order.
        for k in list(best_open):
            new_open = best_open - {k}
            if not new_open:
                continue
            cost, used, assign = _eval_open(new_open, w, box, items)
            if np.isfinite(cost) and cost + 1e-12 < best_cost:
                best_open = new_open
                best_cost = cost
                best_assign = assign
                improved = True

        # Swap one open facility with one candidate facility.
        for l in list(best_open):
            for k in cand:
                if k in best_open:
                    continue
                new_open = (best_open - {l}) | {k}
                cost, used, assign = _eval_open(new_open, w, box, items)
                if np.isfinite(cost) and cost + 1e-12 < best_cost:
                    best_open = new_open
                    best_cost = cost
                    best_assign = assign
                    improved = True

        passes += 1

    if best_assign is None:
        _, _, best_assign = _eval_open({0}, w, box, items)

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape
    n_items = len(items)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    art = _decode_artifact(artifact, K, I)
    if art is None:
        pref = np.zeros((K, I), dtype=np.float64)
        cap = 0.0
    else:
        pref, cap = art

    penalty = _compute_future_penalty(pref, cap, S_arr, t, T)

    w = np.full((K, n_items), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        w[0, idx] = float(c[0, item, j])
        for k in range(1, K):
            if S_arr[k, item] > 0:
                w[k, idx] = float(c[k, item, j]) + penalty[k, item]

    box = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)

    # Build a useful candidate set and keep exact search bounded.
    if K - 1 <= 15:
        cand = {0}
        for k in range(1, K):
            if any(S_arr[k, item] > 0 and np.isfinite(w[k, idx])
                   for idx, item in enumerate(items)):
                cand.add(k)
    else:
        cand = {0}
        top_per_item = 6

        for idx, item in enumerate(items):
            pairs = []
            for k in range(1, K):
                if S_arr[k, item] > 0 and np.isfinite(w[k, idx]):
                    pairs.append((w[k, idx], k))
            pairs.sort()
            for _, k in pairs[:top_per_item]:
                cand.add(k)

        # Include the variable-minimizing facility for each item, even if not in top list.
        for idx, item in enumerate(items):
            k_best = int(np.argmin(w[:, idx]))
            if k_best != 0 and np.isfinite(w[k_best, idx]) and S_arr[k_best, item] > 0:
                cand.add(k_best)

        # Include real facilities that look good as shared single-facility solutions.
        single_scores = []
        for k in range(1, K):
            total = float(box[k])
            needs_fallback = False
            for idx, item in enumerate(items):
                if S_arr[k, item] > 0 and np.isfinite(w[k, idx]):
                    total += w[k, idx]
                else:
                    needs_fallback = True
                    total += w[0, idx]
            if needs_fallback:
                total += float(box[0])
            single_scores.append((total, k))
        single_scores.sort()
        for _, k in single_scores[:12]:
            cand.add(k)

    # Remove candidate real facilities that cannot serve any item in this order.
    filtered = {0}
    for k in cand:
        if k == 0:
            continue
        if any(S_arr[k, item] > 0 and np.isfinite(w[k, idx])
               for idx, item in enumerate(items)):
            filtered.add(k)
    cand = filtered

    if len(cand) <= 14:
        assign, _ = _exact_candidates(cand, items, w, box)
    else:
        assign, _ = _local_search(cand, items, K, w, box)

    allocation = {}
    for item in items:
        k = assign.get(item, 0)
        try:
            k = int(k)
        except Exception:
            k = 0
        if k < 0 or k >= K:
            k = 0
        allocation[item] = k

    return allocation