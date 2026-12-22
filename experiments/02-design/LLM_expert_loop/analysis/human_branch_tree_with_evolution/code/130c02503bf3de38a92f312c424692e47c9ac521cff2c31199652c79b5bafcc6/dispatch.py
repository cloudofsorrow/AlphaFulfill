# DISPATCH_STRATEGY:
# Decode the artifact's preferred_rate into a per-unit scarcity penalty:
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
#   future = max(1, rate_horizon - t)
# This penalty is added to item-to-facility assignment costs, along with the
# per-order box fee b[k,j]. The assignment decision is order-level:
#   cost = sum_i(c[k,i,j] + penalty[k,i]) + sum_{used k} b[k,j]
# Small assignment patterns are enumerated exactly. For larger patterns, an
# exact subset search over facilities is used when the facility count is
# moderate; otherwise a multi-start facility add/drop local search is used.
# The artifact is the primary signal through preferred_rate, shadow_cap, and
# rate_horizon.

import numpy as np

_EXACT_MAX_STATES = 20000
_EXACT_BRANCH_MAX = 13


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
    """Build allowed facilities for each item in the current order.

    Facility 0 is always allowed. Real facility k is allowed only when
    S[k, i] > 0.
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


def _solve_assignment(items, allowed, c, b, penalty, j, K, rng):
    """Return an order-level allocation minimizing immediate plus scarcity cost.

    Uses exact item-pattern enumeration for small pattern counts, exact subset
    search for moderately many facilities, and multi-start facility add/drop
    local search otherwise.
    """
    m = len(items)

    # --- Exact item-pattern enumeration ---------------------------------
    total_patterns = 1
    for opts in allowed:
        total_patterns *= len(opts)
        if total_patterns > _EXACT_MAX_STATES:
            break

    if total_patterns <= _EXACT_MAX_STATES:
        best_alloc = None
        best_cost = float("inf")
        used = [False] * K
        current = {}

        def rec(pos, cost):
            nonlocal best_alloc, best_cost
            if cost >= best_cost:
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
        if best_alloc is not None:
            return best_alloc

    # --- Shared data for subset search and local search ------------------
    a_mat = np.full((K, m), np.inf, dtype=np.float64)
    for idx, item in enumerate(items):
        for k in allowed[idx]:
            a_mat[k, idx] = float(c[k, item, j]) + float(penalty[k, item])

    b_vec = np.array([float(b[k, j]) for k in range(K)], dtype=np.float64)
    candidate_k = sorted({k for opts in allowed for k in opts})

    def _eval_subset(open_k_list):
        """Evaluate a specific set of available facilities.

        Returns (cost, allocation, used_facility_set).  Tie-breaking is
        greedy and tries to concentrate items on the same facilities to keep
        per-order box costs low.
        """
        if not open_k_list:
            return float("inf"), {}, set()

        mins = np.full(m, np.inf, dtype=np.float64)
        for k in open_k_list:
            np.minimum(mins, a_mat[k], out=mins)

        if not np.all(np.isfinite(mins)):
            return float("inf"), {}, set()

        cost_var = float(np.sum(mins))

        cand_sets = []
        item_candidates = []
        for idx in range(m):
            cands = [k for k in open_k_list if a_mat[k, idx] <= mins[idx] + 1e-12]
            cand_sets.append(set(cands))
            item_candidates.append((idx, cands))

        coverage = {k: sum(1 for s in cand_sets if k in s) for k in open_k_list}

        for idx, cands in item_candidates:
            cands.sort(key=lambda k: (b_vec[k], -coverage.get(k, 0)))

        item_candidates.sort(key=lambda x: len(x[1]))

        used = set()
        alloc = {}
        for idx, cands in item_candidates:
            chosen_k = None
            for k in cands:
                if k in used:
                    chosen_k = k
                    break
            if chosen_k is None:
                chosen_k = cands[0]

            alloc[items[idx]] = int(chosen_k)
            used.add(chosen_k)

        cost_box = float(sum(b_vec[k] for k in used))
        return cost_box + cost_var, alloc, used

    # --- Exact subset search over facilities -----------------------------
    n_candidates = len(candidate_k)

    if n_candidates <= _EXACT_BRANCH_MAX:
        best_alloc = None
        best_cost = float("inf")

        initial_sets = []

        # Fallback only.
        if 0 in candidate_k:
            initial_sets.append({0})

        # Each item independently chooses best facility by a + b.
        chosen = set()
        for idx in range(m):
            best_k = None
            best_val = float("inf")
            for k in candidate_k:
                if k in allowed[idx]:
                    val = a_mat[k, idx] + b_vec[k]
                    if val < best_val - 1e-12:
                        best_val = val
                        best_k = k
            if best_k is not None:
                chosen.add(best_k)
        initial_sets.append(chosen)

        # Each item independently chooses best facility by variable cost only.
        chosen2 = set()
        for idx in range(m):
            best_k = None
            best_val = float("inf")
            for k in candidate_k:
                if k in allowed[idx]:
                    val = a_mat[k, idx]
                    if val < best_val - 1e-12:
                        best_val = val
                        best_k = k
            if best_k is not None:
                chosen2.add(best_k)
        initial_sets.append(chosen2)

        # Whole order to a single real facility when feasible.
        for k in candidate_k:
            if k != 0 and all(k in allowed[idx] for idx in range(m)):
                initial_sets.append({k})

        # All candidates, as a safe upper bound.
        initial_sets.append(set(candidate_k))

        for s in initial_sets:
            cost, alloc, used = _eval_subset(list(s))
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_alloc = alloc

        opened_k = []

        def branch(fi):
            nonlocal best_alloc, best_cost

            # Valid lower bound: variable costs for each item over open and
            # undecided facilities. Box fees are nonnegative and are omitted.
            min_item = np.full(m, np.inf, dtype=np.float64)
            for k in opened_k:
                np.minimum(min_item, a_mat[k], out=min_item)
            for fi2 in range(fi, n_candidates):
                k = candidate_k[fi2]
                np.minimum(min_item, a_mat[k], out=min_item)

            if not np.all(np.isfinite(min_item)):
                return

            lb = float(np.sum(min_item))
            if lb >= best_cost - 1e-12:
                return

            if fi == n_candidates:
                cost, alloc, used = _eval_subset(opened_k)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_alloc = alloc
                return

            # Branch: facility fi closed.
            branch(fi + 1)

            # Branch: facility fi available.
            opened_k.append(candidate_k[fi])
            branch(fi + 1)
            opened_k.pop()

        branch(0)

        if best_alloc is not None:
            return best_alloc

    # --- Multi-start facility add/drop local search ---------------------
    starts = []

    # Fallback only.
    starts.append({0})

    # Independent best by a + b.
    chosen = set()
    for idx in range(m):
        best_k = None
        best_val = float("inf")
        for k in candidate_k:
            if k in allowed[idx]:
                val = a_mat[k, idx] + b_vec[k]
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
        if best_k is not None:
            chosen.add(best_k)
    starts.append(chosen)

    # Independent best by variable cost only.
    chosen2 = set()
    for idx in range(m):
        best_k = None
        best_val = float("inf")
        for k in candidate_k:
            if k in allowed[idx]:
                val = a_mat[k, idx]
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
        if best_k is not None:
            chosen2.add(best_k)
    starts.append(chosen2)

    # Single real facility where feasible.
    for k in candidate_k:
        if k != 0 and all(k in allowed[idx] for idx in range(m)):
            starts.append({k})

    # Random starts, using rng per the dispatch safety rules.
    n_random = 3 if len(candidate_k) > 6 else 2
    for _ in range(n_random):
        chosen = set()
        for idx in range(m):
            opts = allowed[idx]
            chosen.add(int(opts[rng.integers(0, len(opts))]))
        starts.append(chosen)

    best_alloc = None
    best_cost = float("inf")

    for start in starts:
        current_set = set(start)
        cost, alloc, used = _eval_subset(list(current_set))
        if used:
            current_set = set(used)
        current_alloc = alloc
        current_cost = cost

        improved = True
        passes = 0

        while improved and passes < 6:
            improved = False
            passes += 1

            # Try opening one additional facility.
            for k in candidate_k:
                if k in current_set:
                    continue
                trial_set = current_set | {k}
                trial_cost, trial_alloc, trial_used = _eval_subset(list(trial_set))
                if trial_cost < current_cost - 1e-12:
                    current_cost = trial_cost
                    current_alloc = trial_alloc
                    current_set = set(trial_used)
                    improved = True

            # Try closing one currently used facility.
            for k in list(current_set):
                if k not in current_set:
                    continue
                trial_set = current_set - {k}
                trial_cost, trial_alloc, trial_used = _eval_subset(list(trial_set))
                if trial_cost < current_cost - 1e-12:
                    current_cost = trial_cost
                    current_alloc = trial_alloc
                    current_set = set(trial_used)
                    improved = True

        if current_cost < best_cost - 1e-12:
            best_cost = current_cost
            best_alloc = current_alloc.copy()

    if best_alloc is not None:
        return best_alloc

    # Absolute fallback: all items to facility 0.
    return {item: 0 for item in items}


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

    return _solve_assignment(items, allowed, c, b, penalty, j, K, rng)