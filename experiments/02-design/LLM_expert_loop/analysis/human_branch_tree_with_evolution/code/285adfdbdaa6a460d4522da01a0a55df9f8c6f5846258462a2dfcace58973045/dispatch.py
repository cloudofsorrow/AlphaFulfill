# DISPATCH_STRATEGY:
# Decode the artifact's preferred_rate/shadow_cap into a scarcity penalty for each real
# facility-item pair.  Concretely, remaining = max(1, rate_horizon - t), and
# penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * remaining))
# when preferred_rate[k,i] > 0, else 0.  Add this penalty to the immediate variable
# cost and solve an order-level facility-choice problem including per-facility box fees.
# If the set of real facilities with usable stock is small, solve exactly by DP over
# used-facility masks; otherwise use a multi-start local-search heuristic.  The artifact
# is the primary signal: it sets which scarce real inventories should be protected.

import numpy as np


def _extract_artifact(artifact, K, I, T):
    default_pref = np.zeros((K, I), dtype=np.float64)
    default_cap = 0.0
    default_rate_horizon = max(1, int(T) - 1)

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        data = None

    if not isinstance(data, dict):
        return default_pref, default_cap, default_rate_horizon

    try:
        pref_raw = data.get("preferred_rate")
        cap_raw = data.get("shadow_cap")
        rate_raw = data.get("rate_horizon")
        item_ids_raw = data.get("item_ids")
        fac_ids_raw = data.get("facility_ids")

        if pref_raw is None or cap_raw is None or rate_raw is None:
            return default_pref, default_cap, default_rate_horizon

        pref = np.asarray(pref_raw, dtype=np.float64)
        if pref.shape != (K, I):
            return default_pref, default_cap, default_rate_horizon

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)

        cap = float(cap_raw)
        if not np.isfinite(cap) or cap <= 0.0:
            return default_pref, default_cap, default_rate_horizon

        rate_horizon = int(rate_raw)
        if rate_horizon < 1:
            rate_horizon = max(1, int(T) - 1)

        if item_ids_raw is None or fac_ids_raw is None:
            return default_pref, default_cap, default_rate_horizon

        item_ids = np.asarray(item_ids_raw).astype(np.int64)
        fac_ids = np.asarray(fac_ids_raw).astype(np.int64)

        if item_ids.shape != (I,) or fac_ids.shape != (K,):
            return default_pref, default_cap, default_rate_horizon

        expected_items = np.arange(I, dtype=np.int64)
        expected_facs = np.arange(K, dtype=np.int64)

        if np.array_equal(item_ids, expected_items) and np.array_equal(fac_ids, expected_facs):
            pref_canonical = pref.copy()
        else:
            if np.unique(item_ids).size != I or np.unique(fac_ids).size != K:
                return default_pref, default_cap, default_rate_horizon
            if np.any(item_ids < 0) or np.any(item_ids >= I) or np.any(fac_ids < 0) or np.any(fac_ids >= K):
                return default_pref, default_cap, default_rate_horizon

            fac_inv = np.empty(K, dtype=np.int64)
            item_inv = np.empty(I, dtype=np.int64)
            fac_inv[fac_ids] = np.arange(K)
            item_inv[item_ids] = np.arange(I)
            pref_canonical = pref[np.ix_(fac_inv, item_inv)]

        pref_canonical[0, :] = 0.0
        pref_canonical = np.clip(pref_canonical, 0.0, None)
        return pref_canonical, float(cap), int(rate_horizon)

    except Exception:
        return default_pref, default_cap, default_rate_horizon


def _compute_penalties(pref, cap, remaining, S, K, I):
    penalty = np.zeros((K, I), dtype=np.float64)
    if K <= 1 or cap <= 0.0:
        return penalty

    rate = np.asarray(pref[1:, :], dtype=np.float64)
    stock = np.asarray(S[1:, :], dtype=np.float64)
    denom = rate * float(remaining)

    ratio = np.zeros_like(rate)
    np.divide(stock, denom, out=ratio, where=denom > 1e-12)
    ratio = np.where(np.isfinite(ratio), ratio, 1e20)

    raw = np.where(rate > 1e-12, cap * np.maximum(0.0, 1.0 - ratio), 0.0)
    raw = np.nan_to_num(raw, nan=0.0, posinf=cap, neginf=0.0)
    penalty[1:, :] = np.clip(raw, 0.0, cap)
    return penalty


def _collect_allowed_real(items, S, K):
    allowed_real = []
    global_set = set()
    for i in items:
        ks = [int(k) for k in range(1, K) if S[k, i] > 0]
        allowed_real.append(ks)
        global_set.update(ks)
    return allowed_real, list(global_set)


def _solve_exact(items, candidate_real, j, S, c, b, penalty):
    R = len(candidate_real)
    fallback_idx = R

    box = [float(b[k, j]) for k in candidate_real] + [float(b[0, j])]

    unit = []
    allowed = []

    for i in items:
        row = []
        allowed_i = []
        for idx, k in enumerate(candidate_real):
            if S[k, i] > 0:
                row.append(float(c[k, i, j]) + float(penalty[k, i]))
                allowed_i.append(idx)
            else:
                row.append(float("inf"))
        row.append(float(c[0, i, j]))
        allowed_i.append(fallback_idx)

        unit.append(row)
        allowed.append(allowed_i)

    dp = {0: 0.0}
    parents = []

    for r in range(len(items)):
        ndp = {}
        np_dict = {}
        for mask, val in dp.items():
            for f in allowed[r]:
                bit = 1 << f
                nval = val + unit[r][f]
                if not (mask & bit):
                    nval += box[f]
                nmask = mask | bit

                if nval < ndp.get(nmask, float("inf")):
                    ndp[nmask] = nval
                    np_dict[nmask] = (mask, f)

        dp = ndp
        parents.append(np_dict)

    if not dp:
        return {i: 0 for i in items}

    best_mask = min(dp, key=dp.get)
    alloc = {}
    mask = best_mask

    for idx in range(len(items) - 1, -1, -1):
        prev_mask, f = parents[idx][mask]
        if f == fallback_idx:
            alloc[items[idx]] = 0
        else:
            alloc[items[idx]] = candidate_real[f]
        mask = prev_mask

    return alloc


def _solve_heuristic(items, j, S, c, b, penalty, rng, K):
    m = len(items)
    allowed_real = []
    all_real_set = set()

    for idx, i in enumerate(items):
        ks = [int(k) for k in range(1, K) if S[k, i] > 0]
        allowed_real.append(ks)
        all_real_set.update(ks)

    def total_cost(alloc):
        used = set()
        total = 0.0
        for idx, i in enumerate(items):
            k = int(alloc.get(i, 0))
            if k == 0:
                total += float(c[0, i, j])
            else:
                total += float(c[k, i, j]) + float(penalty[k, i])
            used.add(k)

        for k in used:
            total += float(b[k, j])

        return total

    def single_score(k):
        total = 0.0
        has_fallback = False
        for i in items:
            if S[k, i] > 0:
                total += float(c[k, i, j]) + float(penalty[k, i])
            else:
                total += float(c[0, i, j])
                has_fallback = True

        total += float(b[k, j])
        if has_fallback:
            total += float(b[0, j])
        return total

    if not all_real_set:
        return {i: 0 for i in items}

    sorted_real = sorted(all_real_set, key=lambda k: single_score(k))
    candidate_real = sorted_real[: min(len(sorted_real), 80)]
    start_ks = sorted_real[: min(len(sorted_real), 8)]

    def make_fallback():
        return {i: 0 for i in items}

    def make_greedy():
        alloc = {}
        used = set()
        for idx, i in enumerate(items):
            best_k = 0
            best_val = float("inf")
            for k in [0] + allowed_real[idx]:
                val = float(c[k, i, j]) + (float(penalty[k, i]) if k > 0 else 0.0)
                if k not in used:
                    val += float(b[k, j])
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
            alloc[i] = best_k
            used.add(best_k)
        return alloc

    def make_single(k):
        alloc = {}
        for i in items:
            if S[k, i] > 0:
                alloc[i] = k
            else:
                alloc[i] = 0
        return alloc

    starts = [make_fallback(), make_greedy()]
    for k in start_ks:
        starts.append(make_single(k))

    cand_set = set(candidate_real)

    def local_improve(alloc):
        current_cost = total_cost(alloc)

        for _ in range(6):
            improved = False

            used_now = {int(v) for v in alloc.values() if int(v) > 0}
            active = cand_set | used_now

            # Single-item moves.
            best_delta = 0.0
            best_alloc = None

            for idx, i in enumerate(items):
                old_k = alloc.get(i, 0)
                choices = [0]
                for k in allowed_real[idx]:
                    if k in active and k != old_k:
                        choices.append(k)

                seen = set()
                unique_choices = []
                for k in choices:
                    if k != old_k and k not in seen:
                        seen.add(k)
                        unique_choices.append(k)

                for k in unique_choices:
                    new_alloc = alloc.copy()
                    new_alloc[i] = k
                    new_cost = total_cost(new_alloc)
                    delta = new_cost - current_cost
                    if delta < best_delta - 1e-12:
                        best_delta = delta
                        best_alloc = new_alloc

            if best_delta < -1e-12:
                alloc = best_alloc
                current_cost += best_delta
                improved = True
                continue

            # Merge moves: move all items from one used real facility to another.
            used_now = {int(v) for v in alloc.values() if int(v) > 0}
            if len(used_now) > 1:
                best_delta = 0.0
                best_alloc = None

                for src in used_now:
                    src_items = [i for i in items if alloc.get(i, 0) == src]
                    if not src_items:
                        continue

                    for dst in active:
                        if dst == src:
                            continue
                        if all(S[dst, i] > 0 for i in src_items):
                            new_alloc = alloc.copy()
                            for i in src_items:
                                new_alloc[i] = dst

                            new_cost = total_cost(new_alloc)
                            delta = new_cost - current_cost
                            if delta < best_delta - 1e-12:
                                best_delta = delta
                                best_alloc = new_alloc

                if best_delta < -1e-12:
                    alloc = best_alloc
                    current_cost += best_delta
                    improved = True
                    continue

            break

        return alloc

    best_alloc = None
    best_cost = float("inf")
    seen_starts = set()

    for start in starts:
        key = tuple((i, start.get(i, 0)) for i in items)
        if key in seen_starts:
            continue
        seen_starts.add(key)

        alloc = local_improve(start)
        cval = total_cost(alloc)
        if cval < best_cost - 1e-12:
            best_cost = cval
            best_alloc = alloc

    if best_alloc is None:
        best_alloc = make_fallback()

    return best_alloc


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[int(q)])
    if not items:
        return {}

    K = int(S.shape[0])
    I = int(S.shape[1])

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_np = np.asarray(S, dtype=np.float64)

    pref, cap, rate_horizon = _extract_artifact(artifact, K, I, int(T))
    remaining = max(1, int(rate_horizon) - int(t))
    penalty = _compute_penalties(pref, cap, remaining, S_np, K, I)

    allowed_real_per_item, global_real = _collect_allowed_real(items, S_np, K)

    # Exact DP is safe and useful for a bounded number of real candidates.
    if len(global_real) <= 14:
        candidate_real = sorted(global_real)
        alloc = _solve_exact(items, candidate_real, j, S_np, c, b, penalty)
    else:
        alloc = _solve_heuristic(items, j, S_np, c, b, penalty, rng, K)

    final_allocation = {}
    for i in items:
        k = int(alloc.get(i, 0))
        if k < 0 or k >= K or (k > 0 and S_np[k, i] <= 0):
            k = 0
        final_allocation[i] = k

    return final_allocation