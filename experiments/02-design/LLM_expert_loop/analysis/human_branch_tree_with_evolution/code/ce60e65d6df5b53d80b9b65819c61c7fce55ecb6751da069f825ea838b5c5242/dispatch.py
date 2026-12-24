# DISPATCH_STRATEGY: Decode the artifact's preferred_rate and shadow_cap into per-unit scarcity
# penalties (penalty = shadow_cap * max(0, 1 - S/(preferred_rate*remaining_periods))). Then choose
# an order-level assignment by minimizing variable cost + per-order box fee + penalty. Small orders
# are solved exactly with a subset DP over facilities; larger orders use a greedy/local-search
# heuristic. The artifact is the primary scarcity signal; missing or malformed artifacts are handled
# with guarded conversions and degrade to zero penalty rather than raising.

import numpy as np


def _load_artifact(artifact, inst):
    """Validate and load the artifact. Returns None if unusable."""
    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    try:
        pref_raw = data.get("preferred_rate")
        if pref_raw is None:
            return None
        pref = np.array(pref_raw, dtype=np.float64, copy=True)
    except Exception:
        return None

    if pref.ndim != 2:
        return None

    S_shape = np.asarray(inst.S, dtype=np.float64).shape
    K = int(inst.n_facilities)
    if pref.shape[0] != K or pref.shape[1] != S_shape[1]:
        return None

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)

    shadow_cap = 0.0
    try:
        shadow_cap = float(data.get("shadow_cap", 0.0))
    except Exception:
        shadow_cap = 0.0
    if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
        shadow_cap = 0.0

    rate_horizon = int(inst.T)
    try:
        rate_horizon = int(data.get("rate_horizon", int(inst.T)))
    except Exception:
        rate_horizon = int(inst.T)
    if rate_horizon <= 0:
        rate_horizon = max(1, int(inst.T))

    return {"pref": pref, "shadow_cap": shadow_cap, "rate_horizon": rate_horizon}


def _compute_penalties(art, S, t, T):
    """Convert preferred rates and shadow_cap into per-unit scarcity penalties."""
    K, I = S.shape
    pen = np.zeros((K, I), dtype=np.float64)

    if art is None:
        return pen

    pref = art.get("pref")
    cap = art.get("shadow_cap", 0.0)
    if pref is None or cap <= 0.0:
        return pen

    remaining = max(1.0, float(T - t))
    real_pref = pref[1:, :]
    denom = real_pref * remaining

    mask = (real_pref > 1e-9) & (denom > 1e-12)
    ratio = np.ones_like(real_pref)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio[mask] = S[1:, :][mask] / denom[mask]

    mult = np.maximum(0.0, 1.0 - ratio)
    mult = np.where(mask, mult, 0.0)

    pen[1:, :] = cap * mult
    pen[1:, :] = np.where(S[1:, :] > 0.5, pen[1:, :], 0.0)
    return pen


def _prepare_order(inst, items, j, S, pen):
    """Build item cost matrix, box fees, availability lists, and facility masks."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = int(inst.n_facilities)
    m = len(items)

    cpen = np.empty((K, m), dtype=np.float64)
    for idx, item in enumerate(items):
        for k in range(K):
            cpen[k, idx] = c[k, item, j] + (pen[k, item] if k > 0 else 0.0)

    box = np.array(b[:, j], dtype=np.float64)

    avail_lists = []
    ok_masks = []
    for idx, item in enumerate(items):
        line = [0]
        for k in range(1, K):
            if S[k, item] > 0.5:
                line.append(k)
        avail_lists.append(line)

    for k in range(K):
        mask = 0
        for idx, item in enumerate(items):
            if k == 0 or S[k, item] > 0.5:
                mask |= (1 << idx)
        ok_masks.append(mask)

    return cpen, box, avail_lists, ok_masks


def _exact_dp(items, cpen, box, ok_masks, K):
    """Exact fixed-charge assignment by subset DP over facilities."""
    m = len(items)
    if m == 0:
        return {}

    N = 1 << m
    full = N - 1
    inf = np.inf

    sub_add = []
    for k in range(K):
        arr = np.full(N, inf, dtype=np.float64)
        arr[0] = 0.0
        ok = ok_masks[k]
        for sub in range(1, N):
            if (sub & ~ok) != 0:
                continue
            lsb = sub & -sub
            idx = lsb.bit_length() - 1
            prev = sub ^ lsb
            arr[sub] = arr[prev] + cpen[k, idx]
            if prev == 0:
                arr[sub] += box[k]
        sub_add.append(arr)

    dp = np.full(N, inf, dtype=np.float64)
    assign = [None] * N
    dp[0] = 0.0
    assign[0] = (-1,) * m

    for k in range(K):
        arr = sub_add[k]
        for old_mask in range(N):
            base = dp[old_mask]
            if not np.isfinite(base):
                continue

            old_assign = assign[old_mask]
            remaining = full ^ old_mask
            sub = remaining
            while sub:
                add = arr[sub]
                if np.isfinite(add):
                    new_mask = old_mask | sub
                    new_cost = base + add
                    if new_cost < dp[new_mask]:
                        dp[new_mask] = new_cost
                        new_assign = list(old_assign)
                        s = sub
                        while s:
                            lsb = s & -s
                            idx = lsb.bit_length() - 1
                            new_assign[idx] = k
                            s ^= lsb
                        assign[new_mask] = tuple(new_assign)
                sub = (sub - 1) & remaining

    final = assign[full]
    if final is None:
        return {item: 0 for item in items}
    return {item: final[idx] for idx, item in enumerate(items)}


def _heuristic_best(items, avail_lists, cpen, box, K):
    """Greedy + local-search heuristic for large fixed-charge assignments."""
    m = len(items)
    if m == 0:
        return {}

    item_idx = {item: idx for idx, item in enumerate(items)}

    def score(assign):
        total = 0.0
        used = set()
        for item, k in assign.items():
            idx = item_idx[item]
            total += cpen[k, idx]
            used.add(k)
        for k in used:
            total += box[k]
        return total

    def greedy(order):
        assign = {}
        used = set()
        for item in order:
            idx = item_idx[item]
            best_k = 0
            best_val = cpen[0, idx] + (box[0] if 0 not in used else 0.0)
            for k in avail_lists[idx]:
                val = cpen[k, idx] + (box[k] if k not in used else 0.0)
                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k
            assign[item] = best_k
            used.add(best_k)
        return assign

    seeds = []
    seeds.append({item: 0 for item in items})
    seeds.append(greedy(items))

    sorted_items = sorted(
        items,
        key=lambda item: min(cpen[k, item_idx[item]] for k in avail_lists[item_idx[item]])
    )
    seeds.append(greedy(sorted_items))

    ind1 = {}
    for item in items:
        idx = item_idx[item]
        ind1[item] = min(avail_lists[idx], key=lambda k: cpen[k, idx])
    seeds.append(ind1)

    ind2 = {}
    for item in items:
        idx = item_idx[item]
        ind2[item] = min(avail_lists[idx], key=lambda k: cpen[k, idx] + box[k])
    seeds.append(ind2)

    best = min(seeds, key=score)
    best_score = score(best)

    candidates = set([0])
    for line in avail_lists:
        candidates.update(line)
    candidates = list(candidates)

    rounds = 0
    improved = True
    while improved and rounds < 20:
        improved = False
        rounds += 1

        # Single item moves
        for item in items:
            idx = item_idx[item]
            old = best[item]
            for k in avail_lists[idx]:
                if k == old:
                    continue
                cand = best.copy()
                cand[item] = k
                sc = score(cand)
                if sc < best_score - 1e-12:
                    best = cand
                    best_score = sc
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge / move all items of a used facility to another candidate facility
        used_fac = list(set(best.values()))
        for a in used_fac:
            items_a = [item for item, k in best.items() if k == a]
            if not items_a:
                continue
            for b in candidates:
                if b == a:
                    continue
                if all(b in avail_lists[item_idx[item]] for item in items_a):
                    cand = best.copy()
                    for item in items_a:
                        cand[item] = b
                    sc = score(cand)
                    if sc < best_score - 1e-12:
                        best = cand
                        best_score = sc
                        improved = True
                        break
            if improved:
                break

    return best


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_work = np.asarray(S, dtype=np.float64)
    K = int(inst.n_facilities)

    art = _load_artifact(artifact, inst)
    pen = _compute_penalties(art, S_work, t, T)
    cpen, box, avail_lists, ok_masks = _prepare_order(inst, items, j, S_work, pen)

    m = len(items)
    exact_limit = 600_000
    if m <= 11 and K * (3 ** m) <= exact_limit:
        assignment = _exact_dp(items, cpen, box, ok_masks, K)
    else:
        assignment = _heuristic_best(items, avail_lists, cpen, box, K)

    allocation = {}
    for item in items:
        k = assignment.get(item, 0)
        try:
            k = int(k)
        except Exception:
            k = 0
        if k < 0 or k >= K or (k > 0 and S_work[k, item] <= 0.5):
            k = 0
        allocation[item] = k

    return allocation