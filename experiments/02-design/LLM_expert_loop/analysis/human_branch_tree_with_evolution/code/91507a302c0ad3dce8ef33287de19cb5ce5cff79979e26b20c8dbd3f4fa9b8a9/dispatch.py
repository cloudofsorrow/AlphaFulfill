# DISPATCH_STRATEGY: Decode the preferred-rate artifact as per-future-period expected usage.
# For the current order, real-facility item costs are increased by a future-scarcity penalty
#   penalty = penalty_scale * max(0, 1 - S[k,i] / target)
#   target  = preferred_rate[k,i] * max(0, T-t-1)
# Then choose an order-level assignment by exact DP over a selected real-facility pool. The
# pool keeps the most promising per-item facilities and the best single-facility consolidations.
# A final local search can move items to any live facility, which both fixes pool omissions and
# improves box-fee consolidation. Per-order box fees are charged exactly by the DP.
import numpy as np


def _artifact_penalty_matrix(S, artifact, t, T, K, I):
    """Return a (K, I) matrix of real-facility future-scarcity penalties.

    All real-facility penalties are zero when remaining future periods are zero.
    """
    P = np.zeros((K, I), dtype=np.float64)
    if artifact is None:
        return P

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return P

    try:
        pref_raw = data.get("preferred_rate")
        scale_raw = float(data.get("penalty_scale", 0.0))
    except Exception:
        return P

    if not np.isfinite(scale_raw):
        scale = 0.0
    else:
        scale = max(0.0, float(scale_raw))

    if scale <= 0.0:
        return P

    try:
        pref = np.asarray(pref_raw, dtype=np.float64)
    except Exception:
        return P

    if pref.shape != (K, I):
        return P

    pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
    pref = np.clip(pref, 0.0, None)
    pref[0, :] = 0.0

    # Validate/map the schema ids if they are present.
    try:
        item_ids_raw = data.get("item_ids")
        fac_ids_raw = data.get("facility_ids")

        if item_ids_raw is not None or fac_ids_raw is not None:
            item_ids = np.asarray(item_ids_raw).reshape(-1)
            fac_ids = np.asarray(fac_ids_raw).reshape(-1)

            if item_ids.shape != (I,) or fac_ids.shape != (K,):
                return P

            canonical_items = np.arange(I)
            canonical_facs = np.arange(K)
            if not (
                np.array_equal(item_ids, canonical_items)
                and np.array_equal(fac_ids, canonical_facs)
            ):
                item_pos = {}
                for idx, v in enumerate(item_ids):
                    vi = int(v)
                    if 0 <= vi < I:
                        item_pos[vi] = idx

                fac_pos = {}
                for idx, v in enumerate(fac_ids):
                    vf = int(v)
                    if 0 <= vf < K:
                        fac_pos[vf] = idx

                mapped = np.zeros((K, I), dtype=np.float64)
                for k in range(K):
                    if k not in fac_pos:
                        continue
                    row = fac_pos[k]
                    for i in range(I):
                        if i in item_pos:
                            mapped[k, i] = pref[row, item_pos[i]]
                pref = mapped
    except Exception:
        pass

    rem = max(0, int(T) - int(t) - 1)
    if rem <= 0:
        return P

    Sarr = np.asarray(S, dtype=np.float64)
    if Sarr.shape != (K, I):
        return P

    target = pref[1:, :] * float(rem)
    Sreal = Sarr[1:, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(
            Sreal,
            target,
            out=np.zeros_like(target, dtype=np.float64),
            where=target > 0,
        )

    shortage = np.clip(1.0 - ratio, 0.0, None)
    penalty_real = scale * np.where(target > 0, shortage, 0.0)
    P[1:, :] = penalty_real.astype(np.float64)
    return P


def _exact_dp_assignment(cands, costs, bj, max_states=50000):
    """Exact DP over the used-facility set. Returns an allocation tuple or None."""
    prev = {0: (0.0, ())}

    for opts, cost_map in zip(cands, costs):
        nxt = {}
        for mask, (cur_cost, alloc) in prev.items():
            for k in opts:
                k = int(k)
                bit = 1 << k
                new_cost = cur_cost + float(cost_map[k])
                if not (mask & bit):
                    new_cost += float(bj[k])

                new_mask = mask | bit
                old = nxt.get(new_mask)
                if old is None or new_cost < old[0]:
                    nxt[new_mask] = (new_cost, alloc + (k,))

        if len(nxt) > max_states:
            return None
        prev = nxt

    if not prev:
        return None

    _, best = min(prev.values(), key=lambda x: x[0])
    return best


def _beam_dp_assignment(cands, costs, bj, beam_width=2048):
    """Bounded fallback beam search over order-level assignments."""
    beam = [(0.0, (), 0)]

    for opts, cost_map in zip(cands, costs):
        new_beam = []
        for cur_cost, alloc, mask in beam:
            for k in opts:
                k = int(k)
                bit = 1 << k
                new_cost = cur_cost + float(cost_map[k])
                if not (mask & bit):
                    new_cost += float(bj[k])

                new_beam.append((new_cost, alloc + (k,), mask | bit))

        if not new_beam:
            return tuple(0 for _ in cands)

        new_beam.sort(key=lambda x: x[0])
        beam = new_beam[:beam_width]

    return min(beam, key=lambda x: x[0])[1]


def _select_candidate_pool(cands, costs, bj, max_pool=12):
    """Select a small real-facility pool that keeps good per-item and whole-order options."""
    real_facs = set()
    for opts in cands:
        for k in opts:
            if k > 0:
                real_facs.add(k)

    if len(real_facs) <= max_pool:
        return list(real_facs)

    important = set()

    # Per-item top-3 real facilities.
    for opts, cost_map in zip(cands, costs):
        real_opts = sorted((cost_map[k], k) for k in opts if k > 0)
        for _, k in real_opts[:3]:
            important.add(k)

    # Best single-facility consolidations.
    single_costs = []
    for k in real_facs:
        total = 0.0
        used = set()
        for opts, cost_map in zip(cands, costs):
            if k in opts:
                total += cost_map[k]
                used.add(k)
            else:
                total += cost_map[0]
                used.add(0)
        total += sum(bj[u] for u in used)
        single_costs.append((total, k))

    single_costs.sort()
    for _, k in single_costs[:5]:
        important.add(k)

    def top_count(k, topn):
        cnt = 0
        for opts, cost_map in zip(cands, costs):
            if k not in opts:
                continue
            real_costs = sorted((cost_map[o], o) for o in opts if o > 0)
            if k in [o for _, o in real_costs[:topn]]:
                cnt += 1
        return cnt

    scored = []
    for k in important:
        cnt1 = top_count(k, 1)
        cnt3 = top_count(k, 3)
        single_total = next((t for t, kk in single_costs if kk == k), 1e30)
        scored.append((cnt1, cnt3, -single_total, k))

    scored.sort(reverse=True)
    selected = [k for _, _, _, k in scored[:max_pool]]

    if len(selected) < max_pool:
        for k in sorted(real_facs):
            if k not in selected:
                selected.append(k)
            if len(selected) >= max_pool:
                break

    return selected


def _local_improve(alloc_tuple, cands, costs, bj, max_passes=5):
    """Improve an assignment by single-item moves and facility merges."""
    alloc = list(alloc_tuple)
    n = len(alloc)
    if n == 0:
        return tuple(alloc)

    def total_cost(assign):
        used = set(assign)
        total = float(sum(bj[k] for k in used))
        for i, k in enumerate(assign):
            total += float(costs[i][k])
        return total

    current = total_cost(alloc)

    for _ in range(max_passes):
        improved = False

        # Single-item move.
        for i in range(n):
            old = alloc[i]
            for k in cands[i]:
                if k == old:
                    continue
                trial = alloc.copy()
                trial[i] = k
                tc = total_cost(trial)
                if tc < current - 1e-12:
                    alloc = trial
                    current = tc
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        # Merge all items from one currently used facility into another.
        used = set(alloc)
        merge_improved = False
        for a in list(used):
            for b in list(used):
                if a == b:
                    continue
                trial = alloc.copy()
                feasible = True
                for i, k in enumerate(trial):
                    if k == a:
                        if b not in cands[i]:
                            feasible = False
                            break
                        trial[i] = b
                if feasible:
                    tc = total_cost(trial)
                    if tc < current - 1e-12:
                        alloc = trial
                        current = tc
                        improved = True
                        merge_improved = True
                        break
            if merge_improved:
                break

        if not improved:
            break

    return tuple(alloc)


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete order-level allocation for arriving order (q, j)."""
    try:
        items = [int(x) for x in inst.order_types[q]]
    except Exception:
        return {}

    if not items:
        return {}

    Sarr = np.asarray(S, dtype=np.float64)
    if Sarr.ndim != 2:
        return {int(i): 0 for i in items}

    K, I = Sarr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.ndim != 3 or c.shape[0] != K or c.shape[1] != I:
        return {int(i): 0 for i in items}
    if b.ndim != 2 or b.shape[0] != K or b.shape[1] != c.shape[2]:
        return {int(i): 0 for i in items}
    if int(j) < 0 or int(j) >= c.shape[2]:
        return {int(i): 0 for i in items}

    P = _artifact_penalty_matrix(Sarr, artifact, t, T, K, I)

    bj = b[:, int(j)].copy()
    cands = []
    costs = []

    for item in items:
        item = int(item)
        if item < 0 or item >= I:
            return {int(i): 0 for i in items}

        opts = [0]
        cost_map = {0: float(c[0, item, j])}

        for k in range(1, K):
            if Sarr[k, item] > 0.5:
                opts.append(k)
                cost_map[k] = float(c[k, item, j]) + float(P[k, item])

        cands.append(opts)
        costs.append(cost_map)

    n = len(items)
    alloc_tuple = None

    # Use exact DP over a selected pool for most orders; beam only as a fallback for
    # unusually large orders where the exact DP would still be safe but slower.
    if n <= 50:
        pool = _select_candidate_pool(cands, costs, bj, max_pool=12)
        pool_set = set(pool)

        cands_pool = []
        costs_pool = []
        for opts, cost_map in zip(cands, costs):
            opts2 = [k for k in opts if k == 0 or k in pool_set]
            cost2 = {k: cost_map[k] for k in opts2}
            cands_pool.append(opts2)
            costs_pool.append(cost2)

        alloc_tuple = _exact_dp_assignment(cands_pool, costs_pool, bj, max_states=200000)

    if alloc_tuple is None:
        alloc_tuple = _beam_dp_assignment(cands, costs, bj, beam_width=2048)

    # Polish with original live candidates, so any useful facility omitted from the
    # exact pool can still be reached greedily.
    alloc_tuple = _local_improve(alloc_tuple, cands, costs, bj, max_passes=5)

    if alloc_tuple is None or len(alloc_tuple) != n:
        return {int(i): 0 for i in items}

    return {int(items[idx]): int(alloc_tuple[idx]) for idx in range(n)}