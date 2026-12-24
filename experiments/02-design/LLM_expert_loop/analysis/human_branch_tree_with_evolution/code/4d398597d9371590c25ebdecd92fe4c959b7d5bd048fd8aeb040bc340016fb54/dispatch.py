# DISPATCH_STRATEGY: Decode the prescribed preferred-rate artifact as per-future-period expected usage.
# For the current order, real-facility item costs are increased by a future-scarcity penalty
#   penalty = penalty_scale * max(0, 1 - S[k,i] / target)
#   target  = preferred_rate[k,i] * max(0, T-t-1)
# Then choose an order-level assignment by exact DP when feasible, otherwise bounded beam DP,
# minimizing item costs plus per-facility box fees for every facility used by the order.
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


def _beam_dp_assignment(cands, costs, bj, beam_width=1024):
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
            # Only use real facilities with positive live stock for this item.
            if Sarr[k, item] > 0.5:
                opts.append(k)
                cost_map[k] = float(c[k, item, j]) + float(P[k, item])

        cands.append(opts)
        costs.append(cost_map)

    n = len(items)
    alloc_tuple = None

    # Use exact DP only where the used-facility state space is safely small.
    if n <= 12 and K <= 12:
        alloc_tuple = _exact_dp_assignment(cands, costs, bj, max_states=50000)
    elif n <= 4 and K <= 30:
        alloc_tuple = _exact_dp_assignment(cands, costs, bj, max_states=50000)

    if alloc_tuple is None:
        alloc_tuple = _beam_dp_assignment(cands, costs, bj, beam_width=1024)

    if alloc_tuple is None or len(alloc_tuple) != n:
        return {int(i): 0 for i in items}

    return {int(items[idx]): int(alloc_tuple[idx]) for idx in range(n)}