# DISPATCH_STRATEGY: Convert the fixed Artifact's preferred_rate/local_cap into
# per-item scarcity penalties for the remaining horizon after the current order:
# future = max(0, T - t - 1), clipped to the artifact's rate_horizon;
# target = preferred_rate[k, item] * future;
# penalty = local_cap[k, item] * max(0, 1 - S[k, item] / target).
# Then choose an order-level assignment minimizing current variable cost
# + per-order box fees + penalty over eligible real facilities with stock > 0.
# A bounded local search over per-item and single-facility starts is used.
# If the artifact is missing/corrupt, fall back to the same search with zero penalties.

import numpy as np


def _arrays(inst):
    """Return c (K,I,J) and b (K,J) arrays."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    if c.ndim == 2:
        c = c[:, :, None]
    if b.ndim == 1:
        b = b[:, None]

    return c, b


def _id_positions(ids, n):
    """Map canonical indices to artifact rows/columns, or None if invalid."""
    if ids is None:
        return np.arange(n, dtype=np.int64)

    ids = np.asarray(ids)
    if ids.shape != (n,):
        return None

    pos = np.full(n, -1, dtype=np.int64)
    for p in range(n):
        v = int(ids[p])
        if 0 <= v < n and pos[v] == -1:
            pos[v] = p
        else:
            return None
    return pos


def _extract_artifact(artifact, K, I):
    """Read and validate the fixed Artifact schema through artifact_data."""
    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    cap = data.get("local_cap")
    rate_horizon = data.get("rate_horizon")
    if pref is None or cap is None or rate_horizon is None:
        return None

    pref = np.asarray(pref)
    cap = np.asarray(cap)

    if pref.ndim != 2 or cap.ndim != 2:
        return None
    if pref.shape != (K, I) or cap.shape != (K, I):
        return None

    item_pos = _id_positions(data.get("item_ids"), I)
    fac_pos = _id_positions(data.get("facility_ids"), K)
    if item_pos is None or fac_pos is None:
        return None

    try:
        rate_horizon = int(rate_horizon)
    except (TypeError, ValueError):
        return None
    if rate_horizon <= 0:
        return None

    return pref, cap, item_pos, fac_pos, rate_horizon


def _compute_penalty_order(pref, cap, item_pos, fac_pos, S, items, t, T, rate_horizon):
    """Compute scarcity penalties for the items in the current order.

    Returns a (K, m) array, where m = len(items).
    """
    K = S.shape[0]
    m = len(items)
    pen = np.zeros((K, m), dtype=np.float64)

    future = max(0, T - t - 1)
    future = min(future, rate_horizon)
    if future <= 0:
        return pen

    for col, item in enumerate(items):
        ci = int(item_pos[item])
        for k in range(1, K):
            row = int(fac_pos[k])
            target = pref[row, ci] * future
            if target > 1e-12:
                val = cap[row, ci]
                if val > 0:
                    pen[k, col] = val * max(0.0, 1.0 - S[k, item] / target)

    return pen


def _solve_order_assignment(items, j, S, c, b, pen):
    """Choose an order-level assignment using current costs, box fees, and penalties."""
    K = S.shape[0]
    m = len(items)
    if m == 0:
        return {}

    region = j if j < c.shape[2] else 0
    region_b = j if j < b.shape[1] else 0

    eligible = []
    for item in items:
        cands = [0]
        for k in range(1, K):
            if S[k, item] > 0:
                cands.append(k)
        eligible.append(cands)

    if K == 1:
        return {item: 0 for item in items}

    def evaluate(assign):
        used = np.zeros(K, dtype=bool)
        total = 0.0
        for col, item in enumerate(items):
            k = int(assign[col])
            total += c[k, item, region]
            if k > 0:
                total += pen[k, col]
            used[k] = True
        for k in range(K):
            if used[k]:
                total += b[k, region_b]
        return total

    def local_search(assign_in):
        assign = np.array(assign_in, dtype=np.int64)
        counts = np.zeros(K, dtype=np.int64)
        for k in assign:
            counts[k] += 1

        total = evaluate(assign)

        for _ in range(3):
            improved = False
            for col, item in enumerate(items):
                a = int(assign[col])
                for cand in eligible[col]:
                    if cand == a:
                        continue

                    delta_item = c[cand, item, region] - c[a, item, region]
                    delta_item += pen[cand, col] - pen[a, col]

                    delta_box = 0.0
                    if counts[a] == 1:
                        delta_box -= b[a, region_b]
                    if counts[cand] == 0:
                        delta_box += b[cand, region_b]

                    delta = delta_item + delta_box
                    if delta < -1e-12:
                        counts[a] -= 1
                        counts[cand] += 1
                        assign[col] = cand
                        total += delta
                        improved = True
                        a = cand

            if not improved:
                break

        return assign, total

    starts = []
    seen = set()

    def add_start(assign):
        key = tuple(int(x) for x in assign)
        if key not in seen:
            seen.add(key)
            starts.append(np.array(assign, dtype=np.int64))

    # Per-item best with no box-fee sharing.
    assign1 = []
    for col, item in enumerate(items):
        cands = eligible[col]
        best_k = cands[0]
        best_val = np.inf
        for k in cands:
            val = c[k, item, region] + pen[k, col]
            if val < best_val:
                best_val = val
                best_k = k
        assign1.append(best_k)
    add_start(assign1)

    # Per-item best with equal box-fee sharing.
    m_float = max(1, m)
    assign2 = []
    for col, item in enumerate(items):
        cands = eligible[col]
        best_k = cands[0]
        best_val = np.inf
        for k in cands:
            val = c[k, item, region] + pen[k, col] + b[k, region_b] / m_float
            if val < best_val:
                best_val = val
                best_k = k
        assign2.append(best_k)
    add_start(assign2)

    # Single-facility starts from a small pool of promising facilities.
    pool = {0}
    top_n = 3 if K <= 30 else 2
    for col, item in enumerate(items):
        cands = eligible[col]
        order = sorted(cands, key=lambda k: c[k, item, region] + pen[k, col])
        for k in order[:top_n]:
            pool.add(k)
        order2 = sorted(
            cands,
            key=lambda k: c[k, item, region] + pen[k, col] + b[k, region_b] / m_float,
        )
        for k in order2[:top_n]:
            pool.add(k)

    if len(pool) > 12:
        def facility_base(k):
            total = b[k, region_b]
            for col, item in enumerate(items):
                if k in eligible[col]:
                    total += c[k, item, region] + pen[k, col]
            return total

        ranked = sorted(pool, key=facility_base)
        pool = set(ranked[:12])
        pool.add(0)

    for k in pool:
        ok = True
        for col in range(m):
            if k not in eligible[col]:
                ok = False
                break
        if ok:
            add_start([k] * m)

    best_assign = None
    best_total = np.inf
    for start in starts:
        assign, total = local_search(start)
        if total < best_total - 1e-12:
            best_total = total
            best_assign = assign.copy()

    if best_assign is None:
        best_assign = np.zeros(m, dtype=np.int64)

    return {item: int(best_assign[col]) for col, item in enumerate(items)}


def dispatch(q, j, S, rng, artifact, t, T):
    c, b = _arrays(inst)
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    items = list(inst.order_types[q])
    if not items:
        return {}

    art = _extract_artifact(artifact, K, I)
    if art is not None:
        pref, cap, item_pos, fac_pos, rate_horizon = art
        pen = _compute_penalty_order(
            pref, cap, item_pos, fac_pos, S_arr, items, t, T, rate_horizon
        )
    else:
        pen = np.zeros((K, len(items)), dtype=np.float64)

    return _solve_order_assignment(items, j, S_arr, c, b, pen)