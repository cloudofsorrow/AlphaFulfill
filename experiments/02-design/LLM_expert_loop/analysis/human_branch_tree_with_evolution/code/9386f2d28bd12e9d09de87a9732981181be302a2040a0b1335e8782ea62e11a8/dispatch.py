# DISPATCH_STRATEGY:
#
# The fixed presolve artifact stores expected future per-item usage rates
# (preferred_rate) plus a shadow_cap and the exact rate_horizon used to
# encode them.  For each real facility-item pair we convert stock left
# relative to preferred_rate * remaining into an approximate marginal
# inventory penalty:
#
#   penalty = shadow_cap * max(0, 1 - stock / (preferred_rate * remaining))
#
# where remaining = max(1, rate_horizon - t), so this matches the presolve
# convention T-t-1 at t=0.  Facility 0 has no capacity penalty.
#
# The decision is order-level: it minimizes variable cost plus the current
# order's per-facility box fee.  We build a fast greedy assignment, also
# evaluate the best single-facility assignment, and then run a bounded
# local improvement that merges facilities and moves individual items.
# The artifact is the primary scarcity signal in normal operation; fallback
# only occurs for missing/corrupted artifacts and uses zero penalties.

import numpy as np


def _extract_artifact_guidance(data, K, I, T, t):
    """Return (preferred_rate, shadow_cap, remaining) or (None, None, None)."""
    if not isinstance(data, dict):
        return None, None, None

    try:
        pref_raw = data.get("preferred_rate")
        if pref_raw is None:
            return None, None, None

        pref = np.asarray(pref_raw, dtype=np.float64)
        if pref.shape != (K, I):
            return None, None, None

        shadow_cap = float(data.get("shadow_cap", 0.0))
        horizon = int(data.get("rate_horizon", T - 1))

        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            return None, None, None
        if not np.isfinite(pref).all():
            return None, None, None

        # The fixed presolve stores canonical index arrays.  Validate rather
        # than silently assuming a different positional schema.
        item_ids = data.get("item_ids")
        if item_ids is not None:
            iids = np.asarray(item_ids)
            if iids.shape != (I,) or not np.array_equal(iids, np.arange(I)):
                return None, None, None

        facility_ids = data.get("facility_ids")
        if facility_ids is not None:
            fids = np.asarray(facility_ids)
            if fids.shape != (K,) or not np.array_equal(fids, np.arange(K)):
                return None, None, None

        remaining = max(1, horizon - int(t))
        return pref, shadow_cap, remaining
    except Exception:
        return None, None, None


def _assignment_cost(assign, items, idx_by_item, item_unit, box):
    """Cost of an assignment for the current order."""
    total = 0.0
    used = set()

    for it in items:
        k = int(assign[int(it)])
        pos = idx_by_item[int(it)]
        u = item_unit[k, pos]
        if not np.isfinite(u):
            return np.inf
        total += u
        used.add(k)

    for k in used:
        total += box[k]

    return total


def _greedy_assign(order_positions, items, item_unit, box):
    """Greedy order-level assignment, including the current order's box fee."""
    K = item_unit.shape[0]
    assign = {}
    used = set()

    for pos in order_positions:
        it = int(items[pos])
        best_k = 0
        best_val = np.inf

        for k in range(K):
            u = item_unit[k, pos]
            if not np.isfinite(u):
                continue

            add_box = 0.0 if k in used else box[k]
            val = u + add_box

            if val < best_val - 1e-12 or (
                abs(val - best_val) <= 1e-12 and best_k == 0 and k > 0
            ):
                best_val = val
                best_k = k

        if not np.isfinite(best_val):
            best_k = 0

        assign[it] = int(best_k)
        used.add(int(best_k))

    return assign


def _single_facility_best(items, item_unit, box):
    """Cheapest assignment that sends the whole order to one facility."""
    K = item_unit.shape[0]
    best_assign = None
    best_cost = np.inf

    for k in range(K):
        assign = {}
        cost = float(box[k])
        valid = True

        for pos, it in enumerate(items):
            u = item_unit[k, pos]
            if not np.isfinite(u):
                valid = False
                break
            cost += u
            assign[int(it)] = k

        if valid and cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign


def _improve_assignment(assign, items, idx_by_item, item_unit, box):
    """Bounded local search: merge whole facilities, then move items."""
    current = assign.copy()
    K = item_unit.shape[0]

    # Pass 1: merge all items from one used facility into another.
    for _ in range(2):
        improved = False
        best_cost = _assignment_cost(current, items, idx_by_item, item_unit, box)
        used = sorted(set(int(v) for v in current.values()))

        for k in used:
            items_k = [it for it in items if int(current[int(it)]) == k]
            if not items_k:
                continue

            for l in range(K):
                if l == k:
                    continue

                valid = True
                for it in items_k:
                    pos = idx_by_item[int(it)]
                    if not np.isfinite(item_unit[l, pos]):
                        valid = False
                        break
                if not valid:
                    continue

                new_assign = current.copy()
                for it in items_k:
                    new_assign[int(it)] = l

                new_cost = _assignment_cost(new_assign, items, idx_by_item, item_unit, box)
                if new_cost < best_cost - 1e-12:
                    current = new_assign
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    # Pass 2: single-item moves, which can also close an opened facility.
    for _ in range(2):
        improved = False
        best_cost = _assignment_cost(current, items, idx_by_item, item_unit, box)

        for it in items:
            old_k = int(current[int(it)])
            pos = idx_by_item[int(it)]
            best_k = old_k
            best_local = best_cost

            for l in range(K):
                if l == old_k:
                    continue
                if not np.isfinite(item_unit[l, pos]):
                    continue

                new_assign = current.copy()
                new_assign[int(it)] = l
                new_cost = _assignment_cost(new_assign, items, idx_by_item, item_unit, box)

                if new_cost < best_local - 1e-12:
                    best_k = l
                    best_local = new_cost

            if best_k != old_k:
                new_assign = current.copy()
                new_assign[int(it)] = best_k
                current = new_assign
                improved = True
                break

        if not improved:
            break

    return current


def dispatch(q, j, S, rng, artifact, t, T):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    live_S = np.asarray(S, dtype=np.float64)

    K, I = live_S.shape
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    # Primary guidance: fixed presolve artifact.
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    pref, shadow_cap, remaining = _extract_artifact_guidance(data, K, I, T, t)

    if pref is None:
        # Corrupted or absent artifact: fall back to zero capacity penalties.
        pref = np.zeros((K, I), dtype=np.float64)
        shadow_cap = 0.0
        remaining = max(1, int(T) - int(t) - 1)

    n = len(items)
    idx_by_item = {items[pos]: pos for pos in range(n)}

    # Per-item unit cost = variable cost + scarcity penalty.
    item_unit = np.zeros((K, n), dtype=np.float64)

    for pos, it in enumerate(items):
        item_unit[0, pos] = float(c[0, it, j])

        for k in range(1, K):
            stock = float(live_S[k, it])
            if not np.isfinite(stock) or stock <= 0.0:
                item_unit[k, pos] = np.inf
                continue

            p = float(pref[k, it])
            penalty = 0.0

            if shadow_cap > 0.0 and p > 1e-12:
                target = p * remaining
                if target > 0.0:
                    ratio = stock / target
                    if ratio < 1.0:
                        penalty = shadow_cap * (1.0 - ratio)

            item_unit[k, pos] = float(c[k, it, j]) + penalty

    box = np.zeros(K, dtype=np.float64)
    for k in range(K):
        box[k] = float(b[k, j])

    # Candidate assignments.
    candidates = []

    original_order = list(range(n))
    candidates.append(_improve_assignment(
        _greedy_assign(original_order, items, item_unit, box),
        items, idx_by_item, item_unit, box
    ))

    if n > 1:
        savings = []
        for pos in range(n):
            base0 = item_unit[0, pos] + box[0]
            real_vals = [
                item_unit[k, pos] + box[k]
                for k in range(1, K)
                if np.isfinite(item_unit[k, pos])
            ]
            best_real = min(real_vals) if real_vals else np.inf

            if np.isfinite(base0) and np.isfinite(best_real):
                s = base0 - best_real
            else:
                s = -1e300

            savings.append((s, pos))

        sorted_order = [pos for _, pos in sorted(savings, key=lambda x: -x[0])]
        candidates.append(_improve_assignment(
            _greedy_assign(sorted_order, items, item_unit, box),
            items, idx_by_item, item_unit, box
        ))

    single_assign = _single_facility_best(items, item_unit, box)
    if single_assign is not None:
        candidates.append(_improve_assignment(
            single_assign, items, idx_by_item, item_unit, box
        ))

    best_assign = candidates[0]
    best_cost = _assignment_cost(best_assign, items, idx_by_item, item_unit, box)

    for cand in candidates[1:]:
        cost = _assignment_cost(cand, items, idx_by_item, item_unit, box)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = cand

    return {it: int(best_assign[it]) for it in items}