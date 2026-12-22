# DISPATCH_STRATEGY: Decode the presolve fluid-rate artifact into a real-inventory scarcity penalty:
#   future = max(0, rate_horizon - t)
#   penalty = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# Effective per-item cost for a real facility k is c[k,i,j] + penalty.
# Then choose an order-level assignment by combining several simple candidates:
# greedy incremental facility opening with per-order box fees, per-item cheapest without box fees,
# anchored promising facilities (to capture shared box fees for subsets), and fallback.
# Each candidate is improved by bounded single-item moves that account for changes in used-facility box fees.
import numpy as np


def _extract_artifact(inst, artifact, t, T):
    if artifact is None:
        return None

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    K = inst.n_facilities
    I = inst.c.shape[1]

    try:
        pref_raw = data.get("preferred_rate")
        if pref_raw is None:
            return None
        pref = np.array(pref_raw, dtype=np.float64)
        if pref.shape != (K, I):
            return None

        shadow = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow) or shadow < 0.0:
            return None

        rate_horizon = int(data.get("rate_horizon", max(0, int(T) - 1)))
        if rate_horizon < 0 or rate_horizon > int(T):
            return None
        future = max(0, rate_horizon - int(t))

        item_ids = data.get("item_ids")
        if item_ids is None:
            item_cols = np.arange(I, dtype=int)
        else:
            item_arr = np.asarray(item_ids)
            if item_arr.shape != (I,):
                return None
            pos = {int(v): p for p, v in enumerate(item_arr.ravel())}
            item_cols = np.array([pos.get(i, -1) for i in range(I)], dtype=int)
            if np.any(item_cols < 0):
                return None

        facility_ids = data.get("facility_ids")
        if facility_ids is None:
            fac_rows = np.arange(K, dtype=int)
        else:
            fac_arr = np.asarray(facility_ids)
            if fac_arr.shape != (K,):
                return None
            pos = {int(v): p for p, v in enumerate(fac_arr.ravel())}
            fac_rows = np.array([pos.get(k, -1) for k in range(K)], dtype=int)
            if np.any(fac_rows < 0):
                return None

        pref_map = pref[np.ix_(fac_rows, item_cols)]
        pref_map = np.nan_to_num(pref_map, nan=0.0, posinf=0.0, neginf=0.0)
        pref_map = np.clip(pref_map, 0.0, None)

        return {"pref": pref_map, "shadow": shadow, "future": future}
    except Exception:
        return None


def _effective_costs(inst, q, j, S, art):
    items = inst.order_types[q]
    K = inst.n_facilities
    eff = np.full((K, len(items)), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        eff[0, idx] = float(inst.c[0, item, j])

        for k in range(1, K):
            stock = float(S[k, item])
            if stock <= 0.0:
                continue

            base = float(inst.c[k, item, j])
            penalty = 0.0

            if art is not None:
                pref = float(art["pref"][k, item])
                future = float(art["future"])
                if future > 0.0 and pref > 0.0:
                    denom = pref * future
                    penalty = float(art["shadow"]) * max(0.0, 1.0 - stock / denom)

            eff[k, idx] = base + penalty

    return eff


def _assignment_cost(inst, items, j, eff, assign):
    if len(assign) != len(items):
        return np.inf

    used = set()
    total = 0.0

    for idx, item in enumerate(items):
        k = assign.get(item)
        if k is None:
            return np.inf
        val = eff[k, idx]
        if not np.isfinite(val):
            return np.inf
        total += val
        used.add(k)

    for k in used:
        total += float(inst.b[k, j])

    return total


def _greedy_assignment(inst, items, j, eff):
    K = inst.n_facilities
    assign = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = eff[0, idx]
        if 0 not in used:
            best_cost += float(inst.b[0, j])

        for k in range(1, K):
            val = eff[k, idx]
            if not np.isfinite(val):
                continue
            inc = val
            if k not in used:
                inc += float(inst.b[k, j])
            if inc < best_cost - 1e-12:
                best_cost = inc
                best_k = k

        assign[item] = best_k
        used.add(best_k)

    return assign


def _improve_assignment(inst, items, j, eff, assign):
    K = inst.n_facilities
    assign = dict(assign)
    used = set(assign.values())

    max_passes = max(3, min(len(items) * 2, 12))

    for _ in range(max_passes):
        improved = False

        for idx, item in enumerate(items):
            current = assign[item]
            current_count = sum(1 for v in assign.values() if v == current)

            for k in range(K):
                if k == current:
                    continue

                val = eff[k, idx]
                if not np.isfinite(val):
                    continue

                delta = val - eff[current, idx]

                if current_count == 1:
                    delta -= float(inst.b[current, j])
                if k not in used:
                    delta += float(inst.b[k, j])

                if delta < -1e-12:
                    assign[item] = k
                    used = set(assign.values())
                    improved = True
                    break

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    art = _extract_artifact(inst, artifact, t, T)
    eff = _effective_costs(inst, q, j, S, art)
    K = inst.n_facilities
    m = len(items)

    candidates = []

    # 1) Greedy incremental facility opening, then local improvement.
    greedy = _greedy_assignment(inst, items, j, eff)
    candidates.append(_improve_assignment(inst, items, j, eff, greedy))

    # 2) Per-item cheapest without box fees, then local improvement.
    cheapest = {}
    for idx, item in enumerate(items):
        best_k = 0
        best = eff[0, idx]
        for k in range(1, K):
            if np.isfinite(eff[k, idx]) and eff[k, idx] < best - 1e-12:
                best = eff[k, idx]
                best_k = k
        cheapest[item] = best_k
    candidates.append(_improve_assignment(inst, items, j, eff, cheapest))

    # 3) All-fallback, improved locally.
    fallback = {item: 0 for item in items}
    candidates.append(_improve_assignment(inst, items, j, eff, fallback))

    # 4) Anchored promising real facilities. These capture shared box fees when
    #    a real facility serves two or more items of the current order.
    anchored = []
    for k in range(1, K):
        eligible = [idx for idx in range(m) if np.isfinite(eff[k, idx])]
        if len(eligible) < 2:
            continue

        score = 0.0
        for idx in eligible:
            score += max(0.0, eff[0, idx] - eff[k, idx])
        score += float(inst.b[0, j]) - float(inst.b[k, j])
        anchored.append((score, len(eligible), k, eligible))

    anchored.sort(reverse=True, key=lambda x: (x[0], x[1]))
    MAX_ANCHOR_CANDIDATES = 6

    for _, _, k, eligible in anchored[:MAX_ANCHOR_CANDIDATES]:
        anchor_assign = {}
        used = {k}

        for idx in eligible:
            anchor_assign[items[idx]] = k

        for idx, item in enumerate(items):
            if item in anchor_assign:
                continue

            best_k = 0
            best = eff[0, idx]
            if 0 not in used:
                best += float(inst.b[0, j])

            for kk in range(1, K):
                val = eff[kk, idx]
                if not np.isfinite(val):
                    continue
                inc = val
                if kk not in used:
                    inc += float(inst.b[kk, j])
                if inc < best - 1e-12:
                    best = inc
                    best_k = kk

            anchor_assign[item] = best_k
            used.add(best_k)

        candidates.append(_improve_assignment(inst, items, j, eff, anchor_assign))

    best_assign = None
    best_cost = np.inf
    for cand in candidates:
        cost = _assignment_cost(inst, items, j, eff, cand)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = cand

    return best_assign