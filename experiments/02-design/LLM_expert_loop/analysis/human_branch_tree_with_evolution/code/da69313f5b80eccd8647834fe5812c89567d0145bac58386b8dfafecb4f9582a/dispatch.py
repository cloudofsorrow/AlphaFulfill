# DISPATCH_STRATEGY: Decode the artifact's preferred_rate into a per-unit
# inventory penalty for real (facility, item) pairs using
# remaining = max(0, rate_horizon - t). The penalty is
# shadow_cap * max(0, 1 - S / (preferred_rate * remaining)). Then for the
# current order, build adjusted item costs (variable cost + penalty, real
# facilities only if stock is positive). Generate several order-level
# candidates (single-facility, box-aware greedy, local-improved split) and
# return the candidate with the lowest current-order cost including per-order
# box fees.

import numpy as np


def _load_guide(artifact, K, I, T):
    """Validate and map the fixed presolve Artifact into canonical K,I order."""
    if artifact is None:
        return None

    raw = artifact_data(artifact, None)
    if not isinstance(raw, dict):
        return None

    try:
        pref = np.asarray(raw.get("preferred_rate"), dtype=np.float64)
        shadow = float(raw.get("shadow_cap", 0.0))
        horizon_raw = raw.get("rate_horizon", None)
        if horizon_raw is None:
            horizon = max(0, int(T) - 1)
        else:
            horizon = int(horizon_raw)
    except Exception:
        return None

    if pref.ndim != 2 or pref.shape[0] < 1 or pref.shape[1] < 1:
        return None
    if not np.isfinite(shadow) or shadow < 0.0:
        return None

    # Use T to keep the horizon convention consistent with the interface.
    horizon = max(0, min(horizon, max(0, int(T) - 1)))

    pref = np.where(np.isfinite(pref), pref, 0.0)
    pref = np.clip(pref, 0.0, None)

    item_ids = raw.get("item_ids")
    fac_ids = raw.get("facility_ids")

    if isinstance(item_ids, np.ndarray) and item_ids.ndim == 1 and len(item_ids) == pref.shape[1]:
        item_to_idx = {int(x): idx for idx, x in enumerate(item_ids)}
    else:
        item_to_idx = {i: i for i in range(pref.shape[1])}

    if isinstance(fac_ids, np.ndarray) and fac_ids.ndim == 1 and len(fac_ids) == pref.shape[0]:
        fac_to_idx = {int(x): idx for idx, x in enumerate(fac_ids)}
    else:
        fac_to_idx = {k: k for k in range(pref.shape[0])}

    pref_mapped = np.zeros((K, I), dtype=np.float64)
    for k in range(K):
        row = fac_to_idx.get(k)
        if row is None:
            continue
        for i in range(I):
            col = item_to_idx.get(i)
            if col is not None:
                pref_mapped[k, i] = pref[row, col]

    pref_mapped[0, :] = 0.0
    return {
        "pref": pref_mapped,
        "shadow": shadow,
        "horizon": horizon,
    }


def _compute_penalty(guide, S, t):
    """Compute real-facility inventory penalties from Artifact guidance."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    if guide is None:
        return penalty

    remaining = max(0, int(guide["horizon"]) - int(t))
    shadow = float(guide["shadow"])
    if remaining <= 0 or shadow <= 0.0:
        return penalty

    pref = guide["pref"]
    denom = pref[1:, :] * remaining
    stock = S[1:, :]
    mask = (stock > 1e-12) & (denom > 1e-12)

    if np.any(mask):
        denom_safe = np.where(mask, denom, 1.0)
        ratio = np.where(mask, stock / denom_safe, 1.0)
        short = np.clip(1.0 - ratio, 0.0, None)
        penalty[1:, :] = shadow * np.where(mask, short, 0.0)

    return penalty


def _greedy_box(items, item_costs, b, j, order=None):
    """Box-aware greedy assignment for one candidate allocation."""
    K = item_costs[0].shape[0]
    idxs = list(range(len(items))) if order is None else order
    used = set()
    alloc = {}

    for idx in idxs:
        costs = item_costs[idx]
        best_k = 0
        best_val = np.inf

        for k in range(K):
            if not np.isfinite(costs[k]):
                continue
            val = float(costs[k])
            if k not in used:
                val += float(b[k, j])

            if val < best_val - 1e-12:
                best_val = val
                best_k = k

        alloc[items[idx]] = int(best_k)
        used.add(int(best_k))

    return alloc


def _local_improve(alloc, items, item_costs, b, j, max_passes=3):
    """One-item-conditional improvement accounting for shared box fees."""
    alloc = {it: int(kk) for it, kk in alloc.items()}
    K = item_costs[0].shape[0]

    for _ in range(max_passes):
        changed = False

        for idx, item in enumerate(items):
            old = int(alloc.get(item, 0))

            used_others = set()
            for it2 in items:
                if it2 != item:
                    used_others.add(int(alloc.get(it2, 0)))

            best_k = old
            best_val = float(item_costs[idx][old])
            if old not in used_others:
                best_val += float(b[old, j])

            for k in range(K):
                if not np.isfinite(item_costs[idx][k]):
                    continue
                val = float(item_costs[idx][k])
                if k not in used_others:
                    val += float(b[k, j])

                if val < best_val - 1e-12:
                    best_val = val
                    best_k = k

            if best_k != old:
                alloc[item] = int(best_k)
                changed = True

        if not changed:
            break

    return alloc


def _evaluate_alloc(alloc, items, c, b, j, penalty, S):
    """Exact current-order cost of a complete allocation, including box fees."""
    used = set()
    total = 0.0

    for it in items:
        kk = int(alloc.get(it, 0))
        if kk != 0 and S[kk, it] <= 1e-12:
            return np.inf

        total += float(c[kk, it, j])
        if kk != 0:
            total += float(penalty[kk, it])
        used.add(kk)

    for kk in used:
        total += float(b[kk, j])

    return total


def dispatch(q, j, S, rng, artifact, t, T):
    """Return a complete item-to-facility allocation for order (q, j)."""
    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    items = list(inst.order_types[q])
    if not items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    guide = _load_guide(artifact, K, I, T)
    penalty = _compute_penalty(guide, S_arr, t)

    # Adjusted per-item costs. Real facilities are feasible only with stock > 0.
    item_costs = []
    for item in items:
        costs = np.full(K, np.inf, dtype=np.float64)
        for k in range(K):
            if k == 0:
                costs[k] = float(c[0, item, j])
            elif S_arr[k, item] > 1e-12:
                costs[k] = float(c[k, item, j]) + float(penalty[k, item])
        item_costs.append(costs)

    candidates = []

    # Single-facility candidates (often strong because of per-order box fees).
    for k in range(K):
        if k == 0 or all(S_arr[k, item] > 1e-12 for item in items):
            candidates.append({item: k for item in items})

    # Independent best item costs, then locally improved.
    alloc_ind = {}
    for idx, item in enumerate(items):
        costs = item_costs[idx]
        k = int(np.argmin(costs))
        if not np.isfinite(costs[k]):
            k = 0
        alloc_ind[item] = k
    candidates.append(alloc_ind)
    candidates.append(_local_improve(alloc_ind, items, item_costs, b, j))

    # Box-aware greedy in two item orders.
    alloc_greedy = _greedy_box(items, item_costs, b, j)
    candidates.append(alloc_greedy)
    candidates.append(_local_improve(alloc_greedy, items, item_costs, b, j))

    spreads = []
    for idx, costs in enumerate(item_costs):
        finite_vals = np.sort(costs[np.isfinite(costs)])
        if len(finite_vals) >= 2:
            spreads.append(float(finite_vals[1] - finite_vals[0]))
        else:
            spreads.append(0.0)
    order_spread = sorted(range(len(items)), key=lambda idx: spreads[idx], reverse=True)

    alloc_greedy2 = _greedy_box(items, item_costs, b, j, order=order_spread)
    candidates.append(alloc_greedy2)
    candidates.append(_local_improve(alloc_greedy2, items, item_costs, b, j))

    best_alloc = None
    best_cost = np.inf

    for alloc in candidates:
        if len(alloc) != len(items):
            continue

        fixed = {}
        for item in items:
            kk = int(alloc.get(item, 0))
            if kk != 0 and S_arr[kk, item] <= 1e-12:
                kk = 0
            fixed[item] = kk

        val = _evaluate_alloc(fixed, items, c, b, j, penalty, S_arr)
        if val < best_cost:
            best_cost = val
            best_alloc = fixed

    if best_alloc is None:
        best_alloc = {item: 0 for item in items}

    return {item: int(best_alloc[item]) for item in items}