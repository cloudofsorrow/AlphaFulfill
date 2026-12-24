# DISPATCH_STRATEGY:
# 1. Decode the fixed Artifact into a per-unit scarcity penalty for each real
#    facility-item pair:
#       penalty = cap * max(0, 1 - S / (rate * remaining_periods)).
# 2. Add that penalty to the real-facility item cost for the current order.
# 3. Solve the resulting order-level facility-location problem jointly for all
#    items in the order, paying each used facility's per-order box fee once.
#    Exact subset enumeration is used for up to 12 real facilities; otherwise a
#    controlled local search over promising facility subsets is used.

import numpy as np


def _load_penalty(inst, t, T, S_np, artifact):
    """Extract the calibrated scarcity penalty table from the artifact."""
    K, I = S_np.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return penalty

    main = data.get("scarcity_curve")
    if main is None:
        return penalty

    try:
        curve = np.asarray(main, dtype=np.float64)
    except Exception:
        return penalty

    if curve.ndim != 3 or curve.shape[0] < 2:
        return penalty

    R_art = int(curve.shape[1])
    I_art = int(curve.shape[2])
    if R_art <= 0 or I_art <= 0:
        return penalty

    try:
        fac_ids = np.asarray(data.get("facility_ids"), dtype=np.int64)
    except Exception:
        fac_ids = np.arange(1, R_art + 1, dtype=np.int64)
    if fac_ids.shape != (R_art,):
        fac_ids = np.arange(1, R_art + 1, dtype=np.int64)

    try:
        item_ids = np.asarray(data.get("item_ids"), dtype=np.int64)
    except Exception:
        item_ids = np.arange(I_art, dtype=np.int64)
    if item_ids.shape != (I_art,):
        item_ids = np.arange(I_art, dtype=np.int64)

    rem = max(1, int(T) - int(t))

    for ra in range(R_art):
        k = int(fac_ids[ra])
        if k <= 0 or k >= K:
            continue

        for ia in range(I_art):
            i = int(item_ids[ia])
            if i < 0 or i >= I:
                continue

            rate = float(curve[0, ra, ia])
            cap = float(curve[1, ra, ia])

            if not np.isfinite(rate):
                rate = 0.0
            if not np.isfinite(cap) or cap <= 0.0:
                continue

            stock = max(0.0, float(S_np[k, i]))

            if rate <= 1e-12:
                # Degenerate malformed rate: positive stock means no scarcity.
                scarcity = 0.0 if stock > 0 else 1.0
                penalty[k, i] = cap * scarcity
            else:
                ratio = stock / (rate * rem)
                penalty[k, i] = cap * max(0.0, 1.0 - ratio)

    return penalty


def _evaluate_mask(mask, real_costs, fallback_costs, b_real, b0):
    """Return (best_cost, use_fallback) for a fixed subset of real facilities."""
    n = len(fallback_costs)
    bits = []
    box = 0.0

    sub = mask
    while sub:
        lsb = sub & -sub
        r = lsb.bit_length() - 1
        bits.append(r)
        box += b_real[r]
        sub ^= lsb

    # Option A: no fallback. Every item must go to a real facility in mask.
    total_no = box
    feasible_no = True

    # Option B: fallback available; b0 is paid once if fallback is used.
    total_with = box + b0

    for i in range(n):
        min_real = float("inf")
        for r in bits:
            v = real_costs[i][r]
            if v < min_real:
                min_real = v

        fb = fallback_costs[i]

        if min_real == float("inf"):
            feasible_no = False
        else:
            total_no += min_real

        total_with += min(min_real, fb)

    if feasible_no and total_no < total_with - 1e-9:
        return total_no, False
    return total_with, True


def _optimize_exact(real_costs, fallback_costs, b_real, b0):
    """Exact subset enumeration for a small number of real facilities."""
    R = len(b_real)
    best_mask = 0
    best_use_fallback = True
    best_total = float("inf")

    for mask in range(1 << R):
        total, use_fallback = _evaluate_mask(
            mask, real_costs, fallback_costs, b_real, b0
        )
        if total < best_total - 1e-9:
            best_total = total
            best_mask = mask
            best_use_fallback = use_fallback

    return best_mask, best_use_fallback, best_total


def _optimize_heuristic(real_costs, fallback_costs, b_real, b0):
    """Local search over top real facilities for larger facility counts."""
    n = len(fallback_costs)
    R = len(b_real)

    # Gather the top-5 real facilities per item by variable + scarcity cost.
    top_lists = []
    top_set = set()
    for i in range(n):
        row = []
        for r in range(R):
            v = real_costs[i][r]
            if np.isfinite(v):
                row.append((float(v), r))
        row.sort(key=lambda x: x[0])
        row = row[:5]
        top_lists.append(row)
        for _, r in row:
            top_set.add(r)

    candidate_masks = {0}
    for r in top_set:
        candidate_masks.add(1 << r)

    # Unions of the k-th best facility for each item.
    for take in (1, 2, 3):
        union = 0
        for i in range(n):
            if len(top_lists[i]) >= take:
                union |= 1 << top_lists[i][take - 1][1]
        candidate_masks.add(union)

    if 0 < len(top_set) <= 40:
        union = 0
        for r in top_set:
            union |= 1 << r
        candidate_masks.add(union)

    best_mask = 0
    best_use_fallback = True
    best_total = float("inf")

    # Evaluate all generated candidates.
    for mask in candidate_masks:
        total, use_fallback = _evaluate_mask(
            mask, real_costs, fallback_costs, b_real, b0
        )
        if total < best_total - 1e-9:
            best_total = total
            best_mask = mask
            best_use_fallback = use_fallback

    # Greedy local search.
    for start_mask in (0, best_mask):
        current = start_mask
        current_total, current_use = _evaluate_mask(
            current, real_costs, fallback_costs, b_real, b0
        )

        # Add facilities.
        for _ in range(18):
            add_mask = None
            add_total = float("inf")
            add_use = None

            for r in top_set:
                if current & (1 << r):
                    continue
                cand = current | (1 << r)
                total, use_fallback = _evaluate_mask(
                    cand, real_costs, fallback_costs, b_real, b0
                )
                if total < add_total - 1e-9:
                    add_total = total
                    add_mask = cand
                    add_use = use_fallback

            if add_mask is None or add_total >= current_total - 1e-9:
                break

            current = add_mask
            current_total = add_total
            current_use = add_use

            if current_total < best_total - 1e-9:
                best_total = current_total
                best_mask = current
                best_use_fallback = current_use

        # Remove facilities while it improves the current solution.
        while True:
            rem_mask = None
            rem_total = current_total
            rem_use = current_use

            sub = current
            while sub:
                lsb = sub & -sub
                r = lsb.bit_length() - 1
                cand = current ^ (1 << r)
                total, use_fallback = _evaluate_mask(
                    cand, real_costs, fallback_costs, b_real, b0
                )
                if total < rem_total - 1e-9:
                    rem_total = total
                    rem_mask = cand
                    rem_use = use_fallback
                sub ^= lsb

            if rem_mask is None:
                break

            current = rem_mask
            current_total = rem_total
            current_use = rem_use

            if current_total < best_total - 1e-9:
                best_total = current_total
                best_mask = current
                best_use_fallback = current_use

    return best_mask, best_use_fallback, best_total


def _assign_from_mask(mask, use_fallback, real_costs, fallback_costs, items):
    """Translate a chosen real-facility subset into a concrete item->facility map."""
    assignment = {}

    for idx, item in enumerate(items):
        best_r = -1
        best_real = float("inf")

        sub = mask
        while sub:
            lsb = sub & -sub
            r = lsb.bit_length() - 1
            v = real_costs[idx][r]
            if v < best_real - 1e-9:
                best_real = v
                best_r = r
            sub ^= lsb

        if use_fallback and fallback_costs[idx] <= best_real + 1e-9:
            assignment[item] = 0
        else:
            if best_r < 0:
                assignment[item] = 0
            else:
                assignment[item] = best_r + 1

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_np = np.asarray(S)
    K, I = S_np.shape
    R = K - 1

    penalty = _load_penalty(inst, t, T, S_np, artifact)

    fallback_costs = []
    real_costs = []

    for item in items:
        fallback_costs.append(float(inst.c[0, item, j]))

        row = []
        for k in range(1, K):
            if S_np[k, item] > 0:
                row.append(float(inst.c[k, item, j]) + float(penalty[k, item]))
            else:
                row.append(float("inf"))
        real_costs.append(row)

    b_real = [float(inst.b[k, j]) for k in range(1, K)]
    b0 = float(inst.b[0, j])

    if R == 0:
        return {item: 0 for item in items}

    if R <= 12:
        mask, use_fallback, _ = _optimize_exact(
            real_costs, fallback_costs, b_real, b0
        )
    else:
        mask, use_fallback, _ = _optimize_heuristic(
            real_costs, fallback_costs, b_real, b0
        )

    return _assign_from_mask(mask, use_fallback, real_costs, fallback_costs, items)