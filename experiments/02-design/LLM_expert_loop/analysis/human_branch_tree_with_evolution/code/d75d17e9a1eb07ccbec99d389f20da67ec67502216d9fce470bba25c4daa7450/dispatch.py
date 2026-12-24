# DISPATCH_STRATEGY:
# Build an order-level fixed-charge cost model for the current order. For each
# feasible real facility-item assignment, add the variable shipping cost plus a
# scarcity penalty decoded from the artifact:
#   penalty = cap * max(0, 1 - S / (rate * remaining_periods)).
# Facility 0 is always feasible, has no scarcity penalty, and pays its normal
# variable cost. Then solve the order-level facility-location problem with
# per-order box fees b[k,j] charged once per used facility. Small orders use an
# exact subset DP; larger orders use a greedy + local-improvement heuristic.
# The resulting allocation never assigns a real facility with zero stock.

import numpy as np


def _load_artifact_tables(inst, artifact):
    K, I = inst.S.shape
    rates = np.zeros((K, I), dtype=np.float64)
    caps = np.zeros((K, I), dtype=np.float64)

    try:
        data = artifact_data(artifact, None)
    except NameError:
        data = getattr(artifact, "data", None)

    if not isinstance(data, dict):
        return rates, caps

    curve = data.get("scarcity_curve")
    if curve is None:
        return rates, caps

    try:
        arr = np.asarray(curve, dtype=np.float64)
    except Exception:
        return rates, caps

    if arr.ndim != 3 or arr.shape[0] < 2:
        return rates, caps

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1e12)

    R = arr.shape[1]
    Icurve = arr.shape[2]

    fac_ids = data.get("facility_ids")
    if fac_ids is not None:
        try:
            fac_ids = [int(x) for x in fac_ids]
            if len(fac_ids) == R:
                fac_map = {f: r for r, f in enumerate(fac_ids)}
            else:
                fac_map = {r + 1: r for r in range(R)}
        except Exception:
            fac_map = {r + 1: r for r in range(R)}
    else:
        fac_map = {r + 1: r for r in range(R)}

    item_ids = data.get("item_ids")
    if item_ids is not None:
        try:
            item_ids = [int(x) for x in item_ids]
            if len(item_ids) == Icurve:
                item_map = {i: c for c, i in enumerate(item_ids)}
            else:
                item_map = {i: i for i in range(Icurve)}
        except Exception:
            item_map = {i: i for i in range(Icurve)}
    else:
        item_map = {i: i for i in range(Icurve)}

    for k in range(1, K):
        r = fac_map.get(k)
        if r is None or r >= R:
            continue
        for i in range(I):
            cidx = item_map.get(i)
            if cidx is None or cidx >= Icurve:
                continue
            rates[k, i] = arr[0, r, cidx]
            caps[k, i] = arr[1, r, cidx]

    return rates, caps


def _build_effective_costs(inst, S, t, T, items, j, rates, caps):
    K, I = inst.S.shape
    INF = 1e100

    c = np.nan_to_num(
        np.asarray(inst.c, dtype=np.float64), nan=1e9, posinf=1e9, neginf=0.0
    )
    b = np.nan_to_num(
        np.asarray(inst.b, dtype=np.float64), nan=0.0, posinf=1e9, neginf=0.0
    )
    Sarr = np.nan_to_num(np.asarray(S, dtype=np.float64), nan=0.0)

    m = len(items)
    costs = np.full((m, K), INF, dtype=np.float64)
    box = np.zeros(K, dtype=np.float64)

    for k in range(K):
        try:
            if b.ndim >= 2 and k < b.shape[0] and j < b.shape[1]:
                bval = b[k, j]
            elif b.ndim == 1 and k < b.shape[0]:
                bval = b[k]
            else:
                bval = 0.0
        except Exception:
            bval = 0.0
        box[k] = bval if (np.isfinite(bval) and bval >= 0.0) else 0.0

    rem = float(max(1, T - t))

    for col, item in enumerate(items):
        for k in range(K):
            try:
                if c.ndim >= 3:
                    cval = c[k, item, j]
                elif c.ndim == 2:
                    cval = c[k, item]
                else:
                    cval = c[k]
            except Exception:
                cval = 1e9

            if not np.isfinite(cval):
                cval = 1e9

            if k == 0:
                costs[col, 0] = cval
                continue

            stock = Sarr[k, item]
            if stock <= 1e-12:
                continue

            rate = rates[k, item]
            cap = caps[k, item]

            if cap > 0 and rate > 0:
                ratio = max(0.0, 1.0 - stock / (rate * rem))
                pen = cap * ratio
            elif cap > 0 and rate <= 0:
                pen = cap
            else:
                pen = 0.0

            pen = max(0.0, min(cap, pen))
            costs[col, k] = cval + pen

    # Fallback must always exist; if the instance data is corrupt, use a large
    # but finite value so every item can still be assigned.
    for col in range(m):
        if not np.isfinite(costs[col, 0]) or costs[col, 0] >= INF * 0.5:
            costs[col, 0] = 1e9

    return costs, box


def _dp_fixed_charge(m, costs, box):
    INF = 1e100
    K = len(box)
    full = (1 << m) - 1

    dp = [INF] * (full + 1)
    dp[0] = 0.0
    parent = [None] * (full + 1)

    for k in range(K):
        sub_cost = [0.0] * (full + 1)
        for sub in range(1, full + 1):
            lsb = sub & -sub
            idx = lsb.bit_length() - 1
            val = sub_cost[sub ^ lsb] + costs[idx][k]
            sub_cost[sub] = min(val, INF)

        for sub in range(1, full + 1):
            if sub_cost[sub] < INF:
                sub_cost[sub] += box[k]
                if sub_cost[sub] > INF:
                    sub_cost[sub] = INF

        ndp = dp[:]
        ndp_parent = parent[:]

        for prev in range(full + 1):
            base = dp[prev]
            if base >= INF * 0.5:
                continue

            rem = full ^ prev
            sub = rem
            while sub:
                val = base + sub_cost[sub]
                new_mask = prev | sub
                if val < ndp[new_mask]:
                    ndp[new_mask] = val
                    ndp_parent[new_mask] = (prev, k, sub)
                sub = (sub - 1) & rem

        dp, parent = ndp, ndp_parent

    if dp[full] >= INF * 0.5:
        return None

    assign = [0] * m
    mask = full
    while mask:
        prev, k, sub = parent[mask]
        s = sub
        while s:
            lsb = s & -s
            idx = lsb.bit_length() - 1
            assign[idx] = k
            s ^= lsb
        mask = prev

    return assign


def _heuristic_fixed_charge(m, costs, box, rng=None):
    INF = 1e100
    K = len(box)

    finite_counts = []
    min_costs = []
    for i in range(m):
        vals = [
            costs[i][k]
            for k in range(K)
            if np.isfinite(costs[i][k]) and costs[i][k] < INF * 0.5
        ]
        finite_counts.append(len(vals))
        min_costs.append(min(vals) if vals else INF)

    item_orders = [
        list(range(m)),
        sorted(range(m), key=lambda i: (finite_counts[i], min_costs[i])),
        sorted(range(m), key=lambda i: (min_costs[i], -finite_counts[i])),
        sorted(range(m), key=lambda i: (-min_costs[i], finite_counts[i])),
        list(reversed(range(m))),
    ]

    if rng is not None and m > 1:
        shuf = list(range(m))
        rng.shuffle(shuf)
        item_orders.append(shuf)

    def improve(assign):
        total, opened = 0.0, set()
        for i in range(m):
            total += costs[i][assign[i]]
            opened.add(assign[i])
        for k in opened:
            total += box[k]

        improved = True
        while improved:
            improved = False
            opened = set(assign)
            total = sum(costs[i][assign[i]] for i in range(m)) + sum(
                box[k] for k in opened
            )

            for i in range(m):
                old_k = assign[i]
                for k in range(K):
                    if k == old_k:
                        continue
                    cval = costs[i][k]
                    if not np.isfinite(cval) or cval >= INF * 0.5:
                        continue

                    trial = assign[:]
                    trial[i] = k
                    trial_opened = set(trial)

                    new_total = total + cval - costs[i][old_k]
                    if old_k not in trial_opened:
                        new_total -= box[old_k]
                    if k not in opened:
                        new_total += box[k]

                    if new_total < total - 1e-12:
                        assign = trial
                        total = new_total
                        improved = True
                        break
                if improved:
                    break

        return assign, total

    best_assign = [0] * m
    best_val = INF

    for order in item_orders:
        assign = [0] * m
        opened = set()
        total = 0.0

        for i in order:
            best_k = -1
            best_inc = INF

            for k in range(K):
                cval = costs[i][k]
                if not np.isfinite(cval) or cval >= INF * 0.5:
                    continue

                inc = cval
                if k not in opened:
                    inc += box[k]

                # Tie-break slightly prefers using a real facility over fallback.
                if inc < best_inc - 1e-12 or (
                    abs(inc - best_inc) <= 1e-12 and k > 0 and best_k == 0
                ):
                    best_inc = inc
                    best_k = k

            if best_k < 0:
                best_k = 0
                best_inc = costs[i][0] + (box[0] if 0 not in opened else 0.0)

            assign[i] = best_k
            opened.add(best_k)
            total += best_inc

        assign, total = improve(assign)
        if total < best_val - 1e-12:
            best_val = total
            best_assign = assign[:]

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    rates, caps = _load_artifact_tables(inst, artifact)
    costs, box = _build_effective_costs(inst, S, t, T, items, j, rates, caps)

    m = len(items)
    K = costs.shape[1]

    use_exact_dp = False
    if m <= 10:
        est_ops = K * (3 ** m)
        if est_ops <= 500_000:
            use_exact_dp = True

    assign = None
    if use_exact_dp:
        assign = _dp_fixed_charge(m, costs, box)

    if assign is None:
        assign = _heuristic_fixed_charge(m, costs, box, rng)

    # Safety: ensure every item has a valid facility index.
    for idx in range(m):
        if not isinstance(assign[idx], int) or assign[idx] < 0 or assign[idx] >= K:
            assign[idx] = 0

    return {items[i]: int(assign[i]) for i in range(m)}