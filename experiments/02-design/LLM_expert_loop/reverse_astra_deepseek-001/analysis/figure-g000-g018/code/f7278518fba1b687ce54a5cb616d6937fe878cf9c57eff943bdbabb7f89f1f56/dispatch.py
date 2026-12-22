# DISPATCH_STRATEGY: Interpolate the artifact's finite-horizon inventory bids at
# h=T-t-1 and live stock, then minimize shipping-plus-bids and per-order box
# charges jointly. Use exact bounded-size dynamic programs, otherwise bounded
# multistart consolidation/search. Invalid artifact entries receive zero bids.

def _sv_bids(data, items, S, K, I, h):
    bids = {}
    if not isinstance(data, dict) or h <= 0:
        return bids
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "stochastic_inventory_values_v1":
        return bids

    horizons = data.get("horizon_knots")
    curves = data.get("curves")
    if not isinstance(horizons, (tuple, list)) or not 1 <= len(horizons) <= 128:
        return bids
    if not isinstance(curves, (tuple, list)) or len(curves) > 4096:
        return bids
    if any(type(x) is not int or x < 0 for x in horizons):
        return bids
    if horizons[0] != 0:
        return bids
    if any(horizons[a] >= horizons[a + 1] for a in range(len(horizons) - 1)):
        return bids

    h = min(h, horizons[-1])
    if h == 0:
        return bids
    H = len(horizons)
    hh = 0
    while hh < H - 1 and horizons[hh] < h:
        hh += 1
    hl = max(0, hh - 1)
    hw = (
        (h - horizons[hl]) / (horizons[hh] - horizons[hl])
        if hh != hl else 0.0
    )
    wanted = set(items)
    infinity = float("inf")

    for record in curves:
        if not isinstance(record, (tuple, list)) or len(record) != 4:
            continue
        resource, stocks, unit, packed = record
        if type(resource) is not int or not I <= resource < K * I:
            continue
        k, i = divmod(resource, I)
        if i not in wanted:
            continue
        if not isinstance(stocks, (tuple, list)) or not 1 <= len(stocks) <= 256:
            continue
        if type(unit) not in (int, float) or not 0.0 < unit < infinity:
            continue
        if not isinstance(packed, (bytes, bytearray)):
            continue
        L = len(stocks)
        if len(packed) != 2 * H * L:
            continue
        if any(type(x) is not int or x <= 0 for x in stocks):
            continue
        if any(stocks[a] >= stocks[a + 1] for a in range(L - 1)):
            continue

        s = float(S[k, i])
        if not s > 0.0 or s > stocks[-1]:
            continue
        s = max(1.0, s)
        sh = 0
        while sh < L - 1 and stocks[sh] < s:
            sh += 1
        sl = max(0, sh - 1)

        # Only numeric corruption of a particular record is discarded.
        try:
            sw = (
                (s - stocks[sl]) / (stocks[sh] - stocks[sl])
                if sh != sl else 0.0
            )
            o00 = 2 * (hl * L + sl)
            o01 = 2 * (hl * L + sh)
            o10 = 2 * (hh * L + sl)
            o11 = 2 * (hh * L + sh)
            v00 = packed[o00] + 256 * packed[o00 + 1]
            v01 = packed[o01] + 256 * packed[o01 + 1]
            v10 = packed[o10] + 256 * packed[o10 + 1]
            v11 = packed[o11] + 256 * packed[o11 + 1]
            low = (1.0 - sw) * v00 + sw * v01
            high = (1.0 - sw) * v10 + sw * v11
            bid = unit * ((1.0 - hw) * low + hw * high)
        except OverflowError:
            continue

        if 0.0 <= bid < infinity:
            bids[resource] = bid
    return bids


def _sv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _sv_improve(rows, fees, initial, targets, rounds):
    best_plan = tuple(initial)
    best_cost = _sv_cost(rows, fees, best_plan)
    infinity = float("inf")

    for _ in range(rounds):
        current = best_plan
        current_cost = best_cost
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Exact single-item deltas account for opening and closing boxes.
        for a, old in enumerate(current):
            old_variable = rows[a][old]
            closing_credit = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                value = current_cost + variable - old_variable - closing_credit
                if k not in groups:
                    value += fees[k]
                if value < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    best_plan = tuple(proposal)
                    best_cost = _sv_cost(rows, fees, best_plan)

        popular = sorted(groups, key=lambda k: (-len(groups[k]), k))[:12]
        local_targets = tuple(dict.fromkeys(tuple(targets) + (0,) + tuple(popular)))

        # Open/consolidate into one facility, including coordinated closures.
        for k in local_targets:
            proposal = list(current)
            for old, indices in groups.items():
                if old == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old])
                    for a in indices if k in rows[a]
                ]
                chosen = [a for a, delta in eligible if delta < 0.0]
                change = sum(delta for _, delta in eligible if delta < 0.0)
                if len(chosen) == len(indices):
                    change -= fees[old]
                if change >= 0.0:
                    chosen, change = [], 0.0
                if len(eligible) == len(indices):
                    full_change = sum(delta for _, delta in eligible) - fees[old]
                    if full_change < change:
                        chosen = indices
                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _sv_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_plan, best_cost = proposal, value

        # Close a box and redistribute its items among existing boxes, with
        # the option of opening one replacement. Fallback is not fee-free.
        closings = sorted(groups, key=lambda k: (-fees[k], k))[:12]
        replacements = tuple(dict.fromkeys((None, 0) + tuple(targets[:8])))
        for closed in closings:
            indices = groups[closed]
            remaining = tuple(k for k in groups if k != closed)
            base = []
            for a in indices:
                alternatives = [k for k in remaining if k in rows[a]]
                if alternatives:
                    k = min(alternatives, key=rows[a].get)
                    base.append((k, rows[a][k]))
                else:
                    base.append((None, infinity))

            for opened in replacements:
                if opened == closed or (opened is not None and opened in groups):
                    continue
                proposal = list(current)
                feasible = True
                for a, (k, variable) in zip(indices, base):
                    if opened is not None and opened in rows[a]:
                        if k is None or rows[a][opened] < variable:
                            k = opened
                    if k is None:
                        feasible = False
                        break
                    proposal[a] = k
                if not feasible:
                    continue
                proposal = tuple(proposal)
                value = _sv_cost(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        if best_plan == current:
            break
        best_cost = _sv_cost(rows, fees, best_plan)

    return best_plan


def _sv_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    budget = 100000
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= min(budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    next_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    incumbent = following.get(next_mask)
                    if incumbent is None or value < incumbent[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = 0
            for a, row in enumerate(rows):
                if k in row:
                    available |= 1 << a
            sums = [0.0] * size
            for mask in range(1, size):
                if mask & ~available:
                    continue
                bit = mask & -mask
                a = bit_index[bit]
                sums[mask] = sums[mask ^ bit] + rows[a][k]
                value = sums[mask] + fees[k]
                if value < group_cost[mask]:
                    group_cost[mask] = value
                    group_facility[mask] = k

        # With nonnegative fees, groups using the same facility can merge
        # without increasing cost, so this partition DP is exact.
        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask] = value
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: every seed and search proposal is a complete assignment,
    # evaluated with a fresh set of per-order box charges.
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k])
        for row in rows
    )
    seeds = [
        (_sv_cost(rows, fees, independent), independent),
        (_sv_cost(rows, fees, boxed), boxed),
        (_sv_cost(rows, fees, (0,) * m), (0,) * m),
    ]
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_cost = _sv_cost(rows, fees, full)
        selective_cost = _sv_cost(rows, fees, selective)
        seeds.append((full_cost, full))
        if selective != full:
            seeds.append((selective_cost, selective))
        ranked.append((min(full_cost, selective_cost), k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    seeds.sort(key=lambda entry: entry[0])
    best_cost, best_plan = seeds[0]

    starts = []
    for _, plan in seeds:
        if plan not in starts:
            starts.append(plan)
        if len(starts) == 2:
            break
    if independent not in starts:
        starts.append(independent)

    work = sum(len(row) for row in rows) + m * (4 * len(targets) + 120)
    rounds = max(2, min(5, 100000 // max(1, work)))
    for start in starts:
        plan = _sv_improve(rows, fees, start, targets, rounds)
        value = _sv_cost(rows, fees, plan)
        if value < best_cost:
            best_plan, best_cost = plan, value
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    bids = _sv_bids(data, items, S, K, I, h)

    # The artifact bid is the continuation opportunity cost itself:
    # no additional time, demand-coverage, or inventory multiplier is applied.
    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if S[k, i] > 0:
                row[k] = float(inst.c[k, i, j]) + bids.get(k * I + i, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _sv_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}