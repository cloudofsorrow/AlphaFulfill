# DISPATCH_STRATEGY: Minimize complete-order shipping and fresh per-used-facility
# box fees plus the artifact's exact separable continuation-value decrements at
# h=max(0,T-t-1). Decode Bellman values or full cut-envelope finite differences
# using live pooled inventory. Use exact order optimization when bounded, otherwise
# multistart facility-group search. Missing or invalid records contribute zero
# continuation value; valid records are never replaced by another pricing signal.

def _pool_u16(packed, index):
    offset = 2 * index
    return packed[offset] + 256 * packed[offset + 1]


def _pool_prices(items, S, data, h, K):
    prices = {}
    if h <= 0:
        return prices
    if not isinstance(data, dict):
        return prices
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "online_pooled_values_v2":
        return prices

    knots = data.get("horizon_knots")
    scenarios = data.get("scenario_count")
    records = data.get("items")
    if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 64:
        return prices
    if type(scenarios) is not int or not 1 <= scenarios <= 64:
        return prices
    if not isinstance(records, (tuple, list)) or len(records) > 512:
        return prices

    previous = 0
    maximum_horizon = max(0, int(inst.T))
    for knot in knots:
        if type(knot) is not int or not previous < knot <= maximum_horizon:
            return prices
        previous = knot

    H = len(knots)
    M = scenarios
    h = min(h, knots[-1])
    upper = 0
    while knots[upper] < h:
        upper += 1
    if knots[upper] == h:
        terms = ((upper, 1.0),)
    elif upper == 0:
        terms = ((0, h / knots[0]),)
    else:
        weight = (h - knots[upper - 1]) / (knots[upper] - knots[upper - 1])
        terms = ((upper - 1, 1.0 - weight), (upper, weight))

    wanted = set(items)
    infinity = float("inf")
    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 6:
            continue
        kind, item, facilities, unit, layout, packed = record
        if type(item) is not int or item not in wanted or item in prices:
            continue
        if not isinstance(kind, str) or kind not in ("bellman", "cuts"):
            continue
        if not isinstance(facilities, (tuple, list)):
            continue
        F = len(facilities)
        if not 1 <= F < K:
            continue
        if any(type(k) is not int or not 1 <= k < K for k in facilities):
            continue
        if len(set(facilities)) != F:
            continue
        if type(unit) is not float or not 0.0 < unit < infinity:
            continue
        if not isinstance(packed, (bytes, bytearray)) or len(packed) > 250000:
            continue

        if kind == "bellman":
            if F not in (1, 2):
                continue
            if not isinstance(layout, (tuple, list)) or len(layout) != F:
                continue
            if any(type(cap) is not int or cap < 0 for cap in layout):
                continue
            strides = []
            size = 1
            for cap in layout:
                strides.append(size)
                size *= cap + 1
            if len(packed) != 2 * H * size:
                continue
        else:
            if type(layout) is not int or not 1 <= layout <= 48:
                continue
            width = F + H * M
            if len(packed) != 2 * layout * width:
                continue

        stocks = []
        valid = True
        for k in facilities:
            stock = float(S[k, item])
            if not -infinity < stock < infinity:
                valid = False
                break
            stocks.append(max(0, int(stock)))
        if not valid:
            continue

        marginal = {}
        if kind == "bellman":
            clamped = [min(layout[a], stocks[a]) for a in range(F)]
            index = sum(clamped[a] * strides[a] for a in range(F))
            for a, k in enumerate(facilities):
                if stocks[a] < 1:
                    continue
                # Clamp the original and decremented stocks separately.
                down = min(layout[a], max(0, stocks[a] - 1))
                after = index - (clamped[a] - down) * strides[a]
                difference = 0.0
                for r, weight in terms:
                    offset = r * size
                    difference += weight * (
                        _pool_u16(packed, offset + index)
                        - _pool_u16(packed, offset + after)
                    )
                value = difference * unit
                if not -infinity < value < infinity:
                    valid = False
                    break
                marginal[k] = max(0.0, value)
        else:
            slopes = []
            cut_values = []
            for cut in range(layout):
                offset = cut * width
                slope = [_pool_u16(packed, offset + a) for a in range(F)]
                # Work in code units; slopes receive no horizon multiplier.
                base = sum(float(slope[a]) * stocks[a] for a in range(F))
                values = []
                for scenario in range(M):
                    intercept = 0.0
                    for r, weight in terms:
                        intercept += (
                            weight * knots[r]
                            * _pool_u16(packed, offset + F + r * M + scenario)
                        )
                    values.append(base + intercept)
                slopes.append(slope)
                cut_values.append(values)

            before = [
                min(values[scenario] for values in cut_values)
                for scenario in range(M)
            ]
            if any(not value < infinity for value in before):
                continue

            for a, k in enumerate(facilities):
                if stocks[a] < 1:
                    continue
                difference = 0.0
                for scenario in range(M):
                    after = min(
                        cut_values[cut][scenario] - slopes[cut][a]
                        for cut in range(layout)
                    )
                    difference += before[scenario] - after
                value = (difference / M) * unit
                if not -infinity < value < infinity:
                    valid = False
                    break
                marginal[k] = max(0.0, value)

        if valid:
            prices[item] = marginal

    return prices


def _pool_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _pool_refine(rows, fees, start, targets):
    m = len(rows)
    edges = sum(len(row) for row in rows)
    rounds = max(1, min(8, 90000 // max(1, 10 * edges + 400 * m)))
    row_minima = [min(row.values()) for row in rows]
    current = tuple(start)
    current_cost = _pool_cost(rows, fees, current)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        used = set(groups)
        ranked_groups = sorted(
            groups,
            key=lambda k: (
                -fees[k] - sum(
                    rows[a][k] - row_minima[a] for a in groups[k]
                ),
                k,
            ),
        )
        closed_candidates = ranked_groups[:6]
        merge_targets = tuple(dict.fromkeys(
            tuple(targets[:24]) + tuple(ranked_groups[:12])
        ))

        next_plan = current
        next_cost = current_cost
        best_single = None

        # Single-item exchanges, with exact opening and closing box fees.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                change = variable - rows[a][old]
                if len(groups[old]) == 1:
                    change -= fees[old]
                if k not in used:
                    change += fees[k]
                value = current_cost + change
                if value < next_cost - 1e-10:
                    next_cost = value
                    best_single = (a, k)

        if best_single is not None:
            proposal = list(current)
            proposal[best_single[0]] = best_single[1]
            next_plan = tuple(proposal)
            next_cost = _pool_cost(rows, fees, next_plan)

        # Move coordinated subsets or entire facility groups to one target.
        for k in merge_targets:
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
                    chosen = []
                    change = 0.0
                if len(eligible) == len(indices):
                    full_change = sum(delta for _, delta in eligible) - fees[old]
                    if full_change < change:
                        chosen = indices
                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _pool_cost(rows, fees, proposal)
            if value < next_cost - 1e-10:
                next_plan, next_cost = proposal, value

        # Close a facility and redistribute its items among existing boxes.
        for closed in closed_candidates:
            for include_fallback in (False, True):
                allowed = used - {closed}
                if include_fallback and closed != 0:
                    allowed = allowed | {0}
                proposal = list(current)
                feasible = True
                for a in groups[closed]:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(
                        alternatives, key=lambda k: (rows[a][k], k)
                    )
                if feasible:
                    proposal = tuple(proposal)
                    value = _pool_cost(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

        # Opening/closing swaps can escape one-facility merge local minima.
        for closed in closed_candidates:
            allowed = (used | {0}) - {closed}
            base = []
            for row in rows:
                alternatives = [k for k in row if k in allowed]
                base.append(
                    min(alternatives, key=lambda k: (row[k], k))
                    if alternatives else None
                )

            for k in targets[:8]:
                if k in used:
                    continue
                proposal = []
                feasible = True
                for a, row in enumerate(rows):
                    old = base[a]
                    if k in row and (old is None or row[k] < row[old]):
                        proposal.append(k)
                    elif old is not None:
                        proposal.append(old)
                    else:
                        feasible = False
                        break
                if feasible:
                    proposal = tuple(proposal)
                    value = _pool_cost(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

        if next_plan == current or next_cost >= current_cost - 1e-10:
            break
        current, current_cost = next_plan, next_cost

    return current_cost, current


def _pool_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    budget = 200000
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # Exact DP over facilities used by this order, not historical usage.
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
                    old = following.get(next_mask)
                    if old is None or value < old[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: (entry[0], entry[1]))[1]

    # Exact item-partition DP. Nonnegative fees ensure that merging repeated
    # groups assigned to the same facility cannot increase cost.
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

    # Bounded multistart search; every candidate is scored at order level.
    independent = tuple(
        min(row, key=lambda k: (row[k], k)) for row in rows
    )
    standalone = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    fallback = (0,) * m
    seeds = [
        (_pool_cost(rows, fees, plan), plan)
        for plan in (independent, standalone, fallback)
    ]

    ordering = sorted(
        range(m),
        key=lambda a: (
            len(rows[a]),
            -(rows[a][0] - min(rows[a].values())),
            a,
        ),
    )
    for order in (ordering, list(reversed(ordering))):
        plan = [0] * m
        used = set()
        for a in order:
            k = min(
                rows[a],
                key=lambda k: (
                    rows[a][k] + (0.0 if k in used else fees[k]), k
                ),
            )
            plan[a] = k
            used.add(k)
        plan = tuple(plan)
        seeds.append((_pool_cost(rows, fees, plan), plan))

    base = min(seeds, key=lambda entry: (entry[0], entry[1]))[1]
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        full_cost = _pool_cost(rows, fees, full)
        selective_cost = _pool_cost(rows, fees, selective)
        seeds.extend(((full_cost, full), (selective_cost, selective)))
        ranked.append((min(full_cost, selective_cost), k))
        if len(seeds) > 24:
            seeds.sort(key=lambda entry: (entry[0], entry[1]))
            seeds = seeds[:12]

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    seeds.sort(key=lambda entry: (entry[0], entry[1]))
    best_cost, best_plan = seeds[0]
    starts = []
    seen = set()
    for _, plan in seeds:
        if plan not in seen:
            seen.add(plan)
            starts.append(plan)
        if len(starts) == 3:
            break

    for start in starts:
        value, plan = _pool_refine(rows, fees, start, targets)
        if value < best_cost:
            best_cost, best_plan = value, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    opportunities = _pool_prices(items, S, data, h, K)
    fees = [float(inst.b[k, j]) for k in range(K)]

    rows = []
    for item in items:
        marginal = opportunities.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = float(inst.c[k, item, j]) + marginal.get(k, 0.0)
        rows.append(row)

    plan = _pool_route(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}