# DISPATCH_STRATEGY: Decode the artifact's joint live-stock continuation values
# at h=T-t-1 and add exact nonnegative one-unit savings decrements to shipping
# costs. Optimize the complete order with fresh per-used-facility box fees:
# exact dynamic programming for small problems, bounded multi-start joint
# route improvement otherwise. Missing or malformed guidance contributes zero
# opportunity cost; valid guidance is used without additional multipliers.

def _opv_u16(packed, index):
    offset = 2 * index
    return packed[offset] + 256 * packed[offset + 1]


def _opv_prices(data, items, S, K, h):
    result = {}
    if h <= 0 or not isinstance(data, dict):
        return result

    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "online_pooled_values_v2":
        return result

    knots = data.get("horizon_knots")
    records = data.get("items")
    M = data.get("scenario_count")
    if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 64:
        return result
    if not isinstance(records, (tuple, list)) or len(records) > 512:
        return result
    if not isinstance(M, int) or not 1 <= M <= 64:
        return result

    previous = 0
    for knot in knots:
        if not isinstance(knot, int) or knot <= previous:
            return result
        previous = knot

    H = len(knots)
    h = min(h, knots[-1])
    upper = 0
    while knots[upper] < h:
        upper += 1
    lower = upper - 1
    h0 = knots[lower] if lower >= 0 else 0
    h1 = knots[upper]
    weight = (h - h0) / (h1 - h0)
    lower_weight = 1.0 - weight
    wanted = set(items)
    infinity = float("inf")

    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 6:
            continue
        kind, item, facilities, raw_unit, layout, packed = record
        if not isinstance(item, int) or item not in wanted or item in result:
            continue
        if not isinstance(kind, str) or kind not in ("bellman", "cuts"):
            continue
        if not isinstance(facilities, (tuple, list)):
            continue
        F = len(facilities)
        if not 1 <= F < K:
            continue
        if not all(isinstance(k, int) and 1 <= k < K for k in facilities):
            continue
        if len(set(facilities)) != F:
            continue
        if not isinstance(packed, (bytes, bytearray)):
            continue

        # Record-local validation: a damaged record is unavailable guidance,
        # not a reason to discard other valid continuation-value records.
        try:
            unit = float(raw_unit)
            if not 0.0 < unit < infinity:
                continue
            stocks = [max(0, int(S[k, item])) for k in facilities]
            local = {}

            if kind == "bellman":
                if F not in (1, 2):
                    continue
                if not isinstance(layout, (tuple, list)) or len(layout) != F:
                    continue
                if not all(isinstance(cap, int) and cap >= 0 for cap in layout):
                    continue

                strides = []
                N = 1
                for cap in layout:
                    strides.append(N)
                    N *= cap + 1
                if len(packed) != 2 * H * N:
                    continue

                clamped = [
                    min(layout[a], stocks[a]) for a in range(F)
                ]
                index = sum(clamped[a] * strides[a] for a in range(F))
                before_high = _opv_u16(packed, upper * N + index)
                before_low = (
                    _opv_u16(packed, lower * N + index)
                    if lower >= 0 else 0
                )

                for a, k in enumerate(facilities):
                    if stocks[a] < 1:
                        continue
                    # Decrement the original stock BEFORE applying the cap.
                    after_coordinate = min(layout[a], stocks[a] - 1)
                    after_index = (
                        index - (clamped[a] - after_coordinate) * strides[a]
                    )
                    after_high = _opv_u16(packed, upper * N + after_index)
                    after_low = (
                        _opv_u16(packed, lower * N + after_index)
                        if lower >= 0 else 0
                    )
                    # Difference of interpolated VALUE levels, with the
                    # nonnegative clamp applied only after interpolation.
                    decrement = unit * (
                        lower_weight * (before_low - after_low)
                        + weight * (before_high - after_high)
                    )
                    if not -infinity < decrement < infinity:
                        raise ValueError("Nonfinite continuation decrement")
                    local[k] = max(0.0, decrement)

            else:
                if not isinstance(layout, int) or not 1 <= layout <= 48:
                    continue
                B = layout
                width = F + H * M
                if len(packed) != 2 * B * width:
                    continue

                slopes = []
                levels = []
                before = [infinity] * M

                # Compute in code units; the positive common unit is applied
                # after taking each complete envelope finite difference.
                for cut in range(B):
                    offset = cut * width
                    slope = [
                        _opv_u16(packed, offset + a) for a in range(F)
                    ]
                    dot = sum(slope[a] * stocks[a] for a in range(F))
                    high_offset = offset + F + upper * M
                    low_offset = offset + F + lower * M
                    values = []
                    for scenario in range(M):
                        intercept = (
                            weight * h1
                            * _opv_u16(packed, high_offset + scenario)
                        )
                        if lower >= 0 and lower_weight:
                            intercept += (
                                lower_weight * h0
                                * _opv_u16(packed, low_offset + scenario)
                            )
                        value = dot + intercept
                        values.append(value)
                        if value < before[scenario]:
                            before[scenario] = value
                    slopes.append(slope)
                    levels.append(values)

                for a, k in enumerate(facilities):
                    if stocks[a] < 1:
                        continue
                    difference = 0.0
                    for scenario in range(M):
                        after = min(
                            levels[cut][scenario] - slopes[cut][a]
                            for cut in range(B)
                        )
                        difference += before[scenario] - after
                    decrement = unit * (difference / M)
                    if not -infinity < decrement < infinity:
                        raise ValueError("Nonfinite continuation decrement")
                    local[k] = max(0.0, decrement)

            result[item] = local

        except (TypeError, ValueError, OverflowError, IndexError):
            # Explicitly reject this malformed record only.
            continue

    return result


def _opv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _opv_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        k = min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        )
        return (k,)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    budget = 200000

    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= min(budget, partition_work):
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
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= budget:
        size = 1 << m
        positions = {1 << a: a for a in range(m)}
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
                a = positions[bit]
                sums[mask] = sums[mask ^ bit] + rows[a][k]
                value = sums[mask] + fees[k]
                if value < group_cost[mask]:
                    group_cost[mask] = value
                    group_facility[mask] = k

        # With nonnegative fees, groups using the same facility can merge
        # without increasing cost. Thus this partition optimum equals the
        # optimum with one box charge per actually used facility.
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
                if not subset:
                    break
                subset = (subset - 1) & remainder

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            if not group:
                break
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[positions[bit]] = k
                remaining ^= bit
            mask ^= group
        if not mask:
            return tuple(plan)

    # Large orders: every candidate is evaluated with the complete-order
    # objective, including fallback's fee and all continuation decrements.
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = []
    seen = set()
    ranked = []
    initial = (independent, boxed, (0,) * m)
    for plan in initial:
        if plan not in seen:
            seen.add(plan)
            seeds.append((_opv_cost(rows, fees, plan), plan))

    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        mixed = tuple(
            k if k in row else independent[a]
            for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        rank = infinity
        for plan in (full, mixed, selective):
            cost = _opv_cost(rows, fees, plan)
            rank = min(rank, cost)
            if plan not in seen:
                seen.add(plan)
                seeds.append((cost, plan))
        ranked.append((rank, k))

    seeds.sort(key=lambda entry: entry[0])
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    best_cost, best_plan = seeds[0]
    starts = [entry[1] for entry in seeds[:2]]
    if independent not in starts:
        starts.append(independent)
    rounds = max(
        2,
        min(7, 90000 // max(1, len(starts) * m * (2 * nf + 32))),
    )

    for start in starts:
        current = start
        current_cost = _opv_cost(rows, fees, current)
        for _ in range(rounds):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            next_plan = current
            next_cost = current_cost

            # Exact single-item changes, including opening and closing boxes
            # for this order only.
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    change = variable - rows[a][old]
                    if len(groups[old]) == 1:
                        change -= fees[old]
                    if k not in groups:
                        change += fees[k]
                    if current_cost + change < next_cost - 1e-10:
                        proposal = list(current)
                        proposal[a] = k
                        proposal = tuple(proposal)
                        value = _opv_cost(rows, fees, proposal)
                        if value < next_cost - 1e-10:
                            next_plan, next_cost = proposal, value

            # Joint consolidation can profit even when no individual move
            # pays for the destination facility's box.
            destinations = tuple(dict.fromkeys(
                targets + tuple(groups) + (0,)
            ))
            for k in destinations:
                proposal = list(current)
                changed = False
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    chosen = [a for a, delta in eligible if delta < 0.0]
                    change = sum(
                        delta for _, delta in eligible if delta < 0.0
                    )
                    if len(chosen) == len(indices):
                        change -= fees[old]
                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                        changed = True
                if changed:
                    proposal = tuple(proposal)
                    value = _opv_cost(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

            # Close an entire shipping group, redistributing its items among
            # other used facilities, optionally including fallback.
            used = set(groups)
            for closed, indices in groups.items():
                for include_fallback in (False, True):
                    allowed = used - {closed}
                    if include_fallback and closed != 0:
                        allowed.add(0)
                    if not allowed:
                        continue
                    proposal = list(current)
                    feasible = True
                    for a in indices:
                        alternatives = [
                            k for k in rows[a] if k in allowed
                        ]
                        if not alternatives:
                            feasible = False
                            break
                        proposal[a] = min(alternatives, key=rows[a].get)
                    if feasible:
                        proposal = tuple(proposal)
                        value = _opv_cost(rows, fees, proposal)
                        if value < next_cost - 1e-10:
                            next_plan, next_cost = proposal, value

            if next_plan == current:
                break
            current, current_cost = next_plan, next_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        # A missing or unreadable artifact has no available value records.
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    prices = _opv_prices(data, items, S, K, h)

    rows = []
    used_candidates = {0}
    for item in items:
        item_prices = prices.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j]) + item_prices.get(k, 0.0)
                )
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _opv_route(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}