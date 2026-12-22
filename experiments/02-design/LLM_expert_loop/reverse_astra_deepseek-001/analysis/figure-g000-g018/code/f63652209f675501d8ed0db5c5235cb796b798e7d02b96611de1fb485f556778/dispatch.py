# DISPATCH_STRATEGY: Decode the artifact's joint live-stock continuation savings,
# interpolate at h=max(0,T-t-1), and add full one-unit finite differences to
# shipping costs. Optimize the complete order, charging each used facility's
# box fee once, using exact small-state DP or bounded multi-start local search.
# Invalid artifact components explicitly receive zero modeled opportunity cost.

def _op_code(packed, index):
    index *= 2
    return packed[index] + 256 * packed[index + 1]


def _op_marginals(data, items, S, h, K):
    result = {}
    infinity = float("inf")
    if not isinstance(data, dict):
        return result
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "online_pooled_values_v2":
        return result

    knots = data.get("horizon_knots")
    scenarios = data.get("scenario_count")
    records = data.get("items")
    if (
        not isinstance(knots, (tuple, list))
        or not 1 <= len(knots) <= 64
        or not isinstance(scenarios, int)
        or not 1 <= scenarios <= 64
        or not isinstance(records, (tuple, list))
        or len(records) > 512
    ):
        return result

    previous = 0
    for knot in knots:
        if not isinstance(knot, int) or knot <= previous:
            return result
        previous = knot
    if h <= 0:
        return result

    h = min(h, knots[-1])
    upper = 0
    while knots[upper] < h:
        upper += 1
    lower = upper - 1
    low_h = knots[lower] if lower >= 0 else 0
    weight = (h - low_h) / float(knots[upper] - low_h)
    low_weight = 1.0 - weight
    H = len(knots)
    wanted = set(items)

    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 6:
            continue
        kind, item, facilities, unit, layout, packed = record
        if (
            not isinstance(kind, str)
            or kind not in ("bellman", "cuts")
            or not isinstance(item, int)
            or item not in wanted
            or item in result
            or not isinstance(facilities, (tuple, list))
            or not 1 <= len(facilities) < K
            or not isinstance(packed, (bytes, bytearray))
            or len(packed) > 1000000
        ):
            continue
        if any(
            not isinstance(k, int) or not 1 <= k < K
            for k in facilities
        ):
            continue
        if len(set(facilities)) != len(facilities):
            continue

        F = len(facilities)
        if kind == "bellman":
            if (
                F not in (1, 2)
                or not isinstance(layout, (tuple, list))
                or len(layout) != F
                or any(
                    not isinstance(cap, int) or cap < 0
                    for cap in layout
                )
            ):
                continue
            strides = []
            size = 1
            for cap in layout:
                strides.append(size)
                size *= cap + 1
            if len(packed) != 2 * H * size:
                continue
        else:
            if not isinstance(layout, int) or not 1 <= layout <= 48:
                continue
            width = F + H * scenarios
            if len(packed) != 2 * layout * width:
                continue

        # Recovery is record-local: valid records remain the primary signal.
        try:
            unit = float(unit)
            if not 0.0 < unit < infinity:
                continue
            stocks = [max(0, int(S[k, item])) for k in facilities]
            local = {}

            if kind == "bellman":
                state = sum(
                    min(layout[a], stocks[a]) * strides[a]
                    for a in range(F)
                )
                original = weight * _op_code(
                    packed, upper * size + state
                )
                if lower >= 0:
                    original += low_weight * _op_code(
                        packed, lower * size + state
                    )

                for a, k in enumerate(facilities):
                    if stocks[a] < 1:
                        continue
                    # Decrement the original stock before applying the cap.
                    shift = (
                        min(layout[a], stocks[a])
                        - min(layout[a], stocks[a] - 1)
                    ) * strides[a]
                    if shift == 0:
                        local[k] = 0.0
                        continue
                    depleted = weight * _op_code(
                        packed, upper * size + state - shift
                    )
                    if lower >= 0:
                        depleted += low_weight * _op_code(
                            packed, lower * size + state - shift
                        )
                    local[k] = max(0.0, (original - depleted) * unit)

            else:
                # Work in code units; the common unit is applied only after
                # evaluating both complete lower envelopes.
                slopes = []
                values = []
                upper_factor = weight * knots[upper]
                lower_factor = low_weight * low_h
                for face in range(layout):
                    offset = face * width
                    prices = [
                        _op_code(packed, offset + a) for a in range(F)
                    ]
                    inventory_term = sum(
                        prices[a] * stocks[a] for a in range(F)
                    )
                    face_values = []
                    for m in range(scenarios):
                        intercept = upper_factor * _op_code(
                            packed, offset + F + upper * scenarios + m
                        )
                        if lower >= 0:
                            intercept += lower_factor * _op_code(
                                packed, offset + F + lower * scenarios + m
                            )
                        face_values.append(inventory_term + intercept)
                    slopes.append(prices)
                    values.append(face_values)

                original = [
                    min(values[face][m] for face in range(layout))
                    for m in range(scenarios)
                ]
                for a, k in enumerate(facilities):
                    if stocks[a] < 1:
                        continue
                    difference = 0.0
                    for m in range(scenarios):
                        depleted = min(
                            values[face][m] - slopes[face][a]
                            for face in range(layout)
                        )
                        difference += original[m] - depleted
                    local[k] = max(
                        0.0, (difference / scenarios) * unit
                    )

            if all(0.0 <= value < infinity for value in local.values()):
                result[item] = local
        except (TypeError, ValueError, OverflowError, IndexError, KeyError):
            # Malformed numeric content or an invalid stock reference.
            continue

    return result


def _op_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _op_route(rows, fees):
    n = len(rows)
    if n == 1:
        return (
            min(
                rows[0],
                key=lambda k: (rows[0][k] + fees[k], k == 0, k),
            ),
        )

    facilities = sorted(
        {k for row in rows for k in row},
        key=lambda k: (k == 0, k),
    )
    nf = len(facilities)
    edges = sum(len(row) for row in rows)
    infinity = float("inf")
    budget = 180000
    facility_work = (
        (1 << nf) * edges if nf <= 16 else infinity
    )
    partition_work = (
        nf * (1 << n) + (3 ** n - 1) // 2
        if n <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # Exact DP over facilities already used by THIS order.
    if facility_work <= min(budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            candidates = sorted(row, key=lambda k: (k == 0, k))
            for mask, (cost, plan) in states.items():
                for k in candidates:
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + row[k]
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # Exact item-partition DP for nonnegative fees. Repeated facility groups
    # can be merged without increasing cost, so this has the same optimum.
    if partition_work <= budget:
        size = 1 << n
        indices = {1 << a: a for a in range(n)}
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
                a = indices[bit]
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

        plan = [0] * n
        mask = size - 1
        while mask:
            group = choices[mask]
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[indices[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: diverse complete-order seeds followed by exact-cost
    # reassignment, facility-opening/consolidation, and facility-closing moves.
    independent = tuple(
        min(row, key=lambda k: (row[k], k == 0, k)) for row in rows
    )
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
        for row in rows
    )
    fallback = (0,) * n
    seeds = {}
    for plan in (independent, boxed, fallback):
        seeds[plan] = _op_cost(rows, fees, plan)

    ranked = []
    for k in facilities:
        best_seed = infinity
        for default in (fallback, independent):
            full = tuple(
                k if k in row else default[a]
                for a, row in enumerate(rows)
            )
            selective = tuple(
                k if k in row and row[k] < row[default[a]] else default[a]
                for a, row in enumerate(rows)
            )
            for plan in (full, selective):
                value = seeds.get(plan)
                if value is None:
                    value = _op_cost(rows, fees, plan)
                    seeds[plan] = value
                best_seed = min(best_seed, value)
        ranked.append((best_seed, k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    ordered = sorted(seeds, key=lambda plan: seeds[plan])
    best_plan = ordered[0]
    best_cost = seeds[best_plan]
    starts = ordered[:2]
    estimated_round = (
        edges + (len(targets) + 16) * n
        + 24 * n * min(n + 1, nf)
    )
    rounds = max(
        1, min(7, 180000 // max(1, len(starts) * estimated_round))
    )

    for start in starts:
        current = start
        current_cost = seeds[start]
        for _ in range(rounds):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            next_plan, next_cost = current, current_cost

            best_delta = 0.0
            best_move = None
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if k not in groups:
                        delta += fees[k]
                    if delta < best_delta - 1e-10:
                        best_delta = delta
                        best_move = (a, k)
            if best_move is not None:
                proposal = list(current)
                proposal[best_move[0]] = best_move[1]
                proposal = tuple(proposal)
                value = _op_cost(rows, fees, proposal)
                if value < next_cost:
                    next_plan, next_cost = proposal, value

            important_groups = sorted(
                groups, key=lambda k: (-fees[k], -len(groups[k]), k)
            )[:16]
            merge_targets = tuple(
                dict.fromkeys(targets + tuple(important_groups))
            )
            for k in merge_targets:
                proposal = list(current)
                for old, group in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in group if k in rows[a]
                    ]
                    negative = [(a, d) for a, d in eligible if d < 0.0]
                    chosen = [a for a, _ in negative]
                    change = sum(d for _, d in negative)
                    if len(chosen) == len(group):
                        change -= fees[old]
                    if change >= 0.0:
                        chosen, change = [], 0.0

                    if len(eligible) == len(group):
                        full_change = sum(d for _, d in eligible) - fees[old]
                        if full_change < change:
                            chosen = list(group)
                            change = full_change

                    # Retaining one item can matter if a box fee is negative.
                    if len(negative) == len(group) and len(group) > 1:
                        retained, retained_delta = max(
                            negative, key=lambda pair: pair[1]
                        )
                        partial_change = (
                            sum(d for _, d in negative) - retained_delta
                        )
                        if partial_change < change:
                            chosen = [a for a in group if a != retained]

                    for a in chosen:
                        proposal[a] = k

                proposal = tuple(proposal)
                value = _op_cost(rows, fees, proposal)
                if value < next_cost - 1e-10:
                    next_plan, next_cost = proposal, value

            # Close a whole box, redistributing its items across existing
            # boxes, with and without permitting a newly opened fallback box.
            for closed in important_groups[:12]:
                existing = set(groups) - {closed}
                alternatives = [existing]
                if closed != 0 and 0 not in existing:
                    alternatives.append(existing | {0})
                for allowed in alternatives:
                    proposal = list(current)
                    feasible = True
                    for a in groups[closed]:
                        candidates = [k for k in allowed if k in rows[a]]
                        if not candidates:
                            feasible = False
                            break
                        proposal[a] = min(
                            candidates,
                            key=lambda k: (rows[a][k], k == 0, k),
                        )
                    if feasible:
                        proposal = tuple(proposal)
                        value = _op_cost(rows, fees, proposal)
                        if value < next_cost - 1e-10:
                            next_plan, next_cost = proposal, value

            if next_plan == current:
                break
            current, current_cost = next_plan, next_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError, KeyError, IndexError):
        # Explicit recovery for an absent or damaged artifact wrapper.
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    opportunity = _op_marginals(data, items, S, h, K)
    fees = [float(inst.b[k, j]) for k in range(K)]

    rows = []
    for item in items:
        item_opportunity = opportunity.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j])
                    + item_opportunity.get(k, 0.0)
                )
        rows.append(row)

    plan = _op_route(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}