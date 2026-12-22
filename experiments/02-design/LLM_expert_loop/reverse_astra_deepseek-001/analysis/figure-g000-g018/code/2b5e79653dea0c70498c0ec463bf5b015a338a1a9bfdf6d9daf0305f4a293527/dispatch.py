# DISPATCH_STRATEGY: Decode the artifact's joint live-stock savings envelopes,
# compute exact one-unit continuation-value differences at h=T-t-1, and add
# them to shipping costs. Optimize the complete current order with per-order
# box fees using exact small-instance DP or bounded configuration search.
# Invalid/missing tables explicitly contribute zero continuation guidance.

def _envelope_opportunities(items, S, data, future, K):
    result = {}
    if future <= 0 or not isinstance(data, dict):
        return result
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "pooled_stochastic_values_v1":
        return result

    knots = data.get("horizon_knots")
    scenarios = data.get("scenario_count")
    records = data.get("items")
    if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 32:
        return result
    if type(scenarios) is not int or not 1 <= scenarios <= 64:
        return result
    if not isinstance(records, (tuple, list)) or len(records) > 512:
        return result

    previous = 0
    for horizon in knots:
        if type(horizon) is not int or not previous < horizon <= int(inst.T):
            return result
        previous = horizon
    if knots[-1] != int(inst.T):
        return result

    h = min(future, knots[-1])
    upper = 0
    while knots[upper] < h:
        upper += 1
    lower = upper - 1
    low_h = knots[lower] if lower >= 0 else 0
    high_h = knots[upper]
    fraction = (h - low_h) / (high_h - low_h)
    low_weight = (1.0 - fraction) * low_h
    high_weight = fraction * high_h

    wanted = set(items)
    infinity = float("inf")
    H = len(knots)
    M = scenarios

    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 5:
            continue
        item, facilities, unit, cut_count, packed = record
        if type(item) is not int or item not in wanted or item in result:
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
        if not unit * 65535.0 < infinity:
            continue
        if type(cut_count) is not int or not 1 <= cut_count <= 48:
            continue
        if not isinstance(packed, (bytes, bytearray)):
            continue

        stride = F + H * M
        if len(packed) != 2 * cut_count * stride or len(packed) > 220000:
            continue

        stocks = [float(S[k, item]) for k in facilities]
        if any(not 0.0 <= stock < infinity for stock in stocks):
            continue

        slopes = []
        workloads = []
        valid = True
        for cut in range(cut_count):
            start = 2 * cut * stride
            codes = [
                packed[start + 2 * a] | (packed[start + 2 * a + 1] << 8)
                for a in range(F)
            ]
            inventory_term = sum(
                codes[a] * stocks[a] for a in range(F)
            )
            if not inventory_term < infinity:
                valid = False
                break

            # Work in code units. Interpolate TOTAL intercepts, not rates.
            high_offset = start + 2 * (F + upper * M)
            low_offset = start + 2 * (F + lower * M)
            values = []
            for m in range(M):
                offset = high_offset + 2 * m
                high_code = packed[offset] | (packed[offset + 1] << 8)
                intercept = high_weight * high_code
                if lower >= 0 and low_weight:
                    offset = low_offset + 2 * m
                    low_code = packed[offset] | (packed[offset + 1] << 8)
                    intercept += low_weight * low_code
                value = inventory_term + intercept
                if not value < infinity:
                    valid = False
                    break
                values.append(value)
            if not valid:
                break
            slopes.append(codes)
            workloads.append(values)

        if not valid:
            continue

        base = [
            min(workloads[cut][m] for cut in range(cut_count))
            for m in range(M)
        ]
        gaps = [
            [workloads[cut][m] - base[m] for m in range(M)]
            for cut in range(cut_count)
        ]

        prices = {}
        for a, k in enumerate(facilities):
            if stocks[a] < 1.0:
                continue
            # For each scenario:
            # min_l(v_l) - min_l(v_l - p_l,a)
            # = max_l(p_l,a - (v_l - min_r(v_r))).
            # Every cut participates, including cuts inactive before removal.
            decrement = sum(
                max(
                    slopes[cut][a] - gaps[cut][m]
                    for cut in range(cut_count)
                )
                for m in range(M)
            ) / M
            price = unit * max(0.0, decrement)
            if not 0.0 <= price < infinity:
                valid = False
                break
            prices[k] = price
        if valid:
            result[item] = prices

    return result


def _order_value(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _improve_order(rows, fees, start, targets, rounds):
    current = tuple(start)
    current_cost = _order_value(rows, fees, current)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        next_plan = current
        next_cost = current_cost

        # Exact changes for one-item reassignment, including box opening
        # and closing in this order only.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                change = variable - rows[a][old]
                if len(groups[old]) == 1:
                    change -= fees[old]
                if k not in groups:
                    change += fees[k]
                value = current_cost + change
                if value < next_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    next_plan = tuple(proposal)
                    next_cost = value

        # Consolidate entire groups or beneficial subsets onto one facility.
        candidates = tuple(dict.fromkeys(tuple(targets) + tuple(groups) + (0,)))
        for target in candidates:
            proposal = list(current)
            for old, indices in groups.items():
                if old == target:
                    continue
                eligible = [
                    (a, rows[a][target] - rows[a][old])
                    for a in indices if target in rows[a]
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
                    proposal[a] = target

            proposal = tuple(proposal)
            value = _order_value(rows, fees, proposal)
            if value < next_cost - 1e-10:
                next_plan, next_cost = proposal, value

        # Try closing a facility and distributing its items among the other
        # currently used facilities, with fallback available as necessary.
        for closed, indices in groups.items():
            allowed = (set(groups) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a in indices:
                alternatives = [k for k in allowed if k in rows[a]]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _order_value(rows, fees, proposal)
                if value < next_cost - 1e-10:
                    next_plan, next_cost = proposal, value

        if next_plan == current:
            break
        exact_cost = _order_value(rows, fees, next_plan)
        if exact_cost >= current_cost - 1e-10:
            break
        current, current_cost = next_plan, exact_cost

    return current_cost, current


def _choose_order(rows, fees):
    n = len(rows)
    if n == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    choices_count = sum(len(row) for row in rows)
    infinity = float("inf")
    budget = 180000

    facility_work = (
        (1 << nf) * choices_count if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << n) + 3 ** n
        if n <= 11 and all(fees[k] >= 0.0 for k in facilities)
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
                    new_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= budget:
        size = 1 << n
        bit_index = {1 << a: a for a in range(n)}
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

        plan = [0] * n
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

    # Bounded used-facility-mask beam search. Every state includes the
    # complete box fees incurred by its partial assignment.
    width = max(1, min(96, 60000 // max(1, choices_count)))
    bits = {k: 1 << a for a, k in enumerate(facilities)}
    states = {0: (0.0, ())}
    for row in rows:
        following = {}
        for mask, (cost, plan) in states.items():
            for k, variable in row.items():
                bit = bits[k]
                new_mask = mask | bit
                value = cost + variable
                if not mask & bit:
                    value += fees[k]
                old = following.get(new_mask)
                if old is None or value < old[0]:
                    following[new_mask] = (value, plan + (k,))
        if len(following) > width:
            selected = sorted(
                following.items(), key=lambda entry: entry[1][0]
            )[:width]
            states = dict(selected)
        else:
            states = following

    beam_plan = min(states.values(), key=lambda entry: entry[0])[1]
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    fallback = (0,) * n

    seeds = []
    for plan in (beam_plan, independent, boxed, fallback):
        if not any(plan == old_plan for _, old_plan in seeds):
            seeds.append((_order_value(rows, fees, plan), plan))

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        anchored = tuple(
            k if k in row else independent[a]
            for a, row in enumerate(rows)
        )
        anchor_score = infinity
        for plan in (full, selective, anchored):
            value = _order_value(rows, fees, plan)
            anchor_score = min(anchor_score, value)
            if not any(plan == old_plan for _, old_plan in seeds):
                seeds.append((value, plan))
        ranked.append((anchor_score, k))
        seeds.sort(key=lambda entry: entry[0])
        del seeds[8:]

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    seeds.sort(key=lambda entry: entry[0])
    best_cost, best_plan = seeds[0]

    round_work = choices_count + 24 * n + n * n
    rounds = max(1, min(7, 100000 // max(1, 3 * round_work)))
    for _, start in seeds[:3]:
        value, plan = _improve_order(rows, fees, start, targets, rounds)
        if value < best_cost:
            best_cost, best_plan = value, plan

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Failure handling is restricted to artifact extraction. A valid artifact
    # always supplies the continuation prices used in the routing objective.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    future = max(0, int(T) - int(t) - 1)
    opportunities = _envelope_opportunities(items, S, data, future, K)

    rows = []
    for item in items:
        guidance = opportunities.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + guidance.get(k, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _choose_order(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}