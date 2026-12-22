# DISPATCH_STRATEGY: Add artifact-derived, remaining-horizon inventory bids to
# item shipping costs, then optimize the complete order with one box fee per
# actually used facility, including fallback. Use exact dynamic programming
# when small and bounded consolidation/local search otherwise. Explicitly
# invalid or missing artifacts use the same order-level optimizer with zero bids.

def _sb_log(x):
    exponent = 0
    while x > 1.5:
        x *= 0.5
        exponent += 1
    while x < 0.75:
        x *= 2.0
        exponent -= 1
    z = (x - 1.0) / (x + 1.0)
    z2 = z * z
    term = z
    result = z
    for denominator in range(3, 26, 2):
        term *= z2
        result += term / denominator
    return 2.0 * result + exponent * 0.6931471805599453


def _sb_unpack(data, K, I):
    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "stock_bid_curve_v1":
        return None

    grid = data.get("capacity_multipliers")
    ids = data.get("resource_ids")
    unit = data.get("price_unit")
    packed = data.get("bid_u16le")

    if not isinstance(grid, (tuple, list)):
        return None
    if not isinstance(ids, (tuple, list)):
        return None
    if not isinstance(packed, (bytes, bytearray)):
        return None
    if not isinstance(unit, (int, float)) or not (0.0 < unit <= 1e300):
        return None

    G, N = len(grid), len(ids)
    if not (1 <= G <= 64) or N > 10000:
        return None
    if len(packed) != 2 * G * N:
        return None

    checked_grid = []
    previous = 0.0
    for value in grid:
        if not isinstance(value, (int, float)):
            return None
        if not (previous < value <= 1e300):
            return None
        value = float(value)
        checked_grid.append(value)
        previous = value

    columns = {}
    previous_id = -1
    for n, resource in enumerate(ids):
        if type(resource) is not int:
            return None
        if not (previous_id < resource and I <= resource < K * I):
            return None
        columns[resource] = n
        previous_id = resource

    return (
        tuple(checked_grid),
        tuple(_sb_log(value) for value in checked_grid),
        columns,
        float(unit),
        packed,
        N,
    )


def _sb_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _sb_route(rows, fees):
    m = len(rows)
    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    limit = 240000

    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= limit and facility_work <= partition_work:
        # The mask describes facilities used by THIS order only.
        bits = {k: 1 << n for n, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (old_value, old_plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = old_value + variable
                    if not (mask & bit):
                        value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        next_states[new_mask] = (
                            value, old_plan + (k,)
                        )
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= limit:
        # For nonnegative box fees, partitioning the items into minimum-cost
        # single-facility groups is exact. Repeated use of a facility in an
        # optimal partition can be merged without increasing cost.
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
            best = infinity
            chosen = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best
            choices[mask] = chosen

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

    # Larger problems: feasible seeds followed by bounded order-level moves.
    variable_plan = tuple(min(row, key=row.get) for row in rows)
    best_plan = variable_plan
    best_value = _sb_cost(rows, fees, best_plan)
    fallback_plan = (0,) * m
    fallback_value = _sb_cost(rows, fees, fallback_plan)
    if fallback_value < best_value:
        best_plan, best_value = fallback_plan, fallback_value

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_value = _sb_cost(rows, fees, full)
        selective_value = _sb_cost(rows, fees, selective)
        ranked.append((min(full_value, selective_value), k))
        if full_value < best_value:
            best_plan, best_value = full, full_value
        if selective_value < best_value:
            best_plan, best_value = selective, selective_value
    ranked.sort()
    rank = {k: position for position, (_, k) in enumerate(ranked)}

    if nf <= 64:
        candidates = facilities
    else:
        proposed = {k for _, k in ranked[:32]}
        proposed.update(variable_plan)
        proposed.update(best_plan)
        used = set(best_plan)
        candidates = [0] + sorted(
            proposed - {0},
            key=lambda k: (k not in used, rank[k], k),
        )[:63]

    rounds = max(
        1, min(7, 180000 // max(1, 3 * m * len(candidates)))
    )
    for _ in range(rounds):
        current = best_plan
        current_value = best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Single-item moves charge newly introduced boxes and remove a box
        # fee exactly when its last item leaves.
        for a, old_k in enumerate(current):
            for k in candidates:
                if k == old_k or k not in rows[a]:
                    continue
                delta = rows[a][k] - rows[a][old_k]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old_k]) == 1:
                    delta -= fees[old_k]
                if current_value + delta < best_value - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _sb_cost(rows, fees, proposal)
                    if value < best_value - 1e-10:
                        best_plan, best_value = proposal, value

        # A star move may move selected items to one destination and close
        # several source boxes simultaneously.
        for k in candidates:
            proposal = list(current)
            for old_k, indices in groups.items():
                if old_k == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old_k])
                    for a in indices if k in rows[a]
                ]
                if not eligible:
                    continue

                moved = [a for a, delta in eligible if delta < 0.0]
                partial_delta = sum(
                    delta for _, delta in eligible if delta < 0.0
                )
                if len(moved) == len(indices):
                    partial_delta -= fees[old_k]

                selected = moved
                selected_delta = partial_delta
                if selected_delta >= 0.0:
                    selected, selected_delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = (
                        sum(delta for _, delta in eligible) - fees[old_k]
                    )
                    if full_delta < selected_delta:
                        selected = list(indices)
                        selected_delta = full_delta

                    # Retaining one item can be useful with a negative fee.
                    if fees[old_k] < 0.0 and len(moved) == len(indices):
                        leave_a, leave_delta = max(
                            eligible, key=lambda entry: entry[1]
                        )
                        retained_delta = (
                            sum(delta for _, delta in eligible)
                            - leave_delta
                        )
                        if retained_delta < selected_delta:
                            selected = [
                                a for a in indices if a != leave_a
                            ]
                            selected_delta = retained_delta

                for a in selected:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _sb_cost(rows, fees, proposal)
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

        # Closing one box can split its items among other currently used
        # facilities. Fallback, if introduced, still pays its own box fee.
        alternatives = [0] + sorted(
            set(groups) - {0}, key=lambda k: rank[k]
        )[:63]
        closing_order = sorted(
            groups, key=lambda k: (-fees[k], rank[k])
        )[:64]
        for closed in closing_order:
            proposal = list(current)
            feasible = True
            for a in groups[closed]:
                allowed = [
                    k for k in alternatives
                    if k != closed and k in rows[a]
                ]
                if not allowed:
                    feasible = False
                    break
                proposal[a] = min(allowed, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _sb_cost(rows, fees, proposal)
                if value < best_value - 1e-10:
                    best_plan, best_value = proposal, value

        if best_plan == current:
            break

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    guidance = _sb_unpack(data, K, I)

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    h = max(0, int(T) - int(t) - 1)
    horizon_scale = float(inst.T) / h if h > 0 else 0.0
    fees = [float(inst.b[k, j]) for k in range(K)]

    # Missing/corrupt guidance is explicitly distinguished from valid curves.
    # No static shipping or box costs are replaced by artifact values.
    use_bids = guidance is not None and h > 0
    if use_bids:
        grid, log_grid, columns, unit, packed, N = guidance
        G = len(grid)

    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            stock = float(S[k, i])
            if not (stock > 0.0):
                continue

            bid = 0.0
            if use_bids:
                n = columns.get(k * I + i)
                initial = float(inst.S[k, i])
                if n is not None and initial > 0.0:
                    # The rate includes no-arrival periods: do not normalize
                    # demand by the probability that an arrival occurs.
                    x = (stock / initial) * horizon_scale
                    if x != x:
                        # Infinite real stock cannot have scarcity value.
                        x = grid[-1]

                    if x <= grid[0]:
                        lower = upper = 0
                        weight = 0.0
                    elif x >= grid[-1]:
                        lower = upper = G - 1
                        weight = 0.0
                    else:
                        upper = 1
                        while grid[upper] < x:
                            upper += 1
                        lower = upper - 1
                        weight = (
                            (_sb_log(x) - log_grid[lower])
                            / (log_grid[upper] - log_grid[lower])
                        )
                        weight = max(0.0, min(1.0, weight))

                    offset = 2 * (lower * N + n)
                    low_code = packed[offset] + 256 * packed[offset + 1]
                    if upper == lower:
                        bid = unit * low_code
                    else:
                        offset = 2 * (upper * N + n)
                        high_code = (
                            packed[offset] + 256 * packed[offset + 1]
                        )
                        bid = unit * (
                            (1.0 - weight) * low_code
                            + weight * high_code
                        )

            row[k] = float(inst.c[k, i, j]) + bid
        rows.append(row)

    plan = _sb_route(rows, fees)
    return {i: int(plan[a]) for a, i in enumerate(items)}