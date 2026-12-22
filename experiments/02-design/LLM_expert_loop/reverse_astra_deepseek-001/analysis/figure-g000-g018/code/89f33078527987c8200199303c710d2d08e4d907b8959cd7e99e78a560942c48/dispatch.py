# DISPATCH_STRATEGY: Treat the artifact curves as marginal inventory values,
# smoothing their log-linear interpolation with finite-horizon binomial
# future-use tails. This values individual remaining units rather than using
# a deterministic fluid-stock lookup. Minimize shipping plus these opportunity
# costs and exactly one box fee per facility used by THIS order, including
# fallback. Use exact order-level optimization when small and bounded local
# search otherwise. Explicitly invalid artifacts receive zero opportunity bids.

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
    term = result = z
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
    if not isinstance(unit, (int, float)) or not (0.0 < unit <= 1e200):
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
    previous = -1
    for n, resource in enumerate(ids):
        if type(resource) is not int:
            return None
        if not (previous < resource and I <= resource < K * I):
            return None
        columns[resource] = n
        previous = resource

    return (
        tuple(checked_grid),
        tuple(_sb_log(x) for x in checked_grid),
        columns,
        float(unit),
        packed,
        N,
    )


def _sb_tail(stock, periods, mean):
    # Surrogate probability that future demand consumes the stock-th unit.
    # A resource can be consumed at most once per period.
    if stock > periods or mean <= 0.0:
        return 0.0
    if mean >= periods:
        return 1.0

    p = mean / periods
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0

    if stock <= 24 or periods <= 64:
        term = (1.0 - p) ** periods
        cumulative = term
        ratio = p / (1.0 - p)
        for a in range(1, stock):
            term *= ((periods - a + 1) / a) * ratio
            cumulative += term
        return max(0.0, min(1.0, 1.0 - cumulative))

    variance = mean * (1.0 - p)
    if variance <= 1e-20:
        return 1.0 if mean >= stock else 0.0

    sd = variance ** 0.5
    z = (mean - stock + 0.5) / sd
    if z >= 9.0:
        return 1.0
    if z <= -9.0:
        return 0.0

    absolute = abs(z)
    u = 1.0 / (1.0 + 0.2316419 * absolute)
    density = 0.3989422804014327 * (
        2.718281828459045 ** (-0.5 * absolute * absolute)
    )
    upper = density * u * (
        0.319381530 + u * (
            -0.356563782 + u * (
                1.781477937 + u * (
                    -1.821255978 + u * 1.330274429
                )
            )
        )
    )
    probability = 1.0 - upper if z >= 0.0 else upper
    probability += (
        (1.0 - 2.0 * p) * (z * z - 1.0) * density / (6.0 * sd)
    )
    return max(0.0, min(1.0, probability))


def _sb_route(rows, fees):
    m = len(rows)
    if m == 1:
        row = rows[0]
        return (min(row, key=lambda k: row[k] + fees[k]),)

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
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (value, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    new_value = value + variable
                    if not mask & bit:
                        new_value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or new_value < incumbent[0]:
                        next_states[new_mask] = (
                            new_value, plan + (k,)
                        )
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= limit:
        # With nonnegative fees, an optimal partition never needs to pay
        # twice for one facility: its groups can be merged at no higher cost.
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
                sums[mask] = (
                    sums[mask ^ bit] + rows[bit_index[bit]][k]
                )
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
            best, chosen = infinity, mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask], choices[mask] = best, chosen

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

    variable_plan = tuple(min(row, key=row.get) for row in rows)
    best_plan = variable_plan
    best_value = (
        sum(rows[a][k] for a, k in enumerate(best_plan))
        + sum(fees[k] for k in set(best_plan))
    )

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        seed_value = infinity
        for proposal in (full, selective):
            value = (
                sum(rows[a][f] for a, f in enumerate(proposal))
                + sum(fees[f] for f in set(proposal))
            )
            seed_value = min(seed_value, value)
            if value < best_value:
                best_plan, best_value = proposal, value
        ranked.append((seed_value, k))
    ranked.sort()
    rank = {k: a for a, (_, k) in enumerate(ranked)}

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
        1, min(7, 180000 // max(1, 4 * m * len(candidates)))
    )
    for _ in range(rounds):
        current, current_value = best_plan, best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Every mask/group here belongs only to the current order.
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
                    value = (
                        sum(rows[z][f] for z, f in enumerate(proposal))
                        + sum(fees[f] for f in set(proposal))
                    )
                    if value < best_value - 1e-10:
                        best_plan, best_value = proposal, value

        # Joint consolidation accounts for eliminating several source boxes.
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
                partial = sum(
                    delta for _, delta in eligible if delta < 0.0
                )
                if len(moved) == len(indices):
                    partial -= fees[old_k]
                selected, selected_delta = moved, partial
                if selected_delta >= 0.0:
                    selected, selected_delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = (
                        sum(delta for _, delta in eligible) - fees[old_k]
                    )
                    if full_delta < selected_delta:
                        selected, selected_delta = indices, full_delta
                    if fees[old_k] < 0.0 and len(moved) == len(indices):
                        leave_a, leave_delta = max(
                            eligible, key=lambda entry: entry[1]
                        )
                        retain_delta = (
                            sum(delta for _, delta in eligible) - leave_delta
                        )
                        if retain_delta < selected_delta:
                            selected = [
                                a for a in indices if a != leave_a
                            ]
                for a in selected:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = (
                sum(rows[a][f] for a, f in enumerate(proposal))
                + sum(fees[f] for f in set(proposal))
            )
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

        # Close a box, possibly replacing it with a different box while
        # splitting some of its items among already-used facilities.
        used = set(groups)
        closing_order = sorted(
            used, key=lambda k: (-fees[k], rank[k])
        )[:32]
        replacements = [None] + [
            k for _, k in ranked[:8] if k not in used
        ]
        for closed in closing_order:
            base_allowed = (used | {0}) - {closed}
            for replacement in replacements:
                allowed = base_allowed
                if replacement is not None:
                    allowed = base_allowed | {replacement}
                proposal = list(current)
                feasible = True
                for a in groups[closed]:
                    options = [k for k in allowed if k in rows[a]]
                    if not options:
                        feasible = False
                        break
                    proposal[a] = min(options, key=rows[a].get)
                if not feasible:
                    continue
                proposal = tuple(proposal)
                value = (
                    sum(rows[a][f] for a, f in enumerate(proposal))
                    + sum(fees[f] for f in set(proposal))
                )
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
    fees = [float(inst.b[k, j]) for k in range(K)]
    use_bids = guidance is not None and h > 0 and float(inst.T) > 0.0

    # This cache exists only for this call. It shares integration weights
    # between resources having the same live and initial stock.
    query_cache = {}
    if use_bids:
        grid, logs, columns, unit, packed, N = guidance
        G = len(grid)
        time_fraction = h / float(inst.T)
        log_h = _sb_log(float(h))
        fractions = (
            (0.1127016653792583, 0.2777777777777778),
            (0.5, 0.4444444444444444),
            (0.8872983346207417, 0.2777777777777778),
        )
        interval_nodes = []
        for g in range(G - 1):
            width = logs[g + 1] - logs[g]
            interval_nodes.append(tuple(
                (
                    2.718281828459045 ** (logs[g] + f * width),
                    weight,
                )
                for f, weight in fractions
            ))

    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            stock = float(S[k, i])
            if not stock >= 1.0:
                continue

            bid = 0.0
            if use_bids and stock <= h:
                column = columns.get(k * I + i)
                initial = float(inst.S[k, i])
                if column is not None and 0.0 < initial < float("inf"):
                    units = int(stock)
                    cache_key = (units, initial)
                    weights = query_cache.get(cache_key)
                    if weights is None:
                        scale = initial * time_fraction

                        if G == 1:
                            weights = (1.0,)
                        elif scale <= 0.0:
                            weights = (0.0,) * (G - 1) + (1.0,)
                        else:
                            log_scale = _sb_log(scale)
                            stock_cut = _sb_log(float(units)) - log_scale
                            horizon_cut = log_h - log_scale
                            averages = []

                            # For a deterministic threshold d, replace
                            # 1{stock <= d} with P(Binomial(h,d/h) >= stock).
                            # Integrating these tails over log-grid intervals
                            # smooths the artifact's piecewise-log price curve.
                            for g in range(G - 1):
                                lo, hi = logs[g], logs[g + 1]
                                width = hi - lo

                                if lo >= horizon_cut:
                                    average = 1.0
                                else:
                                    upper = min(hi, horizon_cut)
                                    integral = max(0.0, hi - upper)
                                    split = lo < stock_cut < upper

                                    if upper == hi and not split:
                                        integral += width * sum(
                                            weight * _sb_tail(
                                                units, h, scale * node
                                            )
                                            for node, weight in interval_nodes[g]
                                        )
                                    else:
                                        boundaries = [lo]
                                        if split:
                                            boundaries.append(stock_cut)
                                        boundaries.append(upper)

                                        for a in range(len(boundaries) - 1):
                                            left = boundaries[a]
                                            span = boundaries[a + 1] - left
                                            if span <= 0.0:
                                                continue
                                            subtotal = 0.0
                                            for fraction, weight in fractions:
                                                multiplier = (
                                                    2.718281828459045 ** (
                                                        left + fraction * span
                                                    )
                                                )
                                                subtotal += weight * _sb_tail(
                                                    units,
                                                    h,
                                                    scale * multiplier,
                                                )
                                            integral += span * subtotal
                                    average = integral / width

                                average = max(0.0, min(1.0, average))
                                if averages:
                                    average = max(averages[-1], average)
                                averages.append(average)

                            # Convex interpolation weights also safely support
                            # valid but nonmonotone or randomized price curves.
                            weights_list = [averages[0]]
                            for g in range(1, G - 1):
                                weights_list.append(
                                    averages[g] - averages[g - 1]
                                )
                            weights_list.append(1.0 - averages[-1])
                            weights = tuple(weights_list)

                        query_cache[cache_key] = weights

                    encoded_bid = 0.0
                    for g, weight in enumerate(weights):
                        if weight <= 0.0:
                            continue
                        offset = 2 * (g * N + column)
                        code = packed[offset] + 256 * packed[offset + 1]
                        encoded_bid += weight * code
                    bid = unit * max(0.0, min(65535.0, encoded_bid))

            # Stock exceeding the number of future periods has no marginal
            # future value, since an item occurs at most once in an order.
            # The current order's actual variable and box charges remain
            # separate from the inventory opportunity cost.
            row[k] = float(inst.c[k, i, j]) + bid
        rows.append(row)

    plan = _sb_route(rows, fees)
    return {i: int(plan[a]) for a, i in enumerate(items)}