# DISPATCH_STRATEGY: Use artifact demand exposures to price future inventory
# shortages, then search jointly over the order's assignments using exact
# per-item costs and per-order, per-used-facility box fees.

def _exposure_rates(items, j, artifact, K, I):
    """Read the forecast; explicitly reconstruct guidance only when damaged."""
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError, KeyError):
        data = None

    valid = isinstance(data, dict)
    if valid:
        shape = data.get("shape")
        schema = data.get("schema")
        table = data.get("rates")
        omitted = data.get("omitted_max")
        valid = (
            isinstance(schema, str)
            and schema == "balanced_demand_rates_v1"
            and isinstance(shape, (tuple, list))
            and len(shape) == 2
            and all(type(x) is int for x in shape)
            and tuple(shape) == (K, I)
            and isinstance(table, dict)
            and len(table) <= 6000
            and type(omitted) in (int, float)
            and 0.0 <= omitted <= 1.0
        )

    rows = []
    needs_demand = False
    for i in items:
        if not valid:
            rows.append(None)
            needs_demand = True
            continue

        row = []
        damaged = False
        for k in range(K):
            index = k * I + i
            if index not in table:
                row.append(None if omitted > 0.0 else 0.0)
                continue
            value = table[index]
            if (
                type(value) not in (int, float)
                or not 0.0 <= value <= 1.0
            ):
                damaged = True
                break
            row.append(float(value))

        known_sum = sum(x for x in row if x is not None)
        if damaged or known_sum > 1.0 + 1e-8:
            rows.append(None)
            needs_demand = True
        elif any(x is None for x in row):
            rows.append(row)
            needs_demand = True
        elif known_sum == 0.0:
            # This is suspicious for an item in an arriving order. Checking
            # its actual demand also handles legitimate zero-demand items.
            rows.append(None)
            needs_demand = True
        else:
            rows.append(row)

    if not needs_demand:
        return rows

    wanted = set(items)
    demand = {i: 0.0 for i in items}
    for order_index, order_items in enumerate(inst.order_types):
        common = wanted.intersection(order_items)
        if common:
            probability = float(inst.lam[order_index].sum())
            for i in common:
                demand[i] += probability

    horizon = max(1, int(inst.T))
    for p, i in enumerate(items):
        probability = min(1.0, max(0.0, demand[i]))
        row = rows[p]

        if row is None:
            # Explicit emergency reconstruction, not the normal policy:
            # distribute demand across initially stocked, economical sites.
            eligible = [
                k for k in range(1, K)
                if float(inst.S[k, i]) >= 1.0
            ]
            row = [0.0] * K
            if not eligible:
                row[0] = probability
            else:
                singleton = {
                    k: float(inst.c[k, i, j]) + float(inst.b[k, j])
                    for k in eligible
                }
                cheapest = min(singleton.values())
                weights = {
                    k: min(float(inst.S[k, i]), float(horizon))
                    / (1.0 + max(0.0, singleton[k] - cheapest))
                    for k in eligible
                }
                total = sum(weights.values())
                for k in eligible:
                    row[k] = probability * weights[k] / total
            rows[p] = row
            continue

        # A pruned entry is uncertain, not necessarily zero. Preserve every
        # stored rate and distribute the unresolved item-demand residual.
        unknown = []
        for k, value in enumerate(row):
            if value is None:
                if k == 0 or float(inst.S[k, i]) >= 1.0:
                    unknown.append(k)
                row[k] = 0.0
        if unknown:
            residual = max(0.0, probability - sum(row))
            estimate = min(float(omitted), residual / len(unknown))
            for k in unknown:
                row[k] = estimate

    return rows


def _future_shortage(periods, rate, stock):
    """Approximate P[Binomial(periods, rate) >= stock]."""
    if periods <= 0 or rate <= 0.0:
        return 0.0
    if stock <= 0.0:
        return 1.0
    if stock > periods:
        return 0.0

    rate = min(1.0, rate)
    if rate == 1.0:
        return 1.0

    threshold = max(1, int(stock))
    if threshold <= 24:
        term = (1.0 - rate) ** periods
        cumulative = term
        for r in range(1, threshold):
            term *= ((periods - r + 1) / r) * rate / (1.0 - rate)
            cumulative += term
        return min(1.0, max(0.0, 1.0 - cumulative))

    if periods - threshold < 24:
        term = rate ** periods
        cumulative = term
        for r in range(1, periods - threshold + 1):
            term *= ((periods - r + 1) / r) * (1.0 - rate) / rate
            cumulative += term
        return min(1.0, max(0.0, cumulative))

    mean = periods * rate
    variance = max(1e-12, mean * (1.0 - rate))
    z = (threshold - 0.5 - mean) / (variance ** 0.5)
    if z >= 9.0:
        return 0.0
    if z <= -9.0:
        return 1.0

    a = abs(z)
    u = 1.0 / (1.0 + 0.2316419 * a)
    polynomial = u * (
        0.319381530 + u * (
            -0.356563782 + u * (
                1.781477937 + u * (-1.821255978 + u * 1.330274429)
            )
        )
    )
    tail = (
        0.3989422804014327
        * (2.718281828459045 ** (-0.5 * a * a))
        * polynomial
    )
    return min(1.0, max(0.0, tail if z >= 0.0 else 1.0 - tail))


def _route_value(assignment, variable, boxes):
    return (
        sum(variable[p][k] for p, k in enumerate(assignment))
        + sum(boxes[k] for k in set(assignment))
    )


def _route_order(variable, boxes):
    """Exact subset DP when small; bounded multistart search otherwise."""
    n = len(variable)
    if n == 0:
        return ()
    if n == 1:
        return (min(
            variable[0],
            key=lambda k: (variable[0][k] + boxes[k], k)
        ),)

    facilities = sorted({k for row in variable for k in row})
    infinity = float("inf")

    if n <= 9 and len(facilities) * (3 ** n) <= 120000:
        size = 1 << n
        costs = [infinity] * size
        paths = [None] * size
        costs[0] = 0.0

        for k in facilities:
            eligible = 0
            item_cost = [infinity] * n
            for p, row in enumerate(variable):
                if k in row:
                    eligible |= 1 << p
                    item_cost[p] = row[k]

            subset_cost = [0.0] * size
            for mask in range(1, size):
                bit = mask & -mask
                p = bit.bit_length() - 1
                subset_cost[mask] = subset_cost[mask ^ bit] + item_cost[p]

            next_costs = costs[:]
            next_paths = paths[:]
            for covered, previous_cost in enumerate(costs):
                if previous_cost == infinity:
                    continue
                available = eligible & ~covered
                subset = available
                while subset:
                    target = covered | subset
                    value = previous_cost + subset_cost[subset] + boxes[k]
                    if value < next_costs[target] - 1e-10:
                        next_costs[target] = value
                        next_paths[target] = (paths[covered], k, subset)
                    subset = (subset - 1) & available

            costs, paths = next_costs, next_paths

        assignment = [0] * n
        node = paths[-1]
        while node is not None:
            previous, k, subset = node
            while subset:
                bit = subset & -subset
                assignment[bit.bit_length() - 1] = k
                subset ^= bit
            node = previous
        return tuple(assignment)

    # Small Cartesian spaces can remain easy even for larger orders.
    limit = min(4096, max(32, 80000 // n))
    combinations = 1
    options = [tuple(sorted(row)) for row in variable]
    for choices in options:
        combinations *= len(choices)
        if combinations > limit:
            break
    if combinations <= limit:
        best = (0,) * n
        best_value = _route_value(best, variable, boxes)
        for number in range(combinations):
            candidate = []
            for choices in options:
                number, offset = divmod(number, len(choices))
                candidate.append(choices[offset])
            value = _route_value(candidate, variable, boxes)
            if value < best_value - 1e-10:
                best, best_value = tuple(candidate), value
        return best

    independent = tuple(
        min(row, key=lambda k: (row[k], k)) for row in variable
    )
    singleton_seed = tuple(
        min(row, key=lambda k: (row[k] + boxes[k], k))
        for row in variable
    )
    seeds = []
    for candidate in ((0,) * n, independent, singleton_seed):
        if not any(candidate == entry[1] for entry in seeds):
            seeds.append((_route_value(candidate, variable, boxes), candidate))
    seeds.sort(key=lambda entry: entry[0])

    for k in facilities:
        candidates = (
            tuple(k if k in row else 0 for row in variable),
            tuple(
                k if k in row else independent[p]
                for p, row in enumerate(variable)
            ),
        )
        for candidate in candidates:
            if any(candidate == entry[1] for entry in seeds):
                continue
            value = _route_value(candidate, variable, boxes)
            if len(seeds) < 3 or value < seeds[-1][0] - 1e-10:
                seeds.append((value, candidate))
                seeds.sort(key=lambda entry: entry[0])
                del seeds[3:]

    work = max(1, n * len(facilities))
    sweeps = max(1, min(3, 80000 // work))
    starts = max(1, min(3, 160000 // (4 * sweeps * work)))
    best_value, best = seeds[0]

    for seed_value, seed in seeds[:starts]:
        assignment = list(seed)
        value = seed_value

        for unused_sweep in range(sweeps):
            previous_value = value
            counts = {}
            for k in assignment:
                counts[k] = counts.get(k, 0) + 1

            # Relocation deltas account for opening and closing boxes exactly.
            for p, row in enumerate(variable):
                old = assignment[p]
                selected = old
                best_delta = 0.0
                for k, item_cost in row.items():
                    if k == old:
                        continue
                    delta = item_cost - row[old]
                    if counts.get(k, 0) == 0:
                        delta += boxes[k]
                    if counts[old] == 1:
                        delta -= boxes[old]
                    if delta < best_delta - 1e-10:
                        best_delta, selected = delta, k
                if selected != old:
                    counts[old] -= 1
                    counts[selected] = counts.get(selected, 0) + 1
                    assignment[p] = selected

            value = _route_value(assignment, variable, boxes)

            # Coordinated moves can pay one box to relocate several items.
            for k in facilities:
                candidate = [
                    k if k in row else assignment[p]
                    for p, row in enumerate(variable)
                ]
                candidate_value = _route_value(candidate, variable, boxes)
                if candidate_value < value - 1e-10:
                    assignment, value = candidate, candidate_value

                candidate = [
                    k if k in row and row[k] < row[assignment[p]]
                    else assignment[p]
                    for p, row in enumerate(variable)
                ]
                candidate_value = _route_value(candidate, variable, boxes)
                if candidate_value < value - 1e-10:
                    assignment, value = candidate, candidate_value

            # Try eliminating an expensive box, possibly using multiple sites.
            if work <= 12000:
                closing = sorted(
                    set(assignment), key=lambda k: (-boxes[k], k)
                )[:6]
                for old in closing:
                    positions = [
                        p for p, k in enumerate(assignment) if k == old
                    ]
                    if not positions:
                        continue
                    candidate = assignment[:]
                    opened = set(assignment)
                    opened.discard(old)
                    feasible = True
                    for p in sorted(positions, key=lambda p: len(variable[p])):
                        choices = [k for k in variable[p] if k != old]
                        if not choices:
                            feasible = False
                            break
                        selected = min(
                            choices,
                            key=lambda k: (
                                variable[p][k]
                                + (0.0 if k in opened else boxes[k]),
                                k,
                            ),
                        )
                        candidate[p] = selected
                        opened.add(selected)
                    if feasible:
                        candidate_value = _route_value(candidate, variable, boxes)
                        if candidate_value < value - 1e-10:
                            assignment, value = candidate, candidate_value

            if value >= previous_value - 1e-10:
                break

        if value < best_value - 1e-10:
            best_value, best = value, tuple(assignment)

    return best


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    rates = _exposure_rates(items, j, artifact, K, I)
    if not items:
        return {}

    future = max(0, int(T) - int(t) - 1)
    boxes = [float(inst.b[k, j]) for k in range(K)]

    # Regional weights only estimate the value of saving a unit. Forecast
    # arrival rates themselves are never conditioned on an arrival.
    regions = []
    if future > 0 and K > 1:
        masses = inst.lam.sum(axis=0)
        selected_regions = sorted(
            range(int(inst.lam.shape[1])),
            key=lambda r: (-float(masses[r]), r),
        )[:8]
        mass = sum(max(0.0, float(masses[r])) for r in selected_regions)
        if mass > 0.0:
            regions = [
                (r, max(0.0, float(masses[r])) / mass)
                for r in selected_regions
                if float(masses[r]) > 0.0
            ]
        else:
            regions = [(int(j), 1.0)]

    variable = []
    for p, i in enumerate(items):
        forecast = rates[p]
        live = [
            k for k in range(1, K)
            if float(S[k, i]) >= 1.0
        ]
        row = {0: float(inst.c[0, i, j])}

        if future <= 0 or not live:
            for k in live:
                row[k] = float(inst.c[k, i, j])
            variable.append(row)
            continue

        live_set = set(live)
        total_rate = min(1.0, max(0.0, sum(forecast)))
        live_rate = sum(forecast[k] for k in live)
        spill = forecast[0] + sum(
            forecast[k] for k in range(1, K) if k not in live_set
        )

        # Cap only quantities already exceeding every possible future demand.
        stock_weights = {
            k: min(float(S[k, i]), float(future + 1)) for k in live
        }
        pooled_stock = sum(stock_weights.values())
        pooled_risk = _future_shortage(future, total_rate, pooled_stock)

        outside_costs = [
            (r, weight, float(inst.c[0, i, r]))
            for r, weight in regions
        ]

        for k in live:
            stock = float(S[k, i])
            share = (
                forecast[k] / live_rate
                if live_rate > 1e-15
                else stock_weights[k] / pooled_stock
            )

            # Re-offer demand forecast for unavailable sites, including
            # fallback, to the remaining substitutes. These are soft
            # opportunity forecasts, never quotas or feasibility constraints.
            offered_rate = min(
                1.0, max(0.0, forecast[k] + spill * share)
            )
            mean = future * offered_rate
            shortage = _future_shortage(future, offered_rate, stock)
            coverage_pressure = mean / (mean + stock) if mean > 0.0 else 0.0
            own_risk = 0.90 * shortage + 0.10 * coverage_pressure
            risk = 0.85 * own_risk + 0.15 * pooled_risk

            # Only an opportunity-price scale: no box fee is amortized,
            # prepaid, or removed from the actual order-level objective.
            unit_value = sum(
                weight * max(0.0, outside - float(inst.c[k, i, region]))
                for region, weight, outside in outside_costs
            )
            reservation_price = 0.90 * unit_value * risk
            row[k] = float(inst.c[k, i, j]) + reservation_price

        variable.append(row)

    assignment = _route_order(variable, boxes)
    return {i: int(k) for i, k in zip(items, assignment)}