# PRESOLVE_PURPOSE: Estimate stochastic, finite-horizon marginal inventory values using an order-configuration fluid dual followed by resource-wise Bellman decomposition.
# ARTIFACT_DATA_SCHEMA: dict(schema:str, horizon_knots:tuple[int,H], curves:tuple[(resource_id:int, stock_knots:tuple[int,L], price_unit:float, bid_u16le:bytes[2*H*L])]); resource_id=k*I+i. Each decoded entry is the opportunity cost of consuming one currently available unit with h future periods and s current units.

def _dv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _dv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    resources = []
    cost = 0.0
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        cost += variable
        if resource >= 0:
            resources.append(resource)
    cost += sum(record["fees"][k] for k in set(plan))
    record["seen"].add(plan)
    record["plans"].append(plan)
    record["patterns"].append((cost, tuple(resources)))
    return True


def _dv_route(record, prices, banned=None):
    rows = [
        {
            k: variable + (prices[r] if r >= 0 else 0.0)
            for k, (variable, r) in row.items()
            if r != banned
        }
        for row in record["rows"]
    ]
    fees = record["fees"]
    facilities = sorted({k for row in rows for k in row})
    m = len(rows)
    nf = len(facilities)
    infinity = float("inf")

    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= min(30000, partition_work):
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
                    incumbent = following.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 30000:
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

    # All candidates are complete assignments. Box charges are evaluated
    # afresh for this order, including the fallback box.
    best_plan = tuple(min(row, key=row.get) for row in rows)
    best_cost = _dv_cost(rows, fees, best_plan)

    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            value = _dv_cost(rows, fees, plan)
            if value < best_cost:
                best_plan, best_cost = plan, value

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_cost = _dv_cost(rows, fees, full)
        selective_cost = _dv_cost(rows, fees, selective)
        ranked.append((min(full_cost, selective_cost), k))
        if full_cost < best_cost:
            best_plan, best_cost = full, full_cost
        if selective_cost < best_cost:
            best_plan, best_cost = selective, selective_cost
    ranked.sort()

    candidates = {k for _, k in ranked[:32]}
    candidates.update(best_plan)
    candidates.add(0)
    candidates = tuple(sorted(candidates))

    for _ in range(5):
        current = best_plan
        current_cost = best_cost
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        for a, old_k in enumerate(current):
            for k, variable in rows[a].items():
                if k == old_k:
                    continue
                delta = variable - rows[a][old_k]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old_k]) == 1:
                    delta -= fees[old_k]
                if current_cost + delta < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    best_plan = tuple(proposal)
                    best_cost = current_cost + delta

        for k in candidates:
            proposal = list(current)
            for old_k, indices in groups.items():
                if old_k == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old_k])
                    for a in indices if k in rows[a]
                ]
                selected = [a for a, delta in eligible if delta < 0.0]
                delta = sum(d for _, d in eligible if d < 0.0)
                if len(selected) == len(indices):
                    delta -= fees[old_k]
                if delta >= 0.0:
                    selected, delta = [], 0.0
                if len(eligible) == len(indices):
                    full_delta = sum(d for _, d in eligible) - fees[old_k]
                    if full_delta < delta:
                        selected = list(indices)
                for a in selected:
                    proposal[a] = k
            proposal = tuple(proposal)
            value = _dv_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_plan, best_cost = proposal, value

        for closed, indices in groups.items():
            proposal = list(current)
            allowed = (set(groups) | {0}) - {closed}
            feasible = True
            for a in indices:
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _dv_cost(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        if best_plan == current:
            break

    return best_plan


def _dv_fit(records, stocks, prices, temperature, sweeps):
    # Coordinate maximization of an entropy-smoothed configuration-LP dual.
    # A configuration represents one order, never a horizon-wide activation.
    links = [[] for _ in stocks]
    scores = []
    for d, record in enumerate(records):
        patterns = record["patterns"]
        scores.append([
            cost + sum(prices[r] for r in resources)
            for cost, resources in patterns
        ])
        membership = {}
        for a, (_, resources) in enumerate(patterns):
            for r in resources:
                membership.setdefault(r, []).append(a)
        for r, on_indices in membership.items():
            on_set = set(on_indices)
            off_indices = tuple(
                a for a in range(len(patterns)) if a not in on_set
            )
            links[r].append((d, tuple(on_indices), off_indices))

    active = [r for r, entries in enumerate(links) if entries]
    for r, entries in enumerate(links):
        if not entries:
            prices[r] = 0.0

    for sweep in range(sweeps):
        largest_change = 0.0
        ordering = active if sweep % 2 == 0 else reversed(active)
        for r in ordering:
            old_price = prices[r]
            capacity = stocks[r]
            maximum_load = sum(records[d]["mass"] for d, _, _ in links[r])

            if capacity >= maximum_load:
                new_price = 0.0
            else:
                groups = []
                largest_gap = 0.0
                for d, on_indices, off_indices in links[r]:
                    values = scores[d]
                    on_min = min(values[a] for a in on_indices)
                    off_min = min(values[a] for a in off_indices)
                    on_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - on_min)
                                                / temperature))
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - off_min)
                                                / temperature))
                        )
                        for a in off_indices
                    )
                    gap = (off_min - on_min + old_price) / temperature
                    largest_gap = max(largest_gap, gap)
                    groups.append((
                        record["mass"] if d == len(records) else records[d]["mass"],
                        gap, on_weight, off_weight,
                    ))

                low = 0.0
                high = max(
                    temperature,
                    old_price,
                    temperature * (largest_gap + 60.0),
                )
                for iteration in range(25):
                    middle = 0.0 if iteration == 0 else 0.5 * (low + high)
                    load = 0.0
                    scaled = middle / temperature
                    for mass, gap, on_weight, off_weight in groups:
                        z = gap - scaled
                        if z >= 0.0:
                            attenuation = (
                                2.718281828459045 ** (-min(z, 745.0))
                            )
                            probability = on_weight / (
                                on_weight + off_weight * attenuation
                            )
                        else:
                            attenuation = (
                                2.718281828459045 ** max(z, -745.0)
                            )
                            numerator = on_weight * attenuation
                            probability = numerator / (numerator + off_weight)
                        load += mass * probability
                    if iteration == 0 and load <= capacity:
                        high = 0.0
                        break
                    if load > capacity:
                        low = middle
                    else:
                        high = middle
                new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on_indices, _ in links[r]:
                    for a in on_indices:
                        scores[d][a] += delta

        if largest_change <= max(1e-9, 0.005 * temperature):
            break

    return prices


def _dv_curve(rewards, initial_stock, horizon_knots, knot_budget):
    # Positive reduced-order savings define the reward distribution for one
    # unit-capacity resource. Probabilities remain unconditional per period.
    largest_reward = max(value for value, probability in rewards)
    buckets = {}
    for value, probability in rewards:
        bucket = min(63, int(63.0 * value / largest_reward))
        old_mass, old_value = buckets.get(bucket, (0.0, 0.0))
        buckets[bucket] = (
            old_mass + probability,
            old_value + probability * value,
        )
    distribution = sorted(
        (weighted_value / mass, mass)
        for mass, weighted_value in buckets.values()
        if mass > 0.0
    )
    reward_values = [entry[0] for entry in distribution]
    count = len(distribution)
    tail_rate = [0.0] * (count + 1)
    tail_reward = [0.0] * (count + 1)
    for a in range(count - 1, -1, -1):
        value, probability = distribution[a]
        tail_rate[a] = tail_rate[a + 1] + probability
        tail_reward[a] = tail_reward[a + 1] + probability * value

    horizon = horizon_knots[-1]
    rate = tail_rate[0]
    mean = horizon * rate
    # Beyond this tail boundary the marginal value is negligible. The
    # dispatcher is explicitly instructed to use zero beyond the last knot.
    tail_capacity = int(mean + 9.0 * (mean + 1.0) ** 0.5 + 20.0) + 1
    capacity = max(
        1, min(int(initial_stock + 0.999999999), horizon, tail_capacity)
    )

    if capacity <= knot_budget:
        endpoints = list(range(1, capacity + 1))
    else:
        endpoints = [1, 2, 3]
        remaining = max(1, knot_budget - 3)
        for a in range(1, remaining + 1):
            point = int(3.0 * (capacity / 3.0) ** (a / remaining) + 0.5)
            endpoints.append(min(capacity, max(3, point)))
        endpoints = sorted(set(endpoints))
        if endpoints[-1] != capacity:
            endpoints.append(capacity)

    # A ghost cell permits endpoint interpolation instead of interpreting
    # a wide cell's average marginal value as its right-endpoint value.
    final_width = endpoints[-1] - (endpoints[-2] if len(endpoints) > 1 else 0)
    boundaries = endpoints + [endpoints[-1] + max(1, final_width)]
    widths = []
    centers = []
    previous = 0
    for boundary in boundaries:
        widths.append(boundary - previous)
        centers.append(0.5 * (previous + 1 + boundary))
        previous = boundary

    marginal = [0.0] * len(boundaries)
    snapshots = []
    current_time = 0
    for target in horizon_knots:
        while current_time < target:
            # Exact Bernoulli Bellman updates at unit time steps. Larger
            # steps use a stable implicit, Poissonized Bellman approximation.
            step = min(
                target - current_time,
                max(1, int(0.02 * current_time), int(0.10 / rate)),
            )
            following = [0.0] * len(boundaries)
            previous_hinge = 0.0

            for a, width in enumerate(widths):
                old_value = marginal[a]
                if step == 1:
                    low, high = 0, count
                    while low < high:
                        middle = (low + high) // 2
                        if reward_values[middle] <= old_value:
                            low = middle + 1
                        else:
                            high = middle
                    hinge = max(
                        0.0, tail_reward[low] - old_value * tail_rate[low]
                    )
                    following[a] = max(
                        0.0,
                        old_value + (hinge - previous_hinge) / width,
                    )
                    previous_hinge = hinge
                else:
                    coefficient = step / width
                    intercept = old_value - coefficient * previous_hinge

                    # Solve x = intercept + coefficient * E[(reward-x)+]
                    # exactly for the discrete reward distribution.
                    low, high = 0, count
                    while low < high:
                        middle = (low + high) // 2
                        boundary = reward_values[middle]
                        residual = (
                            boundary * (1.0 + coefficient * tail_rate[middle])
                            - intercept - coefficient * tail_reward[middle]
                        )
                        if residual >= 0.0:
                            high = middle
                        else:
                            low = middle + 1
                    value = (
                        intercept + coefficient * tail_reward[low]
                    ) / (1.0 + coefficient * tail_rate[low])
                    value = max(0.0, min(largest_reward, value))
                    following[a] = value
                    previous_hinge = max(
                        0.0, tail_reward[low] - value * tail_rate[low]
                    )

            marginal = following
            current_time += step

        row = []
        for a, stock in enumerate(endpoints):
            weight = (
                (stock - centers[a]) / (centers[a + 1] - centers[a])
            )
            weight = max(0.0, min(1.0, weight))
            value = (
                (1.0 - weight) * marginal[a]
                + weight * marginal[a + 1]
            )
            row.append(max(0.0, value))
        snapshots.append(row)

    largest_bid = max(
        (value for row in snapshots for value in row), default=0.0
    )
    unit = largest_bid / 65535.0 if largest_bid > 0.0 else 1.0
    packed = bytearray()
    for row in snapshots:
        for value in row:
            code = min(65535, max(0, int(value / unit + 0.5)))
            packed.append(code & 255)
            packed.append(code >> 8)

    return tuple(endpoints), float(unit), bytes(packed)


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))

    classes = {}
    for q, order in enumerate(inst.order_types):
        items = tuple(sorted(int(i) for i in order))
        if not items:
            continue
        for j in range(J):
            probability = float(inst.lam[q, j])
            if probability > 0.0:
                key = (items, j)
                classes[key] = classes.get(key, 0.0) + probability

    item_rates = {}
    for (items, _), probability in classes.items():
        for i in items:
            item_rates[i] = item_rates.get(i, 0.0) + probability

    resource_ids = []
    resource_index = {}
    stocks = []
    for k in range(1, K):
        for i in sorted(item_rates):
            stock = float(inst.S[k, i])
            if 0.0 < stock < 1e300:
                resource_index[k * I + i] = len(stocks)
                resource_ids.append(k * I + i)
                stocks.append(stock)

    records = []
    zero_prices = [0.0] * len(stocks)
    weighted_savings = 0.0
    expected_items = 0.0

    for (items, j), probability in sorted(classes.items()):
        rows = []
        facilities = {0}
        for i in items:
            row = {0: (float(inst.c[0, i, j]), -1)}
            for k in range(1, K):
                if float(inst.S[k, i]) > 0.0:
                    r = resource_index.get(k * I + i, -1)
                    row[k] = (float(inst.c[k, i, j]), r)
                    facilities.add(k)
            rows.append(row)
        fees = {k: float(inst.b[k, j]) for k in facilities}
        record = {
            "rows": rows,
            "fees": fees,
            "probability": probability,
            "mass": horizon * probability,
            "seen": set(),
            "plans": [],
            "patterns": [],
        }

        _dv_add(record, (0,) * len(items))
        variable_rows = [
            {k: entry[0] for k, entry in row.items()} for row in rows
        ]
        _dv_add(
            record,
            tuple(min(row, key=row.get) for row in variable_rows),
        )
        for k in sorted(facilities - {0}):
            _dv_add(record, tuple(k if k in row else 0 for row in rows))
            _dv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _dv_add(record, _dv_route(record, zero_prices))

        fallback_cost = record["patterns"][0][0]
        cheapest_cost = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(
            0.0, fallback_cost - cheapest_cost
        )
        expected_items += probability * len(items)
        records.append(record)

    temperature = max(
        1e-7, 0.01 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = [0.0] * len(stocks)

    if horizon > 0 and stocks and records:
        # Calibrate competitors' opportunity costs at initial capacity.
        for _ in range(6):
            work = sum(
                len(record["patterns"]) * (
                    24 + sum(len(resources) for _, resources
                             in record["patterns"])
                    / max(1, len(record["patterns"]))
                )
                for record in records
            )
            sweeps = max(2, min(10, int(650000 / max(1.0, work))))
            prices = _dv_fit(
                records, stocks, prices, temperature, sweeps
            )
            added = False
            for record in records:
                if _dv_add(record, _dv_route(record, prices)):
                    added = True
            if not added:
                break

        # Enrich the pool specifically for marginal-value estimation.
        # Merely having a good cheapest route is insufficient: the best
        # route without each used resource determines its outside option.
        for record in records:
            best = _dv_route(record, prices)
            _dv_add(record, best)
            used_resources = set()

            for a, old_k in enumerate(best):
                old_resource = record["rows"][a][old_k][1]
                if old_resource >= 0:
                    used_resources.add(old_resource)
                for k in record["rows"][a]:
                    if k != old_k:
                        proposal = list(best)
                        proposal[a] = k
                        _dv_add(record, proposal)

            for r in sorted(used_resources):
                _dv_add(record, _dv_route(record, prices, banned=r))

        prices = _dv_fit(records, stocks, prices, temperature, 6)

        # One final pricing pass reduces dependence on the initial seeds.
        for record in records:
            best = _dv_route(record, prices)
            _dv_add(record, best)
            for a, k in enumerate(best):
                r = record["rows"][a][k][1]
                if r >= 0:
                    _dv_add(record, _dv_route(record, prices, banned=r))

    rewards_by_resource = [[] for _ in stocks]
    if horizon > 0:
        for record in records:
            patterns = record["patterns"]
            scores = [
                cost + sum(prices[r] for r in resources)
                for cost, resources in patterns
            ]
            best_index = min(range(len(scores)), key=lambda a: scores[a])
            best_score = scores[best_index]
            best_resources = set(patterns[best_index][1])

            best_on = {}
            for score, (_, resources) in zip(scores, patterns):
                for r in resources:
                    previous = best_on.get(r)
                    if previous is None or score < previous:
                        best_on[r] = score

            best_off = {}
            unresolved = set(best_resources)
            for a in sorted(range(len(scores)), key=lambda a: scores[a]):
                if not unresolved:
                    break
                used = set(patterns[a][1])
                removed = []
                for r in unresolved:
                    if r not in used:
                        best_off[r] = scores[a]
                        removed.append(r)
                for r in removed:
                    unresolved.remove(r)

            probability = record["probability"]
            for r, on_score in best_on.items():
                outside = best_off[r] if r in best_resources else best_score
                # Both alternatives contain complete per-order costs.
                # Remove only this resource's dual price from its "on" cost;
                # all other resources retain their calibrated bid prices.
                reward = outside - on_score + prices[r]
                if reward > max(1e-10, temperature * 1e-5):
                    rewards_by_resource[r].append((reward, probability))

    horizon_knots = {0}
    if horizon > 0:
        horizon_knots.update((1, min(2, horizon), horizon))
        for a in range(1, 13):
            point = int(horizon * (a / 13.0) ** 3 + 0.5)
            horizon_knots.add(max(0, min(horizon, point)))
    horizon_knots = tuple(sorted(horizon_knots))

    retained = []
    importance = {}
    for r, rewards in enumerate(rewards_by_resource):
        if not rewards:
            continue
        rate = sum(probability for _, probability in rewards)
        expected_reward = sum(
            value * probability for value, probability in rewards
        )
        impact = expected_reward * min(horizon, stocks[r] / rate)
        importance[r] = max(impact, prices[r] * min(stocks[r], horizon * rate))
        retained.append(r)

    # Conservative pickle-size budgeting includes tuple and integer overhead.
    # The artifact contains only one information object: continuation bids.
    if len(retained) > 800:
        retained.sort(key=lambda r: (-importance[r], resource_ids[r]))
        retained = retained[:800]
    retained.sort(key=lambda r: resource_ids[r])

    H = len(horizon_knots)
    if retained:
        bytes_per_resource = 224000 // len(retained)
        knot_budget = max(
            4, min(32, (bytes_per_resource - 90) // (2 * H + 6))
        )
    else:
        knot_budget = 4

    curves = []
    for r in retained:
        stock_knots, unit, packed = _dv_curve(
            rewards_by_resource[r], stocks[r], horizon_knots, knot_budget
        )
        curves.append((resource_ids[r], stock_knots, unit, packed))

    return Artifact(
        id="stochastic_inventory_values",
        description=(
            "Finite-horizon marginal continuation values for real inventory. "
            "An entropy-smoothed order-configuration fluid dual prices competing "
            "resources. For each resource, complete-order alternatives with and "
            "without that resource yield a distribution of incremental savings; "
            "a stochastic single-resource Bellman decomposition converts this "
            "distribution into bids indexed by future periods and current stock. "
            "This accounts for discrete last-unit risk and demand uncertainty, "
            "rather than using a common deterministic capacity multiplier. "
            "All configurations charge every item's shipping cost and each "
            "used facility's per-order box fee, including fallback."
        ),
        form=(
            "dict with three keys: "
            "'schema': 'stochastic_inventory_values_v1'; "
            "'horizon_knots': ascending tuple of H integer future-period counts "
            "including 0 and inst.T; "
            "'curves': ascending tuple of resource records. "
            "Each record is (resource_id, stock_knots, price_unit, bid_u16le). "
            "resource_id is a Python int k*I+i with I=inst.S.shape[1], k>0. "
            "stock_knots is an ascending tuple of L positive integer stocks. "
            "price_unit is a positive float. bid_u16le is bytes of length "
            "2*H*L, horizon-major and stock-minor. At offset "
            "o=2*(horizon_index*L+stock_index), the bid is "
            "price_unit*(bid_u16le[o]+256*bid_u16le[o+1]). "
            "For dispatch at period t, query h=max(0,T-t-1), the number of "
            "future periods AFTER the current order, and s=S[k,i], the live "
            "stock BEFORE assigning its current unit. Bilinearly interpolate "
            "in ordinary horizon and stock coordinates. Clamp h to the stored "
            "horizon range; for 0<s<1 use stock 1. Use bid zero for h=0, "
            "facility 0, unlisted resources, or s above the last stock knot. "
            "Above-range stock can occur only for a negligible-demand tail "
            "truncation; no replenishment occurs. Exclude unavailable real "
            "inventory from feasible assignments. "
            "The tables use unconditional per-period arrival probabilities, "
            "including no-arrival periods. Unit time steps implement the "
            "Bernoulli Bellman recurrence; larger time steps and stock cells "
            "use a stable implicit finite-volume approximation. "
            "Add bids to item shipping costs during complete-order optimization; "
            "still charge inst.b[k,j] exactly once per facility actually used "
            "by the current order, including facility 0. Do not multiply bids "
            "by a further remaining-horizon or inventory-coverage factor."
        ),
        data={
            "schema": "stochastic_inventory_values_v1",
            "horizon_knots": horizon_knots,
            "curves": tuple(curves),
        },
    )