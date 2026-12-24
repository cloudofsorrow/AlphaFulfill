# PRESOLVE_PURPOSE: Precompute stochastic, item-level continuation-value envelopes that jointly price substitutable inventories at different facilities.
# ARTIFACT_DATA_SCHEMA: {"schema": str, "horizon_knots": tuple[int,H], "scenario_count": int M, "items": tuple[(item:int, facilities:tuple[int,F], unit:float, cut_count:int B, packed:bytes[2*B*(F+H*M)])]}. Each item record represents one concave, scenario-averaged future-savings function of its entire live facility-stock vector.

def _pv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _pv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    cost = 0.0
    resources = []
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


def _pv_route(record, prices, forced=None, budget=22000):
    rows = []
    for a, source in enumerate(record["rows"]):
        row = {}
        for k, (variable, resource) in source.items():
            if forced is not None and a == forced[0] and k != forced[1]:
                continue
            row[k] = variable + (prices[resource] if resource >= 0 else 0.0)
        rows.append(row)

    fees = record["fees"]
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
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

    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = [
        (_pv_cost(rows, fees, independent), independent),
        (_pv_cost(rows, fees, boxed), boxed),
    ]
    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            seeds.append((_pv_cost(rows, fees, plan), plan))

    default = tuple(
        0 if 0 in row else min(row, key=row.get) for row in rows
    )
    ranked = []
    for k in facilities:
        full = tuple(
            k if k in row else default[a] for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[default[a]] else default[a]
            for a, row in enumerate(rows)
        )
        full_cost = _pv_cost(rows, fees, full)
        selective_cost = _pv_cost(rows, fees, selective)
        seeds.append((full_cost, full))
        seeds.append((selective_cost, selective))
        ranked.append((min(full_cost, selective_cost), k))

    seeds.sort(key=lambda entry: entry[0])
    ranked.sort()
    targets = tuple(k for _, k in ranked[:20])
    best_cost, best_plan = seeds[0]
    starts = [best_plan]
    if independent != best_plan:
        starts.append(independent)

    for start in starts:
        current = start
        current_cost = _pv_cost(rows, fees, current)
        for _ in range(4):
            next_plan, next_cost = current, current_cost
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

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
                        next_plan = tuple(proposal)
                        next_cost = _pv_cost(rows, fees, next_plan)

            for k in tuple(dict.fromkeys(targets + tuple(groups))):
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
                value = _pv_cost(rows, fees, proposal)
                if value < next_cost - 1e-10:
                    next_plan, next_cost = proposal, value

            for closed, indices in groups.items():
                allowed = (set(groups) | {0}) - {closed}
                proposal = list(current)
                feasible = True
                for a in indices:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(alternatives, key=rows[a].get)
                if feasible:
                    proposal = tuple(proposal)
                    value = _pv_cost(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

            if next_plan == current:
                break
            current, current_cost = next_plan, next_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _pv_fit(records, stocks, prices, temperature, sweeps):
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

    temperature = max(1e-9, float(temperature))
    for sweep in range(sweeps):
        largest_change = 0.0
        ordering = active if sweep % 2 == 0 else reversed(active)
        for r in ordering:
            old_price = prices[r]
            capacity = max(0.0, stocks[r])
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
                            -min(745.0, max(0.0, (values[a] - on_min) / temperature))
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - off_min) / temperature))
                        )
                        for a in off_indices
                    )
                    gap = (off_min - on_min + old_price) / temperature
                    largest_gap = max(largest_gap, gap)
                    groups.append((
                        records[d]["mass"], gap, on_weight, off_weight
                    ))

                low = 0.0
                high = max(
                    temperature, old_price,
                    temperature * (largest_gap + 50.0),
                )
                for iteration in range(20):
                    middle = 0.0 if iteration == 0 else 0.5 * (low + high)
                    scaled = middle / temperature
                    load = 0.0
                    for mass, gap, on_weight, off_weight in groups:
                        z = gap - scaled
                        if z >= 0.0:
                            attenuation = 2.718281828459045 ** (-min(z, 745.0))
                            probability = on_weight / (
                                on_weight + off_weight * attenuation
                            )
                        else:
                            attenuation = 2.718281828459045 ** max(z, -745.0)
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
        if largest_change <= max(1e-9, 0.003 * temperature):
            break
    return prices


def _pv_item(item, facilities, stocks, events, horizons, snapshots, limit, seed):
    F = len(facilities)
    M = len(snapshots[0])
    maximum = max(max(rewards) for _, rewards, _ in events)
    unit = maximum * (1.0 + 1e-10) / 65535.0
    caps = tuple(
        min(65535, int(max(rewards[a] for _, rewards, _ in events) / unit) + 1)
        for a in range(F)
    )
    zero = (0,) * F
    cuts = [zero, caps]
    seen = {zero, caps}

    if F == 1:
        levels = sorted({
            min(caps[0], max(0, int(rewards[0] / unit + 0.5)))
            for _, rewards, _ in events
        })
        for a in range(max(0, limit - 2)):
            index = min(
                len(levels) - 1,
                int((a + 0.5) * len(levels) / max(1, limit - 2)),
            )
            codes = (levels[index],)
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)
    else:
        # Availability corners are important: an exhausted substitute must
        # stop suppressing the value of the surviving facility's inventory.
        rates = [
            sum(probability for probability, rewards, _ in events if rewards[a] > 0.0)
            for a in range(F)
        ]
        ordering = sorted(
            range(F),
            key=lambda a: (stocks[a] / max(rates[a], 1e-12), facilities[a]),
        )
        masks = []
        full = (1 << F) - 1
        for a in ordering:
            masks.append(1 << a)
            masks.append(full ^ (1 << a))
        if F <= 6:
            masks.extend(sorted(
                range(1, full),
                key=lambda mask: (bin(mask).count("1"), mask),
            ))
        corner_limit = min(limit, max(2, int(0.42 * limit)))
        for mask in masks:
            if len(cuts) >= corner_limit:
                break
            codes = tuple(caps[a] if mask & (1 << a) else 0 for a in range(F))
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)

        # Reward-vector vertices supply region-specific preference cuts.
        event_limit = min(limit, max(len(cuts), int(0.57 * limit)))
        for probability, rewards, _ in sorted(
            events, key=lambda event: -event[0] * max(event[1])
        ):
            if len(cuts) >= event_limit:
                break
            codes = tuple(
                min(caps[a], max(0, int(rewards[a] / unit + 0.5)))
                for a in range(F)
            )
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)

        local_records = []
        total_rate = sum(probability for probability, _, _ in events)
        mean_reward = sum(
            probability * max(rewards) for probability, rewards, _ in events
        )
        temperature = max(1e-8, 0.008 * mean_reward / max(total_rate, 1e-12))
        for probability, rewards, _ in events:
            patterns = [(0.0, ())]
            patterns.extend(
                (-reward, (a,))
                for a, reward in enumerate(rewards) if reward > 0.0
            )
            local_records.append({"mass": probability, "patterns": patterns})

        total_stock = sum(stocks)
        prices = [0.0] * F
        coverages = (0.18, 0.38, 0.65, 0.88, 1.05, 1.4, 2.2, 3.5)
        for attempt in range(max(12, 2 * limit)):
            if len(cuts) >= limit:
                break
            if attempt == 0:
                capacities = [stock / max(1, horizons[-1]) for stock in stocks]
            else:
                coverage = coverages[(attempt - 1) % len(coverages)]
                capacities = [
                    total_rate * coverage * stock / max(total_stock, 1e-12)
                    for stock in stocks
                ]
                if attempt > len(coverages):
                    for a in range(F):
                        seed = (1664525 * seed + 1013904223) & 4294967295
                        z = (seed + 0.5) / 4294967296.0
                        if z < 0.12:
                            factor = 0.0
                        else:
                            factor = 0.12 * (35.0 ** ((z - 0.12) / 0.88))
                        capacities[a] *= factor
                if attempt % 5 == 0:
                    capacities = [
                        0.5 * capacities[a]
                        + 0.5 * stocks[a] / max(1, horizons[-1])
                        for a in range(F)
                    ]

            if attempt % 4 == 0:
                prices = [0.0] * F
            prices = _pv_fit(
                local_records, capacities, prices, temperature,
                10 if attempt == 0 else 5,
            )
            # Coarse deduplication avoids spending the artifact budget on
            # nearly identical entropy-smoothed dual solutions.
            codes = tuple(
                min(caps[a], max(0, 64 * int(prices[a] / (64.0 * unit) + 0.5)))
                for a in range(F)
            )
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)

    cuts = cuts[:limit]
    packed = bytearray()
    inflation = (M / max(1, M - 1)) ** 0.5

    for codes in cuts:
        for code in codes:
            packed.append(code & 255)
            packed.append(code >> 8)
        prices = [unit * code for code in codes]
        residuals = [
            max(0.0, max(rewards[a] - prices[a] for a in range(F)))
            for _, rewards, _ in events
        ]
        mean = sum(
            event[0] * residual for event, residual in zip(events, residuals)
        )
        largest_residual = max(residuals)
        if largest_residual <= 1e-12:
            packed.extend(bytes(2 * len(horizons) * M))
            continue

        for h, samples in zip(horizons, snapshots):
            totals = [
                sum(
                    sample[event[2]] * residual
                    for event, residual in zip(events, residuals)
                )
                for sample in samples
            ]
            average = sum(totals) / M
            target = h * mean
            upper = h * largest_residual
            values = [
                target + inflation * (value - average) for value in totals
            ]

            # A control variate enforces the exact unconditional mean of
            # each dual workload; bounded centering prevents negative
            # demand workloads in rare-event or Gaussian-tail scenarios.
            if min(values) < 0.0 or max(values) > upper:
                low = -max(values)
                high = upper - min(values)
                for _ in range(24):
                    shift = 0.5 * (low + high)
                    average_clipped = sum(
                        min(upper, max(0.0, value + shift)) for value in values
                    ) / M
                    if average_clipped < target:
                        low = shift
                    else:
                        high = shift
                shift = 0.5 * (low + high)
                values = [
                    min(upper, max(0.0, value + shift)) for value in values
                ]

            for value in values:
                code = min(65535, max(0, int(value / (h * unit) + 0.5)))
                packed.append(code & 255)
                packed.append(code >> 8)

    return (int(item), tuple(facilities), float(unit), len(cuts), bytes(packed))


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    T = max(0, int(inst.T))
    infinity = float("inf")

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

    demanded_items = sorted({i for items, _ in classes for i in items})
    resource_index = {}
    stocks = []
    for k in range(1, K):
        for i in demanded_items:
            stock = float(inst.S[k, i])
            if 1.0 <= stock < infinity:
                resource_index[k * I + i] = len(stocks)
                stocks.append(stock)

    zero_prices = [0.0] * len(stocks)
    records = []
    weighted_savings = 0.0
    expected_items = 0.0

    for (items, j), probability in sorted(classes.items()):
        rows = []
        facilities = {0}
        for i in items:
            row = {0: (float(inst.c[0, i, j]), -1)}
            for k in range(1, K):
                if float(inst.S[k, i]) >= 1.0:
                    row[k] = (
                        float(inst.c[k, i, j]),
                        resource_index.get(k * I + i, -1),
                    )
                    facilities.add(k)
            rows.append(row)
        fees = {k: float(inst.b[k, j]) for k in facilities}
        record = {
            "items": items,
            "rows": rows,
            "fees": fees,
            "probability": probability,
            "mass": T * probability,
            "seen": set(),
            "plans": [],
            "patterns": [],
        }
        _pv_add(record, (0,) * len(items))
        _pv_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _pv_add(record, tuple(k if k in row else 0 for row in rows))
            _pv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _pv_add(record, _pv_route(record, zero_prices))
        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    temperature = max(
        1e-8, 0.008 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = [0.0] * len(stocks)
    if T > 0 and records and stocks:
        for _ in range(5):
            work = sum(
                len(record["patterns"]) * (20 + len(record["items"]))
                for record in records
            )
            sweeps = max(2, min(9, int(600000 / max(1, work))))
            prices = _pv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                best = _pv_route(record, prices)
                if _pv_add(record, best):
                    added = True
                for a, old in enumerate(best):
                    for k in record["rows"][a]:
                        if k != old:
                            proposal = list(best)
                            proposal[a] = k
                            if _pv_add(record, proposal):
                                added = True
            if not added:
                break
        prices = _pv_fit(records, stocks, prices, temperature, 6)

    # Every conditional reward is a difference of COMPLETE order costs.
    # The focal item's competitors are not priced here: they will instead
    # share a joint inventory-value envelope, evaluated using live stocks.
    item_events = {}
    item_facilities = {}
    if T > 0:
        for i in demanded_items:
            facilities = tuple(
                k for k in range(1, K) if k * I + i in resource_index
            )
            if facilities:
                item_facilities[i] = facilities
                item_events[i] = []

        for d, record in enumerate(records):
            adjusted_rows = [
                {
                    k: variable + (prices[r] if r >= 0 else 0.0)
                    for k, (variable, r) in row.items()
                }
                for row in record["rows"]
            ]
            force_count = sum(len(row) for row in record["rows"])
            route_budget = max(1500, min(18000, 180000 // max(1, force_count)))

            for a, i in enumerate(record["items"]):
                if i not in item_facilities:
                    continue
                conditional = {}
                for k, (_, r) in record["rows"][a].items():
                    plan = _pv_route(
                        record, prices, forced=(a, k), budget=route_budget
                    )
                    value = _pv_cost(adjusted_rows, record["fees"], plan)
                    if r >= 0:
                        value -= prices[r]
                    conditional[k] = value

                outside = min(
                    conditional[k]
                    for k, (_, r) in record["rows"][a].items() if r < 0
                )
                rewards = tuple(
                    max(0.0, outside - conditional[k])
                    for k in item_facilities[i]
                )
                if max(rewards) > max(1e-10, temperature * 1e-6):
                    item_events[i].append((
                        record["probability"], rewards, d
                    ))

    specifications = []
    for i, events in item_events.items():
        if not events:
            continue
        facilities = item_facilities[i]
        retained = [
            a for a in range(len(facilities))
            if any(rewards[a] > 1e-10 for _, rewards, _ in events)
        ]
        facilities = tuple(facilities[a] for a in retained)
        events = [
            (probability, tuple(rewards[a] for a in retained), d)
            for probability, rewards, d in events
        ]
        local_stocks = tuple(float(inst.S[k, i]) for k in facilities)
        expected_reward = sum(
            probability * max(rewards) for probability, rewards, _ in events
        )
        inventory_bound = sum(
            local_stocks[a] * max(rewards[a] for _, rewards, _ in events)
            for a in range(len(facilities))
        )
        importance = min(T * expected_reward, inventory_bound)
        if importance > 0.0:
            specifications.append((
                i, facilities, local_stocks, events, importance
            ))

    knots = set()
    if T > 0:
        knots.update((1, min(2, T), min(4, T), T))
        if T > 4:
            for a in range(1, 7):
                knots.add(max(1, min(T, int(4.0 * (T / 4.0) ** (a / 7.0) + 0.5))))
    horizons = tuple(sorted(knots))
    M = 6
    H = len(horizons)

    # Reserve a conservative bound for pickle metadata as well as payloads.
    # The allocation is to one value-function representation, not a bundle
    # of independent policy signals.
    specifications.sort(key=lambda entry: (-entry[4], entry[0]))
    retained_specs = []
    used_bytes = 3000
    for specification in specifications:
        F = len(specification[1])
        minimum_bytes = 112 + 8 * F + 4 * (F + H * M)
        if len(retained_specs) < 512 and used_bytes + minimum_bytes <= 220000:
            retained_specs.append(specification)
            used_bytes += minimum_bytes
    specifications = retained_specs

    limits = [2] * len(specifications)
    cut_bytes = [2 * (len(specification[1]) + H * M) for specification in specifications]
    remaining = 220000 - used_bytes
    weights = [specification[4] ** 0.5 for specification in specifications]
    total_weight = sum(weights)
    if total_weight > 0.0:
        initial_remaining = remaining
        for a in range(len(specifications)):
            extra = min(
                46,
                int(initial_remaining * weights[a] / total_weight / cut_bytes[a]),
            )
            limits[a] += extra
            remaining -= extra * cut_bytes[a]
        while True:
            choices = [
                a for a in range(len(specifications))
                if limits[a] < 48 and cut_bytes[a] <= remaining
            ]
            if not choices:
                break
            a = max(
                choices,
                key=lambda a: (
                    weights[a] / ((limits[a] + 1) * cut_bytes[a]),
                    -specifications[a][0],
                ),
            )
            limits[a] += 1
            remaining -= cut_bytes[a]

    # Common, balanced future-demand scenarios. These use the unconditional
    # period distribution: non-arrivals and empty orders consume periods.
    # No runtime history or external randomness is used.
    snapshots = []
    if specifications:
        D = len(records)
        probabilities = [record["probability"] for record in records]
        no_event = max(0.0, 1.0 - sum(probabilities))
        cumulative_counts = [[0.0] * D for _ in range(M)]
        seed = (917631 + 97 * T + 193 * K + 389 * I + 769 * D) & 4294967295
        previous = 0

        for target in horizons:
            length = target - previous
            total = M * length
            if total <= 240000:
                seed = (1664525 * seed + 1013904223) & 4294967295
                shift = (seed + 0.5) / 4294967296.0
                labels = []
                cumulative = 0.0
                allocated = 0
                for d, probability in enumerate(probabilities):
                    cumulative += probability
                    boundary = min(total, max(allocated, int(total * cumulative + shift)))
                    labels.extend([d] * (boundary - allocated))
                    allocated = boundary
                labels.extend([D] * (total - allocated))
                for a in range(total - 1, 0, -1):
                    seed = (1664525 * seed + 1013904223) & 4294967295
                    other = (seed * (a + 1)) >> 32
                    labels[a], labels[other] = labels[other], labels[a]
                for a, d in enumerate(labels):
                    if d < D:
                        cumulative_counts[a % M][d] += 1.0
            else:
                # Moment-matched antithetic multinomial increments avoid
                # simulation work proportional to exceptionally long T.
                for pair in range(M // 2):
                    noises = []
                    aggregate = 0.0
                    for probability in probabilities + [no_event]:
                        z = -6.0
                        for _ in range(12):
                            seed = (1664525 * seed + 1013904223) & 4294967295
                            z += (seed + 0.5) / 4294967296.0
                        weighted = probability ** 0.5 * z
                        noises.append(weighted)
                        aggregate += weighted
                    scale = length ** 0.5
                    for d, probability in enumerate(probabilities):
                        deviation = scale * (noises[d] - probability * aggregate)
                        mean = length * probability
                        cumulative_counts[2 * pair][d] += mean + deviation
                        cumulative_counts[2 * pair + 1][d] += mean - deviation

            snapshots.append(tuple(tuple(row) for row in cumulative_counts))
            previous = target
    snapshots = tuple(snapshots)

    item_tables = []
    for a, specification in enumerate(specifications):
        i, facilities, local_stocks, events, _ = specification
        item_tables.append(_pv_item(
            i, facilities, local_stocks, events, horizons, snapshots,
            limits[a], (104729 + 1009 * i + 9176 * K + T) & 4294967295,
        ))
    item_tables.sort(key=lambda entry: entry[0])

    return Artifact(
        id="pooled_stochastic_values",
        description=(
            "Joint-facility stochastic continuation-savings envelopes, one per "
            "item. Complete-order configuration duals first value other items; "
            "conditional complete-order routes then produce the focal item's "
            "facility-dependent savings. A stochastic assignment-dual envelope "
            "models competition among all stocked facilities for that item. "
            "Unlike independent resource curves, its opportunity costs respond "
            "immediately when alternative facilities run out of the same item. "
            "Mean-calibrated future-demand scenarios capture finite-horizon "
            "shortage risk. Every underlying route charges all variable costs "
            "and a fresh box fee for each facility used by that order, including "
            "fallback. This is an approximate separable continuation value, "
            "not an assertion that future multi-item orders are independent."
        ),
        form=(
            "Dictionary with exactly four keys. "
            "'schema' = 'pooled_stochastic_values_v1'. "
            "'horizon_knots' is an ascending tuple of H positive integer future-"
            "period counts, ending at inst.T when T>0; horizon zero is implicit. "
            "'scenario_count' is integer M. "
            "'items' is a tuple sorted by item index. Each record is "
            "(item, facilities, unit, cut_count, packed): item is an int; "
            "facilities is a tuple of F real facility indices; unit is a "
            "positive float; cut_count is B; packed is bytes of length "
            "2*B*(F+H*M). All codes are unsigned 16-bit little-endian. "
            "Cut l starts at byte offset 2*l*(F+H*M). Its first F codes "
            "give nonnegative inventory slopes p[l,a]=unit*code. Its next "
            "H*M codes are horizon-major, scenario-minor workload values. "
            "At stored horizon h_r the total intercept is "
            "A[l,m,h_r]=h_r*unit*code[r,m], NOT just unit*code. "
            "Interpolate these TOTAL intercepts linearly in h, with intercept "
            "zero at h=0, and clamp h to the stored horizon range. "
            "For live item stocks s[a]=S[facilities[a],item], define "
            "U_item(s,h)=(1/M)*sum_m min_l("
            "sum_a p[l,a]*s[a] + A[l,m,h]). "
            "U is approximate FUTURE SAVINGS, not future cost. "
            "At dispatch use h=max(0,T-t-1). For assigning item i to a listed "
            "facility k, its opportunity cost is "
            "U_i(S[:,i],h)-U_i(S[:,i]-e_k,h). Compute this finite difference "
            "using the full live stock vector for the item's listed facilities; "
            "do not substitute initial stocks, and do not use only the slope "
            "of one currently active cut. Numerical negative roundoff may be "
            "clamped to zero. Unlisted items/facilities and facility 0 have "
            "zero opportunity cost. At h=0 every opportunity cost is zero. "
            "Add these opportunity costs to current item shipping costs, then "
            "optimize the COMPLETE current order, charging inst.b[k,j] once "
            "for every facility actually used, including fallback. Because "
            "items do not repeat within an order, these item finite differences "
            "are the exact decrement of the stored separable approximation. "
            "Exclude real facilities with fewer than one live unit. Never "
            "mutate S. Apply no additional horizon, coverage, or scarcity "
            "multiplier. Tables contain only derived continuation envelopes; "
            "costs, fees, arrival probabilities, and initial stocks remain in inst."
        ),
        data={
            "schema": "pooled_stochastic_values_v1",
            "horizon_knots": horizons,
            "scenario_count": M,
            "items": tuple(item_tables),
        },
    )