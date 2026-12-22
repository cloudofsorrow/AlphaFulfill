# PRESOLVE_PURPOSE: Fit converged complete-order inventory duals, then construct one joint-facility continuation-value function per item, prioritizing high-impact value representations.
# ARTIFACT_DATA_SCHEMA: {"schema": str, "horizon_knots": tuple[int,H], "scenario_count": int M, "items": tuple[record,...]}. A record is (kind,item,facilities,unit,layout,packed). Bellman layout is inventory caps; cuts layout is face count. packed contains little-endian uint16 codes, fully documented by Artifact.form.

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
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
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
    boxed = tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows)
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
                        proposal = tuple(proposal)
                        value = _pv_cost(rows, fees, proposal)
                        if value < next_cost:
                            next_plan, next_cost = proposal, value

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
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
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
    tolerance = max(1e-12, 0.003 * temperature)
    root_tolerance = max(1e-13, 0.00015 * temperature)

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
                            -min(
                                745.0,
                                max(0.0, (values[a] - on_min) / temperature),
                            )
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                745.0,
                                max(0.0, (values[a] - off_min) / temperature),
                            )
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
                    temperature,
                    old_price,
                    temperature * (largest_gap + 50.0),
                )
                for iteration in range(26):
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
                    if iteration > 0 and high - low <= root_tolerance:
                        break
                new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on_indices, _ in links[r]:
                    for a in on_indices:
                        scores[d][a] += delta
        if largest_change <= tolerance:
            break
    return prices


def _pv_item(
    item, facilities, stocks, events, horizons, snapshots,
    limit, seed, grid_caps=None
):
    F = len(facilities)

    if grid_caps is not None:
        # Exact online recursion for the derived focal-item reward process.
        # The unchanged-value term includes all periods without this event.
        grouped = {}
        for probability, rewards, _ in events:
            grouped[rewards] = grouped.get(rewards, 0.0) + probability

        maximum = min(
            horizons[-1] * sum(
                probability * max(rewards)
                for rewards, probability in grouped.items()
            ),
            sum(
                grid_caps[a] * max(rewards[a] for rewards in grouped)
                for a in range(F)
            ),
        )
        unit = maximum * (1.0 + 1e-9) / 65535.0
        shape = tuple(cap + 1 for cap in grid_caps)
        size = 1
        for length in shape:
            size *= length

        previous = [0.0] * size
        packed = bytearray()
        knot_index = 0

        if F == 1:
            reward_mass = {}
            for rewards, probability in grouped.items():
                reward = rewards[0]
                reward_mass[reward] = reward_mass.get(reward, 0.0) + probability
            rewards = sorted(reward_mass)
            count = len(rewards)
            tail_probability = [0.0] * (count + 1)
            tail_reward = [0.0] * (count + 1)
            for a in range(count - 1, -1, -1):
                probability = reward_mass[rewards[a]]
                tail_probability[a] = tail_probability[a + 1] + probability
                tail_reward[a] = tail_reward[a + 1] + probability * rewards[a]

            cap = grid_caps[0]
            for h in range(1, horizons[-1] + 1):
                following = [0.0] * size
                last = min(cap, h)
                for s in range(1, last + 1):
                    marginal = max(0.0, previous[s] - previous[s - 1])
                    low, high = 0, count
                    while low < high:
                        middle = (low + high) // 2
                        if rewards[middle] <= marginal:
                            low = middle + 1
                        else:
                            high = middle
                    increment = (
                        tail_reward[low] - marginal * tail_probability[low]
                    )
                    following[s] = previous[s] + max(0.0, increment)
                if last < cap:
                    following[last + 1:] = [following[last]] * (cap - last)
                previous = following

                if h == horizons[knot_index]:
                    for value in previous:
                        code = min(65535, max(0, int(value / unit + 0.5)))
                        packed.append(code & 255)
                        packed.append(code >> 8)
                    knot_index += 1
                    if knot_index == len(horizons):
                        break
        else:
            width = shape[0]
            event_rows = tuple(
                (probability, rewards[0], rewards[1])
                for rewards, probability in grouped.items()
            )
            infinity = float("inf")
            for h in range(1, horizons[-1] + 1):
                following = [0.0] * size
                for y in range(shape[1]):
                    offset = y * width
                    for x in range(width):
                        index = offset + x
                        if index == 0:
                            continue
                        base = previous[index]
                        first = (
                            max(0.0, base - previous[index - 1])
                            if x else infinity
                        )
                        second = (
                            max(0.0, base - previous[index - width])
                            if y else infinity
                        )
                        increment = 0.0
                        for probability, left_reward, right_reward in event_rows:
                            increment += probability * max(
                                0.0, left_reward - first, right_reward - second
                            )
                        following[index] = base + increment
                previous = following

                if h == horizons[knot_index]:
                    for value in previous:
                        code = min(65535, max(0, int(value / unit + 0.5)))
                        packed.append(code & 255)
                        packed.append(code >> 8)
                    knot_index += 1
                    if knot_index == len(horizons):
                        break

        return (
            "bellman", int(item), tuple(facilities), float(unit),
            tuple(grid_caps), bytes(packed),
        )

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
        # Endpoints already occupy faces. Sample only genuinely new slopes;
        # with sufficient budget this includes every scalar breakpoint.
        levels = sorted({
            min(caps[0], max(0, int(rewards[0] / unit + 0.5)))
            for _, rewards, _ in events
        } - {zero[0], caps[0]})
        slots = min(len(levels), max(0, limit - len(cuts)))
        for a in range(slots):
            index = min(
                len(levels) - 1,
                int((a + 0.5) * len(levels) / slots),
            )
            codes = (levels[index],)
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)
    else:
        rates = [
            sum(
                probability for probability, rewards, _ in events
                if rewards[a] > 0.0
            )
            for a in range(F)
        ]
        ordering = sorted(
            range(F),
            key=lambda a: (stocks[a] / max(rates[a], 1e-12), facilities[a]),
        )

        full = (1 << F) - 1
        masks = []
        for a in ordering[:limit]:
            masks.append(1 << a)
            masks.append(full ^ (1 << a))
        if F <= 6:
            masks.extend(sorted(
                range(1, full),
                key=lambda mask: (bin(mask).count("1"), mask),
            ))
        corner_limit = min(limit, max(2, int(0.33 * limit)))
        for mask in masks:
            if len(cuts) >= corner_limit:
                break
            codes = tuple(caps[a] if mask & (1 << a) else 0 for a in range(F))
            if codes not in seen:
                seen.add(codes)
                cuts.append(codes)

        event_limit = min(limit, max(len(cuts), int(0.48 * limit)))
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
        temperature = max(1e-8, 0.005 * mean_reward / max(total_rate, 1e-12))
        for probability, rewards, _ in events:
            patterns = [(0.0, ())]
            patterns.extend(
                (-reward, (a,))
                for a, reward in enumerate(rewards) if reward > 0.0
            )
            local_records.append({"mass": probability, "patterns": patterns})

        total_stock = sum(stocks)
        prices = [0.0] * F
        coverages = (0.22, 0.45, 0.72, 0.93, 1.12, 1.55, 2.3, 3.8)

        for attempt in range(max(16, 3 * limit)):
            if len(cuts) >= limit:
                break

            use_scenario = attempt >= len(coverages) and attempt % 2 == 1
            if use_scenario:
                hi = (attempt // 2 + item) % len(horizons)
                scenario = (3 * attempt + item) % M
                sample = snapshots[hi][scenario]
                denominator = float(horizons[hi])
                for record, event in zip(local_records, events):
                    record["mass"] = max(0.0, sample[event[2]]) / denominator
            else:
                for record, event in zip(local_records, events):
                    record["mass"] = event[0]

            fitted_rate = sum(record["mass"] for record in local_records)
            if fitted_rate <= 1e-14:
                continue

            if attempt == 0:
                capacities = [stock / max(1, horizons[-1]) for stock in stocks]
            else:
                coverage = coverages[(attempt - 1) % len(coverages)]
                capacities = [
                    fitted_rate * coverage * stock / max(total_stock, 1e-12)
                    for stock in stocks
                ]
                if attempt > len(coverages):
                    for a in range(F):
                        seed = (1664525 * seed + 1013904223) & 4294967295
                        z = (seed + 0.5) / 4294967296.0
                        factor = (
                            0.0 if z < 0.16
                            else 0.14 * 30.0 ** ((z - 0.16) / 0.84)
                        )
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
                14 if attempt == 0 else 6,
            )
            codes = tuple(
                min(
                    caps[a],
                    max(0, 32 * int(prices[a] / (32.0 * unit) + 0.5)),
                )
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

            if min(values) < 0.0 or max(values) > upper:
                low = -max(values)
                high = upper - min(values)
                for _ in range(25):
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

    return (
        "cuts", int(item), tuple(facilities), float(unit),
        len(cuts), bytes(packed),
    )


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
                stocks.append(float(int(stock)))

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
        1e-8, 0.007 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = [0.0] * len(stocks)
    if T > 0 and records and stocks:
        # More accurate coordinate solves and additional sweeps reduce
        # systematic distortion of the conditional focal-item rewards.
        for _ in range(8):
            work = sum(
                len(record["patterns"]) * (20 + len(record["items"]))
                for record in records
            )
            sweeps = max(3, min(14, int(1000000 / max(1, work))))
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

        work = sum(
            len(record["patterns"]) * (20 + len(record["items"]))
            for record in records
        )
        final_sweeps = max(8, min(14, int(1000000 / max(1, work))))
        prices = _pv_fit(
            records, stocks, prices, temperature, final_sweeps
        )

    # Each conditional reward compares complete current-order routes.
    # Every comparison includes every item cost and one fresh box fee
    # per facility used by that order, including the fallback facility.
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
            route_budget = max(
                1800, min(20000, 200000 // max(1, force_count))
            )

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
        local_stocks = tuple(float(int(inst.S[k, i])) for k in facilities)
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
        knots.update((1, min(2, T), min(3, T), min(4, T), T))
        if T > 4:
            for a in range(1, 8):
                knots.add(max(
                    1, min(T, int(4.0 * (T / 4.0) ** (a / 8.0) + 0.5))
                ))
    horizons = tuple(sorted(knots))
    H = len(horizons)
    M = 8

    specifications.sort(key=lambda entry: (-entry[4], entry[0]))

    # Reserve differentiated minimum resolutions before choosing exact
    # tables. Scalar envelopes need no more than their distinct breakpoints:
    # do not strand bytes on duplicate or nonexistent faces.
    retained_specs = []
    initial_limits = []
    face_ceilings = []
    used_bytes = 4000
    count_specs = len(specifications)

    for rank, specification in enumerate(specifications):
        F = len(specification[1])
        events = specification[3]
        ceiling = 48
        if F == 1:
            maximum = max(rewards[0] for _, rewards, _ in events)
            unit = maximum * (1.0 + 1e-10) / 65535.0
            cap = min(65535, int(maximum / unit) + 1)
            possible = {0, cap}
            possible.update(
                min(cap, max(0, int(rewards[0] / unit + 0.5)))
                for _, rewards, _ in events
            )
            ceiling = min(48, len(possible))

        if 3 * rank < count_specs:
            initial = 8
        elif 3 * rank < 2 * count_specs:
            initial = 4
        else:
            initial = 2
        initial = min(initial, ceiling)
        stride = 2 * (F + H * M)
        minimum_bytes = 220 + 8 * F + initial * stride

        if (
            len(retained_specs) < 512
            and used_bytes + minimum_bytes <= 220000
        ):
            retained_specs.append(specification)
            initial_limits.append(initial)
            face_ceilings.append(ceiling)
            used_bytes += minimum_bytes

    specifications = retained_specs
    remaining = 220000 - used_bytes
    grid_caps = [None] * len(specifications)
    weights = [specification[4] ** 0.5 for specification in specifications]
    total_weight = sum(weights)
    cut_bytes = [
        2 * (len(specification[1]) + H * M)
        for specification in specifications
    ]

    candidates = []
    for a, specification in enumerate(specifications):
        i, facilities, local_stocks, events, importance = specification
        F = len(facilities)
        if F not in (1, 2):
            continue
        caps = tuple(min(T, int(stock)) for stock in local_stocks)
        size = 1
        for cap in caps:
            size *= cap + 1
        if size > 50000:
            continue

        distinct = len({rewards for _, rewards, _ in events})
        if F == 1:
            work = T * size * (3 + max(1, distinct.bit_length()))
        else:
            work = T * size * (3 + 2 * distinct)
        payload = 2 * H * size
        fair_share = (
            210000.0 * weights[a] / total_weight
            if total_weight > 0.0 else 0.0
        )
        storage_ceiling = max(4096, min(18000, int(2.0 * fair_share)))
        if payload > storage_ceiling or work > 20000000:
            continue
        priority = importance / (
            max(1.0, float(work)) ** 0.35
            * max(128.0, float(payload)) ** 0.25
        )
        candidates.append((-priority, a, caps, work, payload))

    bellman_budget = 65000000
    for _, a, caps, work, payload in sorted(candidates):
        extra_bytes = payload - initial_limits[a] * cut_bytes[a]
        if work <= bellman_budget and extra_bytes <= remaining:
            grid_caps[a] = caps
            bellman_budget -= work
            remaining -= extra_bytes

    limits = [
        0 if grid_caps[a] is not None else initial_limits[a]
        for a in range(len(specifications))
    ]
    envelope_indices = [
        a for a in range(len(specifications)) if grid_caps[a] is None
    ]

    # Highest-impact items receive the remaining useful faces first.
    # The 48-face cap bounds both fitting effort and dispatch decoding.
    for a in envelope_indices:
        extra = min(
            face_ceilings[a] - limits[a],
            max(0, remaining // cut_bytes[a]),
        )
        limits[a] += extra
        remaining -= extra * cut_bytes[a]

    # Balanced common scenarios retain unconditional per-period rates:
    # a non-arrival consumes a period but adds no item demand.
    snapshots = []
    if envelope_indices:
        D = len(records)
        probabilities = [record["probability"] for record in records]
        no_event = max(0.0, 1.0 - sum(probabilities))
        cumulative_counts = [[0.0] * D for _ in range(M)]
        seed = (
            917631 + 97 * T + 193 * K + 389 * I + 769 * D
        ) & 4294967295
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
                    boundary = min(
                        total, max(allocated, int(total * cumulative + shift))
                    )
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
                for pair in range(M // 2):
                    noises = []
                    aggregate = 0.0
                    for probability in probabilities + [no_event]:
                        z = -6.0
                        for _ in range(12):
                            seed = (
                                1664525 * seed + 1013904223
                            ) & 4294967295
                            z += (seed + 0.5) / 4294967296.0
                        weighted = probability ** 0.5 * z
                        noises.append(weighted)
                        aggregate += weighted
                    scale = length ** 0.5
                    for d, probability in enumerate(probabilities):
                        deviation = scale * (
                            noises[d] - probability * aggregate
                        )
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
            grid_caps=grid_caps[a],
        ))
    item_tables.sort(key=lambda entry: entry[1])

    return Artifact(
        id="online_pooled_values",
        description=(
            "One joint-facility continuation-savings function per retained item. "
            "Tightly fitted complete-order inventory duals account for other "
            "items' resource competition; forced complete-order routes derive "
            "facility-dependent focal-item savings. Compact state spaces use "
            "exact online Bellman recursion for this derived item process. "
            "Other items use mean-calibrated stochastic assignment-dual "
            "envelopes, with additional faces prioritized by economic impact. "
            "Scalar envelopes exclude duplicate endpoint slopes and receive "
            "no more faces than their distinct breakpoints require. Each item "
            "has one representation of the same continuation quantity. "
            "This is a separable approximation to the full multi-item value "
            "function. Every underlying order-route cost includes all item "
            "costs and a fresh fee for every facility used, including fallback."
        ),
        form=(
            "Dictionary with exactly four keys: "
            "'schema'='online_pooled_values_v2'; "
            "'horizon_knots'=ascending tuple of H positive integer future-period "
            "counts, ending at inst.T when T>0; "
            "'scenario_count'=integer M; "
            "'items'=tuple of at most 512 records sorted by item index. "
            "Each record is (kind,item,facilities,unit,layout,packed). "
            "item is an int; facilities is a tuple of F distinct real facility "
            "indices; unit is a positive float; packed is bytes. "
            "All packed codes are unsigned 16-bit LITTLE-ENDIAN: "
            "code[z]=packed[2*z]+256*packed[2*z+1]. "
            "A missing item/facility has zero modeled opportunity cost; "
            "facility 0 always has zero opportunity cost. "
            "Use h=max(0,T-t-1) for FUTURE periods after the current order. "
            "At h=0 all continuation values are zero. Clamp h above the last "
            "stored horizon. Between adjacent knots h0,h1 use linear "
            "interpolation with w=(h-h0)/(h1-h0), including the implicit "
            "zero-horizon value when h is below the first knot. "
            "There are two encodings of the SAME continuation-savings quantity. "
            "(1) kind='bellman': F is 1 or 2; layout is tuple caps of F "
            "nonnegative integer inventory caps. Let shape[a]=caps[a]+1, "
            "stride[0]=1, stride[a]=product(shape[:a]), N=product(shape). "
            "packed has exactly 2*H*N bytes, horizon-major. For integer stock "
            "vector s, x[a]=min(caps[a],max(0,int(s[a]))). At horizon index r, "
            "z=r*N+sum_a x[a]*stride[a], and U(s,h_r)=unit*code[z]. "
            "Interpolate VALUE levels linearly in h. Evaluate original and "
            "decremented stock vectors separately before clamping. Caps below "
            "initial stock arise only from the total-horizon bound: at most "
            "one unit of an item can be demanded per period. These tables "
            "solve the derived item model exactly at stored integer states "
            "and horizons before quantization, not the full multi-item model. "
            "(2) kind='cuts': layout is integer face count B, at most 48. "
            "packed has exactly 2*B*(F+H*M) bytes. For face l its first F codes "
            "give p[l,a]=unit*code[l*(F+H*M)+a]. The following H*M codes are "
            "horizon-major, scenario-minor. At stored horizon h_r define "
            "A[l,m,h_r]=h_r*unit*code[l*(F+H*M)+F+r*M+m]. "
            "Interpolate these TOTAL intercepts A linearly in h, using A=0 "
            "at h=0. Do not interpolate slopes or multiply them by h. "
            "For s[a]=max(0,int(S[facilities[a],item])), define "
            "U(s,h)=(1/M)*sum_m min_l(sum_a p[l,a]*s[a]+A[l,m,h]). "
            "For BOTH encodings U is future SAVINGS, not future cost. "
            "The opportunity cost of allocating the item to listed facility "
            "k is max(0,U(s,h)-U(s-e_k,h)), using the entire LIVE stock "
            "vector for that item. For cuts use this full finite difference, "
            "not merely an active face's slope. Add these opportunity costs "
            "to current variable shipping costs and optimize the COMPLETE "
            "current order. Charge inst.b[k,j] exactly once per facility "
            "actually used by that order, including facility 0; fees are "
            "charged again on every subsequent order using that facility. "
            "Exclude real facilities with less than one live unit. Items "
            "do not repeat within an order, so these differences give the "
            "exact decrement of the stored separable approximation. "
            "Do not mutate S or apply additional horizon, scarcity, or "
            "coverage multipliers. Read raw costs, fees, demand rates and "
            "initial stocks directly from inst."
        ),
        data={
            "schema": "online_pooled_values_v2",
            "horizon_knots": horizons,
            "scenario_count": M,
            "items": tuple(item_tables),
        },
    )