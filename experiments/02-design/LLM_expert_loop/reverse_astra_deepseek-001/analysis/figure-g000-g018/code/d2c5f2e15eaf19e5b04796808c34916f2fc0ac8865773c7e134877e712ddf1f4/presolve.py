# PRESOLVE_PURPOSE: Build stochastic continuation-value envelopes that couple strongly co-ordered items, preserving inventory substitution, correlated depletion, and within-order box economies.
# ARTIFACT_DATA_SCHEMA: {"schema": str, "noise_pairs": int B, "groups": tuple}. Each group is (resource_keys, price_unit, mean_unit, noise_unit, face_bytes), where resource_keys is a tuple of (facility, item) pairs. Each little-endian uint16 face contains R slopes, one demand mean, and B offset-signed demand deviations. Artifact.form documents joint, order-level finite-difference consumption.

def _ce_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _ce_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    value = sum(record["fees"][k] for k in set(plan))
    resources = []
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        value += variable
        if resource >= 0:
            resources.append(resource)
    record["seen"].add(plan)
    record["plans"].append(plan)
    record["patterns"].append((value, tuple(resources)))
    return True


def _ce_route(record, prices, forced=None):
    # forced[a] == -1 allows only capacity-free alternatives for row a.
    # All box accounting here is local to this one complete order.
    result = [None] * len(record["rows"])
    rows = []
    positions = []
    already_used = set()

    for a, source in enumerate(record["rows"]):
        restriction = None if forced is None else forced.get(a)
        row = {}
        for k, (variable, resource) in source.items():
            if restriction is not None:
                if restriction >= 0 and k != restriction:
                    continue
                if restriction < 0 and resource >= 0:
                    continue
            row[k] = variable + (prices[resource] if resource >= 0 else 0.0)
        if len(row) == 1:
            k = next(iter(row))
            result[a] = k
            already_used.add(k)
        else:
            rows.append(row)
            positions.append(a)

    m = len(rows)
    if m == 0:
        return tuple(result)

    facilities = sorted({k for row in rows for k in row})
    fees = {
        k: 0.0 if k in already_used else record["fees"][k]
        for k in facilities
    }
    if m == 1:
        result[positions[0]] = min(
            rows[0], key=lambda k: (rows[0][k] + fees[k], k)
        )
        return tuple(result)

    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= min(24000, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (value, prefix) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    candidate = value + variable
                    if not mask & bit:
                        candidate += fees[k]
                    old = following.get(new_mask)
                    if old is None or candidate < old[0]:
                        following[new_mask] = (candidate, prefix + (k,))
            states = following
        best = min(states.values(), key=lambda entry: entry[0])[1]

    elif partition_work <= 24000:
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

        best = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                best[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        best = tuple(best)

    else:
        base = tuple(
            0 if 0 in row else min(row, key=lambda k: row[k] + fees[k])
            for row in rows
        )
        independent = tuple(min(row, key=row.get) for row in rows)
        boxed = tuple(
            min(row, key=lambda k: row[k] + fees[k]) for row in rows
        )
        seeds = {base, independent, boxed}
        for original in record["plans"]:
            proposal = tuple(original[a] for a in positions)
            if all(k in rows[a] for a, k in enumerate(proposal)):
                seeds.add(proposal)

        ranked = []
        for k in facilities:
            full = tuple(
                k if k in row else base[a] for a, row in enumerate(rows)
            )
            selective = tuple(
                k if k in row and row[k] < row[base[a]] else base[a]
                for a, row in enumerate(rows)
            )
            seeds.add(full)
            seeds.add(selective)
            ranked.append((
                min(_ce_cost(rows, fees, full),
                    _ce_cost(rows, fees, selective)),
                k,
            ))
        ranked.sort()
        targets = tuple(k for _, k in ranked[:24])
        scored = sorted(
            (_ce_cost(rows, fees, plan), plan) for plan in seeds
        )
        best_value, best = scored[0]

        for _, start in scored[:2]:
            current = start
            current_value = _ce_cost(rows, fees, current)
            for _ in range(4):
                groups = {}
                for a, k in enumerate(current):
                    groups.setdefault(k, []).append(a)

                candidate = current
                candidate_value = current_value
                for a, old in enumerate(current):
                    removal = fees[old] if len(groups[old]) == 1 else 0.0
                    for k, variable in rows[a].items():
                        if k == old:
                            continue
                        delta = variable - rows[a][old] - removal
                        if k not in groups:
                            delta += fees[k]
                        if current_value + delta < candidate_value - 1e-10:
                            trial = list(current)
                            trial[a] = k
                            trial = tuple(trial)
                            value = _ce_cost(rows, fees, trial)
                            if value < candidate_value:
                                candidate, candidate_value = trial, value

                for k in targets:
                    trial = list(current)
                    for old, indices in groups.items():
                        if old == k:
                            continue
                        eligible = [
                            (a, rows[a][k] - rows[a][old])
                            for a in indices if k in rows[a]
                        ]
                        partial = [(a, d) for a, d in eligible if d < 0.0]
                        if partial and len(partial) == len(indices):
                            partial.remove(max(partial, key=lambda entry: entry[1]))
                        change = sum(d for _, d in partial)
                        chosen = tuple(a for a, _ in partial) if change < 0.0 else ()
                        change = min(0.0, change)
                        if len(eligible) == len(indices):
                            full_change = (
                                sum(d for _, d in eligible) - fees[old]
                            )
                            if full_change < change:
                                chosen = indices
                        for a in chosen:
                            trial[a] = k
                    trial = tuple(trial)
                    value = _ce_cost(rows, fees, trial)
                    if value < candidate_value - 1e-10:
                        candidate, candidate_value = trial, value

                for closed, indices in groups.items():
                    trial = list(current)
                    opened = set(groups) - {closed}
                    feasible = True
                    for a in sorted(indices, key=lambda a: len(rows[a])):
                        alternatives = [k for k in rows[a] if k != closed]
                        if not alternatives:
                            feasible = False
                            break
                        k = min(
                            alternatives,
                            key=lambda k: rows[a][k]
                            + (0.0 if k in opened else fees[k]),
                        )
                        trial[a] = k
                        opened.add(k)
                    if feasible:
                        trial = tuple(trial)
                        value = _ce_cost(rows, fees, trial)
                        if value < candidate_value - 1e-10:
                            candidate, candidate_value = trial, value

                if candidate == current:
                    break
                current, current_value = candidate, candidate_value

            if current_value < best_value:
                best, best_value = current, current_value

    for a, k in zip(positions, best):
        result[a] = k
    return tuple(result)


def _ce_fit(records, capacities, prices, temperature, sweeps):
    # Configuration dual: every column represents a complete order, or a
    # complete conditional group configuration. Resource incidence is binary.
    links = [[] for _ in capacities]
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
        for r, on in membership.items():
            on_set = set(on)
            off = tuple(a for a in range(len(patterns)) if a not in on_set)
            links[r].append((d, tuple(on), off))

    active = [r for r, entries in enumerate(links) if entries]
    for r, entries in enumerate(links):
        if not entries:
            prices[r] = 0.0

    for sweep in range(sweeps):
        largest_change = 0.0
        ordering = active if sweep % 2 == 0 else reversed(active)
        for r in ordering:
            old_price = prices[r]
            capacity = capacities[r]
            maximum_load = sum(records[d]["mass"] for d, _, _ in links[r])
            if capacity >= maximum_load:
                new_price = 0.0
            else:
                groups = []
                largest_gap = 0.0
                for d, on, off in links[r]:
                    values = scores[d]
                    on_min = min(values[a] for a in on)
                    off_min = min(values[a] for a in off)
                    on_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - on_min)
                                                / temperature))
                        ) for a in on
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - off_min)
                                                / temperature))
                        ) for a in off
                    )
                    gap = (off_min - on_min + old_price) / temperature
                    largest_gap = max(largest_gap, gap)
                    groups.append((
                        records[d]["mass"], gap, on_weight, off_weight
                    ))

                low = 0.0
                high = max(
                    temperature, old_price,
                    temperature * (largest_gap + 45.0),
                )
                for iteration in range(18):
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
                for d, on, _ in links[r]:
                    for a in on:
                        scores[d][a] += delta
        if largest_change <= max(1e-10, 0.008 * temperature):
            break
    return prices


def _ce_envelope(keys, inventory, records, horizon, face_budget, B):
    R = len(keys)
    caps = [0.0] * R
    rates = [0.0] * R
    expected_units = 0.0
    for record in records:
        possible = set()
        largest_use = 0
        for cost, resources in record["patterns"]:
            reward = -cost
            largest_use = max(largest_use, len(resources))
            for r in resources:
                caps[r] = max(caps[r], reward)
                possible.add(r)
        for r in possible:
            rates[r] += record["mass"]
        expected_units += record["mass"] * largest_use

    largest = max(caps)
    price_unit = largest / 65535.0
    temperature = max(1e-9, 0.002 * largest)
    initial_rates = [
        min(2.0 * rates[r], inventory[r] / max(1, horizon))
        for r in range(R)
    ]
    raw_faces = [[0.0] * R, list(caps)]

    seed = (12345 + 31 * horizon + 7919 * R) & 0xFFFFFFFF
    for k, i in keys:
        seed = (1664525 * seed + 1013904223
                + 104729 * (i + 1) + 1543 * k) & 0xFFFFFFFF

    if R == 1:
        levels = {}
        for record in records:
            reward = max(-cost for cost, _ in record["patterns"])
            if reward > 0.0:
                levels[reward] = levels.get(reward, 0.0) + record["mass"]
        ordered = sorted(levels.items())
        if len(ordered) <= face_budget - 2:
            raw_faces.extend([value] for value, _ in ordered)
        else:
            total = sum(probability for _, probability in ordered)
            for a in range(1, face_budget - 1):
                target = total * a / (face_budget - 1)
                cumulative = 0.0
                for value, probability in ordered:
                    cumulative += probability
                    if cumulative >= target:
                        raw_faces.append([value])
                        break
    else:
        items = sorted({i for k, i in keys})
        facilities = sorted({k for k, i in keys})
        resource_order = sorted(
            range(R),
            key=lambda r: initial_rates[r] / max(rates[r], 1e-30),
        )
        targets = [
            list(initial_rates),
            [0.50 * value for value in initial_rates],
            [1.50 * value for value in initial_rates],
            [0.80 * value for value in rates],
        ]

        # Explicit faces near joint depletion boundaries are important:
        # paired items often exhaust together, and whole facilities compete.
        for i in items:
            targets.append([
                0.0 if item == i else initial_rates[r]
                for r, (k, item) in enumerate(keys)
            ])
        for k in facilities:
            targets.append([
                0.0 if facility == k else initial_rates[r]
                for r, (facility, i) in enumerate(keys)
            ])
        for r in resource_order:
            target = list(initial_rates)
            target[r] = 0.0
            targets.append(target)
        for k in facilities:
            targets.append([
                max(initial_rates[r], 0.70 * rates[r])
                if facility == k else 0.0
                for r, (facility, i) in enumerate(keys)
            ])

        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        work = sum(
            len(record["patterns"])
            + sum(len(resources) for _, resources in record["patterns"])
            for record in records
        )
        sweeps = max(3, min(8, int(18000 / max(1, work))))
        loads = (0.18, 0.40, 0.65, 0.85, 1.00, 1.20, 1.55, 2.10)
        current = [0.0] * R

        for f in range(max(0, face_budget - 2)):
            if f < len(targets):
                capacities = targets[f]
            else:
                weights = []
                for r in range(R):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.70 * shares[r] + 0.30 / R)
                        * (0.10 + 3.0 * u * u)
                    )
                total = sum(weights)
                load = expected_units * loads[(f - len(targets)) % len(loads)]
                capacities = [
                    min(2.0 * rates[r], load * weights[r] / total)
                    for r in range(R)
                ]
                if f % 4 == 0:
                    k = facilities[(f // 4) % len(facilities)]
                    capacities = [
                        0.0 if facility == k else capacities[r]
                        for r, (facility, i) in enumerate(keys)
                    ]
                elif f % 4 == 1 and len(items) > 1:
                    i = items[(f // 4) % len(items)]
                    capacities = [
                        0.0 if item == i else capacities[r]
                        for r, (k, item) in enumerate(keys)
                    ]

            if f % 4 == 0:
                current = [0.0] * R
            current = _ce_fit(
                records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(caps[r], current[r])) for r in range(R)
            ]
            raw_faces.append(list(current))

    codes_seen = set()
    face_codes = []
    for a, face in enumerate(raw_faces):
        rounding = 0.999999999 if a == 1 else 0.5
        codes = tuple(
            min(65535, max(0, int(value / price_unit + rounding)))
            for value in face
        )
        if codes not in codes_seen:
            codes_seen.add(codes)
            face_codes.append(codes)
        if len(face_codes) >= face_budget:
            break

    # Each demand class receives one shared shock vector. A class is a
    # complete arrival, not an independently sampled occurrence of each item.
    normals = []
    for _ in range(len(records) + 1):
        row = []
        for _ in range(B):
            value = -6.0
            for _ in range(12):
                seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                value += (seed + 0.5) / 4294967296.0
            row.append(value)
        norm = (sum(value * value for value in row) / B) ** 0.5
        if norm > 1e-12:
            row = [value / norm for value in row]
        normals.append(row)

    total_rate = sum(record["mass"] for record in records)
    common = [
        max(0.0, 1.0 - total_rate) ** 0.5 * normals[-1][a]
        for a in range(B)
    ]
    for d, record in enumerate(records):
        weight = record["mass"] ** 0.5
        for a in range(B):
            common[a] += weight * normals[d][a]

    faces = []
    for codes in face_codes:
        prices = [code * price_unit for code in codes]
        mean = 0.0
        second = 0.0
        deviations = [0.0] * B
        for d, record in enumerate(records):
            surplus = max(
                0.0,
                max(
                    -cost - sum(prices[r] for r in resources)
                    for cost, resources in record["patterns"]
                ),
            )
            probability = record["mass"]
            mean += probability * surplus
            second += probability * surplus * surplus
            weight = probability ** 0.5 * surplus
            for a in range(B):
                deviations[a] += weight * normals[d][a]
        for a in range(B):
            deviations[a] -= mean * common[a]

        variance = max(0.0, second - mean * mean)
        empirical = sum(value * value for value in deviations) / B
        if variance <= 1e-24:
            deviations = [0.0] * B
        elif empirical > 1e-24:
            correction = (variance / empirical) ** 0.5
            deviations = [value * correction for value in deviations]
        faces.append((codes, mean, deviations))

    max_mean = max((mean for _, mean, _ in faces), default=0.0)
    max_noise = max(
        (abs(value) for _, _, row in faces for value in row), default=0.0
    )
    mean_unit = max_mean / 65535.0 if max_mean > 0.0 else 1.0
    noise_unit = max_noise / 32767.0 if max_noise > 0.0 else 1.0
    packed = bytearray()

    for codes, mean, deviations in faces:
        entries = list(codes)
        entries.append(min(65535, max(0, int(mean / mean_unit + 0.5))))
        for value in deviations:
            magnitude = int(abs(value) / noise_unit + 0.5)
            signed = magnitude if value >= 0.0 else -magnitude
            entries.append(max(1, min(65535, 32768 + signed)))
        for code in entries:
            packed.append(code & 255)
            packed.append(code >> 8)

    return (
        tuple((int(k), int(i)) for k, i in keys),
        float(price_unit),
        float(mean_unit),
        float(noise_unit),
        bytes(packed),
    )


def presolve(inst):
    K = int(inst.n_facilities)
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

    demanded_items = sorted({i for items, j in classes for i in items})
    resource_index = {}
    resource_keys = []
    stocks = []
    item_resources = {}
    for i in demanded_items:
        for k in range(1, K):
            stock = float(inst.S[k, i])
            if 1.0 <= stock < float("inf"):
                r = len(stocks)
                resource_index[(k, i)] = r
                resource_keys.append((k, i))
                stocks.append(stock)
                item_resources.setdefault(i, []).append(r)

    zero_prices = [0.0] * len(stocks)
    records = []
    weighted_savings = 0.0
    expected_items = 0.0
    item_rates = {}
    pair_mass = {}
    pair_box_weight = {}

    for (items, j), probability in sorted(classes.items()):
        rows = []
        facilities = {0}
        for i in items:
            row = {0: (float(inst.c[0, i, j]), -1)}
            for k in range(1, K):
                if float(inst.S[k, i]) >= 1.0:
                    row[k] = (
                        float(inst.c[k, i, j]),
                        resource_index.get((k, i), -1),
                    )
                    facilities.add(k)
            rows.append(row)
            item_rates[i] = item_rates.get(i, 0.0) + probability

        fees = {k: float(inst.b[k, j]) for k in facilities}
        record = {
            "items": items,
            "rows": rows,
            "fees": fees,
            "probability": probability,
            "mass": horizon * probability,
            "seen": set(),
            "plans": [],
            "patterns": [],
        }
        _ce_add(record, (0,) * len(items))
        _ce_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        _ce_add(record, tuple(
            min(row, key=lambda k: row[k][0] + fees[k]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _ce_add(record, tuple(k if k in row else 0 for row in rows))
            _ce_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _ce_add(record, _ce_route(record, zero_prices))
        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

        eligible = [i for i in items if i in item_resources]
        box_signal = abs(fees[0]) + sum(
            abs(fees[k]) for k in facilities if k != 0
        ) / max(1, len(facilities) - 1)
        for a, i in enumerate(eligible):
            for other in eligible[:a]:
                pair = (other, i)
                pair_mass[pair] = pair_mass.get(pair, 0.0) + probability
                pair_box_weight[pair] = (
                    pair_box_weight.get(pair, 0.0) + probability * box_signal
                )

    temperature = max(
        1e-8, 0.007 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = list(zero_prices)
    if horizon > 0 and stocks and records:
        for _ in range(6):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(10, int(650000 / max(1, work))))
            prices = _ce_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _ce_add(record, _ce_route(record, prices)):
                    added = True
            if not added:
                break

    # Disjoint pairs are selected only when co-occurrence and box coupling
    # justify spending representation capacity on cross-item interactions.
    candidates = []
    for (i, other), mass in pair_mass.items():
        if len(item_resources[i]) + len(item_resources[other]) > 18:
            continue
        association = mass / max(
            1e-30, min(item_rates[i], item_rates[other])
        )
        box_weight = pair_box_weight[(i, other)]
        if association < 0.35 or box_weight <= 1e-12:
            continue
        mutual = mass / max(item_rates[i], item_rates[other], 1e-30)
        score = box_weight * mutual ** 0.5
        candidates.append((-score, i, other))
    candidates.sort()

    assigned = set()
    item_groups = []
    for _, i, other in candidates:
        if i not in assigned and other not in assigned:
            item_groups.append((i, other))
            assigned.add(i)
            assigned.add(other)
    for i in sorted(item_resources):
        if i not in assigned:
            item_groups.append((i,))
    item_groups.sort()

    item_to_group = {}
    group_global_resources = []
    group_local_index = []
    for g, items in enumerate(item_groups):
        global_resources = sorted(
            r for i in items for r in item_resources[i]
        )
        group_global_resources.append(global_resources)
        group_local_index.append({
            r: a for a, r in enumerate(global_resources)
        })
        for i in items:
            item_to_group[i] = g

    menus = [{} for _ in item_groups]
    for record in records:
        best = _ce_route(record, prices)
        _ce_add(record, best)
        positions_by_group = {}
        for a, i in enumerate(record["items"]):
            if i in item_to_group:
                positions_by_group.setdefault(item_to_group[i], []).append(a)

        for g, positions in sorted(positions_by_group.items()):
            local_index = group_local_index[g]
            outside_plan = _ce_route(
                record, prices, {a: -1 for a in positions}
            )
            projected = {}
            local_choices = {
                tuple(plan[a] for a in positions)
                for plan in record["plans"]
            }
            local_choices.add(tuple(outside_plan[a] for a in positions))
            local_choices.add(tuple(best[a] for a in positions))
            local_choices.add((0,) * len(positions))

            options = [tuple(sorted(record["rows"][a])) for a in positions]
            combinations = 1
            for option in options:
                combinations *= len(option)

            if combinations <= 100:
                complete = [()]
                for option in options:
                    complete = [
                        prefix + (k,) for prefix in complete for k in option
                    ]
                local_choices.update(complete)
            else:
                anchors = [
                    tuple(outside_plan[a] for a in positions),
                    tuple(best[a] for a in positions),
                    (0,) * len(positions),
                ]
                for anchor in anchors:
                    for z, option in enumerate(options):
                        for k in option:
                            choice = list(anchor)
                            choice[z] = k
                            local_choices.add(tuple(choice))
                facilities = sorted({k for option in options for k in option})
                for k in facilities:
                    local_choices.add(tuple(
                        k if k in record["rows"][a] else outside_plan[a]
                        for a in positions
                    ))

            # Optimize all non-group assignments conditionally. Their fluid
            # prices account for competition without allocating any box fee
            # fractionally or treating it as a horizon-wide activation.
            plans = [outside_plan]
            for choice in sorted(local_choices):
                plans.append(_ce_route(
                    record, prices,
                    {a: k for a, k in zip(positions, choice)},
                ))

            for plan in plans:
                value = sum(record["fees"][k] for k in set(plan))
                consumed = []
                for a, k in enumerate(plan):
                    variable, r = record["rows"][a][k]
                    value += variable
                    if r in local_index:
                        consumed.append(local_index[r])
                    elif r >= 0:
                        value += prices[r]
                consumed = tuple(sorted(consumed))
                previous = projected.get(consumed)
                if previous is None or value < previous:
                    projected[consumed] = value

            outside = projected[()]
            patterns = [(0.0, ())]
            for consumed, value in sorted(projected.items()):
                saving = outside - value
                if consumed and saving > 1e-10:
                    patterns.append((-saving, consumed))
            if len(patterns) > 1:
                key = tuple(patterns)
                menus[g][key] = (
                    menus[g].get(key, 0.0) + record["probability"]
                )

    specifications = []
    for g, merged in enumerate(menus):
        if not merged:
            continue
        used = sorted({
            r for patterns in merged
            for cost, resources in patterns for r in resources
        })
        remap = {old: new for new, old in enumerate(used)}
        global_resources = group_global_resources[g]
        keys = [resource_keys[global_resources[r]] for r in used]
        inventory = [stocks[global_resources[r]] for r in used]
        local_records = []
        expected_reward = 0.0
        demand_rate = 0.0

        for patterns, probability in sorted(merged.items()):
            converted = [
                (cost, tuple(remap[r] for r in resources))
                for cost, resources in patterns
            ]
            local_records.append({
                "mass": probability,
                "patterns": converted,
            })
            expected_reward += probability * max(-cost for cost, _ in patterns)
            demand_rate += probability

        impact = expected_reward * min(
            max(1, horizon),
            sum(inventory) / max(demand_rate, 1e-30),
        )
        specifications.append({
            "keys": keys,
            "inventory": inventory,
            "records": local_records,
            "impact": impact,
        })

    # Budget packed faces plus conservative pickle/index overhead. No raw
    # instance arrays, demand tables, or configuration catalogues are stored.
    B = 12
    available = 218000
    selected = []
    specifications.sort(
        key=lambda entry: (-entry["impact"], tuple(entry["keys"]))
    )
    for specification in specifications:
        R = len(specification["keys"])
        stride = 2 * (R + 1 + B)
        base_cost = 260 + 24 * R + 4 * stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = stride
            specification["limit"] = min(96, 24 + 5 * R)
            available -= base_cost
            selected.append(specification)

    for _ in range(92):
        added = False
        for specification in selected:
            if (
                specification["faces"] < specification["limit"]
                and specification["stride"] <= available
            ):
                specification["faces"] += 1
                available -= specification["stride"]
                added = True
        if not added:
            break

    group_models = []
    for specification in sorted(
        selected, key=lambda entry: tuple(entry["keys"])
    ):
        group_models.append(_ce_envelope(
            specification["keys"],
            specification["inventory"],
            specification["records"],
            horizon,
            specification["faces"],
            B,
        ))

    return Artifact(
        id="coupled_inventory_envelopes",
        description=(
            "A single stochastic continuation-value model, separable across "
            "disjoint item groups but joint across every retained facility and "
            "the strongly co-ordered items within each group. Conditional "
            "complete-order configuration rewards retain shared box economies "
            "rather than counting the same avoided fallback box independently "
            "for two frequently co-ordered items. Initial full-order fluid "
            "shadow prices calibrate competition from items outside a group. "
            "Shared arrival shocks preserve both facility substitution and "
            "correlated depletion of paired items. All calibration routes "
            "charge each item cost and each used facility's box fee once for "
            "that order, including facility 0."
        ),
        form=(
            "Data has exactly three keys: "
            "schema='coupled_inventory_envelopes_v2'; noise_pairs=B, a positive "
            "int; groups, a tuple of group records. A group record is "
            "(resource_keys, price_unit, mean_unit, noise_unit, face_bytes). "
            "resource_keys is a tuple of R distinct (k,i) integer pairs with "
            "k>0. An item occurs in at most one group; several facilities for "
            "that item may occur in its group. Missing resources have zero "
            "continuation contribution. The three units are positive floats. "
            "face_bytes consists of F consecutive faces of exactly "
            "2*(R+1+B) bytes each. Decode every word as unsigned little-endian "
            "uint16: word=blob[o]+256*blob[o+1]. In a face, the first R words "
            "times price_unit are slopes pi[f,r]; the next word times "
            "mean_unit is the per-period mean mu[f]; each of the last B words "
            "decodes as z[f,a]=(word-32768)*noise_unit. "
            "CONSUMPTION: let h=max(0,T-t-1), the periods AFTER the current "
            "arrival, including periods without an order. For each face form "
            "2*B intercepts in the fixed order "
            "(max(0,h*mu+sqrt(h)*z[0]), max(0,h*mu-sqrt(h)*z[0]), ...). "
            "Let raw_mean be their mean. Multiply all these intercepts by "
            "h*mu/raw_mean when raw_mean>0; otherwise set them to zero. "
            "Call the results A[f,m]. The same scenario index m must be used "
            "across every face within this group. No randomness or resampling "
            "is needed. For s[r]=S[k,i] at resource_keys[r]=(k,i), define "
            "V_g(h,s)=mean_m min_f(dot(pi[f],s)+A[f,m]); define V_g(0,s)=0. "
            "This is one joint continuation surface, not a set of policies. "
            "For a proposed COMPLETE current-order assignment sigma, define "
            "x_g[r]=1 if that order assigns item i to facility k, else 0. "
            "Its opportunity cost is the SUM OVER GROUPS of "
            "V_g(h,s_g)-V_g(h,s_g-x_g). Re-minimize over all faces after "
            "subtracting the entire group's consumption vector. In particular, "
            "when both paired items are shipped, do NOT add their separate "
            "one-unit marginal costs: that loses the box and depletion "
            "interaction this model was built to represent. "
            "Efficient evaluation: precompute all face/scenario scores "
            "dot(pi[f],s)+A[f,m] once for the current order, then subtract "
            "sum(pi[f,r] for consumed r) to evaluate each candidate assignment. "
            "Only groups containing current-order items need be evaluated. "
            "Single-unit marginal prices or active-face slopes may generate "
            "candidate routes, but rank and refine complete routes using the "
            "joint finite difference above. Minimize actual current-order "
            "cost plus this continuation loss. Actual cost is "
            "sum_i inst.c[sigma[i],i,j] plus "
            "sum(inst.b[k,j] for k in set(sigma.values())), including k=0. "
            "Exclude real facilities with S[k,i]<1; facility 0 is unlimited. "
            "Do not mutate S, and do not apply an additional horizon, coverage, "
            "or scarcity multiplier. Clip only negative numerical roundoff "
            "in continuation losses. At h=0 minimize actual order cost."
        ),
        data={
            "schema": "coupled_inventory_envelopes_v2",
            "noise_pairs": B,
            "groups": tuple(group_models),
        },
    )