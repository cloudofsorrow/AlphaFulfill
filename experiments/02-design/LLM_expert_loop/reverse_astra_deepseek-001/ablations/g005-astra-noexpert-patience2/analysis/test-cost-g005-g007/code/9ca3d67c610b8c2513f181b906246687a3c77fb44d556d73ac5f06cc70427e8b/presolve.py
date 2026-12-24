# PRESOLVE_PURPOSE: Precompute substitution-aware inventory continuation values, using stochastic online Bellman recursions where affordable and correlated transportation-dual envelopes elsewhere.
# ARTIFACT_DATA_SCHEMA: {"schema": "online_network_values_v2", "noise_pairs": B, "items": tuple(records)}. Records encode one per-item joint-inventory continuation function, either ("bellman", item, facilities, caps, times, value_unit, uint24_bytes) or ("envelope", item, facilities, price_unit, mean_unit, noise_unit, uint16_bytes). Artifact.form specifies indexing, interpolation, and whole-unit opportunity costs.

def _iv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _iv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    cost = sum(record["fees"][k] for k in set(plan))
    resources = []
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        cost += variable
        if resource >= 0:
            resources.append(resource)
    record["seen"].add(plan)
    record["plans"].append(plan)
    record["patterns"].append((cost, tuple(resources)))
    return True


def _iv_route(record, prices, fixed=None):
    rows = []
    for a, row in enumerate(record["rows"]):
        rows.append({
            k: variable + (prices[r] if r >= 0 else 0.0)
            for k, (variable, r) in row.items()
            if fixed is None or a != fixed[0] or k == fixed[1]
        })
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

    if facility_work <= min(24000, partition_work):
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

    if partition_work <= 24000:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size
        for k in facilities:
            available = sum(
                1 << a for a, row in enumerate(rows) if k in row
            )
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

    base = tuple(
        0 if 0 in row else min(row, key=row.get) for row in rows
    )
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = [base, independent, boxed]
    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            seeds.append(plan)

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a]
                     for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.extend((full, selective))
        ranked.append((
            min(_iv_cost(rows, fees, full),
                _iv_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_iv_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _iv_cost(rows, fees, current)
        for _ in range(4):
            candidate, candidate_cost = current, current_cost
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if current_cost + delta < candidate_cost - 1e-10:
                        proposal = list(current)
                        proposal[a] = k
                        candidate = tuple(proposal)
                        candidate_cost = _iv_cost(rows, fees, candidate)

            for k in targets:
                proposal = list(current)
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
                    chosen = ()
                    change = 0.0
                    partial_change = sum(d for _, d in partial)
                    if partial_change < change:
                        chosen = tuple(a for a, _ in partial)
                        change = partial_change
                    if len(eligible) == len(indices):
                        full_change = sum(d for _, d in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _iv_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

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
                    value = _iv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _iv_fit(records, stocks, prices, temperature, sweeps):
    # Configuration-dual optimization: each pattern is ONE complete order.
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
            capacity = stocks[r]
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
                            -min(745.0, max(
                                0.0, (values[a] - on_min) / temperature
                            ))
                        ) for a in on
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(
                                0.0, (values[a] - off_min) / temperature
                            ))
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
                    temperature * (largest_gap + 45.0)
                )
                for iteration in range(21):
                    middle = 0.0 if iteration == 0 else 0.5 * (low + high)
                    scaled = middle / temperature
                    load = 0.0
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
                for d, on, _ in links[r]:
                    for a in on:
                        scores[d][a] += delta
        if largest_change <= max(1e-10, 0.006 * temperature):
            break
    return prices


def _iv_model(specification, horizon, B):
    item = specification["item"]
    facilities = specification["facilities"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    G = len(facilities)

    if specification["kind"] == "bellman":
        caps = specification["caps"]
        times = specification["times"]
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= cap + 1

        previous = [0.0] * size
        snapshots = [list(previous)]
        wanted = set(times[1:])

        if G == 1:
            # Exact stop-loss evaluation of E[(reward - marginal)^+].
            distribution = {}
            for probability, values in rewards:
                value = values[0]
                if value > 0.0:
                    distribution[value] = (
                        distribution.get(value, 0.0) + probability
                    )
            levels = sorted(distribution)
            L = len(levels)
            tail_probability = [0.0] * (L + 1)
            tail_reward = [0.0] * (L + 1)
            for a in range(L - 1, -1, -1):
                p = distribution[levels[a]]
                tail_probability[a] = tail_probability[a + 1] + p
                tail_reward[a] = tail_reward[a + 1] + p * levels[a]
            mean_reward = tail_reward[0]

            for h in range(1, times[-1] + 1):
                following = [0.0] * size
                for state in range(1, min(size, h)):
                    marginal = max(
                        0.0, previous[state] - previous[state - 1]
                    )
                    low, high = 0, L
                    while low < high:
                        middle = (low + high) // 2
                        if levels[middle] <= marginal:
                            low = middle + 1
                        else:
                            high = middle
                    gain = tail_reward[low] - marginal * tail_probability[low]
                    following[state] = previous[state] + max(0.0, gain)

                # With at least h units, every possible beneficial arrival
                # over h periods can be accepted.
                unrestricted = h * mean_reward
                for state in range(h, size):
                    following[state] = unrestricted
                previous = following
                if h in wanted:
                    snapshots.append(list(previous))
        else:
            neighbors = [()] * size
            for state in range(1, size):
                neighbors[state] = tuple(
                    (g, state - strides[g])
                    for g in range(G)
                    if (state // strides[g]) % (caps[g] + 1) > 0
                )
            for h in range(1, times[-1] + 1):
                following = [0.0] * size
                for state in range(1, size):
                    base = previous[state]
                    losses = tuple(
                        (g, max(0.0, base - previous[neighbor]))
                        for g, neighbor in neighbors[state]
                    )
                    gain = 0.0
                    for probability, values in rewards:
                        best = 0.0
                        for g, loss in losses:
                            improvement = values[g] - loss
                            if improvement > best:
                                best = improvement
                        gain += probability * best
                    following[state] = base + gain
                previous = following
                if h in wanted:
                    snapshots.append(list(previous))

        largest = max(max(values) for values in snapshots)
        unit = largest / 16777215.0 if largest > 0.0 else 1.0
        packed = bytearray()
        for values in snapshots:
            for value in values:
                code = min(16777215, max(0, int(value / unit + 0.5)))
                packed.append(code & 255)
                packed.append((code >> 8) & 255)
                packed.append(code >> 16)
        return (
            "bellman", int(item), tuple(int(k) for k in facilities),
            tuple(int(cap) for cap in caps), tuple(int(h) for h in times),
            float(unit), bytes(packed)
        )

    face_budget = specification["faces"]
    caps = [
        max(values[g] for probability, values in rewards)
        for g in range(G)
    ]
    largest = max(caps)
    price_unit = largest / 65535.0
    rate = sum(probability for probability, values in rewards)
    local_records = []
    for probability, values in rewards:
        patterns = [(0.0, ())]
        patterns.extend(
            (-value, (g,)) for g, value in enumerate(values) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, list(caps)]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-9, 0.0025 * largest)

    if G == 1:
        levels = sorted({values[0] for _, values in rewards if values[0] > 0.0})
        if len(levels) <= face_budget - 1:
            raw_faces.extend([value] for value in levels)
        else:
            ordered = sorted((values[0], p) for p, values in rewards)
            for a in range(1, face_budget - 1):
                target = rate * a / (face_budget - 1)
                cumulative = 0.0
                for value, probability in ordered:
                    cumulative += probability
                    if cumulative >= target:
                        raw_faces.append([value])
                        break
    else:
        initial_rates = [
            min(rate * 2.0, stock / max(1, horizon)) for stock in inventory
        ]
        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        current = [0.0] * G
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(3, min(9, int(14000 / max(1, work))))
        loads = (0.12, 0.35, 0.60, 0.82, 0.98, 1.12, 1.40, 1.85)

        # Include the initial capacity ratio, depleted alternatives, and
        # broad pooled-stock regimes. Faces all belong to the same value
        # envelope; they are not different policies.
        for f in range(max(0, face_budget - 2)):
            if f == 0:
                capacities = list(initial_rates)
            elif f <= G:
                capacities = list(initial_rates)
                capacities[f - 1] = 0.0
            elif f <= 2 * G:
                capacities = [0.0] * G
                g = f - G - 1
                capacities[g] = rate * (0.35 + 0.55 * (g + 1) / G)
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.72 * shares[g] + 0.28 / G) * (0.12 + 2.8 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _iv_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(caps[g], current[g])) for g in range(G)
            ]
            raw_faces.append(list(current))

    codes_seen = set()
    face_codes = []
    for a, face in enumerate(raw_faces):
        if a == 1:
            codes = tuple(
                min(65535, max(0, int(value / price_unit + 0.999999999)))
                for value in face
            )
        else:
            codes = tuple(
                min(65535, max(0, int(value / price_unit + 0.5)))
                for value in face
            )
        if codes not in codes_seen:
            codes_seen.add(codes)
            face_codes.append(codes)
        if len(face_codes) >= face_budget:
            break

    normals = []
    for _ in range(len(rewards) + 1):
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

    common_noise = [
        max(0.0, 1.0 - rate) ** 0.5 * normals[-1][a]
        for a in range(B)
    ]
    for d, (probability, values) in enumerate(rewards):
        weight = probability ** 0.5
        for a in range(B):
            common_noise[a] += weight * normals[d][a]

    faces = []
    for codes in face_codes:
        prices = [code * price_unit for code in codes]
        mean = 0.0
        second = 0.0
        deviations = [0.0] * B
        for d, (probability, values) in enumerate(rewards):
            surplus = max(
                0.0, max(values[g] - prices[g] for g in range(G))
            )
            mean += probability * surplus
            second += probability * surplus * surplus
            weight = probability ** 0.5 * surplus
            for a in range(B):
                deviations[a] += weight * normals[d][a]
        for a in range(B):
            deviations[a] -= mean * common_noise[a]

        variance = max(0.0, second - mean * mean)
        empirical = sum(value * value for value in deviations) / B
        if variance <= 1e-24:
            deviations = [0.0] * B
        elif empirical > 1e-24:
            correction = (variance / empirical) ** 0.5
            deviations = [value * correction for value in deviations]
        faces.append((codes, mean, tuple(deviations)))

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
        "envelope", int(item), tuple(int(k) for k in facilities),
        float(price_unit), float(mean_unit), float(noise_unit), bytes(packed)
    )


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))
    future_horizon = max(0, horizon - 1)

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
    stocks = []
    for k in range(1, K):
        for i in demanded_items:
            stock = float(inst.S[k, i])
            if 1.0 <= stock < float("inf"):
                resource_index[k * I + i] = len(stocks)
                stocks.append(float(int(stock)))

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
                if float(inst.S[k, i]) >= 1.0:
                    r = resource_index.get(k * I + i, -1)
                    row[k] = (float(inst.c[k, i, j]), r)
                    facilities.add(k)
            rows.append(row)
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
        _iv_add(record, (0,) * len(items))
        _iv_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _iv_add(record, tuple(k if k in row else 0 for row in rows))
            _iv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _iv_add(record, _iv_route(record, zero_prices))
        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    temperature = max(
        1e-8, 0.008 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = list(zero_prices)
    if horizon > 0 and stocks and records:
        for _ in range(5):
            work = sum(
                len(record["patterns"]) * (
                    20 + sum(len(resources) for _, resources
                             in record["patterns"])
                    / max(1, len(record["patterns"]))
                )
                for record in records
            )
            sweeps = max(3, min(10, int(700000 / max(1.0, work))))
            prices = _iv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _iv_add(record, _iv_route(record, prices)):
                    added = True
            if not added:
                break

    # Enrich the configuration master before the final calibration.
    # Each forced route still pays precisely its own order's used-box fees.
    for record in records:
        best = _iv_route(record, prices)
        _iv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _iv_add(record, proposal)
                _iv_add(record, _iv_route(record, prices, fixed=(a, k)))

    if horizon > 0 and stocks and records:
        for _ in range(2):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(7, int(650000 / max(1, work))))
            prices = _iv_fit(records, stocks, prices, temperature, sweeps)
            for record in records:
                _iv_add(record, _iv_route(record, prices))

    by_item = {}
    for record in records:
        conditional = [{} for _ in record["items"]]
        for plan, (cost, resources) in zip(
            record["plans"], record["patterns"]
        ):
            score = cost + sum(prices[r] for r in resources)
            for a, k in enumerate(plan):
                r = record["rows"][a][k][1]
                value = score - (prices[r] if r >= 0 else 0.0)
                previous = conditional[a].get(k)
                if previous is None or value < previous:
                    conditional[a][k] = value

        for a, i in enumerate(record["items"]):
            alternatives = conditional[a]
            outside = alternatives[0]
            for k, (_, r) in record["rows"][a].items():
                if k != 0 and r < 0:
                    outside = min(outside, alternatives[k])
            values = {}
            for k, (_, r) in record["rows"][a].items():
                if r >= 0:
                    values[k] = max(0.0, outside - alternatives[k])
            if any(value > 1e-10 for value in values.values()):
                by_item.setdefault(i, []).append(
                    (record["probability"], values)
                )

    specifications = []
    for i, entries in sorted(by_item.items()):
        facilities = sorted({
            k for probability, values in entries
            for k, value in values.items() if value > 1e-10
        })
        if not facilities:
            continue
        merged = {}
        for probability, values in entries:
            vector = tuple(float(values.get(k, 0.0)) for k in facilities)
            if max(vector) > 0.0:
                merged[vector] = merged.get(vector, 0.0) + probability
        rewards = [
            (probability, vector)
            for vector, probability in sorted(merged.items())
        ]
        inventory = [float(int(inst.S[k, i])) for k in facilities]
        rate = sum(probability for probability, vector in rewards)
        expected_reward = sum(
            probability * max(vector) for probability, vector in rewards
        )
        impact = expected_reward * min(
            max(1, horizon), sum(inventory) / max(rate, 1e-30)
        )
        specifications.append({
            "item": i,
            "facilities": facilities,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
            "kind": "envelope",
        })

    # Conservative byte accounting leaves ample space for tuple framing,
    # identifiers, the documented schema, and the Artifact itself.
    B = 8
    available = 218000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 240 + 12 * G + 8 * stride
        if base_cost <= available:
            specification["faces"] = 8
            specification["stride"] = stride
            specification["budget_cost"] = base_cost
            available -= base_cost
            selected.append(specification)

    # Spend the most expensive representation on networks for which online
    # Bellman recursion is tractable. This replaces, rather than supplements,
    # that item's envelope: the consumer always receives one value function.
    candidates = []
    if future_horizon >= 2:
        times = list(range(min(8, future_horizon) + 1))
        while times[-1] < future_horizon:
            following = max(times[-1] + 1, int(times[-1] * 1.25 + 0.5))
            times.append(min(future_horizon, following))
        times = tuple(times)

        for specification in selected:
            G = len(specification["facilities"])
            rewards = specification["rewards"]
            inventory = specification["inventory"]
            caps = []
            size = 1
            for g in range(G):
                rate = min(1.0, sum(
                    probability for probability, values in rewards
                    if values[g] > 0.0
                ))
                mean = future_horizon * rate
                variance = future_horizon * rate * max(0.0, 1.0 - rate)
                # Far-tail truncation saves space; within this lattice the
                # categorical-period Bellman recursion is exact.
                tail_cap = max(1, int(mean + 8.0 * variance ** 0.5 + 12.0) + 1)
                cap = min(int(inventory[g]), future_horizon, tail_cap)
                caps.append(cap)
                size *= cap + 1
                if size > 3500:
                    break
            if len(caps) != G or size > 3500:
                continue

            if G == 1:
                levels = len({values[0] for _, values in rewards})
                work = future_horizon * size * (3 + levels.bit_length())
            else:
                work = (
                    future_horizon * size * max(1, len(rewards)) * G * 2
                )
            if work > 18000000:
                continue
            byte_cost = (
                320 + 16 * G + 12 * len(times)
                + 3 * size * len(times)
            )
            if byte_cost > 60000:
                continue
            extra = max(0, byte_cost - specification["budget_cost"])
            priority = specification["impact"] / max(512, extra) ** 0.5
            candidates.append((
                -priority, specification["item"], specification,
                tuple(caps), times, work, byte_cost, extra
            ))

    remaining_work = 42000000
    remaining_dp_bytes = 112000
    for _, _, specification, caps, times, work, byte_cost, extra in sorted(
        candidates, key=lambda entry: (entry[0], entry[1])
    ):
        if (
            extra <= available
            and work <= remaining_work
            and byte_cost <= remaining_dp_bytes
        ):
            specification["kind"] = "bellman"
            specification["caps"] = caps
            specification["times"] = times
            available -= extra
            remaining_work -= work
            remaining_dp_bytes -= byte_cost

    # Retain useful face diversity for the higher-dimensional networks.
    for _ in range(40):
        added = False
        for specification in selected:
            if specification["kind"] != "envelope":
                continue
            if specification["stride"] <= available:
                specification["faces"] += 1
                available -= specification["stride"]
                added = True
        if not added:
            break

    models = tuple(
        _iv_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="online_network_values",
        description=(
            "One continuation-value model for joint real-facility inventory "
            "of each retained item. Small networks use stochastic online "
            "Bellman values, preserving integer demand, no-arrival periods, "
            "substitution, and the inability to foresee future order classes. "
            "Larger networks use correlated transportation-dual envelopes. "
            "Both encode the same type of future savings function, not "
            "alternative policy signals. Rewards are calibrated from complete "
            "order configurations after an enriched fluid-dual fit. All "
            "configuration costs include every item's variable cost and one "
            "box fee per facility used by that order, including fallback."
        ),
        form=(
            "Three data keys: schema='online_network_values_v2'; "
            "noise_pairs=B, a positive integer; items, a tuple of records "
            "sorted by item index. Exactly one record per retained item. "
            "Each record has seven fields. "
            "COMMON CONSUMPTION: h=max(0,T-t-1) counts future PERIODS, including "
            "no-arrivals. All values are expected future SAVINGS. V_i(0,s)=0. "
            "For each currently feasible real facility k, its opportunity "
            "cost is max(0,V_i(h,S_i)-V_i(h,S_i-e_k)), evaluated using the "
            "current inventory at ALL facilities in that item's record. "
            "Use the two original stock vectors before applying any clipping. "
            "An omitted item or facility has zero opportunity cost. "
            "Facility 0 always has zero opportunity cost and unlimited stock. "
            "Never route to a real facility with stock<1. Add opportunity "
            "costs to actual inst.c[k,i,j], then minimize the complete current "
            "order's adjusted item costs plus exactly one actual inst.b[k,j] "
            "for EACH used facility, including 0. Do not add any extra "
            "coverage, horizon, or scarcity multiplier. "
            "BELLMan RECORD: ('bellman',i,facilities,caps,times,unit,blob). "
            "facilities is an ascending tuple of G real facility indices. "
            "caps has G positive integer lattice bounds. times is an ascending "
            "tuple of L integer horizon nodes, starts at zero, and ends at "
            "max(0,inst.T-1). unit is positive. Let stride[0]=1 and "
            "stride[g]=product_{a<g}(caps[a]+1); N=product_g(caps[g]+1). "
            "For a stock vector set u[g]=min(caps[g],max(0,int(s[g]))), and "
            "x=sum_g stride[g]*u[g]. blob contains exactly 3*L*N bytes. "
            "At time-node index ell the value at x is unit times the unsigned "
            "little-endian uint24 at offset o=3*(ell*N+x): "
            "blob[o]+256*blob[o+1]+65536*blob[o+2]. "
            "Interpolate VALUES linearly between the two surrounding time "
            "nodes; use the endpoint at an exact node. Nodes were computed "
            "by categorical-period stochastic Bellman recursion, not "
            "clairvoyant demand optimization. Values at stocks above caps "
            "use the capped state; some caps truncate negligible far tails. "
            "Compute whole-unit differences by evaluating the table twice, "
            "not by selecting an adjacent cell before clipping the stocks. "
            "ENVELOPE RECORD: "
            "('envelope',i,facilities,price_unit,mean_unit,noise_unit,blob). "
            "facilities has G ascending real facility indices. All units "
            "are positive. blob has F faces of stride 2*(G+1+B) bytes. "
            "Each word is unsigned little-endian uint16. In each face, "
            "the first G words times price_unit are slopes pi[f,g]; "
            "the next word times mean_unit is mu[f]; the last B words "
            "decode as z[f,a]=(word-32768)*noise_unit. "
            "For each face form 2*B raw intercepts "
            "r[f,2*a]=max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "r[f,2*a+1]=max(0,h*mu[f]-sqrt(h)*z[f,a]). "
            "Let rbar[f] be their mean. Set "
            "A[f,m]=r[f,m]*(h*mu[f]/rbar[f]) when rbar[f]>0, else zero. "
            "Use identical scenario index and sign across ALL faces. "
            "With s[g]=max(0,int(S[facilities[g],i])), "
            "V_i(h,s)=mean_m min_f(sum_g pi[f,g]*s[g]+A[f,m]). "
            "For a feasible g a numerically stable exact difference is "
            "mean_m max(0,max_f(pi[f,g]-(score[f,m]-base[m]))), where "
            "score[f,m]=sum_g pi[f,g]*s[g]+A[f,m] and "
            "base[m]=min_f score[f,m]. Do not replace this whole-unit "
            "difference with one active-face slope. "
            "The two record tags are encodings of the same continuation-value "
            "object; never combine or choose between models for one item. "
            "No raw instance arrays or runtime history are stored."
        ),
        data={
            "schema": "online_network_values_v2",
            "noise_pairs": B,
            "items": models,
        },
    )