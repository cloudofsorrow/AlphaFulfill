# PRESOLVE_PURPOSE: Precompute one inventory-continuation function per item, using online stochastic Bellman tables for tractable substitution networks and compact stochastic dual envelopes for larger networks.
# ARTIFACT_DATA_SCHEMA: {"schema": "online_network_values_v2", "noise_pairs": B, "items": tuple(records)}. Each item has exactly one record: (i, "bellman", axes, time_knots, value_unit, value_bytes), or (i, "dual", facilities, (price_unit, mean_unit, noise_unit), face_bytes). Artifact.form specifies indexing, decoding, and whole-unit continuation differences.

def _on_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _on_add(record, plan):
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


def _on_route(record, prices, fixed=None):
    rows = [
        {
            k: variable + (prices[r] if r >= 0 else 0.0)
            for k, (variable, r) in row.items()
            if fixed is None or a != fixed[0] or k == fixed[1]
        }
        for a, row in enumerate(record["rows"])
    ]
    fees = record["fees"]
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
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

    if mask_work <= min(32000, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, prefix) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, prefix + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 32000:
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
    seeds = {base, independent, boxed}
    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            seeds.add(plan)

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
            min(_on_cost(rows, fees, full),
                _on_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_on_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _on_cost(rows, fees, current)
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
                        proposal = tuple(proposal)
                        value = _on_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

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
                        change = partial_change
                        chosen = tuple(a for a, _ in partial)
                    if len(eligible) == len(indices):
                        full_change = (
                            sum(d for _, d in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k

                proposal = tuple(proposal)
                value = _on_cost(rows, fees, proposal)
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
                    value = _on_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _on_fit(records, stocks, prices, temperature, sweeps):
    # Configuration dual: each column is a complete single-order routing,
    # with the box fee paid once for every facility used by that order.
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
            maximum_load = sum(
                records[d]["mass"] for d, _, _ in links[r]
            )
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
                        )
                        for a in on
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(
                                0.0, (values[a] - off_min) / temperature
                            ))
                        )
                        for a in off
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
                            probability = numerator / (
                                numerator + off_weight
                            )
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


def _on_model(specification, horizon, B):
    item = specification["item"]

    if specification.get("use_table", False):
        axes = specification["axes"]
        rewards = specification["group_rewards"]
        knots = specification["knots"]
        G = len(axes)
        strides = []
        N = 1
        for facilities, cap in axes:
            strides.append(N)
            N *= cap + 1

        previous = [0.0] * N
        snapshots = [list(previous)]
        next_knot = 1

        if G == 1:
            # Exact online recursion for one pooled resource. Ordered
            # revenues give an O(capacity + number_of_revenues) sweep.
            merged = {}
            for probability, values in rewards:
                value = values[0]
                if value > 0.0:
                    merged[value] = merged.get(value, 0.0) + probability
            ordered = sorted(merged.items())
            levels = [value for value, probability in ordered]
            L = len(levels)
            tail_probability = [0.0] * (L + 1)
            tail_reward = [0.0] * (L + 1)
            for a in range(L - 1, -1, -1):
                value, probability = ordered[a]
                tail_probability[a] = tail_probability[a + 1] + probability
                tail_reward[a] = tail_reward[a + 1] + probability * value

            cap = axes[0][1]
            unconditional_reward = tail_reward[0]
            for h in range(1, horizon + 1):
                current = [0.0] * N
                position = L
                stop = min(cap, h)
                for stock in range(1, stop + 1):
                    marginal = max(
                        0.0, previous[stock] - previous[stock - 1]
                    )
                    while position < L and levels[position] <= marginal:
                        position += 1
                    while position > 0 and levels[position - 1] > marginal:
                        position -= 1
                    gain = (
                        tail_reward[position]
                        - marginal * tail_probability[position]
                    )
                    current[stock] = previous[stock] + max(0.0, gain)

                if stop < cap:
                    unrestricted = h * unconditional_reward
                    for stock in range(stop + 1, cap + 1):
                        current[stock] = unrestricted
                previous = current
                if next_knot < len(knots) and h == knots[next_knot]:
                    snapshots.append(list(previous))
                    next_knot += 1
        else:
            # All choices in an event use the SAME preceding value table.
            # Thus substitute facilities compete for an arrival, rather
            # than each independently receiving the full demand stream.
            neighbors = [[] for _ in range(N)]
            free_until = [0] * N
            free_reward = [0.0] * N
            subset_reward = {0: 0.0}

            for state in range(1, N):
                mask = 0
                smallest_positive = horizon + 1
                edges = []
                for g, (facilities, cap) in enumerate(axes):
                    stock = (state // strides[g]) % (cap + 1)
                    if stock:
                        edges.append((g, state - strides[g]))
                        mask |= 1 << g
                        smallest_positive = min(smallest_positive, stock)
                neighbors[state] = edges
                free_until[state] = smallest_positive
                if mask not in subset_reward:
                    subset_reward[mask] = sum(
                        probability * max(values[g] for g, _ in edges)
                        for probability, values in rewards
                    )
                free_reward[state] = subset_reward[mask]

            for h in range(1, horizon + 1):
                current = [0.0] * N
                for state in range(1, N):
                    if h <= free_until[state]:
                        current[state] = h * free_reward[state]
                        continue
                    base = previous[state]
                    marginal = [
                        (g, max(0.0, base - previous[neighbor]))
                        for g, neighbor in neighbors[state]
                    ]
                    improvement = 0.0
                    for probability, values in rewards:
                        best = 0.0
                        for g, price in marginal:
                            gain = values[g] - price
                            if gain > best:
                                best = gain
                        improvement += probability * best
                    current[state] = base + improvement

                previous = current
                if next_knot < len(knots) and h == knots[next_knot]:
                    snapshots.append(list(previous))
                    next_knot += 1

        largest = max(previous) if previous else 0.0
        unit = largest / 16777215.0 if largest > 0.0 else 1.0
        packed = bytearray()
        for values in snapshots:
            for value in values:
                code = min(
                    16777215, max(0, int(value / unit + 0.5))
                )
                packed.append(code & 255)
                packed.append((code >> 8) & 255)
                packed.append((code >> 16) & 255)

        return (
            int(item), "bellman",
            tuple((tuple(int(k) for k in group), int(cap))
                  for group, cap in axes),
            tuple(int(h) for h in knots),
            float(unit), bytes(packed),
        )

    facilities = specification["facilities"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    face_budget = specification["faces"]
    G = len(facilities)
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
            (-value, (g,))
            for g, value in enumerate(values) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, list(caps)]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-9, 0.0020 * largest)

    if G == 1:
        levels = sorted({
            values[0] for probability, values in rewards
            if values[0] > 0.0
        })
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
            min(2.0 * rate, stock / max(1, horizon))
            for stock in inventory
        ]
        total_stock = sum(inventory)
        shares = [
            stock / max(total_stock, 1e-30) for stock in inventory
        ]
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(3, min(10, int(16000 / max(1, work))))
        current = _on_fit(
            local_records, initial_rates, [0.0] * G,
            temperature, sweeps,
        )
        current = [
            max(0.0, min(caps[g], current[g])) for g in range(G)
        ]
        raw_faces.append(list(current))

        # Boundary faces explicitly cover depleted substitution networks.
        # They are still faces of this same continuation-value model.
        corner_budget = min(2 * G, max(0, face_budget // 5))
        for a in range(corner_budget):
            g = (a // 2) % G
            if a % 2 == 0:
                face = list(caps)
                face[g] = 0.0
            else:
                face = [0.0] * G
                face[g] = caps[g]
            raw_faces.append(face)

        loads = (0.12, 0.32, 0.56, 0.78, 0.96, 1.10, 1.35, 1.75)
        remaining_faces = max(0, face_budget - len(raw_faces))
        for f in range(remaining_faces):
            if f < G:
                capacities = list(initial_rates)
                capacities[f] = 0.0
            elif f < 2 * G:
                capacities = [0.0] * G
                g = f - G
                capacities[g] = rate * (0.30 + 0.60 * (g + 1) / G)
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.72 * shares[g] + 0.28 / G)
                        * (0.12 + 2.8 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _on_fit(
                local_records, capacities, list(current),
                temperature, sweeps,
            )
            current = [
                max(0.0, min(caps[g], current[g])) for g in range(G)
            ]
            raw_faces.append(list(current))

    # Intercepts are computed from the quantized, not original, slopes.
    face_codes = []
    codes_seen = set()
    for a, face in enumerate(raw_faces):
        if a == 1:
            codes = tuple(
                min(65535, max(
                    0, int(value / price_unit + 0.999999999)
                ))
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

    # Deterministic, instance-derived antithetic quadrature.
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
        (abs(value) for _, _, row in faces for value in row),
        default=0.0,
    )
    mean_unit = max_mean / 65535.0 if max_mean > 0.0 else 1.0
    noise_unit = max_noise / 32767.0 if max_noise > 0.0 else 1.0
    packed = bytearray()

    for codes, mean, deviations in faces:
        entries = list(codes)
        entries.append(
            min(65535, max(0, int(mean / mean_unit + 0.5)))
        )
        for value in deviations:
            magnitude = int(abs(value) / noise_unit + 0.5)
            signed = magnitude if value >= 0.0 else -magnitude
            entries.append(max(1, min(65535, 32768 + signed)))
        for code in entries:
            packed.append(code & 255)
            packed.append(code >> 8)

    return (
        int(item), "dual", tuple(int(k) for k in facilities),
        (float(price_unit), float(mean_unit), float(noise_unit)),
        bytes(packed),
    )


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
        _on_add(record, (0,) * len(items))
        _on_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _on_add(record, tuple(
                k if k in row else 0 for row in rows
            ))
            _on_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _on_add(record, _on_route(record, zero_prices))
        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    temperature = max(
        1e-8, 0.007 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = list(zero_prices)
    if horizon > 0 and stocks and records:
        for _ in range(5):
            work = sum(
                len(record["patterns"]) * (
                    21 + sum(
                        len(resources) for _, resources in record["patterns"]
                    ) / max(1, len(record["patterns"]))
                )
                for record in records
            )
            sweeps = max(3, min(10, int(750000 / max(1.0, work))))
            prices = _on_fit(
                records, stocks, prices, temperature, sweeps
            )
            added = False
            for record in records:
                if _on_add(record, _on_route(record, prices)):
                    added = True
            if not added:
                break

    # Calibrate each item's reward from complete-order conditional costs.
    # Its own fluid price is removed; other items retain theirs.
    by_item = {}
    for record in records:
        best = _on_route(record, prices)
        _on_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _on_add(record, proposal)
                _on_add(record, _on_route(record, prices, fixed=(a, k)))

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
            vector = tuple(
                float(values.get(k, 0.0)) for k in facilities
            )
            if max(vector) > 0.0:
                merged[vector] = merged.get(vector, 0.0) + probability
        rewards = [
            (probability, vector)
            for vector, probability in sorted(merged.items())
        ]
        inventory = [
            float(int(float(inst.S[k, i]))) for k in facilities
        ]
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
        })

    # Reserve framing and metadata space conservatively. All model choices
    # are made here; the dispatcher receives one encoding per item.
    B = 8
    available = 224000
    selected = []
    specifications.sort(
        key=lambda entry: (-entry["impact"], entry["item"])
    )
    for specification in specifications:
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 240 + 12 * G + 4 * stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = stride
            specification["base_cost"] = base_cost
            available -= base_cost
            selected.append(specification)

    candidates = []
    per_table_limit = min(
        48000, max(3500, 320000 // max(1, len(selected)))
    )

    if horizon > 0:
        for specification in selected:
            facilities = specification["facilities"]
            inventory = specification["inventory"]
            rewards = specification["rewards"]

            # Facilities with identical event-by-event calibrated rewards
            # are exact substitutes and share one inventory coordinate.
            profiles = {}
            for g, k in enumerate(facilities):
                profile = tuple(values[g] for _, values in rewards)
                profiles.setdefault(profile, []).append(g)
            groups = sorted(
                profiles.values(),
                key=lambda indices: facilities[indices[0]],
            )
            group_rewards = [
                (
                    probability,
                    tuple(values[indices[0]] for indices in groups),
                )
                for probability, values in rewards
            ]

            axes = []
            N = 1
            for g, indices in enumerate(groups):
                group_stock = sum(int(inventory[a]) for a in indices)
                useful_rate = min(1.0, max(0.0, sum(
                    probability
                    for probability, values in group_rewards
                    if values[g] > 0.0
                )))
                mean = horizon * useful_rate
                deviation = (
                    horizon * useful_rate * max(0.0, 1.0 - useful_rate)
                ) ** 0.5
                tail_cap = max(1, int(mean + 8.0 * deviation + 10.0) + 1)
                cap = min(group_stock, horizon, tail_cap)
                axes.append((
                    tuple(facilities[a] for a in indices), int(cap)
                ))
                N *= cap + 1
                if N > 1800:
                    break
            if len(axes) != len(groups) or N > 1800:
                continue

            if horizon <= 28:
                knots = tuple(range(horizon + 1))
            else:
                points = {0, 1, 2, 3, horizon}
                for a in range(1, 19):
                    points.add(int(horizon * (a / 18.0) ** 2 + 0.5))
                rate = sum(probability for probability, _ in group_rewards)
                transition = sum(cap for _, cap in axes) / max(rate, 1e-30)
                for factor in (0.60, 0.85, 1.00, 1.20):
                    h = int(transition * factor + 0.5)
                    if 0 < h < horizon:
                        points.add(h)
                knots = tuple(sorted(points))

            table_cost = (
                360 + 12 * len(facilities) + 16 * len(axes)
                + 10 * len(knots) + 3 * N * len(knots)
            )
            if table_cost > per_table_limit:
                continue

            if len(axes) == 1:
                work = horizon * (N + 2 * len(group_rewards))
            else:
                work = (
                    horizon * N * len(axes) * len(group_rewards)
                )
            if work > 12000000:
                continue

            specification["axes"] = tuple(axes)
            specification["group_rewards"] = group_rewards
            specification["knots"] = knots
            extra = max(0, table_cost - specification["base_cost"])
            density = specification["impact"] / max(
                1.0, table_cost ** 0.60
            )
            candidates.append((
                -density, specification["item"], extra, work, specification
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    work_left = 50000000
    table_bytes_left = 136000
    for _, _, extra, work, specification in candidates:
        if (
            extra <= available
            and extra <= table_bytes_left
            and work <= work_left
        ):
            specification["use_table"] = True
            available -= extra
            table_bytes_left -= extra
            work_left -= work

    # Spend remaining storage on substitution faces, not unrelated signals.
    for _ in range(44):
        added = False
        for specification in selected:
            if specification.get("use_table", False):
                continue
            if specification["stride"] <= available:
                specification["faces"] += 1
                available -= specification["stride"]
                added = True
        if not added:
            break

    models = tuple(
        _on_model(specification, horizon, B)
        for specification in sorted(
            selected, key=lambda entry: entry["item"]
        )
    )

    return Artifact(
        id="online_network_values",
        description=(
            "A single collection of item-network continuation-value functions. "
            "Each item has exactly one representation chosen during presolve. "
            "Tractable networks use stochastic online Bellman recursion: each "
            "arrival is accepted, rejected, or assigned to one substitute "
            "facility without knowing future arrivals. Identical reward "
            "profiles are pooled. Larger networks use joint-inventory "
            "transportation-dual envelopes with correlated demand quadrature "
            "and explicit depletion-boundary faces. Both representations use "
            "the same complete-order conditional savings calibration, including "
            "other items' configuration-dual scarcity. All calibration routes "
            "pay variable costs and one box fee per used facility per order, "
            "including fallback. Bellman probabilities are unconditional "
            "per-period probabilities, so empty periods advance time. No raw "
            "cost, stock, or arrival arrays are stored."
        ),
        form=(
            "Exactly three data keys: schema='online_network_values_v2', "
            "noise_pairs=B (positive int), items=tuple of records sorted by "
            "item index. There is at most one record per item. The record tag "
            "selects its storage encoding, NOT a choice of policies. "
            "Both encodings define the same kind of quantity V_i(h,S): "
            "approximate expected future savings from item i's current "
            "real-facility inventory, relative to its calibrated outside "
            "option. Always use h=max(0,T-t-1). V_i(0,S)=0. "
            "An item's opportunity cost at real facility k is the whole-unit "
            "difference V_i(h,S)-V_i(h,S-e_(k,i)), clipped below at zero only "
            "for numerical error. Never mutate S. Missing items/facilities "
            "and facility 0 have zero opportunity cost. "
            "\nBELLMAN record: (i,'bellman',axes,time_knots,value_unit,blob). "
            "axes is a tuple of G pairs (facility_tuple,cap), with nonempty "
            "disjoint tuples of real facility IDs and positive integer caps. "
            "An axis pools facilities with identical calibrated reward "
            "profiles. cap is the represented stock limit; caps may discard "
            "an extremely remote upper demand tail. time_knots is a strictly "
            "increasing tuple beginning at 0 and ending at inst.T. "
            "At every stored knot the table was obtained by per-period online "
            "Bellman recursion on the full Cartesian stock grid, not by "
            "perfect-information demand allocation. For live inventory set "
            "n_g=sum(max(0,int(S[k,i])) for k in axis[g].facility_tuple), "
            "s_g=min(cap_g,n_g). Let stride_0=1 and "
            "stride_g=product_(a<g)(cap_a+1), "
            "N=product_g(cap_g+1), and state=sum_g(s_g*stride_g). "
            "blob contains len(time_knots)*N unsigned LITTLE-ENDIAN 24-bit "
            "words in time-major order. For knot index l and state u, "
            "o=3*(l*N+u), "
            "V=value_unit*(blob[o]+256*blob[o+1]+65536*blob[o+2]). "
            "Linearly interpolate V between the adjacent horizon knots; "
            "equivalently interpolate the two whole-unit differences. "
            "A facility in axis g has zero difference if n_g>cap_g; "
            "otherwise evaluate state and state-stride_g, provided that "
            "facility's live stock is at least one. Evaluate both states at "
            "the SAME actual remaining horizon. The knot-zero table is zero. "
            "value_unit is a positive float and blob is bytes. "
            "\nDUAL record: "
            "(i,'dual',facilities,(price_unit,mean_unit,noise_unit),blob). "
            "facilities is an ascending tuple of G real facility IDs. "
            "The three units are positive floats. blob consists of F faces, "
            "each 2*(G+1+B) bytes, using unsigned little-endian 16-bit words "
            "word=blob[o]+256*blob[o+1]. The first G words times price_unit "
            "are slopes pi[f,g]; the next word times mean_unit is mu[f]; "
            "the remaining B words decode to "
            "z[f,a]=(word-32768)*noise_unit. For each face form 2*B "
            "intercepts max(0,h*mu+sqrt(h)*z[a]) and "
            "max(0,h*mu-sqrt(h)*z[a]), retaining the same scenario a and "
            "sign across ALL faces of this item. Let rbar be this face's "
            "mean raw intercept. Multiply its raw intercepts by "
            "(h*mu)/rbar if rbar>0; otherwise set them all to zero. "
            "Call the results A[f,m]. With s[g]=S[facilities[g],i], "
            "V_i(h,S)=mean_m min_f(sum_g pi[f,g]*s[g]+A[f,m]). "
            "For an eligible facility g, an efficient exact finite difference "
            "uses score[f,m]=pi[f].s+A[f,m], "
            "base[m]=min_f score[f,m], and "
            "difference=mean_m max_f(pi[f,g]-(score[f,m]-base[m])). "
            "Do not substitute an active-face slope for this difference. "
            "\nCURRENT ORDER: Exclude real facilities with live stock<1. "
            "Minimize sum_i(inst.c[sigma(i),i,j]+opportunity(i,sigma(i))) "
            "+sum_(k used by this order) inst.b[k,j], including facility 0. "
            "The continuation model is separable across items but joint "
            "across substitute facilities of each item; because an item "
            "occurs at most once in the order, its differences add across "
            "items. Box fees remain actual per-order costs, not inventory "
            "prices or horizon-wide activation charges. Apply no additional "
            "scarcity, horizon, stock-coverage, or safety-stock multiplier."
        ),
        data={
            "schema": "online_network_values_v2",
            "noise_pairs": B,
            "items": models,
        },
    )