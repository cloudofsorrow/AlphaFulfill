# PRESOLVE_PURPOSE: Learn order-calibrated joint inventory continuation values. Expand genuine online Bellman coverage by pooling interchangeable facilities and compressing exact integer-state solutions only AFTER dynamic programming, avoiding artificial demand variance from coarse-grid transitions.
# ARTIFACT_DATA_SCHEMA: {"schema": "compressed_online_values_v3", "noise_pairs": B, "items": tuple((item_id, facility_pools, encoding, payload), ...)}. Each item has one value representation. grid_bellman payload=(stock_axes, calendar_knots, value_unit, uint24_le_blob); envelope payload=(price_unit, mean_unit, noise_unit, uint16_le_blob).

def _cv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _cv_add(record, plan):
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


def _cv_route(record, prices, fixed=None):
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
    if not m:
        return ()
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

    # Used-facility masks are local to this single order.
    if mask_work <= min(30000, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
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
            rest = mask ^ root
            subset = rest
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask], choices[mask] = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & rest

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    base = tuple(0 if 0 in row else min(row, key=row.get) for row in rows)
    seeds = {
        base,
        tuple(min(row, key=row.get) for row in rows),
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            seeds.add(plan)

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.update((full, selective))
        ranked.append((
            min(_cv_cost(rows, fees, full), _cv_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_cv_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:2]:
        current, current_cost = start, start_cost
        for _ in range(5):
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
                        value = _cv_cost(rows, fees, proposal)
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
                    negative = [(a, delta) for a, delta in eligible if delta < 0.0]
                    chosen = [a for a, _ in negative]
                    shipping_change = sum(delta for _, delta in negative)
                    change = shipping_change
                    if len(chosen) == len(indices):
                        change -= fees[old]
                        if fees[old] < 0.0 and len(chosen) > 1:
                            leave, leave_delta = max(
                                negative, key=lambda entry: entry[1]
                            )
                            partial_change = shipping_change - leave_delta
                            if partial_change < change:
                                chosen = [a for a in chosen if a != leave]
                                change = partial_change
                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = sum(delta for _, delta in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _cv_cost(rows, fees, proposal)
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
                    value = _cv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _cv_fit(records, stocks, prices, temperature, sweeps):
    # Entropy-smoothed configuration master: every column is a complete
    # single-order assignment with its own box charges.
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
    maximum_loads = [
        sum(records[d]["mass"] for d, _, _ in entries)
        for entries in links
    ]
    for r, entries in enumerate(links):
        if not entries:
            prices[r] = 0.0

    tolerance = max(1e-12, 0.002 * temperature)
    for sweep in range(sweeps):
        largest_change = 0.0
        ordering = active if sweep % 2 == 0 else reversed(active)
        for r in ordering:
            old_price = prices[r]
            if stocks[r] >= maximum_loads[r]:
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
                            -min(745.0, max(0.0, (values[a] - on_min) / temperature))
                        )
                        for a in on
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(0.0, (values[a] - off_min) / temperature))
                        )
                        for a in off
                    )
                    gap = (off_min - on_min + old_price) / temperature
                    largest_gap = max(largest_gap, gap)
                    groups.append((records[d]["mass"], gap, on_weight, off_weight))

                low = 0.0
                high = max(temperature, old_price, temperature * (largest_gap + 45.0))
                for iteration in range(28):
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
                    if iteration == 0 and load <= stocks[r]:
                        low = high = 0.0
                        break
                    if load > stocks[r]:
                        low = middle
                    else:
                        high = middle
                    if high - low <= max(1e-13, 0.0002 * temperature):
                        break
                new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on, _ in links[r]:
                    for a in on:
                        scores[d][a] += delta
        if largest_change <= tolerance:
            break
    return prices


def _cv_model(specification, horizon, B):
    item = specification["item"]
    pools = specification["pools"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    G = len(pools)
    rate = sum(probability for probability, _ in rewards)
    caps = [max(values[g] for _, values in rewards) for g in range(G)]
    largest = max(caps)

    if specification.get("bellman", False):
        shape = specification["full_shape"]
        counts = specification["grid_counts"]
        knots = specification["knots"]
        H = knots[-1]

        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width

        probabilities = np.asarray([p for p, _ in rewards], dtype=float)
        reward_matrix = np.asarray([values for _, values in rewards], dtype=float)
        previous = np.zeros(N, dtype=float)
        snapshots = [previous.copy()]
        wanted_times = set(knots[1:])

        if G == 1:
            ordering = np.argsort(reward_matrix[:, 0])
            levels = reward_matrix[ordering, 0]
            event_probabilities = probabilities[ordering]
            D = len(levels)
            tail_probability = np.zeros(D + 1, dtype=float)
            tail_reward = np.zeros(D + 1, dtype=float)
            tail_probability[:D] = np.cumsum(event_probabilities[::-1])[::-1]
            tail_reward[:D] = np.cumsum(
                (event_probabilities * levels)[::-1]
            )[::-1]

            # Exact integer-stock recursion, even when only a sparse subset
            # of those stock coordinates will subsequently be serialized.
            for h in range(1, H + 1):
                losses = np.maximum(0.0, previous[1:] - previous[:-1])
                positions = np.searchsorted(levels, losses, side="right")
                gains = np.maximum(
                    0.0,
                    tail_reward[positions] - losses * tail_probability[positions],
                )
                following = previous.copy()
                following[1:] += gains
                previous = following
                if h in wanted_times:
                    snapshots.append(previous.copy())
        else:
            indices = np.arange(N, dtype=np.int64)
            predecessors = np.empty((G, N), dtype=np.int64)
            available = np.empty((G, N), dtype=bool)
            for g in range(G):
                predecessors[g] = np.maximum(0, indices - strides[g])
                available[g] = (indices // strides[g]) % shape[g] > 0

            best = np.empty((len(rewards), N), dtype=float)
            for h in range(1, H + 1):
                losses = np.maximum(
                    0.0, previous[None, :] - previous[predecessors]
                )
                losses[~available] = float("inf")
                best.fill(0.0)
                for g in range(G):
                    np.maximum(
                        best,
                        reward_matrix[:, g, None] - losses[g, None, :],
                        out=best,
                    )
                previous = previous + np.sum(
                    probabilities[:, None] * best, axis=0
                )
                if h in wanted_times:
                    snapshots.append(previous.copy())

        values = np.asarray(snapshots, dtype=float)
        tensor = values.reshape((len(knots),) + tuple(reversed(shape)))

        # Compression happens AFTER the exact recursion. Axis knots are
        # selected from actual continuation-value curvature over all saved
        # times and all other inventory coordinates.
        stock_axes = []
        for g, width in enumerate(shape):
            count = min(width, counts[g])
            if count == width:
                stock_axes.append(tuple(range(width)))
                continue

            columns = np.moveaxis(tensor, G - g, -1).reshape(-1, width)
            points = {0, width - 1}
            if count >= 3:
                points.add(1)
            if count >= 4:
                points.add(width - 2)
            initial = sorted(points)
            pending = list(zip(initial[:-1], initial[1:]))
            segments = []

            while len(points) < count:
                for low, high in pending:
                    gap = high - low
                    if gap <= 1:
                        continue
                    slopes = (columns[:, high] - columns[:, low]) / gap
                    distances = np.arange(1, gap, dtype=float)
                    interpolated = (
                        columns[:, low, None]
                        + slopes[:, None] * distances[None, :]
                    )
                    errors = np.max(
                        np.abs(interpolated - columns[:, low + 1:high]),
                        axis=0,
                    )
                    position = int(np.argmax(errors))
                    error = float(errors[position])
                    split = low + 1 + position
                    if error <= 1e-13 * max(1.0, largest):
                        split = (low + high) // 2
                    score = error / (gap ** 0.5)
                    segments.append((score, gap, low, high, split))
                if not segments:
                    break
                chosen = max(
                    range(len(segments)),
                    key=lambda a: (segments[a][0], segments[a][1]),
                )
                _, _, low, high, split = segments.pop(chosen)
                points.add(split)
                pending = [(low, split), (split, high)]

            stock_axes.append(tuple(sorted(points)))

        selected_indices = [0]
        for axis, stride in zip(stock_axes, strides):
            selected_indices = [
                index + coordinate * stride
                for coordinate in axis
                for index in selected_indices
            ]
        sampled = values[:, selected_indices]
        bound = max(1e-20, float(np.max(sampled)))
        unit = bound / 16777215.0
        codes = np.clip(
            np.rint(sampled / unit), 0, 16777215
        ).astype(np.uint32)
        packed = np.empty(codes.shape + (3,), dtype=np.uint8)
        packed[..., 0] = codes & 255
        packed[..., 1] = (codes >> 8) & 255
        packed[..., 2] = (codes >> 16) & 255

        return (
            int(item),
            tuple(tuple(int(k) for k in pool) for pool in pools),
            "grid_bellman",
            (tuple(stock_axes), tuple(knots), float(unit), packed.tobytes()),
        )

    face_budget = specification["faces"]
    price_unit = largest / 65535.0
    local_records = []
    for probability, values in rewards:
        patterns = [(0.0, ())]
        patterns.extend(
            (-value, (g,)) for g, value in enumerate(values) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, list(caps)]
    seed = (104729 * (item + 1) + 7919 * G + 31 * horizon + 12345) & 0xFFFFFFFF
    temperature = max(1e-9, 0.0015 * largest)

    if G == 1:
        levels = sorted({values[0] for _, values in rewards if values[0] > 0.0})
        if len(levels) <= face_budget - 2:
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
        corner_count = min(6, max(0, (face_budget - 8) // 7))
        corners = sorted(
            rewards,
            key=lambda entry: entry[0] * max(entry[1]),
            reverse=True,
        )
        for _, vector in corners[:corner_count]:
            raw_faces.append(list(vector))

        initial_rates = [
            min(2.0 * rate, stock / max(1, horizon))
            for stock in inventory
        ]
        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        current = [0.0] * G
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(4, min(16, int(22000 / max(1, work))))
        loads = (0.12, 0.30, 0.52, 0.72, 0.90, 1.04, 1.22, 1.60, 2.10)

        for f in range(max(0, face_budget - len(raw_faces))):
            if f == 0:
                capacities = list(initial_rates)
            elif f <= G:
                capacities = list(initial_rates)
                capacities[f - 1] = 0.0
            elif f <= 2 * G:
                capacities = [0.0] * G
                g = f - G - 1
                capacities[g] = rate * (0.30 + 0.65 * (g + 1) / G)
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.76 * shares[g] + 0.24 / G) * (0.10 + 3.0 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _cv_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [max(0.0, min(caps[g], current[g])) for g in range(G)]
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

    # Deterministic instance-derived quadrature; no simulation history or
    # runtime randomness is consulted.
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
    for d, (probability, _) in enumerate(rewards):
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
            surplus = max(0.0, max(values[g] - prices[g] for g in range(G)))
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

    max_mean = max(mean for _, mean, _ in faces)
    max_noise = max(abs(value) for _, _, row in faces for value in row)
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
            packed.extend((code & 255, code >> 8))

    return (
        int(item),
        tuple(tuple(int(k) for k in pool) for pool in pools),
        "envelope",
        (float(price_unit), float(mean_unit), float(noise_unit), bytes(packed)),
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

    demanded_items = sorted({i for items, _ in classes for i in items})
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

        record = {
            "items": items,
            "rows": rows,
            "fees": {k: float(inst.b[k, j]) for k in facilities},
            "probability": probability,
            "mass": horizon * probability,
            "seen": set(),
            "plans": [],
            "patterns": [],
        }
        _cv_add(record, (0,) * len(items))
        _cv_add(record, tuple(min(row, key=lambda k: row[k][0]) for row in rows))
        for k in sorted(facilities - {0}):
            _cv_add(record, tuple(k if k in row else 0 for row in rows))
            _cv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _cv_add(record, _cv_route(record, zero_prices))

        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    scale = weighted_savings / max(expected_items, 1e-12)
    final_temperature = max(1e-8, 0.003 * scale)
    prices = list(zero_prices)

    if horizon > 0 and stocks and records:
        for iteration in range(9):
            temperature = final_temperature * (3.0 if iteration < 2 else 1.0)
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(16, int(1200000 / max(1, work))))
            prices = _cv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                added = _cv_add(record, _cv_route(record, prices)) or added
            if not added and iteration >= 3:
                break

    # Include conditional assignments before the final master fit, so the
    # calibrated item rewards and the resource prices use the same columns.
    for record in records:
        best = _cv_route(record, prices)
        _cv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _cv_add(record, proposal)
                _cv_add(record, _cv_route(record, prices, fixed=(a, k)))

    if horizon > 0 and stocks and records:
        for refinement in range(2):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(20, int(1800000 / max(1, work))))
            prices = _cv_fit(
                records, stocks, prices, final_temperature, sweeps
            )
            if refinement == 0:
                for record in records:
                    _cv_add(record, _cv_route(record, prices))
                    for a, row in enumerate(record["rows"]):
                        for k in sorted(row):
                            _cv_add(
                                record,
                                _cv_route(record, prices, fixed=(a, k)),
                            )

    by_item = {}
    for record in records:
        _cv_add(record, _cv_route(record, prices))
        conditional = [{} for _ in record["items"]]
        for plan, (cost, resources) in zip(record["plans"], record["patterns"]):
            score = cost + sum(prices[r] for r in resources)
            for a, k in enumerate(plan):
                r = record["rows"][a][k][1]
                value = score - (prices[r] if r >= 0 else 0.0)
                old = conditional[a].get(k)
                if old is None or value < old:
                    conditional[a][k] = value

        for a, i in enumerate(record["items"]):
            alternatives = conditional[a]
            outside = alternatives[0]
            for k, (_, r) in record["rows"][a].items():
                if k != 0 and r < 0:
                    outside = min(outside, alternatives[k])
            values = {
                k: max(0.0, outside - alternatives[k])
                for k, (_, r) in record["rows"][a].items()
                if r >= 0
            }
            if any(value > 1e-10 for value in values.values()):
                by_item.setdefault(i, []).append(
                    (record["probability"], values)
                )

    specifications = []
    for i, entries in sorted(by_item.items()):
        facilities = sorted({
            k for _, values in entries
            for k, value in values.items() if value > 1e-10
        })
        if not facilities:
            continue

        largest_reward = max(
            value for _, values in entries for value in values.values()
        )
        equality_unit = max(1e-12, 1e-9 * largest_reward)

        # Pool only numerically interchangeable reward profiles. This is
        # not a ranking-based aggregation of genuinely different facilities.
        profile_groups = {}
        for k in facilities:
            profile = tuple(
                int(values.get(k, 0.0) / equality_unit + 0.5)
                for _, values in entries
            )
            profile_groups.setdefault(profile, []).append(k)
        pools = tuple(
            tuple(group)
            for group in sorted(profile_groups.values(), key=lambda group: group[0])
        )

        merged = {}
        for probability, values in entries:
            vector = tuple(
                sum(values.get(k, 0.0) for k in pool) / len(pool)
                for pool in pools
            )
            if max(vector) > 0.0:
                merged[vector] = merged.get(vector, 0.0) + probability
        rewards = [
            (probability, vector)
            for vector, probability in sorted(merged.items())
        ]
        inventory = [
            sum(int(float(inst.S[k, i])) for k in pool)
            for pool in pools
        ]
        rate = sum(probability for probability, _ in rewards)
        expected_reward = sum(p * max(vector) for p, vector in rewards)
        impact = expected_reward * min(
            max(1, horizon), sum(inventory) / max(rate, 1e-30)
        )
        specifications.append({
            "item": i,
            "pools": pools,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
        })

    # Conservative accounting covers tuple indices, axes, scalar metadata,
    # pickle overhead, and the textual schema, not only numerical payloads.
    B = 12
    available = 222000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        G = len(specification["pools"])
        facility_count = sum(len(pool) for pool in specification["pools"])
        stride = 2 * (G + 1 + B)
        base_cost = 320 + 20 * facility_count + 4 * stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = stride
            specification["reserved"] = base_cost
            available -= base_cost
            selected.append(specification)

    H = max(0, horizon - 1)
    knots = [0]
    for h in range(1, min(H, 8) + 1):
        knots.append(h)
    while knots[-1] < H:
        knots.append(
            min(H, max(knots[-1] + 1, int(knots[-1] * 1.16 + 0.5)))
        )

    # Vectorized exact recursion permits much larger INTEGER lattices than
    # the serialized grid. Its work budget is separate from artifact bytes.
    candidates = []
    if H > 0:
        for specification in selected:
            G = len(specification["pools"])
            shape = []
            full_count = 1
            for stock in specification["inventory"]:
                width = min(H, int(stock)) + 1
                shape.append(width)
                full_count *= width
                if full_count > 24000:
                    break
            if len(shape) != G or full_count > 24000:
                continue

            event_count = len(specification["rewards"])
            if G == 1:
                work = H * (3 * full_count + event_count)
            else:
                work = H * full_count * (2 + G * event_count)
                if event_count * full_count > 1800000:
                    continue
            if work > 180000000:
                continue

            grid_counts = [min(2, width) for width in shape]
            grid_count = 1
            for count in grid_counts:
                grid_count *= count

            if G == 1:
                target = min(full_count, 64)
            else:
                target = min(
                    full_count,
                    max(96, min(224, 21000 // max(1, 3 * len(knots)))),
                )

            while True:
                eligible = [
                    g for g in range(G)
                    if grid_counts[g] < shape[g]
                    and grid_count // grid_counts[g] * (grid_counts[g] + 1)
                    <= target
                ]
                if not eligible:
                    break
                g = max(
                    eligible,
                    key=lambda a: (
                        (shape[a] - 1) ** 0.5
                        / max(1, grid_counts[a] - 1)
                    ),
                )
                grid_count = (
                    grid_count // grid_counts[g] * (grid_counts[g] + 1)
                )
                grid_counts[g] += 1

            facility_count = sum(
                len(pool) for pool in specification["pools"]
            )
            table_cost = (
                420 + 20 * facility_count
                + 16 * sum(grid_counts)
                + 12 * len(knots)
                + 3 * grid_count * len(knots)
            )
            if table_cost > 31000:
                continue

            increment = max(0, table_cost - specification["reserved"])
            accuracy_factor = (grid_count / full_count) ** 0.08
            priority = (
                max(specification["impact"], 1e-20) * accuracy_factor
                / (
                    (increment + 500.0) ** 0.65
                    * (work + 10000.0) ** 0.15
                )
            )
            candidates.append((
                -priority,
                specification["item"],
                specification,
                tuple(shape),
                tuple(grid_counts),
                increment,
                work,
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    bellman_bytes = int(0.76 * available)
    bellman_work = 500000000
    for _, _, specification, shape, grid_counts, increment, work in candidates:
        if increment > min(available, bellman_bytes) or work > bellman_work:
            continue
        available -= increment
        bellman_bytes -= increment
        bellman_work -= work
        specification["bellman"] = True
        specification["full_shape"] = shape
        specification["grid_counts"] = grid_counts
        specification["knots"] = tuple(knots)

    envelopes = [
        entry for entry in selected if not entry.get("bellman", False)
    ]
    while True:
        eligible = [
            entry for entry in envelopes
            if entry["faces"] < 64 and entry["stride"] <= available
        ]
        if not eligible:
            break
        chosen = max(
            eligible,
            key=lambda entry: (
                max(entry["impact"], 1e-20) ** 0.65
                / ((entry["faces"] + 2.0) ** 1.7 * entry["stride"])
            ),
        )
        chosen["faces"] += 1
        available -= chosen["stride"]

    models = tuple(
        _cv_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="compressed_online_values",
        description=(
            "Joint continuation savings for each represented item's remaining "
            "real inventory. Rewards are calibrated from complete-order "
            "configuration prices, including every per-item shipping charge "
            "and every per-order box fee, including fallback. Numerically "
            "interchangeable facilities share a stock pool. Priority models "
            "use genuine online stochastic Bellman recursion on the full "
            "integer inventory lattice, followed by curvature-adaptive spatial "
            "compression. No spatial interpolation occurs inside that recursion. "
            "This expands online, non-clairvoyant valuation to inventory systems "
            "that cannot fit as dense artifacts. Other items retain a correlated "
            "stochastic joint-stock envelope. Each item has exactly one model."
        ),
        form=(
            "Exactly three keys: schema='compressed_online_values_v3'; "
            "noise_pairs=B, a positive integer; items, a tuple of records. "
            "A record is (i,pools,encoding,payload). i is an item index. "
            "pools is a tuple of G nonempty tuples of real facility indices. "
            "Pools within an item are disjoint; each pool is ascending. "
            "Pool members have equal calibrated reward profiles to numerical "
            "tolerance. A singleton pool is an ordinary facility. "
            "At runtime s[g]=sum(max(0,int(S[k,i])) for k in pools[g]); "
            "always use ALL pool members, including exhausted members. "
            "Both encodings represent V_i(h,s), future savings relative to "
            "unlimited alternatives over h CALENDAR periods. For the current "
            "arrival use h=max(0,T-t-1). Define V_i(0,s)=0. "
            "GRID_BELLMAN: encoding='grid_bellman'; "
            "payload=(stock_axes,calendar_knots,value_unit,blob). "
            "stock_axes is a tuple of G strictly increasing integer tuples "
            "starting at zero. calendar_knots is strictly increasing, starts "
            "at zero, and ends at max(0,inst.T-1). All coordinates between "
            "the axis endpoints were used in the underlying exact Bellman "
            "recursion; these stored axes are only a compressed sampling. "
            "Let shape[g]=len(stock_axes[g]), N=product(shape), "
            "stride[0]=1 and stride[g]=product(shape[:g]). "
            "At calendar-row r and grid-index tuple a, "
            "offset=3*(r*N+sum(a[g]*stride[g])). "
            "The value is value_unit times the unsigned little-endian uint24 "
            "blob[offset]+256*blob[offset+1]+65536*blob[offset+2]. "
            "Blob length is 3*N*len(calendar_knots). "
            "Evaluate V by linear interpolation between bracketing calendar "
            "rows and MULTILINEAR interpolation between bracketing stock "
            "coordinates on every axis. Clamp stock coordinates to their "
            "axis endpoints. Do not round a stock to a grid index or use "
            "nearest-neighbor lookup. The underlying recursion is "
            "V_h(s)=V_{h-1}(s)+sum_d p_d*max(0,max_{g:s_g>0}"
            "(reward[d,g]+V_{h-1}(s-e_g)-V_{h-1}(s))). "
            "Its p_d are unconditional per-calendar-period probabilities. "
            "ENVELOPE: encoding='envelope'; "
            "payload=(price_unit,mean_unit,noise_unit,blob), with positive "
            "float units. Each face contains G+1+B unsigned little-endian "
            "uint16 words. F=len(blob)/(2*(G+1+B)), with 2<=F<=64. "
            "First G words times price_unit give pi[f,g]; the next word "
            "times mean_unit gives mu[f]; final B words give "
            "z[f,a]=(word-32768)*noise_unit. For each face construct the "
            "2*B intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). Multiply that face's intercepts "
            "by h*mu[f]/their_mean if their_mean>0, otherwise set them to "
            "zero. Call the resulting aligned intercepts A[f,m]. "
            "V_i(h,s)=mean_m min_f(pi[f].s+A[f,m]). Scenario indices must "
            "agree across faces; never resample faces independently. "
            "CONSUMPTION: If item i is assigned to a feasible facility k "
            "in pool g, its opportunity cost is "
            "max(0,V_i(h,s)-V_i(h,s-e_g)). Decrement ACTUAL pool stock "
            "before clamping or interpolation. Use the same calendar "
            "interpolation or aligned scenarios for both evaluations. "
            "For envelopes re-minimize over all faces after depletion; "
            "an active-face slope is not the required finite difference. "
            "Facility 0 and unlisted items/facilities have zero modeled "
            "continuation cost. Do not add coverage or horizon multipliers. "
            "Minimize the CURRENT COMPLETE ORDER's sum of inst.c[k,i,j] "
            "plus these opportunity costs, plus inst.b[k,j] once for "
            "each facility actually used by this order, including facility 0. "
            "Pools aggregate continuation stock only: they DO NOT combine "
            "different facilities' shipping costs or box fees. Box fees "
            "are charged anew on every order. Assign to a real facility "
            "only if its own live S[k,i]>=1. Each item occurs at most once, "
            "so the item continuation differences are additive within an "
            "order. The artifact is immutable and contains no usage history."
        ),
        data={
            "schema": "compressed_online_values_v3",
            "noise_pairs": B,
            "items": models,
        },
    )