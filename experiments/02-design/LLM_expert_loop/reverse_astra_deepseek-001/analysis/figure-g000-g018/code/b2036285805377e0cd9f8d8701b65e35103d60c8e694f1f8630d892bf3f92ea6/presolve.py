# PRESOLVE_PURPOSE: Calibrate item continuation values with complete-order configuration prices, then allocate storage and computation to full-horizon online Bellman models, using stochastic joint envelopes for larger inventory systems.
# ARTIFACT_DATA_SCHEMA: Three keys: schema="online_joint_values_v3", noise_pairs=B, items=tuple((item_id, facilities, encoding, payload), ...). Each item has ONE continuation model. scalar_marginal payload=(stock_nodes, calendar_knots, unit, uint16_le_blob); bellman payload=(shape, calendar_knots, unit, uint24_le_blob); envelope payload=(price_unit, mean_unit, noise_unit, uint16_le_blob).


def _ci_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _ci_add(record, plan):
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


def _ci_route(record, prices, fixed=None):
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

    # Used-facility masks are local to THIS order, never to the horizon.
    if mask_work <= min(26000, partition_work):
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

    if partition_work <= 26000:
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
                    values[mask] = value
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & rest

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
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_ci_cost(rows, fees, full), _ci_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_ci_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:2]:
        current, current_cost = start, start_cost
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
                        value = _ci_cost(rows, fees, proposal)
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

                    if (
                        fees[old] < 0.0
                        and len(chosen) == len(indices)
                        and len(chosen) > 1
                    ):
                        leave, leave_delta = max(negative, key=lambda entry: entry[1])
                        partial = shipping_change - leave_delta
                        if partial < change:
                            chosen = [a for a in chosen if a != leave]
                            change = partial

                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = sum(delta for _, delta in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _ci_cost(rows, fees, proposal)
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
                    value = _ci_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _ci_fit(records, stocks, prices, temperature, sweeps):
    # Entropy-smoothed complete-order configuration dual.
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
            capacity = stocks[r]
            if capacity >= maximum_loads[r]:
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
                high = max(
                    temperature, old_price,
                    temperature * (largest_gap + 45.0),
                )
                for iteration in range(27):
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
                        low = high = 0.0
                        break
                    if load > capacity:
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


def _ci_model(specification, horizon, B):
    item = specification["item"]
    facilities = specification["facilities"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    G = len(facilities)
    rate = sum(probability for probability, _ in rewards)
    caps = [max(values[g] for _, values in rewards) for g in range(G)]
    largest = max(caps)
    kind = specification.get("kind", "envelope")

    if kind == "scalar_marginal":
        # Compute every integer stock state, but retain selected stock/time
        # nodes. Store M_h(s)=V_h(s)-V_h(s-1) DIRECTLY, avoiding cancellation.
        cap = specification["cap"]
        nodes = specification["nodes"]
        knots = specification["knots"]
        H = knots[-1]
        unit = max(largest, 1e-20) / 65535.0

        outcomes = sorted(
            (float(values[0]), float(p))
            for p, values in rewards if values[0] > 0.0
        )
        reward_values = np.asarray([value for value, _ in outcomes], dtype=float)
        probabilities = np.asarray([p for _, p in outcomes], dtype=float)
        tail_probability = np.zeros(len(outcomes) + 1, dtype=float)
        tail_reward = np.zeros(len(outcomes) + 1, dtype=float)
        tail_probability[:-1] = np.cumsum(probabilities[::-1])[::-1]
        tail_reward[:-1] = np.cumsum(
            (probabilities * reward_values)[::-1]
        )[::-1]

        marginal = np.zeros(cap + 1, dtype=float)
        node_index = np.asarray(nodes, dtype=int)
        packed = bytearray(2 * len(nodes))
        wanted_times = set(knots[1:])

        for h in range(1, H + 1):
            threshold = marginal[1:]
            positions = np.searchsorted(reward_values, threshold, side="right")
            gain = np.maximum(
                0.0,
                tail_reward[positions] - threshold * tail_probability[positions],
            )
            # g(x)=E[(R-x)+].
            # M_h(1)=M_{h-1}(1)+g(M_{h-1}(1)).
            # M_h(s)=M_{h-1}(s)+g(M_{h-1}(s))-g(M_{h-1}(s-1)).
            marginal[1:] += gain
            marginal[2:] -= gain[:-1]
            np.maximum(marginal[1:], 0.0, out=marginal[1:])
            np.minimum.accumulate(marginal[1:], out=marginal[1:])

            if h in wanted_times:
                codes = np.clip(
                    np.rint(marginal[node_index] / unit), 0, 65535
                ).astype("<u2")
                packed.extend(codes.tobytes())

        return (
            int(item),
            tuple(int(k) for k in facilities),
            "scalar_marginal",
            (tuple(nodes), tuple(knots), float(unit), bytes(packed)),
        )

    if kind == "bellman":
        # Joint tables store VALUES, not marginal prices. All transitions
        # use the preceding calendar-period row and only one event per period.
        shape = specification["shape"]
        knots = specification["knots"]
        H = knots[-1]
        strides = []
        state_count = 1
        for width in shape:
            strides.append(state_count)
            state_count *= width

        total_units = sum(width - 1 for width in shape)
        mean_reward = sum(p * max(values) for p, values in rewards)
        bound = min(total_units * largest, H * mean_reward)
        unit = max(bound, 1e-20) / 16777215.0

        indices = np.arange(state_count, dtype=int)
        predecessor = np.empty((state_count, G), dtype=int)
        feasible = np.empty((state_count, G), dtype=bool)
        for g, stride in enumerate(strides):
            feasible[:, g] = (indices // stride) % shape[g] > 0
            predecessor[:, g] = np.where(
                feasible[:, g], indices - stride, indices
            )

        reward_matrix = np.asarray([values for _, values in rewards], dtype=float)
        probabilities = np.asarray([p for p, _ in rewards], dtype=float)
        previous = np.zeros(state_count, dtype=float)
        packed = bytearray(3 * state_count)
        wanted_times = set(knots[1:])
        byte_row = np.empty((state_count, 3), dtype=np.uint8)

        for h in range(1, H + 1):
            losses = np.maximum(
                0.0, previous[:, None] - previous[predecessor]
            )
            losses[~feasible] = float("inf")
            best_surplus = np.maximum(
                0.0,
                np.max(
                    reward_matrix[None, :, :] - losses[:, None, :],
                    axis=2,
                ),
            )
            previous = previous + best_surplus.dot(probabilities)

            if h in wanted_times:
                codes = np.clip(
                    np.rint(previous / unit), 0, 16777215
                ).astype(np.uint32)
                byte_row[:, 0] = codes & 255
                byte_row[:, 1] = (codes >> 8) & 255
                byte_row[:, 2] = codes >> 16
                packed.extend(byte_row.tobytes())

        return (
            int(item),
            tuple(int(k) for k in facilities),
            "bellman",
            (tuple(shape), tuple(knots), float(unit), bytes(packed)),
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
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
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
            current = _ci_fit(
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

    # Deterministic antithetic quadrature, derived only from this instance.
    # Shared directions across faces retain facility-substitution effects.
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
        tuple(int(k) for k in facilities),
        "envelope",
        (float(price_unit), float(mean_unit), float(noise_unit), bytes(packed)),
    )


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))
    H = max(0, horizon - 1)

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
        _ci_add(record, (0,) * len(items))
        _ci_add(
            record,
            tuple(min(row, key=lambda k: row[k][0]) for row in rows),
        )
        for k in sorted(facilities - {0}):
            _ci_add(record, tuple(k if k in row else 0 for row in rows))
            _ci_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _ci_add(record, _ci_route(record, zero_prices))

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
            prices = _ci_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                added = _ci_add(record, _ci_route(record, prices)) or added
            if not added and iteration >= 3:
                break

    # Introduce conditional configurations BEFORE the final dual refits.
    for record in records:
        best = _ci_route(record, prices)
        _ci_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _ci_add(record, proposal)
                _ci_add(record, _ci_route(record, prices, fixed=(a, k)))

    if horizon > 0 and stocks and records:
        for refinement in range(2):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(20, int(1800000 / max(1, work))))
            prices = _ci_fit(
                records, stocks, prices, final_temperature, sweeps
            )
            if refinement == 0:
                for record in records:
                    _ci_add(record, _ci_route(record, prices))
                    for a, row in enumerate(record["rows"]):
                        for k in sorted(row):
                            _ci_add(
                                record,
                                _ci_route(record, prices, fixed=(a, k)),
                            )

    # Conditional savings use complete-order costs, including all boxes.
    # Other items retain their fitted resource prices; this item's own
    # price is removed before its continuation reward is constructed.
    by_item = {}
    for record in records:
        _ci_add(record, _ci_route(record, prices))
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
        merged = {}
        for probability, values in entries:
            vector = tuple(float(values.get(k, 0.0)) for k in facilities)
            if max(vector) > 0.0:
                merged[vector] = merged.get(vector, 0.0) + probability
        rewards = [
            (probability, vector)
            for vector, probability in sorted(merged.items())
        ]
        inventory = [float(inst.S[k, i]) for k in facilities]
        rate = sum(probability for probability, _ in rewards)
        expected_reward = sum(p * max(vector) for p, vector in rewards)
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

    # Conservative storage reservations include pickle/index overhead.
    # The additional 32 KB below the hard limit covers schema and metadata.
    B = 12
    available = 224000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 240 + 16 * G + 4 * stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = stride
            specification["reserved"] = base_cost
            available -= base_cost
            selected.append(specification)

    # Dense early-calendar snapshots are never dropped to make room for
    # distant tail rows. Sparse alternatives retain the same full horizon.
    time_grids = []
    seen_time_grids = set()
    if H > 0:
        fixed_times = {0, H}
        fixed_times.update(range(1, min(H, 16) + 1))
        fixed_times.update(h for h in (24, 32, 48, 64) if h <= H)
        for power in (64, 42, 28, 21, 14, 8, 0):
            times = set(fixed_times)
            if power:
                times.update(
                    min(H, max(1, int(H ** (a / power) + 0.5)))
                    for a in range(1, power)
                )
            knots = tuple(sorted(times))
            if knots not in seen_time_grids:
                seen_time_grids.add(knots)
                time_grids.append(knots)

    candidates = []
    for specification in selected:
        if H <= 0:
            continue
        G = len(specification["facilities"])
        options = []

        if G == 1 and H <= 20000:
            cap = min(H, int(specification["inventory"][0]))
            dp_work = H * (cap + 1)
            if cap < 1 or dp_work > 5000000:
                continue

            rate = sum(p for p, _ in specification["rewards"])
            initial = int(specification["inventory"][0])
            demand_center = min(cap, max(1, int(H * rate + 0.5)))
            node_grids = []
            seen_node_grids = set()

            for target in (160, 96, 64, 48, 32):
                target = min(cap, target)
                if target == cap:
                    nodes = tuple(range(1, cap + 1))
                else:
                    points = set(range(1, min(cap, 16) + 1))
                    for center in (cap, initial, demand_center):
                        for offset in (-1, 0, 1):
                            point = center + offset
                            if 1 <= point <= cap:
                                points.add(point)
                    points.add(cap)
                    # Fill largest stock gaps, while preserving exact
                    # neighbors of initial stock and the demand boundary.
                    while len(points) < target:
                        ordered = sorted(points)
                        gap, left, right = max(
                            (right - left, left, right)
                            for left, right in zip(ordered[:-1], ordered[1:])
                        )
                        if gap <= 1:
                            break
                        points.add((left + right) // 2)
                    nodes = tuple(sorted(points))

                if nodes not in seen_node_grids:
                    seen_node_grids.add(nodes)
                    node_grids.append(nodes)

            for nodes in node_grids:
                for knots in time_grids:
                    cost = (
                        360 + 12 * len(nodes) + 12 * len(knots)
                        + 2 * len(nodes) * len(knots)
                    )
                    if cost <= 18000:
                        quality = (
                            len(nodes) ** 0.65 * len(knots) ** 0.35
                        )
                        options.append(
                            (quality, cost, nodes, knots)
                        )
            kind = "scalar_marginal"
            shape = None

        elif G > 1 and H <= 10000:
            shape_list = []
            state_count = 1
            for stock in specification["inventory"]:
                width = min(H, int(stock)) + 1
                shape_list.append(width)
                state_count *= width
                if state_count > 128:
                    break
            if len(shape_list) != G or state_count > 128:
                continue

            event_count = len(specification["rewards"])
            dp_work = H * state_count * (1 + G * event_count)
            if dp_work > 10000000:
                continue
            shape = tuple(shape_list)
            for knots in time_grids:
                cost = (
                    320 + 24 * G + 12 * len(knots)
                    + 3 * state_count * len(knots)
                )
                if cost <= 18000:
                    options.append(
                        (float(len(knots)), cost, shape, knots)
                    )
            kind = "bellman"
            cap = None
        else:
            continue

        if not options:
            continue
        options.sort(key=lambda option: (-option[0], option[1]))
        preferred = options[0]
        increment = max(0, preferred[1] - specification["reserved"])
        priority = (
            max(specification["impact"], 1e-20)
            / ((increment + 400.0) ** 0.65 * (dp_work + 1000.0) ** 0.20)
        )
        candidates.append((
            -priority, specification["item"], specification,
            kind, cap, dp_work, options,
        ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    bellman_bytes = int(0.60 * available)
    dp_work_remaining = 40000000

    for _, _, specification, kind, cap, dp_work, options in candidates:
        if dp_work > dp_work_remaining:
            continue

        allowance = min(available, bellman_bytes)
        chosen = None
        for option in options:
            increment = max(0, option[1] - specification["reserved"])
            if increment <= allowance:
                chosen = option
                break
        if chosen is None:
            continue

        _, cost, coordinates, knots = chosen
        increment = max(0, cost - specification["reserved"])
        available -= increment
        bellman_bytes -= increment
        dp_work_remaining -= dp_work
        specification["kind"] = kind
        specification["knots"] = knots
        if kind == "scalar_marginal":
            specification["cap"] = cap
            specification["nodes"] = coordinates
        else:
            specification["shape"] = coordinates

    # Snapshot thinning saves storage, not Bellman transitions: the work
    # budget above always accounts for every calendar-period update.
    # Each selected Bellman model replaces its envelope completely.
    envelopes = [
        entry for entry in selected
        if entry.get("kind", "envelope") == "envelope"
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
        _ci_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="online_joint_values_v3",
        description=(
            "One calibrated continuation model per represented item. "
            "Complete-order configuration duals include each item's shipping "
            "cost and every actually used facility's per-order box fee, "
            "including fallback. Tractable systems use online Bellman "
            "recursions through the full future calendar horizon. Scalar "
            "models store marginal inventory values directly, with dense "
            "early-time and local stock nodes; joint models store values "
            "for finite differences across facilities. Larger systems use "
            "correlated stochastic continuation envelopes. Storage and "
            "computation are allocated by economic impact; no item carries "
            "multiple competing signals."
        ),
        form=(
            "DATA: exactly three keys: schema='online_joint_values_v3'; "
            "noise_pairs=B, a positive integer; items, a tuple of records. "
            "Each record is (item_id, facilities, encoding, payload), with "
            "facilities an ascending tuple of G real facility indices. "
            "At most one record exists per item. All models approximate "
            "future inventory savings relative to unlimited alternatives. "
            "Use future CALENDAR periods h=max(0,T-t-1) for the current "
            "arrival. No-arrival periods are included in all recursions. "
            "All calendar_knots start at 0, end at max(0,inst.T-1), and "
            "are strictly increasing. Interpolate linearly between "
            "bracketing calendar knots; do not rescale a full-horizon row. "
            "\nSCALAR_MARGINAL: encoding='scalar_marginal', G=1. "
            "payload=(stock_nodes,calendar_knots,unit,blob). stock_nodes "
            "is a strictly increasing tuple of positive integers starting "
            "at 1. Let L=len(stock_nodes), C=stock_nodes[-1]. Blob length "
            "is 2*L*len(calendar_knots). At row r, node a, read unsigned "
            "little-endian uint16 at offset o=2*(r*L+a): "
            "(blob[o]+256*blob[o+1])*unit. This is already the inventory "
            "opportunity cost M_h(s)=V_h(s)-V_h(s-1), NOT V_h(s). "
            "For live stock s>=1, use integer n=int(s). If n>C, the "
            "opportunity cost is zero; otherwise interpolate the stored "
            "M values between the bracketing stock_nodes at n, then "
            "interpolate in calendar time. Do NOT difference these "
            "marginal values again. The full integer-stock Bellman "
            "recursion was evaluated before sparse snapshot storage. "
            "\nBELLMAN: encoding='bellman', G>=2. "
            "payload=(shape,calendar_knots,unit,blob). shape contains G "
            "positive integer widths. N=product(shape), stride[0]=1, "
            "stride[g]=product(shape[:g]). For stock vector s define "
            "index=sum_g min(shape[g]-1,max(0,int(s[g])))*stride[g]. "
            "At time row r, offset o=3*(r*N+index), the VALUE is "
            "(blob[o]+256*blob[o+1]+65536*blob[o+2])*unit. "
            "Blob length is 3*N*len(calendar_knots). Interpolate VALUES "
            "in time. Opportunity cost at a feasible facility g is "
            "max(0,V_i(h,s)-V_i(h,s-e_g)). Decrement actual live stock "
            "BEFORE clamping either state to shape. Include zero stocks "
            "of all other listed facilities. Joint values use the online "
            "recursion V_h(s)=V_{h-1}(s)+sum_d p_d*max(0,"
            "max_{g:s_g>0}(reward[d,g]+V_{h-1}(s-e_g)-V_{h-1}(s))), "
            "where p_d are unconditional per-period probabilities. "
            "\nENVELOPE: encoding='envelope'. "
            "payload=(price_unit,mean_unit,noise_unit,blob), with positive "
            "float units. Each face contains G+1+B unsigned little-endian "
            "uint16 words. F=len(blob)/(2*(G+1+B)), 2<=F<=64. First G "
            "words times price_unit give pi[f,g]; next word times "
            "mean_unit gives mu[f]; final B words give "
            "z[f,a]=(word-32768)*noise_unit. For each face construct "
            "2*B intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). If their mean rbar>0, "
            "multiply that face's intercepts by h*mu[f]/rbar; otherwise "
            "set them to zero. Denote these aligned intercepts A[f,m]. "
            "V_i(h,s)=mean_m min_f(pi[f].s+A[f,m]). Use every listed "
            "facility's live stock, including zeros. Opportunity cost "
            "is max(0,V_i(h,s)-V_i(h,s-e_g)); re-minimize over ALL "
            "faces after depletion, preserving the same scenarios. "
            "An active-face slope is not the required finite difference. "
            "\nCOMMON CONSUMPTION: h=0 gives zero opportunity cost. "
            "Facility 0 and unlisted item/facility pairs have zero "
            "modeled opportunity cost. Never allocate to a real facility "
            "with live stock below one. Minimize the CURRENT COMPLETE "
            "ORDER's sum of inst.c[k,i,j] plus these additive opportunity "
            "costs, plus inst.b[k,j] once for EACH facility actually used "
            "by THIS order, INCLUDING facility 0. Charge the box fees "
            "again on every later order; there is no activation history. "
            "Each item appears once, so the item-separable continuation "
            "differences are additive for this order. Do not apply "
            "additional scarcity, stock-coverage, or horizon multipliers. "
            "The artifact is immutable and contains no dispatch history."
        ),
        data={
            "schema": "online_joint_values_v3",
            "noise_pairs": B,
            "items": models,
        },
    )