# PRESOLVE_PURPOSE: Build one inventory-continuation model, using finite-horizon online Bellman tables for tractable item networks and joint stochastic envelopes for larger networks. Calibrate both from complete-order costs, including every per-order box fee.
# ARTIFACT_DATA_SCHEMA: Four keys: schema, noise_pairs, time_knots, items. Each item has exactly one representation: (i, facilities, "bellman", caps, value_unit, value_bytes) or (i, facilities, "envelope", price_unit, mean_unit, noise_unit, face_bytes). Artifact.form specifies indexing, decoding, and depletion differences.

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

    base = tuple(0 if 0 in row else min(row, key=row.get) for row in rows)
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows)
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
            min(_cv_cost(rows, fees, full),
                _cv_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_cv_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _cv_cost(rows, fees, current)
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
                        candidate = tuple(proposal)
                        candidate_cost = _cv_cost(rows, fees, candidate)

            for k in targets:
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
            best_plan, best_cost = current, current_cost
    return best_plan


def _cv_fit(records, stocks, prices, temperature, sweeps):
    # A pattern is a complete assignment for ONE order occurrence.
    # Its cost already includes all item costs and its per-order box fees.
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

    coordinate_tolerance = max(1e-12, 0.0005 * temperature)
    convergence_tolerance = max(1e-12, 0.003 * temperature)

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
                for iteration in range(24):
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
                    if high - low <= coordinate_tolerance:
                        break
                new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on, _ in links[r]:
                    for a in on:
                        scores[d][a] += delta
        if largest_change <= convergence_tolerance:
            break
    return prices


def _cv_model(item, facilities, inventory, rewards, horizon, face_budget,
              B, exact_caps=None, time_knots=()):
    G = len(facilities)

    if exact_caps is not None:
        # Exact online Bellman recursion for the calibrated single-item
        # network. No future arrival sequence is observed or optimized.
        # V_h(s) = V_{h-1}(s) +
        #   sum_d p_d max(0, max_g(v[d,g] - Delta_g V_{h-1}(s))).
        # Probabilities are per PERIOD, not conditional on an arrival.
        caps = tuple(int(x) for x in exact_caps)
        shape = tuple(x + 1 for x in caps)
        N = 1
        for dimension in shape:
            N *= dimension

        states = np.arange(N, dtype=np.int64)
        stride = 1
        strides = [0] * G
        for g in range(G - 1, -1, -1):
            strides[g] = stride
            stride *= shape[g]

        eligible = []
        predecessors = []
        for g in range(G):
            on = np.flatnonzero(
                ((states // strides[g]) % shape[g]) > 0
            )
            eligible.append(on)
            predecessors.append(on - strides[g])

        probabilities = np.asarray(
            [probability for probability, _ in rewards], dtype=float
        )
        reward_matrix = np.asarray(
            [values for _, values in rewards], dtype=float
        )
        D = len(rewards)
        values = np.zeros(N, dtype=float)
        snapshots = [values.copy()]
        wanted = set(time_knots[1:])
        gains = np.zeros((D, N), dtype=float)
        depletion = np.empty(N, dtype=float)

        for h in range(1, time_knots[-1] + 1):
            gains.fill(0.0)
            for g in range(G):
                depletion.fill(float("inf"))
                on = eligible[g]
                depletion[on] = values[on] - values[predecessors[g]]
                np.maximum(
                    gains,
                    reward_matrix[:, g, None] - depletion[None, :],
                    out=gains,
                )
            values = values + (
                probabilities[:, None] * gains
            ).sum(axis=0)
            if h in wanted:
                snapshots.append(values.copy())

        table = np.asarray(snapshots, dtype=float)
        largest_value = float(table.max())
        value_unit = largest_value / 65535.0 if largest_value > 0.0 else 1.0
        words = np.clip(
            np.rint(table / value_unit), 0.0, 65535.0
        ).astype("<u2")
        return (
            int(item), tuple(int(k) for k in facilities), "bellman",
            caps, float(value_unit), words.tobytes(order="C"),
        )

    # Larger networks use stochastic transportation-dual envelopes.
    # All facilities of an item's selected network remain coupled.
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
            current = _cv_fit(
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

    # Deterministic instance-derived antithetic quadrature. Scenario
    # identities are shared across every face of this item's envelope.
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
        int(item), tuple(int(k) for k in facilities), "envelope",
        float(price_unit), float(mean_unit), float(noise_unit), bytes(packed),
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
        _cv_add(record, (0,) * len(items))
        _cv_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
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

    temperature = max(
        1e-8, 0.008 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = list(zero_prices)
    if horizon > 0 and stocks and records:
        last_added = False
        for _ in range(8):
            work = sum(
                len(record["patterns"]) * (
                    20 + sum(
                        len(resources) for _, resources in record["patterns"]
                    ) / max(1, len(record["patterns"]))
                )
                for record in records
            )
            sweeps = max(3, min(14, int(1000000 / max(1.0, work))))
            prices = _cv_fit(records, stocks, prices, temperature, sweeps)
            last_added = False
            for record in records:
                if _cv_add(record, _cv_route(record, prices)):
                    last_added = True
            if not last_added:
                break
        if last_added:
            prices = _cv_fit(records, stocks, prices, temperature, sweeps)

    # Derive each facility's item reward from conditional COMPLETE-order
    # costs. Other items retain their fitted inventory opportunity costs.
    # The forced item's own price is removed, not its shipping or box cost.
    by_item = {}
    for record in records:
        best = _cv_route(record, prices)
        _cv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _cv_add(record, proposal)
                _cv_add(record, _cv_route(record, prices, fixed=(a, k)))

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
            "exact_caps": None,
        })

    # Store all low horizons densely, then geometric time knots. The
    # Bellman computation itself still advances one actual period at a time.
    time_knots = [0]
    while time_knots[-1] < future_horizon:
        previous = time_knots[-1]
        following = (
            previous + 1 if previous < 10
            else max(previous + 1, int(previous * 1.20 + 0.5))
        )
        time_knots.append(min(future_horizon, following))
    time_knots = tuple(time_knots)

    # Conservative accounting includes identifiers, tuples, scales, caps,
    # and pickle overhead, with additional room for the Artifact metadata.
    B = 8
    available = 218000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    count = len(specifications)

    for rank, specification in enumerate(specifications):
        tier = min(2, (3 * rank) // max(1, count))
        initial_faces = (8, 4, 2)[tier]
        target_faces = (64, 48, 32)[tier]
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 240 + 12 * G + initial_faces * stride
        if base_cost <= available:
            specification["faces"] = initial_faces
            specification["target_faces"] = target_faces
            specification["stride"] = stride
            specification["allocated"] = base_cost
            available -= base_cost
            selected.append(specification)

    # Spend a bounded part of the artifact on online rather than
    # clairvoyant continuation values. This especially resolves discrete
    # last-unit effects, rare arrivals, and substitution in small networks.
    candidates = []
    if future_horizon > 0:
        for specification in selected:
            G = len(specification["facilities"])
            if G > 8:
                continue

            caps = tuple(
                min(future_horizon, int(stock))
                for stock in specification["inventory"]
            )
            N = 1
            for cap in caps:
                N *= cap + 1
                if N > 4096:
                    break
            if N > 4096:
                continue

            D = len(specification["rewards"])
            table_bytes = 2 * N * len(time_knots)
            effort = future_horizon * N * (D * (G + 1) + G)
            if (
                table_bytes > 18000
                or effort > 16000000
                or D * N > 131072
                or future_horizon > 6000
            ):
                continue

            table_cost = 280 + 24 * G + table_bytes
            extra = table_cost - specification["allocated"]
            diversity = 1.0 + 0.15 * (min(8, D) - 1)
            priority = (
                specification["impact"] * diversity
                / max(512.0, float(max(0, extra))) ** 0.5
            )
            candidates.append((
                -priority, specification["item"], caps,
                table_cost, extra, effort, specification,
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    bellman_storage = 0
    bellman_work = 0
    bellman_count = 0
    for _, _, caps, table_cost, extra, effort, specification in candidates:
        if (
            extra <= available
            and bellman_storage + table_cost <= 76000
            and bellman_work + effort <= 100000000
        ):
            available -= extra
            bellman_storage += table_cost
            bellman_work += effort
            bellman_count += 1
            specification["allocated"] = table_cost
            specification["exact_caps"] = caps

    # Remaining bytes refine the same continuation function's envelope
    # representation. Bellman items never carry a second competing model.
    envelopes = [
        specification for specification in selected
        if specification["exact_caps"] is None
    ]
    growth_budget = 44 * len(envelopes)
    for specification in envelopes:
        stride = specification["stride"]
        addition = min(
            specification["target_faces"] - specification["faces"],
            available // stride,
            growth_budget,
        )
        if addition > 0:
            specification["faces"] += addition
            available -= addition * stride
            growth_budget -= addition
        if growth_budget <= 0:
            break

    item_models = []
    for specification in sorted(selected, key=lambda entry: entry["item"]):
        item_models.append(_cv_model(
            specification["item"],
            specification["facilities"],
            specification["inventory"],
            specification["rewards"],
            horizon,
            specification["faces"],
            B,
            exact_caps=specification["exact_caps"],
            time_knots=time_knots,
        ))

    return Artifact(
        id="online_joint_values",
        description=(
            "One separable-across-items, joint-across-facilities inventory "
            "continuation-value model. Each modeled item has exactly one "
            "numerical representation. Tractable networks use finite-horizon "
            "online Bellman values, preserving integer inventory, no-arrival "
            "periods, and the irrevocability of future decisions. Larger "
            "networks use shared-scenario stochastic dual envelopes. "
            "Complete-order configuration prices calibrate the surrogate "
            "rewards; every configuration pays every item cost and one box "
            "fee per used facility, including fallback, anew per order. "
            "The artifact contains derived continuation values, not raw "
            "costs, demand arrays, candidate policies, or runtime state."
        ),
        form=(
            "Data has four keys: schema='online_joint_values_v2'; "
            "noise_pairs=B (positive int); time_knots (ascending tuple of "
            "integer future-period counts beginning with 0, or empty when "
            "there are no Bellman records); items (tuple of item records "
            "sorted by item index). Every item record begins with "
            "(item_id, facilities, kind). facilities is an ascending tuple "
            "of G real facility indices. There is at most one record per "
            "item. All byte strings use unsigned little-endian uint16 "
            "words: word=blob[o]+256*blob[o+1]. "
            "COMMON VALUE SEMANTICS: use h=max(0,T-t-1), counting every "
            "period AFTER the current order, including no-arrival periods. "
            "V_i(h,s) is future savings from joint inventory s. At h=0 it "
            "is exactly zero. The opportunity cost of consuming item i "
            "at listed facility g is max(0,V_i(h,s)-V_i(h,s-e_g)), using "
            "CURRENT stocks at ALL listed facilities. Do not multiply by "
            "another horizon, coverage, demand, or scarcity factor. "
            "BELLMan RECORD: (i,facilities,'bellman',caps,value_unit,blob), "
            "where caps is a G-tuple of integer coordinate limits, "
            "value_unit is a positive float, and blob has exactly "
            "2*len(time_knots)*product_g(caps[g]+1) bytes. Decode as a "
            "C-order tensor of shape (len(time_knots),caps[0]+1,...,"
            "caps[G-1]+1), last stock coordinate varying fastest, then "
            "multiply by value_unit. Stocks are integer unit counts. "
            "For any original stock vector x, evaluate at coordinates "
            "min(caps[g],max(0,int(x[g]))). Evaluate s and s-e_g "
            "SEPARATELY before capping: if original s[g]>caps[g], consuming "
            "one unit can leave the capped coordinate unchanged. "
            "At h equal to a time knot use that tensor slice; between "
            "adjacent knots linearly interpolate their values. Equivalently "
            "interpolate the two slices' depletion differences. The final "
            "knot is inst.T-1, so it covers every valid dispatch horizon. "
            "The underlying Bellman recursion uses unconditional per-period "
            "arrival probabilities and makes only online, irrevocable "
            "decisions in the calibrated single-item surrogate; only time "
            "interpolation and uint16 quantization approximate those tables. "
            "ENVELOPE RECORD: (i,facilities,'envelope',price_unit,mean_unit,"
            "noise_unit,blob), with positive units. It contains F faces, "
            "2<=F<=64, each of width G+1+B uint16 words. In each face, "
            "the first G words times price_unit are slopes pi[f,g]; "
            "the next word times mean_unit is mu[f]; and the final B "
            "words decode as z[f,a]=(word-32768)*noise_unit. For each face "
            "form 2*B raw intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). Let rbar be their average. "
            "If rbar>0 multiply all these intercepts by h*mu[f]/rbar; "
            "otherwise set them to zero. Call the resulting intercepts "
            "A[f,m]. Scenario index and sign are shared across ALL faces "
            "of the item. Define V_i(h,s)=mean_m min_f("
            "sum_g pi[f,g]*s[g]+A[f,m]). Do not cap envelope stocks. "
            "Re-minimize over ALL faces after consuming a unit; a single "
            "active-face slope is not the finite difference. An efficient "
            "equivalent is to compute face_values[f,m]=pi[f].s+A[f,m], "
            "slack=face_values-min_f(face_values), and opportunity[g]="
            "mean_m max_f(pi[f,g]-slack[f,m]), clipped below at zero. "
            "ORDER DECISION: facility 0 and unlisted facilities/items have "
            "zero modeled opportunity cost. Exclude every real facility "
            "with live stock below one. Optimize the complete CURRENT "
            "order with item costs inst.c[k,i,j]+opportunity[k,i], plus "
            "exactly one actual inst.b[k,j] for EACH facility actually used "
            "by that order, including facility 0. Charge these fees anew "
            "on every order. Since items do not repeat within an order, "
            "the continuation differences add across its items. The "
            "representation tag selects the sole model for that item; "
            "do not blend the two representations or substitute an "
            "artifact-free allocation rule."
        ),
        data={
            "schema": "online_joint_values_v2",
            "noise_pairs": B,
            "time_knots": time_knots if bellman_count else (),
            "items": tuple(item_models),
        },
    )