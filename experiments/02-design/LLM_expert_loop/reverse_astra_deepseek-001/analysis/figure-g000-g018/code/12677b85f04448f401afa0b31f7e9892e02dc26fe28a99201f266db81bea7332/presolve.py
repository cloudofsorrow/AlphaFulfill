# PRESOLVE_PURPOSE: Build one joint-inventory continuation-value model, using nonanticipative stochastic Bellman tables where tractable and compact stochastic dual envelopes elsewhere.
# ARTIFACT_DATA_SCHEMA: {"schema": "adaptive_joint_values_v2", "noise_pairs": B, "items": tuple((item_id, facilities, kind, payload), ...)}. kind="bellman": payload=(stock_caps, horizon_knots, value_unit, value_bytes). kind="envelope": payload=(price_unit, mean_unit, noise_unit, face_bytes). All packed words are little-endian uint16; Artifact.form specifies indexing and evaluation.


def _sv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _sv_add(record, plan):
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


def _sv_route(record, prices, fixed=None):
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

    base = tuple(
        0 if 0 in row else min(row, key=row.get) for row in rows
    )
    seeds = [
        base,
        tuple(min(row, key=row.get) for row in rows),
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    ]
    for plan in record["plans"]:
        if all(k in rows[a] for a, k in enumerate(plan)):
            seeds.append(plan)

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.extend((full, selective))
        ranked.append((
            min(_sv_cost(rows, fees, full),
                _sv_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_sv_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _sv_cost(rows, fees, current)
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
                        value = _sv_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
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
                value = _sv_cost(rows, fees, proposal)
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
                    value = _sv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost
        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _sv_fit(records, stocks, prices, temperature, sweeps):
    # Each pattern is a complete assignment for one independently charged order.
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
                    temperature * (largest_gap + 45.0),
                )
                for iteration in range(20):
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
        if largest_change <= max(1e-12, 0.003 * temperature):
            break
    return prices


def _sv_model(item, facilities, inventory, rewards, horizon,
              face_budget, B, table_rows):
    G = len(facilities)
    facilities = tuple(int(k) for k in facilities)

    if table_rows:
        # Exact finite-horizon, nonanticipative Bellman recursion on the
        # complete reachable integer inventory rectangle for this item.
        caps = tuple(min(int(stock), horizon) for stock in inventory)
        strides = []
        state_count = 1
        for cap in caps:
            strides.append(state_count)
            state_count *= cap + 1

        neighbors = [[] for _ in range(state_count)]
        for state in range(1, state_count):
            for g, stride in enumerate(strides):
                if (state // stride) % (caps[g] + 1):
                    neighbors[state].append((g, state - stride))

        if horizon <= 96:
            candidate_times = list(range(horizon + 1))
        else:
            count = max(48, min(96, 4 * table_rows))
            ticks = {0, 1, horizon}
            for a in range(1, count - 1):
                ticks.add(int(horizon * (a / (count - 1)) ** 2 + 0.5))
            rate = sum(probability for probability, _ in rewards)
            if rate > 0.0:
                for fraction in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
                    tick = int(fraction * sum(caps) / rate + 0.5)
                    if 0 < tick < horizon:
                        ticks.add(tick)
            candidate_times = sorted(ticks)

        wanted = set(candidate_times)
        old = [0.0] * state_count
        snapshots = [tuple(old)]

        if G == 1:
            distribution = {}
            for probability, vector in rewards:
                value = vector[0]
                if value > 0.0:
                    distribution[value] = distribution.get(value, 0.0) + probability
            levels = sorted(distribution)
            L = len(levels)
            tail_probability = [0.0] * (L + 1)
            tail_reward = [0.0] * (L + 1)
            for a in range(L - 1, -1, -1):
                probability = distribution[levels[a]]
                tail_probability[a] = tail_probability[a + 1] + probability
                tail_reward[a] = tail_reward[a + 1] + probability * levels[a]
            expected_reward = tail_reward[0]

            for h in range(1, horizon + 1):
                new = [0.0] * state_count
                binding = min(caps[0], h - 1)
                for stock in range(1, binding + 1):
                    marginal = max(0.0, old[stock] - old[stock - 1])
                    left, right = 0, L
                    while left < right:
                        middle = (left + right) // 2
                        if levels[middle] <= marginal:
                            left = middle + 1
                        else:
                            right = middle
                    increment = (
                        tail_reward[left] - marginal * tail_probability[left]
                    )
                    new[stock] = old[stock] + max(0.0, increment)
                unrestricted = h * expected_reward
                for stock in range(binding + 1, state_count):
                    new[stock] = unrestricted
                old = new
                if h in wanted:
                    snapshots.append(tuple(old))
        else:
            for h in range(1, horizon + 1):
                new = [0.0] * state_count
                for state in range(1, state_count):
                    value = old[state]
                    alternatives = [
                        (g, max(0.0, value - old[previous]))
                        for g, previous in neighbors[state]
                    ]
                    increment = 0.0
                    for probability, vector in rewards:
                        improvement = 0.0
                        for g, marginal in alternatives:
                            advantage = vector[g] - marginal
                            if advantage > improvement:
                                improvement = advantage
                        increment += probability * improvement
                    new[state] = value + increment
                old = new
                if h in wanted:
                    snapshots.append(tuple(old))

        # Knot selection minimizes errors in one-unit opportunities, rather
        # than errors in the much larger total continuation values.
        signatures = []
        for values in snapshots:
            signatures.append(tuple(
                values[state] - values[previous]
                for state in range(1, state_count)
                for _, previous in neighbors[state]
            ))

        selected = [0, len(candidate_times) - 1]
        segment_errors = {}
        target = min(table_rows, len(candidate_times))
        while len(selected) < target:
            best_error = -1.0
            best_index = None
            for left, right in zip(selected, selected[1:]):
                if right <= left + 1:
                    continue
                key = (left, right)
                if key not in segment_errors:
                    left_time = candidate_times[left]
                    duration = candidate_times[right] - left_time
                    left_values = signatures[left]
                    right_values = signatures[right]
                    error = -1.0
                    index = None
                    for a in range(left + 1, right):
                        weight = (candidate_times[a] - left_time) / duration
                        current_error = 0.0
                        for actual, low, high in zip(
                            signatures[a], left_values, right_values
                        ):
                            difference = abs(
                                actual - ((1.0 - weight) * low + weight * high)
                            )
                            if difference > current_error:
                                current_error = difference
                        if current_error > error:
                            error, index = current_error, a
                    segment_errors[key] = (error, index)
                error, index = segment_errors[key]
                if error > best_error:
                    best_error, best_index = error, index
            if best_index is None:
                break
            selected.append(best_index)
            selected.sort()

        maximum = max(snapshots[-1])
        unit = maximum / 65535.0 if maximum > 0.0 else 1.0
        packed = bytearray()
        for a in selected:
            for value in snapshots[a]:
                word = min(65535, max(0, int(value / unit + 0.5)))
                packed.append(word & 255)
                packed.append(word >> 8)

        return (
            int(item), facilities, "bellman",
            (
                caps,
                tuple(candidate_times[a] for a in selected),
                float(unit),
                bytes(packed),
            ),
        )

    # For larger inventory rectangles use a stochastic transportation-dual
    # envelope. Its scenarios remain shared across all faces of this item.
    caps = [
        max(vector[g] for probability, vector in rewards)
        for g in range(G)
    ]
    largest = max(caps)
    price_unit = largest / 65535.0
    rate = sum(probability for probability, vector in rewards)
    local_records = []
    for probability, vector in rewards:
        patterns = [(0.0, ())]
        patterns.extend(
            (-value, (g,)) for g, value in enumerate(vector) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, list(caps)]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-9, 0.0025 * largest)

    if G == 1:
        distribution = {}
        for probability, vector in rewards:
            value = vector[0]
            if value > 0.0:
                distribution[value] = distribution.get(value, 0.0) + probability
        levels = [0.0] + sorted(distribution)
        if len(levels) <= face_budget:
            raw_faces.extend([value] for value in levels[1:-1])
        else:
            means = [0.0] * len(levels)
            tail_mass = 0.0
            tail_reward = 0.0
            for a in range(len(levels) - 1, -1, -1):
                value = levels[a]
                means[a] = max(0.0, tail_reward - value * tail_mass)
                probability = distribution.get(value, 0.0)
                tail_mass += probability
                tail_reward += probability * value
            selected = [0, len(levels) - 1]
            while len(raw_faces) < face_budget:
                best_index = None
                best_error = -1.0
                for left, right in zip(selected, selected[1:]):
                    if right <= left + 1:
                        continue
                    crossing = (
                        (means[left] - means[right])
                        / (levels[right] - levels[left])
                    )
                    upper = means[left] + levels[left] * crossing
                    for a in range(left + 1, right):
                        error = upper - (means[a] + levels[a] * crossing)
                        if error > best_error:
                            best_error, best_index = error, a
                if best_index is None:
                    break
                selected.append(best_index)
                selected.sort()
                raw_faces.append([levels[best_index]])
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
                        (0.72 * shares[g] + 0.28 / G)
                        * (0.12 + 2.8 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _sv_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(caps[g], current[g])) for g in range(G)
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
    for d, (probability, vector) in enumerate(rewards):
        weight = probability ** 0.5
        for a in range(B):
            common_noise[a] += weight * normals[d][a]

    faces = []
    for codes in face_codes:
        prices = [code * price_unit for code in codes]
        mean = 0.0
        second = 0.0
        deviations = [0.0] * B
        for d, (probability, vector) in enumerate(rewards):
            surplus = max(
                0.0, max(vector[g] - prices[g] for g in range(G))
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
        words = list(codes)
        words.append(min(65535, max(0, int(mean / mean_unit + 0.5))))
        for value in deviations:
            magnitude = int(abs(value) / noise_unit + 0.5)
            signed = magnitude if value >= 0.0 else -magnitude
            words.append(max(1, min(65535, 32768 + signed)))
        for word in words:
            packed.append(word & 255)
            packed.append(word >> 8)

    return (
        int(item), facilities, "envelope",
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

    demanded_items = sorted({i for items, j in classes for i in items})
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
        _sv_add(record, (0,) * len(items))
        _sv_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _sv_add(record, tuple(k if k in row else 0 for row in rows))
            _sv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _sv_add(record, _sv_route(record, zero_prices))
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
            prices = _sv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _sv_add(record, _sv_route(record, prices)):
                    added = True
            if not added:
                break

    # Derive each item's facility-dependent reward from conditional costs
    # of complete orders, retaining the other items' inventory prices.
    by_item = {}
    for record in records:
        best = _sv_route(record, prices)
        _sv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _sv_add(record, proposal)
                _sv_add(record, _sv_route(record, prices, fixed=(a, k)))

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
        inventory = [float(inst.S[k, i]) for k in facilities]
        rate = sum(probability for probability, vector in rewards)
        expected_reward = sum(
            probability * max(vector) for probability, vector in rewards
        )
        impact = expected_reward * min(
            max(1, horizon), sum(inventory) / max(rate, 1e-30)
        )

        state_count = 1
        if horizon > 0:
            for stock in inventory:
                state_count *= min(int(stock), horizon) + 1
                if state_count > 512:
                    break
        else:
            state_count = 513

        if state_count <= 512:
            if len(facilities) == 1:
                dp_work = (
                    horizon * (state_count - 1)
                    * (len(rewards).bit_length() + 1)
                )
            else:
                dp_work = (
                    horizon * (state_count - 1)
                    * len(rewards) * len(facilities)
                )
        else:
            dp_work = float("inf")

        specifications.append({
            "item": i,
            "facilities": facilities,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
            "states": state_count,
            "dp_work": dp_work,
        })

    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    B = 8
    available = 224000
    selected = []
    count = len(specifications)

    # First reserve a useful model for as many items as possible. Refinements
    # cannot evict lower-ranked items that already fit.
    for rank, specification in enumerate(specifications):
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        initial_faces = 8 if 3 * rank < count else (
            4 if 3 * rank < 2 * count else 2
        )
        face_limit = min(52, initial_faces + 44)
        if G == 1:
            useful_faces = 1 + len({
                vector[0]
                for probability, vector in specification["rewards"]
                if vector[0] > 0.0
            })
            face_limit = min(face_limit, useful_faces)
        initial_faces = min(initial_faces, face_limit)
        raw_bytes = initial_faces * stride
        metadata_allowance = 320 + 20 * G
        if metadata_allowance + raw_bytes <= available:
            specification["faces"] = initial_faces
            specification["face_limit"] = face_limit
            specification["stride"] = stride
            specification["raw_bytes"] = raw_bytes
            specification["table_rows"] = 0
            specification["rank"] = rank
            available -= metadata_allowance + raw_bytes
            selected.append(specification)

    remaining_dp_work = 40000000

    # Prefer exact stochastic control to the hindsight relaxation when the
    # full inventory rectangle, computation, and interpolation resolution fit.
    for specification in selected:
        rank = specification["rank"]
        if 3 * rank < count:
            table_byte_limit = 6000
        elif 3 * rank < 2 * count:
            table_byte_limit = 4000
        else:
            table_byte_limit = 2400

        states = specification["states"]
        rows = min(
            24, horizon + 1,
            table_byte_limit // max(1, 2 * states),
        )
        minimum_rows = min(10, horizon + 1)
        new_bytes = 2 * states * rows
        extra = new_bytes - specification["raw_bytes"]
        work = specification["dp_work"]

        if (
            horizon > 0
            and states <= 512
            and rows >= minimum_rows
            and work <= min(6000000, remaining_dp_work)
            and extra <= available
        ):
            specification["table_rows"] = rows
            specification["raw_bytes"] = new_bytes
            available -= extra
            remaining_dp_work -= work
        else:
            additional = min(
                specification["face_limit"] - specification["faces"],
                available // specification["stride"],
            )
            specification["faces"] += additional
            available -= additional * specification["stride"]

    models = []
    for specification in sorted(selected, key=lambda entry: entry["item"]):
        models.append(_sv_model(
            specification["item"],
            specification["facilities"],
            specification["inventory"],
            specification["rewards"],
            horizon,
            specification["faces"],
            B,
            specification["table_rows"],
        ))

    return Artifact(
        id="adaptive_joint_values",
        description=(
            "One continuation-value model for each item's joint inventory "
            "across real facilities. Complete-order configuration prices "
            "calibrate future facility rewards, including every per-order "
            "box fee and fallback box fee. Tractable inventory rectangles use "
            "nonanticipative stochastic Bellman recursion with actual "
            "per-period arrival probabilities; horizon knots are selected "
            "to preserve one-unit opportunity costs. Larger rectangles use "
            "shared-scenario stochastic transportation-dual envelopes. "
            "Each item has exactly one representation, not competing signals."
        ),
        form=(
            "Exactly three data keys: schema='adaptive_joint_values_v2'; "
            "noise_pairs=B, a positive int; items, a tuple of records. "
            "Every record is (i, facilities, kind, payload). facilities is "
            "an ascending tuple of G real facility indices. All byte arrays "
            "contain unsigned little-endian uint16 words: at byte offset o, "
            "word=blob[o]+256*blob[o+1]. Units are positive floats. "
            "These are alternative encodings of ONE per-item continuation "
            "value V_i(h,s), not signals to blend or choose between. "
            "Use h=max(0,T-t-1), the periods AFTER the current order, including "
            "no-arrival periods. Always set V_i(0,s)=0. "
            "BELLMAN: kind='bellman'; payload=(caps,times,unit,blob). "
            "caps is a G-tuple of nonnegative integer grid maxima. times is "
            "a strictly increasing tuple of 2..24 integer horizon knots, "
            "beginning at zero and ending at the presolved full horizon. "
            "Let stride[0]=1 and stride[g]=product_{a<g}(caps[a]+1), and "
            "N=product_g(caps[g]+1), with N<=512. At a stock vector s, let "
            "x[g]=min(caps[g],max(0,int(s[g]))); state=sum_g x[g]*stride[g]. "
            "The value at knot a is unit times the word at byte offset "
            "2*(a*N+state). blob has exactly 2*len(times)*N bytes. "
            "For h between adjacent knots, linearly interpolate their "
            "values at the SAME inventory state. No inventory interpolation "
            "is needed. Compute post-consumption x from s-e_g afresh: if "
            "s[g] exceeds caps[g], clamping before decrementing is WRONG. "
            "Grid caps are bounded by initial stock and the full horizon, "
            "so excess units cannot affect any modeled horizon. The tables "
            "are finite-horizon Bellman savings for the calibrated local "
            "reward process, not perfect-foresight top-reward values. "
            "ENVELOPE: kind='envelope'; payload=(price_unit,mean_unit,"
            "noise_unit,blob). Let W=G+1+B and F=len(blob)//(2*W), with "
            "2<=F<=52. Face f starts at word f*W. Its first G words times "
            "price_unit are slopes pi[f,g]; the next word times mean_unit "
            "is mu[f]; its last B words decode as "
            "z[f,a]=(word-32768)*noise_unit. For each face form 2*B raw "
            "intercepts in the fixed order a=0..B-1, plus then minus: "
            "r_plus=max(0,h*mu+sqrt(h)*z[a]), "
            "r_minus=max(0,h*mu-sqrt(h)*z[a]). Let rbar be their mean. "
            "If rbar>0 multiply every raw intercept of this face by "
            "(h*mu)/rbar; otherwise all intercepts are zero. Call them "
            "A[f,m]. Scenario indices and signs MUST be shared across "
            "faces; do not sort or resample them. With live stocks of ALL "
            "listed facilities, V_i(h,s)=mean_m min_f("
            "sum_g pi[f,g]*s[g]+A[f,m]). Re-minimize over every face for "
            "the post-consumption stock; a whole unit can cross a boundary. "
            "DISPATCH USE FOR BOTH KINDS: the opportunity cost of shipping "
            "item i from facilities[g] is max(0,V_i(h,s)-V_i(h,s-e_g)). "
            "Use current stock of every listed facility in both evaluations. "
            "Missing items/facilities and facility 0 have zero modeled "
            "opportunity cost. Exclude real facilities with stock<1. "
            "Optimize the CURRENT complete order with per-item actual "
            "inst.c plus these opportunities, and one actual inst.b[k,j] "
            "fee for each facility used by this order, INCLUDING fallback. "
            "Box fees are charged again on every later order. Each item "
            "occurs once, so opportunities add within this separable-across-"
            "items approximation. Do not add a second horizon, coverage, "
            "scarcity, or stochastic-safety multiplier."
        ),
        data={
            "schema": "adaptive_joint_values_v2",
            "noise_pairs": B,
            "items": tuple(models),
        },
    )