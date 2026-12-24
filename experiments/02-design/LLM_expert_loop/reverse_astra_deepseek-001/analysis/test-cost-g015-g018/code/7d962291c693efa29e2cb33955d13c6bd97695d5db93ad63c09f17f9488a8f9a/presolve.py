# PRESOLVE_PURPOSE: Calibrate item-wise joint-inventory continuation models using complete-order configuration prices, then spend a bounded artifact budget on online Bellman grids or correlated stochastic envelopes.
# ARTIFACT_DATA_SCHEMA: A dict with keys schema, noise_pairs, items. items is a tuple of four-field records (item_id, facilities, encoding, payload). For encoding="bellman_tree", payload=(shape, calendar_knots, value_unit, uint16_le_tree_edges). For encoding="envelope", payload=(price_unit, mean_unit, noise_unit, uint16_le_faces).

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

    # Every used-set and every box charge here belongs to this one order.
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
    # Entropy-smoothed configuration dual. A pattern is a complete order.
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
                high = max(temperature, old_price, temperature * (largest_gap + 45.0))
                for iteration in range(27):
                    middle = 0.0 if iteration == 0 else 0.5 * (low + high)
                    scaled = middle / temperature
                    load = 0.0
                    for mass, gap, on_weight, off_weight in groups:
                        z = gap - scaled
                        if z >= 0.0:
                            attenuation = 2.718281828459045 ** (-min(z, 745.0))
                            probability = on_weight / (on_weight + off_weight * attenuation)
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
    rate = min(1.0, sum(probability for probability, _ in rewards))
    caps = [max(values[g] for _, values in rewards) for g in range(G)]
    largest = max(caps)

    if specification.get("bellman", False):
        shape = specification["shape"]
        knots = specification["knots"]
        H = knots[-1]
        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width

        indices = np.arange(N, dtype=np.int64)
        stride_array = np.asarray(strides, dtype=np.int64)
        coordinates = (
            indices[:, None] // stride_array[None, :]
        ) % np.asarray(shape, dtype=np.int64)[None, :]
        feasible = coordinates > 0

        # A fixed spanning tree supplies a compact, unambiguous value code.
        # Quantize VALUES first, then difference their integer codes. This
        # avoids accumulating independently rounded marginal errors.
        first_coordinate = np.argmax(feasible, axis=1)
        parents = indices - stride_array[first_coordinate]
        parents[0] = 0
        unit = largest / 65534.0
        packed = bytearray(2 * N)
        wanted_times = set(knots[1:])
        previous = np.zeros(N, dtype=float)

        if G == 1:
            outcomes = sorted(
                (values[0], probability)
                for probability, values in rewards if values[0] > 0.0
            )
            reward_values = np.asarray([v for v, _ in outcomes], dtype=float)
            probabilities = np.asarray([p for _, p in outcomes], dtype=float)
            suffix_probability = np.zeros(len(outcomes) + 1, dtype=float)
            suffix_reward = np.zeros(len(outcomes) + 1, dtype=float)
            suffix_probability[:-1] = np.cumsum(probabilities[::-1])[::-1]
            suffix_reward[:-1] = np.cumsum(
                (probabilities * reward_values)[::-1]
            )[::-1]

            for h in range(1, H + 1):
                thresholds = np.maximum(0.0, previous[1:] - previous[:-1])
                positions = np.searchsorted(reward_values, thresholds, side="right")
                gains = np.maximum(
                    0.0,
                    suffix_reward[positions]
                    - thresholds * suffix_probability[positions],
                )
                following = np.zeros(N, dtype=float)
                following[1:] = previous[1:] + gains
                following[0] = 0.0
                previous = following

                if h in wanted_times:
                    codes = np.floor(previous / unit + 0.5).astype(np.int64)
                    codes[0] = 0
                    edges = np.clip(codes - codes[parents], 0, 65535)
                    edges[0] = 0
                    packed.extend(edges.astype("<u2").tobytes())
        else:
            predecessors = np.maximum(
                0, indices[:, None] - stride_array[None, :]
            )
            probabilities = np.asarray(
                [probability for probability, _ in rewards], dtype=float
            )
            reward_values = np.asarray(
                [values for _, values in rewards], dtype=float
            )

            for h in range(1, H + 1):
                losses = np.where(
                    feasible,
                    np.maximum(0.0, previous[:, None] - previous[predecessors]),
                    float("inf"),
                )
                best = np.max(
                    reward_values[:, None, :] - losses[None, :, :], axis=2
                )
                np.maximum(best, 0.0, out=best)
                following = previous + np.sum(
                    probabilities[:, None] * best, axis=0
                )
                # This boundary is explicit in both the recursion and encoding.
                following[0] = 0.0
                previous = following

                if h in wanted_times:
                    codes = np.floor(previous / unit + 0.5).astype(np.int64)
                    codes[0] = 0
                    edges = np.clip(codes - codes[parents], 0, 65535)
                    edges[0] = 0
                    packed.extend(edges.astype("<u2").tobytes())

        return (
            int(item),
            tuple(int(k) for k in facilities),
            "bellman_tree",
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
            current = _ci_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [max(0.0, min(caps[g], current[g])) for g in range(G)]
            raw_faces.append(list(current))

    cap_codes = tuple(
        min(65535, max(0, int(value / price_unit + 0.999999999)))
        for value in caps
    )
    codes_seen = set()
    face_codes = []
    for a, face in enumerate(raw_faces):
        if a == 1:
            codes = cap_codes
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

    # Deterministic shared antithetic directions, not simulation history.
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
        if codes == cap_codes:
            # The dominating-reward face has identically zero surplus.
            # It also makes the zero-inventory envelope exactly zero.
            faces.append((codes, 0.0, (0.0,) * B))
            continue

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
        tuple(int(k) for k in facilities),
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
        _ci_add(record, tuple(min(row, key=lambda k: row[k][0]) for row in rows))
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

    # Conditional columns enter the master before the final calibration.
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
                            _ci_add(record, _ci_route(record, prices, fixed=(a, k)))

    # Each fitted reward is a complete-order conditional cost difference.
    # Other items retain their dual prices; all actual box charges remain.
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
                by_item.setdefault(i, []).append((record["probability"], values))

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

    # Reservations cover blobs and conservative record/pickle overhead.
    # Metadata and the outer Artifact retain more than 30 KB of headroom.
    B = 12
    available = 224000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        G = len(specification["facilities"])
        face_stride = 2 * (G + 1 + B)
        base_cost = 240 + 16 * G + 4 * face_stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = face_stride
            specification["reserved"] = base_cost
            available -= base_cost
            selected.append(specification)

    H = max(0, horizon - 1)
    knots = [0]
    for h in range(1, min(H, 12) + 1):
        knots.append(h)
    while knots[-1] < H:
        knots.append(min(H, max(knots[-1] + 1, int(knots[-1] * 1.12 + 0.5))))

    candidates = []
    if 0 < H <= 30000:
        for specification in selected:
            G = len(specification["facilities"])
            rewards = specification["rewards"]
            shape = []
            state_count = 1

            for g, stock in enumerate(specification["inventory"]):
                cap = min(H, int(stock))
                positive_rate = min(
                    1.0,
                    sum(p for p, vector in rewards if vector[g] > 0.0),
                )
                mean = H * positive_rate

                # A Bernoulli-sum Chernoff bound permits saturation only
                # beyond an extremely unlikely count of useful arrivals.
                # Keep at least one unit even for extraordinarily rare demand.
                if 0.0 < mean < cap:
                    low = max(1, int(mean) + 1)
                    high = cap + 1
                    while low < high:
                        count = (low + high) // 2
                        exponent = (
                            count * float(np.log(count / mean)) - count + mean
                        )
                        if exponent >= 23.025850929940457:
                            high = count
                        else:
                            low = count + 1
                    cap = min(cap, max(1, low - 1))

                width = cap + 1
                shape.append(width)
                state_count *= width
                if state_count > 4096:
                    break

            if len(shape) != G or state_count > 4096:
                continue

            table_cost = (
                320 + 24 * G + 12 * len(knots)
                + 2 * state_count * len(knots)
            )
            if table_cost > 36000:
                continue

            event_count = len(rewards)
            if G == 1:
                work = H * (state_count + event_count)
            else:
                work = H * state_count * (1 + G * event_count)
                if event_count * state_count * G > 1200000:
                    continue
            if work > 36000000:
                continue

            rate = sum(p for p, _ in rewards)
            first = sum(p * max(vector) for p, vector in rewards)
            second = sum(p * max(vector) ** 2 for p, vector in rewards)
            heterogeneity = (
                max(0.0, 1.0 - first * first / max(rate * second, 1e-30))
            ) ** 0.5
            online_weight = (
                0.85 + 0.65 * heterogeneity + 0.55 / (1.0 + H * rate)
            )
            increment = max(0, table_cost - specification["reserved"])
            priority = (
                max(specification["impact"], 1e-20) * online_weight
                / ((increment + 400.0) ** 0.65 * (work + 1000.0) ** 0.20)
            )
            candidates.append((
                -priority,
                specification["item"],
                specification,
                tuple(shape),
                increment,
                work,
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    bellman_bytes = int(0.55 * available)
    bellman_work = 140000000
    for _, _, specification, shape, increment, work in candidates:
        if increment > min(available, bellman_bytes) or work > bellman_work:
            continue
        available -= increment
        bellman_bytes -= increment
        bellman_work -= work
        specification["bellman"] = True
        specification["shape"] = shape
        specification["knots"] = tuple(knots)

    envelopes = [entry for entry in selected if not entry.get("bellman", False)]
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
        id="joint_continuations",
        description=(
            "Item-wise joint-facility continuation-value approximations, calibrated "
            "from complete-order conditional cost differences after fitting an "
            "inventory-capacitated configuration dual. Calibration charges every "
            "item and every current-order box, including fallback. Each represented "
            "item has one model: an online Bellman grid for the fitted reward process, "
            "or a correlated stochastic fluid envelope when that grid is too large. "
            "Bellman values use tree-differenced integer coding, retaining fine "
            "marginal precision without storing large absolute values. Grid sizes, "
            "representation selection, and envelope refinement depend on the instance. "
            "These are item-separable approximations, not an exact value function "
            "for the original coupled-order problem."
        ),
        form=(
            "Artifact.data is a dict with exactly three keys: "
            "schema='joint_continuations_v3'; noise_pairs=B, a positive integer; "
            "items, a tuple of four-field records "
            "(item_id, facilities, encoding, payload). "
            "Records are sorted by item_id, with at most one record per item. "
            "facilities is an ascending tuple of G real facility indices. "
            "Every payload is a four-tuple. The models define approximate future "
            "savings V_i(h,s), where s includes the live stocks of ALL listed "
            "facilities and h=max(0,T-t-1) is the number of FUTURE CALENDAR periods "
            "after the current arrival. No-arrival periods count. "
            "BELLMan TREE: encoding='bellman_tree'; "
            "payload=(shape, calendar_knots, value_unit, blob). "
            "shape is a tuple of G positive integer widths; calendar_knots is a "
            "strictly increasing tuple beginning at 0 and ending at "
            "max(0,inst.T-1); value_unit is positive; blob is bytes. "
            "Let stride[g]=product(shape[:g]) and N=product(shape). "
            "For actual stock s, x[g]=min(shape[g]-1,max(0,int(s[g]))), "
            "and n=sum_g x[g]*stride[g]. "
            "Each calendar row has N unsigned little-endian uint16 words; "
            "blob length is exactly 2*N*len(calendar_knots). "
            "word(r,n)=blob[o]+256*blob[o+1], o=2*(r*N+n). "
            "IMPORTANT: a word is a tree EDGE INCREMENT, not an absolute value. "
            "Set Q_r(0)=0. For n>0, take the smallest g for which "
            "(n//stride[g])%shape[g]>0 and define parent(n)=n-stride[g]. "
            "Then Q_r(n)=Q_r(parent(n))+word(r,n). "
            "The calendar-row value is value_unit*Q_r(n). "
            "Decode a whole row in ascending n, or sum words along this parent "
            "chain to zero for only the states needed. Index-zero words and "
            "the complete h=0 row are zero. For G=1, word(r,n) directly gives "
            "the marginal between stocks n and n-1. "
            "Interpolate VALUES or their finite differences linearly between "
            "the two bracketing calendar rows. "
            "The underlying unquantized grid is computed by the online recursion "
            "V_h(s)=V_{h-1}(s)+sum_d p_d*max(0,max_{g:s_g>0}"
            "(reward[d,g]+V_{h-1}(s-e_g)-V_{h-1}(s))), with "
            "V_0(s)=0 and V_h(0)=0. The p_d are unconditional per-period "
            "probabilities from the calibrated item reward process. "
            "The grid is exact for that fitted finite-state recursion before "
            "quantization and time interpolation, not for the original full-order "
            "problem. Coordinate limits are at most initial stock and horizon; "
            "some also use a useful-arrival-count Chernoff tail cutoff of 1e-10. "
            "Clamping above such a limit is an approximate saturation convention. "
            "Always decrement ACTUAL stock before clamping the depleted state. "
            "ENVELOPE: encoding='envelope'; "
            "payload=(price_unit,mean_unit,noise_unit,blob), with positive units "
            "and a bytes blob. Each face consists of G+1+B unsigned little-endian "
            "uint16 words; F=len(blob)/(2*(G+1+B)), with 2<=F<=64. "
            "The first G words times price_unit give pi[f,g]; the next word times "
            "mean_unit gives mu[f]; the final B words give "
            "z[f,a]=(word-32768)*noise_unit. "
            "For each face form 2*B intercepts "
            "max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). If their mean rbar is positive, "
            "multiply all intercepts of that face by h*mu[f]/rbar; otherwise "
            "set them to zero. Call the resulting intercepts A[f,m]. "
            "Scenario indices agree across faces and must never be resampled "
            "independently. Define V_i(h,s)=mean_m min_f(pi[f].s+A[f,m]). "
            "This is a stochastic fluid-envelope approximation, not an online "
            "Bellman solution. Its zero-price face and zero-surplus upper-price "
            "face ensure the zero-time and zero-inventory boundaries. "
            "COMMON USE: define V_i(0,s)=0 and V_i(h,0)=0. "
            "For a feasible assignment of item i to listed real facility g, "
            "the inventory opportunity cost is "
            "max(0,V_i(h,s)-V_i(h,s-e_g)). Use the same interpolation or the "
            "same envelope scenarios for both states. For envelopes re-minimize "
            "over ALL faces after depletion; a single active-face slope is not "
            "the required finite difference. "
            "Facility 0 and unlisted items/facilities have zero modeled "
            "continuation cost. Exclude every real facility with live stock "
            "below one. Optimize the CURRENT COMPLETE ORDER using "
            "sum_i(inst.c[k_i,i,j]+opportunity_cost[i,k_i]) "
            "+sum_{k used by this order} inst.b[k,j]. "
            "This includes the fallback box when fallback is used. Every later "
            "order pays its own box fees anew. The continuation differences are "
            "additive because each item occurs at most once in an order. "
            "Do not add separate scarcity or horizon multipliers. "
            "The artifact contains no dispatch history and must remain immutable."
        ),
        data={
            "schema": "joint_continuations_v3",
            "noise_pairs": B,
            "items": models,
        },
    )