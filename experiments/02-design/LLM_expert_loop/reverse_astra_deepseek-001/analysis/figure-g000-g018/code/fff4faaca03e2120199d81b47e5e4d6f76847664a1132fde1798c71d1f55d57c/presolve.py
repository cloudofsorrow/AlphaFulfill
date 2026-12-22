# PRESOLVE_PURPOSE: Calibrate one inventory-continuation model from complete-order costs; enable full-horizon Bellman tables with dense early-time and reachable-stock grids, retaining joint stochastic envelopes for larger networks.
# ARTIFACT_DATA_SCHEMA: {"schema": "online_joint_values_v2", "noise_pairs": B, "items": tuple(records)}; each record is (item, facilities, kind, axes, units, blob). Scalar tables store marginal values, joint tables store total continuation savings, and envelopes encode the same continuation signal for larger stock networks. Artifact.form documents decoding and decisions.

def _ov_cost(rows, fees, plan):
    return sum(rows[a][k] for a, k in enumerate(plan)) + sum(
        fees[k] for k in set(plan)
    )


def _ov_add(record, plan):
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


def _ov_route(record, prices, fixed=None):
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

    if mask_work <= min(30000, partition_work):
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
            subset = mask ^ root
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask] = value
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & (mask ^ root)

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
            min(_ov_cost(rows, fees, full), _ov_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_ov_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _ov_cost(rows, fees, current)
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
                        candidate_cost = _ov_cost(rows, fees, candidate)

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
                value = _ov_cost(rows, fees, proposal)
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
                    value = _ov_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _ov_fit(records, stocks, prices, temperature, sweeps):
    # Every configuration is one order with its own complete set of box fees.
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

    coordinate_tolerance = max(1e-12, 0.0004 * temperature)
    convergence_tolerance = max(1e-12, 0.0025 * temperature)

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


def _ov_model(specification, horizon, B):
    item = specification["item"]
    facilities = tuple(int(k) for k in specification["facilities"])
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    kind = specification["kind"]
    G = len(facilities)

    if kind == "scalar":
        # Full per-period recursion. Probabilities are NOT conditioned on arrival.
        # The serialized entries are marginal values, not total values.
        times = specification["times"]
        nodes = specification["nodes"]
        cap = specification["caps"][0]
        distribution = {}
        for probability, vector in rewards:
            value = float(vector[0])
            if value > 0.0:
                distribution[value] = distribution.get(value, 0.0) + probability
        ordered = sorted(distribution.items())
        levels = np.asarray([value for value, _ in ordered], dtype=float)
        probabilities = np.asarray([p for _, p in ordered], dtype=float)
        tail_probability = np.concatenate((
            np.cumsum(probabilities[::-1])[::-1], np.zeros(1)
        ))
        tail_reward = np.concatenate((
            np.cumsum((probabilities * levels)[::-1])[::-1], np.zeros(1)
        ))
        node_array = np.asarray(nodes, dtype=int)
        values = np.zeros(cap + 1, dtype=float)
        snapshots = np.zeros((len(times), len(nodes)), dtype=float)
        position = 1

        for h in range(1, horizon + 1):
            marginal = np.maximum(0.0, values[1:] - values[:-1])
            indices = np.searchsorted(levels, marginal, side="right")
            increments = tail_reward[indices] - marginal * tail_probability[indices]
            values[1:] += np.maximum(0.0, increments)
            if position < len(times) and h == times[position]:
                snapshots[position] = np.maximum(
                    0.0, values[node_array] - values[node_array - 1]
                )
                position += 1

        unit = float(levels[-1]) / 65535.0
        packed = np.clip(
            np.floor(snapshots / unit + 0.5), 0, 65535
        ).astype("<u2").tobytes()
        return (
            int(item), facilities, "scalar",
            (tuple(times), tuple(nodes)), (float(unit),), packed,
        )

    if kind == "joint":
        # Every integer stock vector is represented, including all reachable
        # neighbors of initial stock. Store V itself for runtime differences.
        times = specification["times"]
        caps = specification["caps"]
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= cap + 1
        indices = np.arange(size, dtype=int)
        predecessors = []
        eligible = []
        for g, cap in enumerate(caps):
            usable = (indices // strides[g]) % (cap + 1) > 0
            eligible.append(usable)
            predecessors.append(np.where(usable, indices - strides[g], indices))
        predecessors = np.asarray(predecessors, dtype=int)
        eligible = np.asarray(eligible, dtype=bool)
        probabilities = np.asarray([p for p, _ in rewards], dtype=float)
        vectors = np.asarray([vector for _, vector in rewards], dtype=float)
        values = np.zeros(size, dtype=float)
        snapshots = np.zeros((len(times), size), dtype=float)
        position = 1

        for h in range(1, horizon + 1):
            opportunity = values[None, :] - values[predecessors]
            opportunity = np.where(eligible, opportunity, float("inf"))
            gains = np.maximum(
                0.0,
                np.max(vectors[:, :, None] - opportunity[None, :, :], axis=1),
            )
            values = values + probabilities @ gains
            if position < len(times) and h == times[position]:
                snapshots[position] = values
                position += 1

        maximum = float(np.max(snapshots))
        unit = maximum / 65535.0 if maximum > 0.0 else 1.0
        packed = np.clip(
            np.floor(snapshots / unit + 0.5), 0, 65535
        ).astype("<u2").tobytes()
        return (
            int(item), facilities, "joint",
            (tuple(times), tuple(caps)), (float(unit),), packed,
        )

    face_budget = specification["faces"]
    caps = [max(vector[g] for _, vector in rewards) for g in range(G)]
    largest = max(caps)
    price_unit = largest / 65535.0
    rate = sum(probability for probability, _ in rewards)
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
    temperature = max(1e-9, 0.002 * largest)

    if G == 1:
        levels = sorted({vector[0] for _, vector in rewards if vector[0] > 0.0})
        if len(levels) <= face_budget - 1:
            raw_faces.extend([value] for value in levels)
        else:
            ordered = sorted((vector[0], p) for p, vector in rewards)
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
                uniforms = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    uniforms.append((seed + 0.5) / 4294967296.0)

                if f % 3 == 0:
                    fraction = (1.0, 0.65, 0.35, 0.15)[(f // 3) % 4]
                    reference_h = max(1.0, horizon * fraction)
                    capacities = []
                    for g, u in enumerate(uniforms):
                        spread = (
                            max(initial_rates[g], rate / (4.0 * G))
                            / reference_h
                        ) ** 0.5
                        capacities.append(max(
                            0.0,
                            min(
                                1.5 * rate,
                                initial_rates[g] * (0.65 + 0.70 * u)
                                + 1.6 * spread * (2.0 * u - 1.0),
                            ),
                        ))
                else:
                    weights = [
                        (0.72 * shares[g] + 0.28 / G)
                        * (0.12 + 2.8 * u * u)
                        for g, u in enumerate(uniforms)
                    ]
                    total = sum(weights)
                    load = rate * loads[(f - 2 * G - 1) % len(loads)]
                    capacities = [load * weight / total for weight in weights]
                    if f % 3 == 2:
                        for g, u in enumerate(uniforms):
                            if u < 0.30:
                                capacities[g] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _ov_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(caps[g], current[g])) for g in range(G)
            ]

            if G * G * len(rewards) <= 6000:
                for polish in range(2):
                    ordering = range(G) if polish == 0 else reversed(range(G))
                    for g in ordering:
                        alternatives = []
                        for probability, vector in rewards:
                            outside = max(
                                0.0,
                                max(
                                    vector[z] - current[z]
                                    for z in range(G) if z != g
                                ),
                            )
                            advantage = max(0.0, vector[g] - outside)
                            if advantage > 0.0:
                                alternatives.append((advantage, probability))
                        alternatives.sort(reverse=True)
                        available_mass = sum(p for _, p in alternatives)
                        capacity = capacities[g]
                        if not alternatives or capacity >= available_mass:
                            current[g] = 0.0
                        elif capacity <= 0.0:
                            current[g] = alternatives[0][0]
                        else:
                            cumulative = 0.0
                            for a, (advantage, probability) in enumerate(alternatives):
                                cumulative += probability
                                if cumulative + 1e-14 >= capacity:
                                    lower = (
                                        alternatives[a + 1][0]
                                        if a + 1 < len(alternatives) else 0.0
                                    )
                                    if abs(cumulative - capacity) <= 1e-14:
                                        current[g] = min(
                                            advantage, max(lower, current[g])
                                        )
                                    else:
                                        current[g] = advantage
                                    break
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

    prices = np.asarray(face_codes, dtype=float) * price_unit
    probabilities = np.asarray([p for p, _ in rewards], dtype=float)
    vectors = np.asarray([vector for _, vector in rewards], dtype=float)
    surplus = np.maximum(
        0.0, np.max(vectors[None, :, :] - prices[:, None, :], axis=2)
    )
    means = surplus @ probabilities
    covariance = (
        (surplus * probabilities[None, :]) @ surplus.T
        - means[:, None] * means[None, :]
    )
    covariance = 0.5 * (covariance + covariance.T)
    variance = np.maximum(0.0, np.diag(covariance))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    rank = min(B, len(face_codes))
    selected = np.argsort(eigenvalues)[-rank:][::-1]
    factor = eigenvectors[:, selected] * np.sqrt(
        np.maximum(0.0, eigenvalues[selected])
    )[None, :]

    normal_rows = []
    for a in range(B):
        row = []
        for r in range(rank):
            value = -6.0
            for _ in range(12):
                seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                value += (seed + 0.5) / 4294967296.0
            row.append(value)
        normal_rows.append(row)
    orthogonal, _ = np.linalg.qr(
        np.asarray(normal_rows, dtype=float), mode="reduced"
    )
    deviations = (factor @ orthogonal.T) * (B ** 0.5)
    empirical = np.mean(deviations * deviations, axis=1)
    correction = np.sqrt(np.divide(
        variance, empirical, out=np.zeros_like(variance), where=empirical > 1e-24
    ))
    deviations *= correction[:, None]

    max_mean = float(np.max(means))
    max_noise = float(np.max(np.abs(deviations)))
    mean_unit = max_mean / 65535.0 if max_mean > 0.0 else 1.0
    noise_unit = max_noise / 32767.0 if max_noise > 0.0 else 1.0
    words = np.empty((len(face_codes), G + 1 + B), dtype="<u2")
    words[:, :G] = np.asarray(face_codes, dtype="<u2")
    words[:, G] = np.clip(np.floor(means / mean_unit + 0.5), 0, 65535)
    signed = np.sign(deviations) * np.floor(
        np.abs(deviations) / noise_unit + 0.5
    )
    words[:, G + 1:] = np.clip(32768 + signed, 1, 65535)

    return (
        int(item), facilities, "envelope", (),
        (float(price_unit), float(mean_unit), float(noise_unit)),
        words.tobytes(),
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
        _ov_add(record, (0,) * len(items))
        _ov_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _ov_add(record, tuple(k if k in row else 0 for row in rows))
            _ov_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _ov_add(record, _ov_route(record, zero_prices))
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
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(14, int(1000000 / max(1, work))))
            prices = _ov_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                added = _ov_add(record, _ov_route(record, prices)) or added
            if not added:
                break

    # Conditional alternatives participate in calibration, rather than being
    # evaluated against prices fitted to an incomplete configuration set.
    for record in records:
        best = _ov_route(record, prices)
        _ov_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _ov_add(record, proposal)
                _ov_add(record, _ov_route(record, prices, fixed=(a, k)))

    if horizon > 0 and stocks and records:
        final_temperature = max(1e-9, 0.35 * temperature)
        for _ in range(3):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(16, int(1400000 / max(1, work))))
            prices = _ov_fit(
                records, stocks, prices, final_temperature, sweeps
            )
            added = False
            for record in records:
                added = _ov_add(record, _ov_route(record, prices)) or added
            if not added:
                break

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
            values = {
                k: max(0.0, outside - alternatives[k])
                for k, (_, r) in record["rows"][a].items() if r >= 0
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
        inventory = [float(int(inst.S[k, i])) for k in facilities]
        rate = sum(probability for probability, _ in rewards)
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

    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    B = 8
    available = 216000
    selected = []
    count = len(specifications)

    # Reserve item coverage before spending on representation accuracy.
    # Charges include conservative allowance for tuple/index pickle overhead.
    for rank, specification in enumerate(specifications):
        tier = min(2, 3 * rank // max(1, count))
        G = len(specification["facilities"])
        initial_faces = (8, 4, 2)[tier]
        target_faces = (64, 48, 32)[tier]
        stride = 2 * (G + 1 + B)
        base_cost = 240 + 12 * G + initial_faces * stride
        if base_cost <= available:
            specification["faces"] = initial_faces
            specification["target_faces"] = target_faces
            specification["stride"] = stride
            specification["charged"] = base_cost
            available -= base_cost
            selected.append(specification)

    dp_work_remaining = 65000000
    growth_budget = 44 * len(selected)
    early_times = tuple(range(1, 17)) + (24, 32, 48, 64)

    for rank, specification in enumerate(selected):
        G = len(specification["facilities"])
        caps = tuple(
            min(horizon, int(stock)) for stock in specification["inventory"]
        )
        state_count = 1
        for cap in caps:
            state_count *= cap + 1

        candidate_kind = None
        dp_work = 0
        times = []
        nodes = []
        protected_nodes = set()

        # The horizon gate no longer disables Bellman tables at T=10000.
        # Actual transition counts remain the controlling computation limits.
        if 1 <= horizon <= 20000 and G == 1:
            cap = caps[0]
            dp_work = horizon * (cap + 1)
            if cap >= 1 and dp_work <= min(5000000, dp_work_remaining):
                candidate_kind = "scalar"

                # Presolve cannot know future live stock. Include all small
                # stocks, the initial-stock neighborhood, and neighborhoods
                # along representative reachable depletion levels.
                initial = min(cap, int(specification["inventory"][0]))
                protected_nodes = (
                    {1, cap}
                    | set(range(1, min(cap, 16) + 1))
                    | {
                        max(1, min(cap, initial + delta))
                        for delta in (-1, 0, 1)
                    }
                )
                stock_grid = (
                    set(protected_nodes)
                    | {min(cap, n) for n in (24, 32, 48, 64)}
                    | {
                        max(1, min(cap, int(cap ** (a / 21.0) + 0.5)))
                        for a in range(22)
                    }
                )
                for numerator in (1, 2, 3):
                    center = max(1, min(cap, (initial * numerator + 2) // 4))
                    stock_grid.update(
                        max(1, min(cap, center + delta))
                        for delta in (-1, 0, 1)
                    )
                if cap <= 48:
                    stock_grid.update(range(1, cap + 1))
                nodes = sorted(stock_grid)

        elif 1 <= horizon <= 10000 and 1 < G <= 4 and state_count <= 128:
            dp_work = (
                horizon * state_count * G * len(specification["rewards"])
            )
            if dp_work <= min(10000000, dp_work_remaining):
                candidate_kind = "joint"

        target_envelope_cost = (
            240 + 12 * G
            + specification["target_faces"] * specification["stride"]
        )

        if candidate_kind is not None:
            protected_times = (
                {0, horizon}
                | {min(horizon, h) for h in early_times}
            )
            time_grid = (
                set(protected_times)
                | {
                    max(1, min(
                        horizon, int(horizon ** (a / 21.0) + 0.5)
                    ))
                    for a in range(22)
                }
                | {
                    max(1, min(horizon, (horizon * a + 8) // 16))
                    for a in range(1, 16)
                }
            )
            times = sorted(time_grid)

            # Preserve a coarse logarithmic tail even when thinning snapshots.
            # This avoids retaining only early periods and one remote endpoint.
            anchor = 128
            while anchor < horizon:
                nearest = min(times, key=lambda h: abs(h - anchor))
                protected_times.add(nearest)
                anchor *= 2

            fair_share = available // max(1, len(selected) - rank)
            memory_limit = min(
                available + specification["charged"],
                max(
                    4 * target_envelope_cost,
                    min(14000, 4 * fair_share),
                ),
            )

            # Thin snapshots before discarding an otherwise affordable DP.
            # This saves bytes, not Bellman transitions: every elapsed period
            # is still evaluated, including no-arrival periods.
            while True:
                if candidate_kind == "scalar":
                    dp_cost = (
                        340 + 12 * G + 12 * (len(times) + len(nodes))
                        + 2 * len(times) * len(nodes)
                    )
                else:
                    dp_cost = (
                        340 + 24 * G + 12 * len(times)
                        + 2 * len(times) * state_count
                    )
                if dp_cost <= memory_limit:
                    break

                removable_times = [
                    p for p in range(1, len(times) - 1)
                    if times[p] not in protected_times
                ]
                if removable_times:
                    p = min(
                        removable_times,
                        key=lambda a: (
                            (times[a + 1] - times[a - 1])
                            / float(max(1, times[a])),
                            -times[a],
                        ),
                    )
                    del times[p]
                    continue

                if candidate_kind == "scalar":
                    removable_nodes = [
                        p for p in range(1, len(nodes) - 1)
                        if nodes[p] not in protected_nodes
                    ]
                    if removable_nodes:
                        p = min(
                            removable_nodes,
                            key=lambda a: (
                                (nodes[a + 1] - nodes[a - 1])
                                / float(max(1, nodes[a])),
                                -nodes[a],
                            ),
                        )
                        del nodes[p]
                        continue
                break

            upgrade_cost = dp_cost - specification["charged"]
            if dp_cost <= memory_limit and upgrade_cost <= available:
                specification["kind"] = candidate_kind
                specification["times"] = tuple(times)
                specification["caps"] = caps
                if candidate_kind == "scalar":
                    specification["nodes"] = tuple(nodes)
                available -= upgrade_cost
                dp_work_remaining -= dp_work
                specification["charged"] = dp_cost
                continue

        addition = min(
            specification["target_faces"] - specification["faces"],
            available // specification["stride"],
            max(0, growth_budget),
        )
        if addition > 0:
            specification["faces"] += addition
            available -= addition * specification["stride"]
            growth_budget -= addition

    models = tuple(
        _ov_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="online_joint_values",
        description=(
            "One nonlinear inventory-continuation approximation, separable "
            "across items and joint across each item's real facilities. "
            "Rewards are conditional savings calibrated from complete-order "
            "configurations and refitted inventory prices. Compact networks "
            "use per-period online Bellman recursion through the full horizon, "
            "with dense early-time snapshots and reachable-stock neighborhoods. "
            "Scalar tables contain marginal values; joint tables contain total "
            "savings for finite differencing. Larger networks use transportation "
            "envelopes with covariance-fitted shared scenarios. Each item has "
            "exactly one representation. All configuration costs include every "
            "item's shipping cost and one box fee per facility used by that "
            "particular order, including fallback. No raw instance arrays "
            "or simulation history are stored."
        ),
        form=(
            "Data has exactly three keys: schema='online_joint_values_v2'; "
            "noise_pairs=B, a positive integer; items, a tuple of records "
            "sorted by item index. Each record is "
            "(i, facilities, kind, axes, units, blob). facilities is an "
            "ascending tuple of G real facility indices. kind is 'scalar', "
            "'joint', or 'envelope'. blob contains little-endian unsigned "
            "16-bit words: word=blob[o]+256*blob[o+1]. Units are positive "
            "floats. These are alternative encodings of ONE continuation "
            "signal, not signals to combine or competing policies. "
            "Always evaluate h=max(0,T-t-1): periods AFTER the current order, "
            "including periods without arrivals. All opportunity costs are "
            "zero at h=0. Time interpolation uses neighboring knots and "
            "clamps at endpoints. "
            "SCALAR: G=1; axes=(time_knots,stock_knots), strictly increasing "
            "integer tuples. Time begins at 0 and ends at inst.T; stock "
            "begins at 1. units=(u,). The blob has "
            "2*len(time_knots)*len(stock_knots) bytes, row-major with time "
            "outermost. Entry word*u is a one-unit marginal continuation "
            "value computed from the online Bellman recursion. For "
            "s=floor(S[facilities[0],i]), use zero if s<1 or s>h. Otherwise "
            "linearly interpolate these marginal values in stock and time, "
            "clamping to axis endpoints. Do NOT finite-difference this table. "
            "JOINT: axes=(time_knots,caps); caps contains G nonnegative integer "
            "stock caps. units=(u,). Let N=product_g(caps[g]+1), stride[0]=1, "
            "and stride[g]=product_{r<g}(caps[r]+1). The blob has "
            "2*len(time_knots)*N bytes, time outermost. Entry word*u is "
            "expected future SAVINGS V(h,s), not a marginal. Set "
            "s[g]=min(caps[g],max(0,floor(S[facilities[g],i]))) and flatten "
            "as index=sum_g stride[g]*s[g]. At each neighboring time row, "
            "compute V(s)-V(s-e_g), then interpolate these differences in h. "
            "Use zero if live stock at g is <1 or floor(live stock)>h. "
            "Include all other listed facilities' current stocks in both "
            "evaluations. Clip negative quantization roundoff to zero. "
            "Every integer stock vector within caps is present, including "
            "all adjacent reachable stock states. Time begins at 0 and ends "
            "at inst.T. "
            "ENVELOPE: axes=(); units=(price_unit,mean_unit,noise_unit). "
            "There are F=len(blob)/(2*(G+1+B)) faces, 2<=F<=64. Each face "
            "contains G slope words, one mean word, and B deviation words. "
            "Decode pi[f,g]=slope_word*price_unit, "
            "mu[f]=mean_word*mean_unit, and "
            "z[f,a]=(deviation_word-32768)*noise_unit. For each face form "
            "2*B raw intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). If their mean rbar>0, multiply "
            "each by h*mu[f]/rbar; otherwise use zeros. Call the resulting "
            "intercepts A[f,m]. Scenario index and sign are shared across "
            "all faces of an item; do not resample. Using CURRENT stocks "
            "of all listed facilities, define "
            "V(h,s)=mean_m min_f(sum_g pi[f,g]*s[g]+A[f,m]). For each "
            "available facility g, use max(0,V(h,s)-V(h,s-e_g)). Re-minimize "
            "over every face after depletion; an active-face slope alone "
            "is not the finite difference. No further coverage or horizon "
            "multiplier applies to any representation. "
            "ORDER DECISION: Facility 0 and absent item/facility pairs have "
            "zero modeled opportunity cost. Exclude real facilities whose "
            "live stock is <1. Minimize the current order's sum of actual "
            "inst.c[k,i,j] plus these opportunity costs, adding actual "
            "inst.b[k,j] ONCE per facility used by THIS order, including "
            "facility 0. Every later order pays its own box fees again. "
            "Items are unique within an order, so the item continuation "
            "differences add within this approximation. Return an assignment "
            "for every ordered item. Do not mutate inst, S, or the artifact, "
            "and do not retain state across dispatch calls."
        ),
        data={
            "schema": "online_joint_values_v2",
            "noise_pairs": B,
            "items": models,
        },
    )