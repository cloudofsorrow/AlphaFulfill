# PRESOLVE_PURPOSE: Build compact joint-inventory continuation values, using finite-horizon stochastic Bellman tables where affordable and covariance-calibrated stochastic dual envelopes elsewhere.
# ARTIFACT_DATA_SCHEMA: {"schema": "online_joint_values_v2", "noise_pairs": B, "items": tuple(records)}. Each item has exactly one record: ("bellman", i, facilities, caps, times, value_unit, value_bytes) or ("faces", i, facilities, price_unit, mean_unit, noise_unit, face_bytes). Artifact.form fully specifies decoding, interpolation, and one-unit continuation differences.

def _jv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jv_add(record, plan):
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


def _jv_route(record, prices, fixed=None):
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
            min(_jv_cost(rows, fees, full),
                _jv_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_jv_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _jv_cost(rows, fees, current)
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
                        candidate_cost = _jv_cost(rows, fees, candidate)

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
                value = _jv_cost(rows, fees, proposal)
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
                    value = _jv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _jv_fit(records, stocks, prices, temperature, sweeps):
    # A pattern is one complete order, with all of that order's box fees.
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


def _jv_model(specification, horizon, B):
    item = specification["item"]
    facilities = specification["facilities"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    face_budget = specification["faces"]
    G = len(facilities)
    rate = sum(probability for probability, values in rewards)
    reward_matrix = np.asarray([values for _, values in rewards], dtype=float)
    probabilities = np.asarray(
        [probability for probability, _ in rewards], dtype=float
    )
    caps = reward_matrix.max(axis=0)
    largest = float(caps.max())
    H = max(0, horizon - 1)

    if specification.get("dp_caps") is not None:
        # Exact stochastic Bellman recursion for this calibrated item model.
        # The probability of no useful item arrival remains 1-sum(p).
        stock_caps = specification["dp_caps"]
        count = 1
        strides = []
        for cap in stock_caps:
            strides.append(count)
            count *= cap + 1

        indices = np.arange(count, dtype=np.int64)
        coordinates = np.column_stack([
            (indices // strides[g]) % (stock_caps[g] + 1)
            for g in range(G)
        ])
        eligible = coordinates > 0
        predecessors = np.column_stack([
            np.where(eligible[:, g], indices - strides[g], indices)
            for g in range(G)
        ])

        node_budget = specification["dp_nodes"]
        tau = 1.0 / max(rate, 1e-12)
        candidate_times = {0, H}
        for a in range(1, 129):
            fraction = a / 128.0
            candidate_times.add(int(round(H * fraction * fraction)))
            candidate_times.add(int(round(
                tau * ((1.0 + H / tau) ** fraction - 1.0)
            )))
        candidate_times = sorted(
            min(H, max(0, value)) for value in candidate_times
        )
        candidate_times = sorted(set(candidate_times))
        wanted = set(candidate_times)

        values = np.zeros(count, dtype=float)
        history = [values.copy()]
        for h in range(1, H + 1):
            opportunities = values[:, None] - values[predecessors]
            gains = reward_matrix[:, None, :] - opportunities[None, :, :]
            gains = np.where(eligible[None, :, :], gains, -float("inf"))
            best = np.maximum(0.0, gains.max(axis=2))
            values = values + np.sum(probabilities[:, None] * best, axis=0)
            if h in wanted:
                history.append(values.copy())

        history = np.asarray(history, dtype=float)
        marginal_history = (
            history[:, :, None] - history[:, predecessors]
        ).reshape(len(candidate_times), -1)

        # Allocate horizon knots to changes in opportunity costs, not merely
        # to equal time intervals or changes in the large absolute value.
        chosen = {0, len(candidate_times) - 1}
        pending = [(0, len(candidate_times) - 1)]
        segments = []
        while len(chosen) < min(node_budget, len(candidate_times)):
            for left, right in pending:
                if right <= left + 1:
                    continue
                interior = np.arange(left + 1, right)
                fraction = (
                    np.asarray([candidate_times[a] for a in interior], dtype=float)
                    - candidate_times[left]
                ) / float(candidate_times[right] - candidate_times[left])
                interpolated = (
                    marginal_history[left][None, :] * (1.0 - fraction[:, None])
                    + marginal_history[right][None, :] * fraction[:, None]
                )
                errors = np.max(
                    np.abs(marginal_history[interior] - interpolated), axis=1
                )
                position = int(np.argmax(errors))
                pivot = int(interior[position])
                segments.append((float(errors[position]), pivot, left, right))
            pending = []
            if not segments:
                break
            location = max(range(len(segments)), key=lambda a: segments[a][0])
            error, pivot, left, right = segments.pop(location)
            if error <= max(1e-10, largest * 0.00002):
                break
            chosen.add(pivot)
            pending = [(left, pivot), (pivot, right)]

        chosen = sorted(chosen)
        table = history[chosen]
        maximum = float(table.max())
        unit = maximum / 65535.0 if maximum > 0.0 else 1.0
        words = np.rint(np.clip(table / unit, 0.0, 65535.0)).astype("<u2")
        return (
            "bellman", int(item), tuple(int(k) for k in facilities),
            tuple(int(cap) for cap in stock_caps),
            tuple(int(candidate_times[a]) for a in chosen),
            float(unit), words.tobytes(),
        )

    price_unit = largest / 65535.0
    local_records = []
    for probability, values in rewards:
        patterns = [(0.0, ())]
        patterns.extend(
            (-value, (g,)) for g, value in enumerate(values) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, caps.tolist()]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-9, 0.002 * largest)

    if G == 1:
        levels = sorted({
            values[0] for _, values in rewards if values[0] > 0.0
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
            min(rate * 2.0, stock / max(1, horizon))
            for stock in inventory
        ]
        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        current = [0.0] * G
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(4, min(12, int(18000 / max(1, work))))
        loads = (0.08, 0.22, 0.42, 0.65, 0.85, 1.0, 1.2, 1.6, 2.3)

        for f in range(max(0, face_budget - 2)):
            if f == 0:
                capacities = list(initial_rates)
            elif f <= G:
                capacities = list(initial_rates)
                capacities[f - 1] = 0.0
            elif f <= 2 * G:
                capacities = [0.0] * G
                g = f - G - 1
                capacities[g] = rate * (0.3 + 0.65 * (g + 1) / G)
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.60 * shares[g] + 0.40 / G)
                        * (2.718281828459045 ** (3.2 * (u - 0.5)))
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _jv_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(float(caps[g]), current[g])) for g in range(G)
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

    price_matrix = np.asarray(face_codes, dtype=float) * price_unit
    surplus = np.maximum(
        0.0,
        np.max(
            reward_matrix[None, :, :] - price_matrix[:, None, :],
            axis=2,
        ),
    )
    means = surplus @ probabilities

    # Compute the categorical per-period covariance analytically. The
    # subtraction of mean products includes no arrivals and irrelevant orders.
    weighted = surplus * np.sqrt(probabilities)[None, :]
    covariance = weighted @ weighted.T - np.outer(means, means)
    covariance = 0.5 * (covariance + covariance.T)
    variances = np.maximum(0.0, np.diag(covariance))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    ordering = np.argsort(eigenvalues)[::-1]
    retained = [
        int(a) for a in ordering[:min(B, len(ordering))]
        if eigenvalues[a] > max(1e-24, largest * largest * 1e-14)
    ]
    deviations = np.zeros((len(face_codes), B), dtype=float)

    if retained:
        # All faces share one low-rank demand shock. A stratified dominant
        # normal direction reduces quadrature noise in the main demand mode.
        generator = np.random.default_rng(seed)
        rotation_seed = generator.standard_normal((B, B))
        normal_sample = np.abs(generator.standard_normal(8192))
        quantiles = (np.arange(B, dtype=float) + 0.5) / B
        dominant = np.quantile(normal_sample, quantiles)
        dominant /= max(1e-30, float(np.sqrt(np.mean(dominant * dominant))))
        rotation_seed[:, 0] = dominant
        orthogonal, _ = np.linalg.qr(rotation_seed)
        loadings = (
            eigenvectors[:, retained]
            * np.sqrt(np.maximum(0.0, eigenvalues[retained]))[None, :]
        )
        deviations = (
            (B ** 0.5) * loadings @ orthogonal[:, :len(retained)].T
        )

        # Preserve each face's exact variance after low-rank compression.
        empirical = np.mean(deviations * deviations, axis=1)
        correction = np.sqrt(np.divide(
            variances, empirical,
            out=np.zeros_like(variances),
            where=empirical > 1e-24,
        ))
        deviations *= correction[:, None]

    maximum_mean = float(means.max())
    maximum_noise = float(np.max(np.abs(deviations)))
    mean_unit = maximum_mean / 65535.0 if maximum_mean > 0.0 else 1.0
    noise_unit = maximum_noise / 32767.0 if maximum_noise > 0.0 else 1.0

    packed = bytearray()
    for f, codes in enumerate(face_codes):
        entries = list(codes)
        entries.append(min(
            65535, max(0, int(float(means[f]) / mean_unit + 0.5))
        ))
        for value in deviations[f]:
            value = float(value)
            magnitude = int(abs(value) / noise_unit + 0.5)
            signed = magnitude if value >= 0.0 else -magnitude
            entries.append(max(1, min(65535, 32768 + signed)))
        for code in entries:
            packed.append(code & 255)
            packed.append(code >> 8)

    return (
        "faces", int(item), tuple(int(k) for k in facilities),
        float(price_unit), float(mean_unit), float(noise_unit), bytes(packed)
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
        _jv_add(record, (0,) * len(items))
        _jv_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _jv_add(record, tuple(k if k in row else 0 for row in rows))
            _jv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _jv_add(record, _jv_route(record, zero_prices))
        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    temperature = max(
        1e-8, 0.006 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = list(zero_prices)
    if horizon > 0 and stocks and records:
        for _ in range(10):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(16, int(1200000 / max(1, work))))
            prices = _jv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _jv_add(record, _jv_route(record, prices)):
                    added = True
            if not added:
                break

    # Forced-item configurations can expose patterns missed by ordinary
    # pricing. Incorporate them BEFORE the final shadow-price refinement.
    for record in records:
        best = _jv_route(record, prices)
        _jv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _jv_add(record, proposal)
                _jv_add(record, _jv_route(record, prices, fixed=(a, k)))

    if horizon > 0 and stocks and records:
        for _ in range(3):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(14, int(1400000 / max(1, work))))
            prices = _jv_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _jv_add(record, _jv_route(record, prices)):
                    added = True
            if not added:
                break

    by_item = {}
    for record in records:
        best = _jv_route(record, prices)
        _jv_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _jv_add(record, proposal)
                _jv_add(record, _jv_route(record, prices, fixed=(a, k)))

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
        })

    # Packed numeric payload is bounded independently of instance dimensions.
    # The remaining headroom covers identifiers, tuples, schema, and prose.
    B = 12
    available = 220000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    count = len(specifications)

    for rank, specification in enumerate(specifications):
        tier = min(2, (3 * rank) // max(1, count))
        initial_faces = (8, 4, 2)[tier]
        target_faces = (64, 48, 32)[tier]
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 260 + 10 * G + initial_faces * stride
        if base_cost <= available:
            specification["faces"] = initial_faces
            specification["target_faces"] = target_faces
            specification["stride"] = stride
            available -= base_cost
            selected.append(specification)

    growth_budget = 44 * len(selected)
    for specification in selected:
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

    # Bellman tables replace, rather than supplement, an item's envelope.
    # Their byte allowance is the same allowance reserved for that envelope.
    remaining_dp_work = 120000000
    H = max(0, horizon - 1)
    for specification in selected:
        specification["dp_caps"] = None
        if not 1 <= H <= 12000:
            continue
        G = len(specification["facilities"])
        rewards = specification["rewards"]
        rate = min(1.0, sum(p for p, values in rewards))
        mean = H * rate
        deviation = max(0.0, mean * (1.0 - rate)) ** 0.5
        demand_cap = max(1, int(mean + 8.0 * deviation + 17.0))
        stock_caps = tuple(
            min(int(stock), H, demand_cap)
            for stock in specification["inventory"]
        )
        states = 1
        for cap in stock_caps:
            states *= cap + 1
            if states > 384:
                break
        if states > 384:
            continue

        payload = specification["faces"] * specification["stride"]
        nodes = min(48, H + 1, payload // (2 * states))
        if nodes < min(12, H + 1):
            continue
        work = H * states * max(1, len(rewards)) * (G + 1)
        if work > min(12000000, remaining_dp_work):
            continue
        specification["dp_caps"] = stock_caps
        specification["dp_nodes"] = int(nodes)
        remaining_dp_work -= work

    models = tuple(
        _jv_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="online_joint_values",
        description=(
            "One continuation-value model for each selected item's joint "
            "real-facility inventory. Complete-order configuration prices "
            "calibrate future savings, with forced-item configurations included "
            "in the final price refinement. Small inventory networks use "
            "finite-horizon stochastic Bellman recursion, retaining the "
            "online choice of which future order to serve. Their time knots "
            "are selected by opportunity-cost interpolation error. Larger "
            "networks use stochastic dual envelopes with analytic categorical "
            "demand covariance and shared low-rank antithetic quadrature. "
            "Each item has exactly one representation, not competing signals. "
            "All calibration configurations charge item shipping costs and "
            "one box fee per facility actually used by that individual order, "
            "including fallback; those fees recur on every order."
        ),
        form=(
            "Data has exactly three keys: schema='online_joint_values_v2', "
            "noise_pairs=B (positive int), and items (tuple of tagged records, "
            "ordered by item index). No instance arrays are copied. Every "
            "record has seven fields and describes one item's joint future "
            "savings V_i(h,s), where h=max(0,T-t-1), counting all periods AFTER "
            "the current arrival, including periods without orders. Facilities "
            "is an ascending tuple of G real facility indices. Set V_i(0,s)=0. "
            "Use all listed facilities' CURRENT inventories jointly. "
            "\n"
            "BELLman layout: ('bellman', i, facilities, caps, times, "
            "value_unit, value_bytes). caps is a length-G tuple of positive "
            "integer inventory truncation bounds. times is a strictly "
            "increasing integer tuple beginning at 0 and ending at inst.T-1, "
            "with 2<=len(times)<=48. Let R=product_g(caps[g]+1). value_bytes "
            "contains len(times)*R little-endian unsigned uint16 words, "
            "row-major by time, with unit value_unit>0. Decode each word "
            "as value_unit*(blob[o]+256*blob[o+1]). Within a row the state "
            "index is sum_g x[g]*product_{a<g}(caps[a]+1), so facility "
            "coordinate 0 varies fastest. For evaluation use "
            "x[g]=min(caps[g],max(0,floor(s[g]))). At a stored time use its "
            "row; between adjacent times linearly interpolate their VALUES "
            "at this same state. Caps exceeding relevant demand were "
            "truncated only at a conservative binomial-tail bound. "
            "The tables solve the calibrated item-level online Bellman "
            "recursion at every integer period before knot selection; "
            "remaining approximation is reward calibration, rare-tail "
            "truncation, time interpolation, and quantization. "
            "\n"
            "FACES layout: ('faces', i, facilities, price_unit, mean_unit, "
            "noise_unit, face_bytes). All units are positive floats. "
            "The blob contains F consecutive faces, 2<=F<=64. Each face "
            "contains G+1+B little-endian unsigned uint16 words, hence "
            "2*(G+1+B) bytes. First G words times price_unit give "
            "nonnegative slopes pi[f,g]; the next word times mean_unit "
            "gives mu[f]; the last B words give "
            "z[f,a]=(word-32768)*noise_unit. For each face form 2*B raw "
            "intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). Let rbar be their mean. "
            "If rbar>0 multiply ALL intercepts of this face by "
            "h*mu[f]/rbar; otherwise use zeros. Call them A[f,m]. "
            "The scenario index and sign are SHARED across all faces "
            "of this item. Define V_i(h,s)=mean_m min_f("
            "sum_g pi[f,g]*s[g]+A[f,m]). Do not independently resample "
            "faces or replace the average of minima by a minimum of averages. "
            "\n"
            "DISPATCH CONSUMPTION: The opportunity cost for shipping item i "
            "from listed facility g is max(0,V_i(h,s)-V_i(h,s-e_g)). "
            "For Bellman records interpolate both states consistently. "
            "For faces records re-minimize over ALL faces after depletion; "
            "using only a currently active slope is not the finite difference. "
            "Facility 0, unlisted facilities, and unlisted items have zero "
            "modeled inventory opportunity cost. Exclude every real facility "
            "whose live stock is below one. Optimize the CURRENT complete "
            "order using actual inst.c plus these opportunity costs, and "
            "exactly one actual inst.b[k,j] for each facility shipping at "
            "least one item of THIS order, including fallback. Charge those "
            "box fees anew on every order. Do not add another horizon, "
            "coverage, scarcity, or safety-stock multiplier. The artifact "
            "is the primary continuation signal; its representation tag "
            "selects the prescribed evaluator, not an alternative policy."
        ),
        data={
            "schema": "online_joint_values_v2",
            "noise_pairs": B,
            "items": models,
        },
    )