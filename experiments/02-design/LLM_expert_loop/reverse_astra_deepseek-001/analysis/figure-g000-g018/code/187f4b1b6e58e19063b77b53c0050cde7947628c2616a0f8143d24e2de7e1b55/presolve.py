# PRESOLVE_PURPOSE: Build configuration-calibrated continuation values, pooling interchangeable facilities and prioritizing exact online Bellman models over stochastic fluid approximations.
# ARTIFACT_DATA_SCHEMA: {"schema": "pooled_online_values_v3", "noise_pairs": B, "items": tuple((item, groups, encoding, payload), ...)}. Groups partition represented real facilities. Encodings are sparse scalar marginal curves, joint Bellman values, or covariance-calibrated stochastic envelopes; each item has exactly one representation.

def _ov_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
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

    # Every used-set and box fee here belongs to this one order.
    if mask_work <= min(32000, partition_work):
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

    if partition_work <= 32000:
        size = 1 << m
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
                a = bit.bit_length() - 1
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
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = group_facility[group]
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
            min(_ov_cost(rows, fees, full), _ov_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_ov_cost(rows, fees, plan), plan) for plan in seeds)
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
                        value = _ov_cost(rows, fees, proposal)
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
            best_cost, best_plan = current_cost, current
    return best_plan


def _ov_fit(records, stocks, prices, temperature, sweeps):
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

    tolerance = max(1e-12, 0.0015 * temperature)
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
                for iteration in range(29):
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
                    if high - low <= max(1e-13, 0.0001 * temperature):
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


def _ov_model(specification, horizon, B):
    item = int(specification["item"])
    groups = tuple(tuple(int(k) for k in group) for group in specification["groups"])
    rewards = specification["rewards"]
    inventory = specification["inventory"]
    G = len(groups)
    probabilities = np.asarray([p for p, _ in rewards], dtype=float)
    vectors = np.asarray([v for _, v in rewards], dtype=float)
    caps = vectors.max(axis=0)
    largest = float(caps.max())
    rate = float(probabilities.sum())
    encoding = specification.get("encoding", "envelope")

    if encoding == "marginal":
        # Exact calendar-period scalar Bellman recursion, evolved directly
        # in marginal values. Sparse interpolation is only a storage step.
        knots = specification["knots"]
        cap = specification["cap"]
        node_budget = specification["nodes"]
        unit = largest / 65535.0
        order = np.argsort(vectors[:, 0])
        levels = vectors[order, 0]
        masses = probabilities[order]
        tail_p = np.concatenate((np.cumsum(masses[::-1])[::-1], [0.0]))
        tail_r = np.concatenate((
            np.cumsum((masses * levels)[::-1])[::-1], [0.0]
        ))
        margins = np.zeros(cap, dtype=float)
        wanted = set(knots)
        blob = bytearray()

        for h in range(knots[-1] + 1):
            if h:
                locations = np.searchsorted(levels, margins, side="right")
                gains = np.maximum(
                    0.0, tail_r[locations] - margins * tail_p[locations]
                )
                margins[1:] += gains[1:] - gains[:-1]
                margins[0] += gains[0]
                np.clip(margins, 0.0, largest, out=margins)

            if h not in wanted:
                continue
            if h == 0:
                pairs = np.asarray([[1, 0], [cap + 1, 0]], dtype="<u2")
                blob.extend((2, 0))
                blob.extend(pairs.tobytes())
                continue

            limit = min(cap, h)
            curve = np.concatenate((margins[:limit], [0.0]))
            chosen = {0, limit}
            pending = [(0, limit)]
            errors = {}
            while True:
                for left, right in pending:
                    if right - left <= 1:
                        continue
                    positions = np.arange(left + 1, right)
                    interpolated = (
                        curve[left]
                        + (curve[right] - curve[left])
                        * (positions - left) / (right - left)
                    )
                    deviations = np.abs(curve[positions] - interpolated)
                    at = int(np.argmax(deviations))
                    errors[(left, right)] = (
                        float(deviations[at]), int(positions[at])
                    )
                if not errors or len(chosen) >= node_budget:
                    break
                interval = max(errors, key=lambda key: errors[key][0])
                error, split = errors.pop(interval)
                if error <= 0.0006 * largest:
                    break
                chosen.add(split)
                left, right = interval
                pending = [(left, split), (split, right)]

            positions = sorted(chosen)
            pairs = np.empty((len(positions), 2), dtype="<u2")
            pairs[:, 0] = np.asarray(positions, dtype=int) + 1
            pairs[:, 1] = np.clip(
                np.rint(curve[positions] / unit), 0, 65535
            ).astype(np.uint16)
            count = len(positions)
            blob.extend((count & 255, count >> 8))
            blob.extend(pairs.tobytes())

        return item, groups, "marginal", (tuple(knots), float(unit), bytes(blob))

    if encoding == "bellman":
        shape = specification["shape"]
        knots = specification["knots"]
        H = knots[-1]
        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width

        bound = min(
            sum(width - 1 for width in shape) * largest,
            H * float((probabilities * vectors.max(axis=1)).sum()),
        )
        unit = max(bound, 1e-20) / 16777215.0
        previous = np.zeros(N, dtype=float)
        index = np.arange(N)
        predecessors = []
        for g in range(G):
            available = (index // strides[g]) % shape[g] > 0
            predecessors.append((available, np.maximum(0, index - strides[g])))

        chunks = [bytes(3 * N)]
        wanted = set(knots[1:])
        event_batch = max(1, min(len(rewards), 180000 // max(1, G * N)))
        for h in range(1, H + 1):
            losses = np.empty((G, N), dtype=float)
            for g, (available, predecessor) in enumerate(predecessors):
                losses[g] = np.where(
                    available,
                    np.maximum(0.0, previous - previous[predecessor]),
                    float("inf"),
                )
            gain = np.zeros(N, dtype=float)
            for start in range(0, len(rewards), event_batch):
                stop = min(len(rewards), start + event_batch)
                best = np.maximum(
                    0.0,
                    (
                        vectors[start:stop, :, None]
                        - losses[None, :, :]
                    ).max(axis=1),
                )
                gain += (probabilities[start:stop, None] * best).sum(axis=0)
            previous += gain
            if h in wanted:
                codes = np.clip(
                    np.rint(previous / unit), 0, 16777215
                ).astype(np.uint32)
                packed = np.empty((N, 3), dtype=np.uint8)
                packed[:, 0] = codes & 255
                packed[:, 1] = (codes >> 8) & 255
                packed[:, 2] = codes >> 16
                chunks.append(packed.tobytes())

        return (
            item, groups, "bellman",
            (tuple(shape), tuple(knots), float(unit), b"".join(chunks)),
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

    raw_faces = [[0.0] * G, caps.tolist()]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-10, 0.001 * largest)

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
        corner_count = min(6, max(0, (face_budget - 8) // 8))
        corners = sorted(
            rewards, key=lambda entry: entry[0] * max(entry[1]), reverse=True
        )
        raw_faces.extend(list(vector) for _, vector in corners[:corner_count])
        initial_rates = [
            min(2.0 * rate, stock / max(1, horizon))
            for stock in inventory
        ]
        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        current = [0.0] * G
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(5, min(18, int(26000 / max(1, work))))
        loads = (0.16, 0.35, 0.58, 0.78, 0.94, 1.08, 1.32, 1.80)

        for f in range(max(0, face_budget - len(raw_faces))):
            if f == 0:
                capacities = list(initial_rates)
            elif f <= G:
                capacities = list(initial_rates)
                capacities[f - 1] = 0.0
            elif f <= 2 * G:
                capacities = [0.0] * G
                g = f - G - 1
                capacities[g] = rate * (0.25 + 0.70 * (g + 1) / G)
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.78 * shares[g] + 0.22 / G) * (0.08 + 3.2 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0
            if f % 4 == 0:
                current = [0.0] * G
            current = _ov_fit(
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

    prices = np.asarray(face_codes, dtype=float) * price_unit
    surplus = np.maximum(
        0.0, (vectors[:, None, :] - prices[None, :, :]).max(axis=2)
    )
    means = (probabilities[:, None] * surplus).sum(axis=0)

    # Exact per-period covariance includes the no-arrival outcome.
    # Principal directions replace independently noisy face projections.
    covariance = (
        (surplus.T * probabilities).dot(surplus)
        - means[:, None] * means[None, :]
    )
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    rank = min(B, len(face_codes))
    order = np.argsort(eigenvalues)[::-1][:rank]
    basis = (
        eigenvectors[:, order]
        * np.sqrt(np.maximum(0.0, eigenvalues[order]))[None, :]
    )
    generator = np.random.default_rng(seed)
    orthogonal, unused = np.linalg.qr(generator.standard_normal((B, B)))
    deviations = basis.dot((B ** 0.5) * orthogonal[:, :rank].T)
    target_variance = np.maximum(0.0, np.diag(covariance))
    empirical_variance = (deviations * deviations).mean(axis=1)
    correction = np.zeros(len(face_codes), dtype=float)
    np.divide(
        target_variance, empirical_variance,
        out=correction, where=empirical_variance > 1e-25,
    )
    deviations *= np.sqrt(correction)[:, None]

    max_mean = float(means.max())
    max_noise = float(np.abs(deviations).max())
    mean_unit = max_mean / 65535.0 if max_mean > 0.0 else 1.0
    noise_unit = max_noise / 32767.0 if max_noise > 0.0 else 1.0
    words = np.empty((len(face_codes), G + 1 + B), dtype="<u2")
    words[:, :G] = np.asarray(face_codes, dtype=np.uint16)
    words[:, G] = np.clip(np.rint(means / mean_unit), 0, 65535).astype(np.uint16)
    words[:, G + 1:] = np.clip(
        32768 + np.rint(deviations / noise_unit), 1, 65535
    ).astype(np.uint16)

    return (
        item, groups, "envelope",
        (float(price_unit), float(mean_unit), float(noise_unit), words.tobytes()),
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
        _ov_add(record, (0,) * len(items))
        _ov_add(record, tuple(min(row, key=lambda k: row[k][0]) for row in rows))
        for k in sorted(facilities - {0}):
            _ov_add(record, tuple(k if k in row else 0 for row in rows))
            _ov_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0 for row in rows
            ))
        _ov_add(record, _ov_route(record, zero_prices))

        fallback = record["patterns"][0][0]
        cheapest = min(cost for cost, _ in record["patterns"])
        weighted_savings += probability * max(0.0, fallback - cheapest)
        expected_items += probability * len(items)
        records.append(record)

    scale = weighted_savings / max(expected_items, 1e-12)
    final_temperature = max(1e-9, 0.0015 * scale)
    prices = list(zero_prices)

    if horizon > 0 and stocks and records:
        for iteration in range(9):
            temperature = final_temperature * (4.0 if iteration < 2 else 1.0)
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(18, int(1500000 / max(1, work))))
            prices = _ov_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                added = _ov_add(record, _ov_route(record, prices)) or added
            if not added and iteration >= 3:
                break

    # Conditional columns expose box consolidation and fallback-box effects
    # to the capacity-price fit, rather than adding these effects afterward.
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
        for refinement in range(2):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(22, int(2000000 / max(1, work))))
            prices = _ov_fit(records, stocks, prices, final_temperature, sweeps)
            if refinement == 0:
                for record in records:
                    _ov_add(record, _ov_route(record, prices))
                    for a, row in enumerate(record["rows"]):
                        for k in sorted(row):
                            _ov_add(record, _ov_route(record, prices, fixed=(a, k)))

    by_item = {}
    for record in records:
        _ov_add(record, _ov_route(record, prices))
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

        largest = max(
            values.get(k, 0.0) for _, values in entries for k in facilities
        )
        equivalence_unit = max(1e-12, 1e-8 * largest)
        equivalent = {}
        for k in facilities:
            signature = tuple(
                int(values.get(k, 0.0) / equivalence_unit + 0.5)
                for _, values in entries
            )
            equivalent.setdefault(signature, []).append(k)
        groups = sorted(
            (tuple(members) for members in equivalent.values()),
            key=lambda members: members[0],
        )
        inventory = [
            sum(int(float(inst.S[k, i])) for k in group)
            for group in groups
        ]

        # Pool only numerically equivalent reward profiles. This removes
        # artificial state dimensions without pooling geographic substitutes.
        merged = {}
        for probability, values in entries:
            vector = tuple(
                sum(
                    int(float(inst.S[k, i])) * values.get(k, 0.0)
                    for k in group
                ) / inventory[g]
                for g, group in enumerate(groups)
            )
            if max(vector) > 0.0:
                merged[vector] = merged.get(vector, 0.0) + probability
        rewards = [
            (probability, vector)
            for vector, probability in sorted(merged.items())
        ]
        rate = sum(probability for probability, _ in rewards)
        expected_reward = sum(p * max(vector) for p, vector in rewards)
        impact = expected_reward * min(
            max(1, horizon), sum(inventory) / max(rate, 1e-30)
        )
        mean_count = H * rate
        variance = H * rate * max(0.0, 1.0 - rate)
        tail_cap = min(
            H, max(1, int(mean_count + 8.0 * variance ** 0.5 + 24.0) + 1)
        )
        specifications.append({
            "item": i,
            "groups": groups,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
            "tail_cap": tail_cap,
        })

    scalar_knots = [0]
    joint_knots = [0]
    for knots, growth in ((scalar_knots, 1.12), (joint_knots, 1.16)):
        for h in range(1, min(H, 8) + 1):
            knots.append(h)
        while knots[-1] < H:
            knots.append(min(H, max(knots[-1] + 1, int(knots[-1] * growth + 0.5))))

    # Reserve more than actual pickle overhead; raw arrays are packed bytes.
    B = 16
    available = 220000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        G = len(specification["groups"])
        members = sum(len(group) for group in specification["groups"])
        stride = 2 * (G + 1 + B)
        base_cost = 280 + 18 * members + 16 * G + 4 * stride
        if base_cost <= available:
            specification["faces"] = 4
            specification["stride"] = stride
            specification["reserved"] = base_cost
            available -= base_cost
            selected.append(specification)

    candidates = []
    if H > 0:
        for specification in selected:
            G = len(specification["groups"])
            members = sum(len(group) for group in specification["groups"])
            event_count = len(specification["rewards"])

            if G == 1:
                cap = min(
                    specification["inventory"][0],
                    specification["tail_cap"],
                )
                work = H * (cap + event_count)
                nodes = min(12, cap + 1)
                cost = (
                    360 + 18 * members
                    + 12 * len(scalar_knots)
                    + len(scalar_knots) * (2 + 4 * nodes)
                )
                if cap > 8192 or H > 25000 or work > 45000000:
                    continue
                detail = ("marginal", cap, tuple(scalar_knots), nodes)
            else:
                shape = tuple(
                    min(int(stock), specification["tail_cap"]) + 1
                    for stock in specification["inventory"]
                )
                state_count = 1
                for width in shape:
                    state_count *= width
                    if state_count > 2048:
                        break
                if state_count > 2048:
                    continue
                work = H * state_count * (1 + G * event_count)
                cost = (
                    360 + 18 * members + 24 * G + 12 * len(joint_knots)
                    + 3 * state_count * len(joint_knots)
                )
                if cost > 48000 or work > 65000000:
                    continue
                detail = ("bellman", shape, tuple(joint_knots), 0)

            increment = max(0, cost - specification["reserved"])
            priority = (
                max(specification["impact"], 1e-20)
                / ((increment + 350.0) ** 0.66 * (work + 3000.0) ** 0.12)
            )
            candidates.append((
                -priority, specification["item"],
                specification, detail, increment, work,
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    online_bytes = int(0.72 * available)
    online_work = 320000000
    for _, _, specification, detail, increment, work in candidates:
        if increment > min(available, online_bytes) or work > online_work:
            continue
        available -= increment
        online_bytes -= increment
        online_work -= work
        encoding, state_description, knots, nodes = detail
        specification["encoding"] = encoding
        specification["knots"] = knots
        if encoding == "marginal":
            specification["cap"] = state_description
            specification["nodes"] = nodes
        else:
            specification["shape"] = state_description

    # Spend remaining bytes on whichever representation most benefits.
    while True:
        best = None
        best_priority = -1.0
        best_cost = 0
        for specification in selected:
            encoding = specification.get("encoding", "envelope")
            if encoding == "bellman":
                continue
            if encoding == "marginal":
                if specification["nodes"] >= min(36, specification["cap"] + 1):
                    continue
                cost = 4 * len(specification["knots"])
                resolution = specification["nodes"]
                benefit = 1.4
            else:
                if specification["faces"] >= 64:
                    continue
                cost = specification["stride"]
                resolution = specification["faces"]
                benefit = 1.0
            if cost > available:
                continue
            priority = (
                benefit * max(specification["impact"], 1e-20) ** 0.65
                / ((resolution + 2.0) ** 1.7 * cost)
            )
            if priority > best_priority:
                best = specification
                best_priority = priority
                best_cost = cost
        if best is None:
            break
        if best.get("encoding") == "marginal":
            best["nodes"] += 1
        else:
            best["faces"] += 1
        available -= best_cost

    models = tuple(
        _ov_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="pooled_online_values",
        description=(
            "Inventory continuation values calibrated from complete-order "
            "configuration costs and capacity prices. Calibration charges every "
            "item and every actually used box, including fallback, per order. "
            "Numerically interchangeable facilities are pooled before building "
            "the value model. Scalar pools use exact online calendar-period "
            "Bellman marginal recursions with adaptive stock-curve compression; "
            "tractable multi-pool systems use joint online Bellman tables. "
            "Other items use stochastic joint-inventory envelopes whose "
            "scenario correlations are calibrated from the exact per-period "
            "surplus covariance. Each item has one continuation model only."
        ),
        form=(
            "Three data keys: schema='pooled_online_values_v3'; noise_pairs=B "
            "(positive int); items=tuple of (item,groups,encoding,payload). "
            "Each item appears at most once. groups is a tuple of G nonempty "
            "tuples of real facility indices. Groups are disjoint; members "
            "are ascending, and groups are ordered by their first member. "
            "For group g use s[g]=sum(int(max(0,S[k,item])) for k in groups[g]). "
            "Use all groups, including those with zero stock. "
            "A shipment from any member of group g consumes one unit of s[g]. "
            "Facility feasibility must still be checked against its OWN live S. "
            "All models represent future savings; for the present arrival use "
            "h=max(0,T-t-1) CALENDAR periods, including future empty periods. "
            "The opportunity cost at h=0 is exactly zero. "
            "TIME INTERPOLATION: clamp to the stored time range and linearly "
            "interpolate between adjacent calendar knots. "
            "ENCODING 'marginal': G=1; payload=(calendar_knots,price_unit,blob). "
            "Blob has one variable-length row per knot, in order. Each row "
            "starts with a little-endian uint16 count n, followed by n pairs "
            "of little-endian uint16 words (stock_node,price_code). Thus the "
            "row occupies 2+4*n bytes. Stock nodes are strictly increasing "
            "positive integers; prices equal price_code*price_unit. "
            "At positive pooled stock s, linearly interpolate price across "
            "the stock nodes. Beyond the last node the price is zero. "
            "The last node always has price zero. Interpolate the resulting "
            "prices in calendar time. This is DIRECTLY the continuation "
            "difference V(h,s)-V(h,s-1), not a total value and not a slope "
            "requiring another finite difference. Every facility in the "
            "single group has this same opportunity cost. Tables are exact "
            "online marginal recursions before curve compression; omitted "
            "extreme stock tails have negligible binomial arrival mass. "
            "ENCODING 'bellman': payload=(shape,calendar_knots,value_unit,blob). "
            "shape has G positive dimensions. N=product(shape), stride[0]=1, "
            "stride[g]=product(shape[:g]). A stock state's index is "
            "sum(min(shape[g]-1,max(0,int(s[g])))*stride[g]). At time row r "
            "its value is value_unit times the unsigned little-endian uint24 "
            "at offset 3*(r*N+index): word=blob[o]+256*blob[o+1]+65536*blob[o+2]. "
            "Blob length is 3*N*len(calendar_knots). Interpolate total values "
            "in time. The opportunity cost for group g is "
            "max(0,V(h,s)-V(h,s-e_g)). Decrement ACTUAL pooled stock before "
            "clamping either state to shape. "
            "ENCODING 'envelope': payload=(price_unit,mean_unit,noise_unit,blob). "
            "Each face is G+1+B little-endian uint16 words, so "
            "F=len(blob)//(2*(G+1+B)), with 2<=F<=64. First G words times "
            "price_unit give pi[f,g]; the next times mean_unit gives mu[f]; "
            "the last B give z[f,a]=(word-32768)*noise_unit. For each face "
            "form 2*B intercepts max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]). Rescale all intercepts of that "
            "face so their mean is h*mu[f]; if their mean is zero use zeros. "
            "Call these A[f,m]. Preserve the same scenario indices across "
            "ALL faces. V(h,s)=mean_m min_f(pi[f].s+A[f,m]). The opportunity "
            "cost is max(0,V(h,s)-V(h,s-e_g)), re-minimizing over ALL faces "
            "after depletion with identical scenarios. Do not substitute "
            "the active-face slope for this finite difference. "
            "COMMON DECISION RULE: unrepresented items/facilities and facility "
            "0 have zero modeled continuation cost. Minimize the current "
            "complete order's sum of inst.c[k,item,j] plus these opportunity "
            "costs, plus inst.b[k,j] ONCE for each facility actually used "
            "by THIS order, including facility 0. Charge boxes anew on every "
            "order. Never use a real facility with its own live stock below "
            "one. No additional scarcity, coverage, or horizon multipliers "
            "are part of the model. The artifact is immutable and contains "
            "no runtime history or raw instance arrays."
        ),
        data={
            "schema": "pooled_online_values_v3",
            "noise_pairs": B,
            "items": models,
        },
    )