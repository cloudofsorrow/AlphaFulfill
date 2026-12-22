# PRESOLVE_PURPOSE: Calibrate inventory continuation values using complete-order costs, then replace hindsight-based inventory envelopes with nonanticipative Bellman relaxations that retain pooled inventory exhaustion and facility substitution.
# ARTIFACT_DATA_SCHEMA: {"schema": "online_inventory_values_v3", "items": tuple((item_id, facilities, encoding, payload), ...)}. Each item has exactly one continuation-value model. Encoding "joint_bellman" uses (shape, calendar_knots, value_unit, uint24_blob). Encodings "pool_online" and "pool_fluid" use (calendar_knots, price_unit, intercept_unit, face_count, lines_per_face, packed_blob). Full byte layout and consumption rules are in Artifact.form.


def _cv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _cv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    value = sum(record["fees"][k] for k in set(plan))
    resources = []
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        value += variable
        if resource >= 0:
            resources.append(resource)
    record["seen"].add(plan)
    record["plans"].append(plan)
    record["patterns"].append((value, tuple(resources)))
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

    # A mask records boxes used by THIS order, never historical usage.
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
                if not subset:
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
                plan[bit.bit_length() - 1] = k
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
    # Entropy-smoothed dual of a complete-order configuration master.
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
        if largest_change <= max(1e-12, 0.002 * temperature):
            break
    return prices


def _cv_model(specification, horizon):
    item = int(specification["item"])
    facilities = tuple(int(k) for k in specification["facilities"])
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    knots = specification["knots"]
    H = max(0, horizon - 1)
    G = len(facilities)
    probabilities = np.asarray([p for p, _ in rewards], dtype=float)
    reward_matrix = np.asarray([v for _, v in rewards], dtype=float)
    caps = reward_matrix.max(axis=0)
    largest = float(caps.max())
    rate = float(probabilities.sum())

    if specification.get("joint", False):
        shape = specification["shape"]
        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width
        mean_reward = float(probabilities.dot(reward_matrix.max(axis=1)))
        bound = min(sum(w - 1 for w in shape) * largest, H * mean_reward)
        unit = max(bound, 1e-20) / 16777215.0
        packed = bytearray(3 * N * len(knots))
        time_rows = {h: r for r, h in enumerate(knots)}
        previous = np.zeros(N, dtype=float)
        indices = np.arange(N, dtype=np.int64)
        available = [
            indices[(indices // strides[g]) % shape[g] > 0]
            for g in range(G)
        ]

        for h in range(1, H + 1):
            gain = np.zeros(N, dtype=float)
            for probability, vector in rewards:
                best = np.zeros(N, dtype=float)
                for g in range(G):
                    active = available[g]
                    if len(active):
                        candidate = (
                            vector[g]
                            + previous[active - strides[g]]
                            - previous[active]
                        )
                        best[active] = np.maximum(best[active], candidate)
                gain += probability * best
            previous = previous + gain

            if h in time_rows:
                offset = 3 * N * time_rows[h]
                codes = np.clip(
                    np.rint(previous / unit), 0, 16777215
                ).astype(np.uint32)
                packed[offset:offset + 3 * N:3] = (
                    codes & 255
                ).astype("u1").tobytes()
                packed[offset + 1:offset + 3 * N:3] = (
                    (codes >> 8) & 255
                ).astype("u1").tobytes()
                packed[offset + 2:offset + 3 * N:3] = (
                    codes >> 16
                ).astype("u1").tobytes()

        return (
            item, facilities, "joint_bellman",
            (tuple(shape), tuple(knots), float(unit), bytes(packed)),
        )

    # Relax facility constraints, but KEEP the total number of units.
    # For each nonnegative price vector pi:
    #
    #   V(h,s) <= pi.s + W_pi(h, sum(s))
    #
    # W_pi is an ONLINE, single-resource stopping problem with rewards
    # max(0, max_g(reward[d,g] - pi[g])). This does not reveal future orders.
    face_budget = specification["faces"]
    L = specification["lines"]
    price_unit = largest / 65535.0
    raw_faces = [[0.0] * G]
    raw_faces.append(caps.tolist())
    initial_rates = [
        min(2.0 * rate, stock / max(1, horizon))
        for stock in inventory
    ]
    probes = [list(initial_rates)]
    probe_weights = [4.0]

    if G > 1:
        ranked_facilities = sorted(
            range(G),
            key=lambda g: (
                inventory[g] * float(probabilities.dot(reward_matrix[:, g]))
            ),
            reverse=True,
        )
        for g in ranked_facilities:
            face = caps.tolist()
            face[g] = 0.0
            raw_faces.append(face)
            capacities = list(initial_rates)
            capacities[g] = 0.0
            probes.append(capacities)
            probe_weights.append(1.0)

        local_records = []
        for probability, vector in rewards:
            patterns = [(0.0, ())]
            patterns.extend(
                (-value, (g,))
                for g, value in enumerate(vector) if value > 0.0
            )
            local_records.append({"mass": probability, "patterns": patterns})

        total_stock = sum(inventory)
        shares = [stock / max(total_stock, 1e-30) for stock in inventory]
        seed = (
            104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
        ) & 0xFFFFFFFF
        work = sum(len(record["patterns"]) for record in local_records)
        sweeps = max(3, min(10, int(18000 / max(1, work))))
        temperature = max(1e-9, 0.001 * largest)
        current = [0.0] * G
        loads = (0.16, 0.35, 0.58, 0.78, 0.95, 1.12, 1.45, 1.90)

        for f in range(min(48, max(8, 2 * face_budget))):
            if f == 0:
                capacities = list(initial_rates)
            elif f == 1:
                capacities = [0.65 * x for x in initial_rates]
            elif f == 2:
                capacities = [1.50 * x for x in initial_rates]
            else:
                weights = []
                for g in range(G):
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    u = (seed + 0.5) / 4294967296.0
                    weights.append(
                        (0.75 * shares[g] + 0.25 / G) * (0.10 + 3.0 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 3) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 4 == 0:
                    capacities[f % G] = 0.0

            probes.append(capacities)
            probe_weights.append(1.5 if f < 3 else 1.0)
            if f % 4 == 0:
                current = [0.0] * G
            current = _cv_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(float(caps[g]), current[g]))
                for g in range(G)
            ]
            raw_faces.append(list(current))

    # A common price shift is redundant when total capacity is retained.
    # Removing it tightens the pooled relaxation and avoids duplicate faces.
    face_codes = []
    seen = set()
    for face in raw_faces:
        shift = min(face)
        codes = tuple(
            min(65535, max(0, int((value - shift) / price_unit + 0.5)))
            for value in face
        )
        if codes not in seen:
            seen.add(codes)
            face_codes.append(codes)

    if len(face_codes) > face_budget:
        candidate_prices = np.asarray(face_codes, dtype=float) * price_unit
        capacities = np.asarray(probes, dtype=float)
        total_capacities = capacities.sum(axis=1)
        scores = np.empty((len(face_codes), len(probes)), dtype=float)
        for f in range(len(face_codes)):
            values = np.maximum(
                0.0, (reward_matrix - candidate_prices[f]).max(axis=1)
            )
            order = np.argsort(-values)
            cumulative_p = np.concatenate((
                np.zeros(1), np.cumsum(probabilities[order])
            ))
            cumulative_v = np.concatenate((
                np.zeros(1), np.cumsum(probabilities[order] * values[order])
            ))
            pooled_fluid = np.interp(
                total_capacities, cumulative_p, cumulative_v
            )
            scores[f] = capacities.dot(candidate_prices[f]) + pooled_fluid

        chosen = [0]
        if face_budget > 1 and len(face_codes) > 1:
            chosen.append(1)
        best = scores[chosen].min(axis=0)
        weights = np.asarray(probe_weights, dtype=float)

        while len(chosen) < face_budget:
            gains = np.maximum(0.0, best[None, :] - scores).dot(weights)
            gains[chosen] = -1.0
            winner = int(np.argmax(gains))
            if gains[winner] <= 1e-12:
                distances = np.full(len(face_codes), float("inf"))
                for f in chosen:
                    distances = np.minimum(
                        distances,
                        ((candidate_prices - candidate_prices[f]) ** 2).sum(axis=1),
                    )
                distances[chosen] = -1.0
                winner = int(np.argmax(distances))
            chosen.append(winner)
            best = np.minimum(best, scores[winner])
        face_codes = [face_codes[f] for f in chosen]

    F = len(face_codes)
    prices = np.asarray(face_codes, dtype=float) * price_unit
    scalar_rewards = np.maximum(
        0.0,
        (reward_matrix[None, :, :] - prices[:, None, :]).max(axis=2),
    )
    means = scalar_rewards.dot(probabilities)
    intercept_unit = max(1e-20, H * float(means.max())) / 16777215.0
    header_size = 2 * F * G
    row_size = 5 * F * L
    packed = bytearray(header_size + row_size * (len(knots) - 1))
    packed[:header_size] = np.asarray(face_codes, dtype="<u2").tobytes()
    time_rows = {h: r - 1 for r, h in enumerate(knots) if r > 0}
    N = min(H, sum(int(stock) for stock in inventory))
    online = bool(specification.get("online", False))
    calendar = range(1, H + 1) if online else knots[1:]

    for f in range(F):
        values = scalar_rewards[f]
        order = np.argsort(values)
        ascending = values[order]
        event_p = probabilities[order]
        prefix_p = np.concatenate((np.zeros(1), np.cumsum(event_p)))
        prefix_v = np.concatenate((
            np.zeros(1), np.cumsum(event_p * ascending)
        ))
        total_p = float(prefix_p[-1])
        mean = float(prefix_v[-1])

        if online:
            previous = np.zeros(N + 1, dtype=float)
            stock_grid = np.arange(N + 1, dtype=float)
        else:
            stock_grid = np.linspace(0.0, float(N), min(129, N + 1))
            descending_order = order[::-1]
            descending = values[descending_order]
            descending_p = probabilities[descending_order]
            cumulative_p = np.concatenate((
                np.zeros(1), np.cumsum(descending_p)
            ))
            cumulative_v = np.concatenate((
                np.zeros(1), np.cumsum(descending_p * descending)
            ))

        for h in calendar:
            if online:
                limit = min(N, h)
                thresholds = np.maximum(
                    0.0, previous[1:limit + 1] - previous[:limit]
                )
                indices = np.searchsorted(ascending, thresholds, side="right")
                gains = (
                    mean - prefix_v[indices]
                    - thresholds * (total_p - prefix_p[indices])
                )
                following = previous.copy()
                following[1:limit + 1] += np.maximum(0.0, gains)
                if limit < N:
                    following[limit + 1:] = h * mean
                previous = following
                if h not in time_rows:
                    continue
                curve = previous
                slopes = np.zeros(N + 1, dtype=float)
                if N:
                    differences = np.maximum(0.0, previous[1:] - previous[:-1])
                    differences = np.minimum.accumulate(differences)
                    slopes[0] = differences[0]
                    if N > 1:
                        slopes[1:N] = 0.5 * (
                            differences[:-1] + differences[1:]
                        )
            else:
                scaled_stock = stock_grid / h
                curve = h * np.interp(
                    scaled_stock, cumulative_p, cumulative_v
                )
                positions = np.searchsorted(
                    cumulative_p, scaled_stock, side="right"
                ) - 1
                slopes = np.zeros(len(stock_grid), dtype=float)
                active = positions < len(descending)
                slopes[active] = descending[positions[active]]

            # Concave supporting lines preserve accurate finite differences
            # without storing a dense stock-by-time table for every face.
            intercepts = np.maximum(0.0, curve - slopes * stock_grid)
            selected = [0]
            if len(stock_grid) > 1:
                selected.append(len(stock_grid) - 1)
            upper = np.full(len(stock_grid), float("inf"))
            for a in selected:
                upper = np.minimum(
                    upper, intercepts[a] + slopes[a] * stock_grid
                )

            while len(selected) < L:
                errors = upper - curve
                errors[selected] = -1.0
                a = int(np.argmax(errors))
                if errors[a] <= max(1e-12, 1e-10 * largest):
                    break
                selected.append(a)
                upper = np.minimum(
                    upper, intercepts[a] + slopes[a] * stock_grid
                )
            while len(selected) < L:
                selected.append(selected[-1])

            offset = (
                header_size + time_rows[h] * row_size + 5 * f * L
            )
            for a in selected[:L]:
                slope_code = min(
                    65535, max(0, int(np.ceil(slopes[a] / price_unit)))
                )
                intercept_code = min(
                    16777215,
                    max(0, int(np.ceil(intercepts[a] / intercept_unit))),
                )
                packed[offset:offset + 5] = bytes((
                    slope_code & 255,
                    slope_code >> 8,
                    intercept_code & 255,
                    (intercept_code >> 8) & 255,
                    intercept_code >> 16,
                ))
                offset += 5

    return (
        item,
        facilities,
        "pool_online" if online else "pool_fluid",
        (
            tuple(knots),
            float(price_unit),
            float(intercept_unit),
            int(F),
            int(L),
            bytes(packed),
        ),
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
                resource_index[(k, i)] = len(stocks)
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
                    row[k] = (
                        float(inst.c[k, i, j]),
                        resource_index.get((k, i), -1),
                    )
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

    scale = weighted_savings / max(expected_items, 1e-12)
    temperature = max(1e-8, 0.0025 * scale)
    prices = list(zero_prices)

    if horizon > 0 and stocks and records:
        for iteration in range(8):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(16, int(1200000 / max(1, work))))
            prices = _cv_fit(
                records, stocks, prices,
                temperature * (3.0 if iteration < 2 else 1.0),
                sweeps,
            )
            added = False
            for record in records:
                added = _cv_add(record, _cv_route(record, prices)) or added
            if not added and iteration >= 3:
                break

    # Conditional columns must participate in the master before extracting
    # item rewards; otherwise the calibration can use a weaker feasible set.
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
        for refinement in range(3):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(4, min(20, int(1800000 / max(1, work))))
            prices = _cv_fit(records, stocks, prices, temperature, sweeps)
            if refinement < 2:
                for record in records:
                    _cv_add(record, _cv_route(record, prices))
                    if refinement == 0:
                        for a, row in enumerate(record["rows"]):
                            for k in sorted(row):
                                _cv_add(
                                    record,
                                    _cv_route(record, prices, fixed=(a, k)),
                                )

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

    knots = [0]
    for h in range(1, min(H, 8) + 1):
        knots.append(h)
    while knots[-1] < H:
        knots.append(
            min(H, max(knots[-1] + 1, int(knots[-1] * 1.22 + 0.5)))
        )
    knots = tuple(knots)
    time_rows = len(knots) - 1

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
        rate = sum(p for p, _ in rewards)
        mean_reward = sum(p * max(vector) for p, vector in rewards)
        impact = mean_reward * min(
            max(1, horizon), sum(inventory) / max(rate, 1e-30)
        )
        G = len(facilities)
        faces = 1 if G == 1 else min(4, G + 1)
        lines = 4
        reserved = (
            280 + 20 * G + 12 * len(knots)
            + 2 * faces * G + 5 * time_rows * faces * lines
        )
        specifications.append({
            "item": int(i),
            "facilities": facilities,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
            "knots": knots,
            "faces": faces,
            "lines": lines,
            "reserved": reserved,
        })

    # Leave substantial headroom for the Artifact, documentation, and pickle
    # framing. No raw costs, inventories, or arrival arrays are serialized.
    available = 222000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    for specification in specifications:
        if specification["reserved"] <= available:
            available -= specification["reserved"]
            selected.append(specification)

    candidates = []
    if H > 0:
        for specification in selected:
            G = len(specification["facilities"])
            shape = []
            N = 1
            for stock in specification["inventory"]:
                width = min(H, int(stock)) + 1
                shape.append(width)
                N *= width
                if N > 384:
                    break
            if len(shape) != G or N > 384:
                continue
            cost = (
                320 + 24 * G + 12 * len(knots)
                + 3 * N * len(knots)
            )
            work = (
                H * N * max(1, G * len(specification["rewards"]))
            )
            if cost > 18000 or work > 3500000:
                continue
            increment = max(0, cost - specification["reserved"])
            priority = (
                max(specification["impact"], 1e-20)
                / ((increment + 400.0) ** 0.65 * (work + 1000.0) ** 0.20)
            )
            candidates.append((
                -priority, specification["item"], specification,
                tuple(shape), increment, work,
            ))

    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    joint_bytes = int(0.32 * available)
    joint_work = 18000000
    for _, _, specification, shape, increment, work in candidates:
        if increment <= min(available, joint_bytes) and work <= joint_work:
            specification["joint"] = True
            specification["shape"] = shape
            available -= increment
            joint_bytes -= increment
            joint_work -= work

    pooled = [entry for entry in selected if not entry.get("joint", False)]

    # Spend refinement bytes on both capacity-curve precision and
    # facility-substitution coverage, with diminishing returns.
    while time_rows > 0:
        options = []
        for specification in pooled:
            G = len(specification["facilities"])
            F = specification["faces"]
            L = specification["lines"]
            importance = max(specification["impact"], 1e-20) ** 0.65

            if L < 16:
                cost = 5 * time_rows * F
                if cost <= available:
                    utility = (
                        1.35 * importance
                        / ((L + 1.0) ** 1.8 * cost)
                    )
                    options.append((utility, -specification["item"], "line", cost, specification))

            maximum_faces = 1 if G == 1 else min(24, 3 * G + 6)
            if F < maximum_faces:
                cost = 2 * G + 5 * time_rows * L
                if cost <= available:
                    utility = (
                        importance * min(2.0, G ** 0.35)
                        / ((F + 1.0) ** 1.65 * cost)
                    )
                    options.append((utility, -specification["item"], "face", cost, specification))

        if not options:
            break
        _, _, kind, cost, specification = max(
            options, key=lambda entry: (entry[0], entry[1], entry[2])
        )
        specification["lines" if kind == "line" else "faces"] += 1
        available -= cost

    # Exact calendar-period scalar Bellman recursions are vectorized.
    # Only unusually expensive, lower-priority systems retain the explicitly
    # marked deterministic pooled relaxation; no hindsight scenarios are used.
    online_candidates = []
    for specification in pooled:
        N = min(H, sum(int(x) for x in specification["inventory"]))
        F = specification["faces"]
        work = F * H * max(1, N)
        calls = F * H
        priority = (
            max(specification["impact"], 1e-20)
            / ((work + 10000.0) ** 0.45 * (calls + 100.0) ** 0.15)
        )
        online_candidates.append((
            -priority, specification["item"], specification, work, calls
        ))

    online_candidates.sort(key=lambda entry: (entry[0], entry[1]))
    scalar_work = 180000000
    scalar_calls = 260000
    for _, _, specification, work, calls in online_candidates:
        if work <= scalar_work and calls <= scalar_calls:
            specification["online"] = True
            scalar_work -= work
            scalar_calls -= calls
        else:
            specification["online"] = False

    models = tuple(
        _cv_model(specification, horizon)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="online_inventory_values",
        description=(
            "One joint-facility inventory continuation-value model per represented "
            "item. Rewards are calibrated from complete-order configurations using "
            "the true variable costs and per-order box fees, including fallback. "
            "Small systems use joint online Bellman recursion. Larger systems use "
            "a minimum of pooled-capacity Lagrangian Bellman relaxations: facility "
            "constraints are priced, but total inventory exhaustion and online "
            "accept/reject decisions remain explicit. These models account for "
            "calendar no-arrival periods and do not assume knowledge of future "
            "orders. Scalar value curves are stored as adaptive concave supporting "
            "lines. Computationally exceptional systems use the same representation "
            "with a clearly marked pooled-fluid approximation. Each item has one "
            "model only; prices and lines are parts of that model, not separate "
            "dispatch signals."
        ),
        form=(
            "data has exactly two keys: schema='online_inventory_values_v3' and "
            "items, a tuple of records sorted by item index. A record is "
            "(i, facilities, encoding, payload), with one record at most per item. "
            "facilities is an ascending tuple of G real facility indices. "
            "Every representation defines V_i(h,s), future savings relative to "
            "unlimited alternatives. Use h=max(0,T-t-1) CALENDAR periods after "
            "the current arrival. V_i(0,s)=0. All listed live stocks, including "
            "zeros, participate. Stocks are nonnegative and interpreted in whole "
            "units. Do not replace live stock by initial stock. "
            "JOINT_BELLMAN: encoding='joint_bellman'; "
            "payload=(shape,calendar_knots,value_unit,blob). shape has G positive "
            "integer dimensions. N=product(shape); stride[0]=1 and "
            "stride[g]=product(shape[:g]). At calendar row r and stock s, "
            "index=sum_g min(shape[g]-1,max(0,int(s[g])))*stride[g]. "
            "Read unsigned uint24 little-endian at o=3*(r*N+index): "
            "word=blob[o]+256*blob[o+1]+65536*blob[o+2]. "
            "V at that row is word*value_unit. "
            "Blob length=3*N*len(calendar_knots). "
            "POOL MODELS: encoding is 'pool_online' or 'pool_fluid'; "
            "payload=(calendar_knots,price_unit,intercept_unit,F,L,blob), "
            "where F and L are positive integers. The first 2*F*G bytes contain "
            "F*G unsigned little-endian uint16 words in face-major order; "
            "pi[f,g]=word*price_unit. Remaining bytes contain "
            "(len(calendar_knots)-1)*F*L records of FIVE bytes each, ordered by "
            "positive calendar row, face, then line. A five-byte record at o "
            "has beta=(blob[o]+256*blob[o+1])*price_unit and "
            "alpha=(blob[o+2]+256*blob[o+3]+65536*blob[o+4])*intercept_unit. "
            "For positive calendar row r, its first record begins at "
            "2*F*G+5*(r-1)*F*L, with r indexing calendar_knots from zero. "
            "At that calendar row evaluate "
            "V_r(s)=min_f(pi[f].s + min_l(alpha[r,f,l]+beta[r,f,l]*sum(s))). "
            "Both minima are required. The row at time zero is identically zero "
            "and has no packed line records. "
            "'pool_online' lines approximate the concave scalar ONLINE recursion "
            "W_h(n)=W_{h-1}(n)+sum_d p_d*max(0,R_d-W_{h-1}(n)+W_{h-1}(n-1)), "
            "where R_d=max(0,max_g(reward[d,g]-pi[f,g])) and p_d are "
            "unconditional per-period probabilities. "
            "'pool_fluid' has the identical runtime formula, but its supporting "
            "lines describe the deterministic fractional-reward capacity bound. "
            "The encoding chooses the representation; do not combine models "
            "or add a separate price signal. "
            "TIME INTERPOLATION FOR ALL ENCODINGS: calendar_knots starts at 0, "
            "is strictly increasing, and ends at max(0,inst.T-1). Evaluate the "
            "complete value at each of the two bracketing calendar rows and "
            "linearly interpolate those two values at h. At a knot use that "
            "row exactly. In pool models minimize separately at each row; "
            "do not interpolate an active face or a selected line. "
            "DISPATCH CONSUMPTION: for assigning item i to listed facility g, "
            "opportunity=max(0,V_i(h,s)-V_i(h,s-e_g)). Recompute BOTH complete "
            "values, including every face and line. A face slope alone is not "
            "the finite difference. For joint_bellman decrement actual live "
            "stock before clamping either state to shape. For pool models "
            "decrement both the corresponding coordinate and sum(s). "
            "Facility 0, unlisted items, and unlisted facilities have zero "
            "modeled continuation cost. Never allocate to a real facility "
            "holding fewer than one live unit. Minimize the current COMPLETE "
            "ORDER's sum of inst.c[k,i,j] plus these opportunity costs, plus "
            "inst.b[k,j] once for every facility actually used by that order, "
            "including facility 0. Every later order pays its own box fees anew. "
            "The differences are additive across items because each item "
            "occurs at most once in an order. Do not multiply these values by "
            "additional scarcity, coverage, or horizon factors. Artifact data "
            "is immutable and contains no order history."
        ),
        data={
            "schema": "online_inventory_values_v3",
            "items": models,
        },
    )