# PRESOLVE_PURPOSE: Fit complete-order inventory shadow prices accurately, then build stochastic joint-inventory continuation envelopes with more resolution for high-impact items.
# ARTIFACT_DATA_SCHEMA: {"schema": str, "noise_pairs": int B, "items": tuple of (item_id, facilities, price_unit, mean_unit, noise_unit, face_bytes)}. Each face stores G uint16 prices, one uint16 mean, and B offset-signed uint16 demand deviations, all little-endian. Artifact.form documents the joint-inventory value and its one-unit opportunity costs.

def _ne_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _ne_add(record, plan):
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


def _ne_route(record, prices, fixed=None):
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

    base = tuple(
        0 if 0 in row else min(row, key=row.get) for row in rows
    )
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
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
            min(_ne_cost(rows, fees, full),
                _ne_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_ne_cost(rows, fees, plan), plan) for plan in set(seeds)),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _ne_cost(rows, fees, current)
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
                        candidate_cost = _ne_cost(rows, fees, candidate)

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
                value = _ne_cost(rows, fees, proposal)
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
                    value = _ne_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def _ne_fit(records, stocks, prices, temperature, sweeps):
    # Each configuration describes ONE complete order. Its box fees
    # are paid again on every occurrence of that configuration.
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
                # Resolve each coordinate more accurately than the sweep
                # stopping criterion, without unnecessary bisection steps.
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


def _ne_envelope(item, facilities, inventory, rewards, horizon, face_budget, B):
    # A face is a transportation-dual upper bound on future savings:
    # pi.s + sum_d demand[d] * max(0, max_k(v[d,k] - pi[k])).
    # Shared demand shocks preserve substitution across facilities.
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
            (-value, (g,)) for g, value in enumerate(values) if value > 0.0
        )
        local_records.append({"mass": probability, "patterns": patterns})

    raw_faces = [[0.0] * G, list(caps)]
    seed = (
        104729 * (item + 1) + 7919 * G + 31 * horizon + 12345
    ) & 0xFFFFFFFF
    temperature = max(1e-9, 0.0025 * largest)

    if G == 1:
        levels = sorted({value[0] for _, value in rewards if value[0] > 0.0})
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
            current = _ne_fit(
                local_records, capacities, list(current), temperature, sweeps
            )
            current = [
                max(0.0, min(caps[g], current[g])) for g in range(G)
            ]
            raw_faces.append(list(current))

    # Quantize slopes before computing their matching demand intercepts.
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

    # Deterministic local quadrature depends only on instance-derived inputs.
    # Its antithetic partners are implicit in the runtime representation.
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

        # Per-period variance includes no-arrival periods and arrivals
        # that do not contain this item.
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
        int(item), tuple(int(k) for k in facilities),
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
        _ne_add(record, (0,) * len(items))
        _ne_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _ne_add(record, tuple(k if k in row else 0 for row in rows))
            _ne_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _ne_add(record, _ne_route(record, zero_prices))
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
            prices = _ne_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _ne_add(record, _ne_route(record, prices)):
                    added = True
            if not added:
                break

    # Conditional complete-order costs retain the other items' scarcity.
    # Removing only the forced item's own price isolates its future reward.
    by_item = {}
    for record in records:
        best = _ne_route(record, prices)
        _ne_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _ne_add(record, proposal)
                _ne_add(record, _ne_route(record, prices, fixed=(a, k)))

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
        inventory = [float(inst.S[k, i]) for k in facilities]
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

    # Reserve generous space for tuple/identifier/pickle overhead.
    # Retain each selected item's entire substitution network.
    B = 8
    available = 224000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    count = len(specifications)
    for rank, specification in enumerate(specifications):
        tier = min(2, (3 * rank) // max(1, count))
        initial_faces = (8, 4, 2)[tier]
        target_faces = (64, 48, 32)[tier]
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        base_cost = 200 + 10 * G + initial_faces * stride
        if base_cost <= available:
            specification["faces"] = initial_faces
            specification["target_faces"] = target_faces
            specification["stride"] = stride
            available -= base_cost
            selected.append(specification)

    # Reallocate the former 44-per-item refinement work in descending
    # impact order, rather than round-robin. Tier-specific ceilings prevent
    # a single item from absorbing all work and bound runtime decoding.
    # Each batched increment is equivalent to repeatedly granting one face
    # to the highest-impact eligible item whose stride still fits.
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

    item_models = []
    for specification in sorted(selected, key=lambda entry: entry["item"]):
        item_models.append(_ne_envelope(
            specification["item"],
            specification["facilities"],
            specification["inventory"],
            specification["rewards"],
            horizon,
            specification["faces"],
            B,
        ))

    return Artifact(
        id="joint_inventory_envelopes",
        description=(
            "Stochastic continuation-value envelopes for each item's joint "
            "real-facility inventory. Complete-order configuration duals "
            "calibrate future facility savings while retaining other items' "
            "scarcity. Tighter coordinate convergence stabilizes these "
            "rewards, and high-impact items receive preferential face "
            "resolution. Shared antithetic demand deviations preserve "
            "substitution across facilities. Every underlying order "
            "configuration charges every item's variable cost and one "
            "per-order box fee for every used facility, including fallback. "
            "The stored information is one joint-inventory continuation "
            "model, not a collection of competing policies."
        ),
        form=(
            "Data has exactly three keys: schema='joint_inventory_envelopes_v1', "
            "noise_pairs=B (positive int), and items (tuple of item records). "
            "An item record is (i, facilities, price_unit, mean_unit, "
            "noise_unit, face_bytes). facilities is an ascending tuple of G "
            "real facility indices; all three units are positive floats. "
            "face_bytes is bytes containing F consecutive faces, with "
            "2<=F<=64, each exactly 2*(G+1+B) bytes. All words are unsigned "
            "little-endian uint16: word=blob[o]+256*blob[o+1]. The first G "
            "words times price_unit are nonnegative slopes pi[f,g]; the "
            "next word times mean_unit is mu[f]; the last B words decode as "
            "z[f,a]=(word-32768)*noise_unit. No instance arrays are stored. "
            "CONSUMPTION: use h=max(0,T-t-1), the number of periods AFTER "
            "the current order, including possible no-arrival periods. "
            "For each face and a=0..B-1 form two raw intercepts "
            "r_plus=max(0,h*mu+sqrt(h)*z[a]) and "
            "r_minus=max(0,h*mu-sqrt(h)*z[a]). "
            "Let rbar be their mean over all 2*B entries. "
            "If rbar>0 multiply every raw intercept of this face by "
            "(h*mu)/rbar; otherwise use zero intercepts. This preserves "
            "the per-face unconditional mean while avoiding negative "
            "Gaussian demand surpluses. Scenario index a and its sign must "
            "be shared across ALL faces of this item, not resampled per face. "
            "Call the resulting intercepts A[f,m], m=0..2*B-1. "
            "For s[g]=S[facilities[g],i], define "
            "V_i(h,s)=mean_m min_f(sum_g pi[f,g]*s[g]+A[f,m]). "
            "Set V_i(0,s)=0. The opportunity cost of assigning this item "
            "to facility facilities[g] is "
            "V_i(h,s)-V_i(h,s-e_g), using the CURRENT stocks of ALL listed "
            "facilities in both evaluations. Clip negative roundoff to "
            "zero. Re-minimize over all faces after depletion; do not "
            "substitute a single active-face slope for this finite "
            "difference, because consuming a unit can cross a face boundary. "
            "Facility 0 and facilities/items absent from the model have "
            "zero modeled opportunity cost. Exclude every real facility "
            "with stock<1. Optimize the CURRENT complete order using "
            "actual item costs plus these opportunity costs and one "
            "actual inst.b[k,j] fee per used facility, including facility "
            "0. These fees are charged anew for each order. Each item "
            "occurs once, so the per-item continuation differences add "
            "within this separable-across-items, joint-across-facilities "
            "approximation. Do not apply an additional horizon, coverage, "
            "or scarcity multiplier."
        ),
        data={
            "schema": "joint_inventory_envelopes_v1",
            "noise_pairs": B,
            "items": tuple(item_models),
        },
    )