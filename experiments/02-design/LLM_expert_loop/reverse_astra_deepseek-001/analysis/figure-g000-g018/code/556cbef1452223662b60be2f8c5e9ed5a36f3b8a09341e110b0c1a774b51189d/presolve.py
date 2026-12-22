# PRESOLVE_PURPOSE: Build one joint-inventory continuation-value model, using finite-horizon stochastic Bellman tables where tractable and compact stochastic dual envelopes otherwise.
# ARTIFACT_DATA_SCHEMA: {"schema": "joint_continuation_v2", "noise_pairs": B, "items": tuple(records)}. Records are tagged "grid" or "envelope"; Artifact.form fully specifies both encodings and their common value-function interpretation.

def _jc_cost(rows, fees, plan):
    return sum(rows[a][k] for a, k in enumerate(plan)) + sum(
        fees[k] for k in set(plan)
    )


def _jc_add(record, plan):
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


def _jc_route(record, prices, fixed=None):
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
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= min(30000, partition_work):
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
    seeds.extend(
        plan for plan in record["plans"]
        if all(k in rows[a] for a, k in enumerate(plan))
    )

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.extend((full, selective))
        ranked.append((
            min(_jc_cost(rows, fees, full), _jc_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        (_jc_cost(rows, fees, plan), plan) for plan in set(seeds)
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:2]:
        current = start
        current_cost = _jc_cost(rows, fees, current)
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
                        value = _jc_cost(rows, fees, proposal)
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
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _jc_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            for closed, indices in groups.items():
                permitted = set(groups) - {closed}
                alternatives_sets = [permitted]
                if closed != 0 and 0 not in permitted:
                    alternatives_sets.append(permitted | {0})
                for allowed in alternatives_sets:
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
                        value = _jc_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
                            candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost
        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _jc_fit(records, stocks, prices, temperature, sweeps):
    # Each pattern represents one complete order, with all its box fees.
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
                        )
                        for a in on
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(745.0, max(
                                0.0, (values[a] - off_min) / temperature
                            ))
                        )
                        for a in off
                    )
                    gap = (off_min - on_min + old_price) / temperature
                    largest_gap = max(largest_gap, gap)
                    groups.append((
                        records[d]["mass"], gap, on_weight, off_weight
                    ))

                low = 0.0
                high = max(
                    temperature, old_price, temperature * (largest_gap + 45.0)
                )
                for iteration in range(21):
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


def _jc_model(specification, horizon, B):
    item = specification["item"]
    facilities = specification["facilities"]
    inventory = specification["inventory"]
    rewards = specification["rewards"]
    G = len(facilities)
    caps = [max(vector[g] for _, vector in rewards) for g in range(G)]
    largest = max(caps)
    rate = sum(probability for probability, _ in rewards)

    if specification["mode"] == "grid":
        limits = specification["limits"]
        times = specification["times"]
        strides = []
        size = 1
        for limit in limits:
            strides.append(size)
            size *= limit + 1

        upper_bound = min(
            sum(cap * limit for cap, limit in zip(caps, limits)),
            horizon * sum(p * max(v) for p, v in rewards),
        )
        unit = upper_bound / 16777215.0
        wanted_times = set(times)
        packed = bytearray()
        previous = [0.0] * size

        if G == 1:
            distribution = {}
            for probability, vector in rewards:
                value = vector[0]
                distribution[value] = distribution.get(value, 0.0) + probability
            levels = sorted(distribution)
            nlevels = len(levels)
            tail_mass = [0.0] * (nlevels + 1)
            tail_reward = [0.0] * (nlevels + 1)
            for a in range(nlevels - 1, -1, -1):
                value = levels[a]
                probability = distribution[value]
                tail_mass[a] = tail_mass[a + 1] + probability
                tail_reward[a] = tail_reward[a + 1] + probability * value
        else:
            neighbors = []
            for state in range(size):
                neighbors.append(tuple(
                    (g, state - strides[g])
                    for g in range(G)
                    if (state // strides[g]) % (limits[g] + 1) > 0
                ))

        # Exact online Bellman recursion for the calibrated per-item reward
        # process. The omitted probability leaves inventory unchanged.
        # V_h(s)=V_{h-1}(s)+sum_d p_d max(0,max_g[r_dg-Delta_g V]).
        for h in range(horizon + 1):
            if h in wanted_times:
                for value in previous:
                    code = min(
                        16777215, max(0, int(value / unit + 0.5))
                    )
                    packed.append(code & 255)
                    packed.append((code >> 8) & 255)
                    packed.append(code >> 16)
            if h == horizon:
                break

            following = [0.0] * size
            if G == 1:
                reachable = min(limits[0], h + 1)
                for stock in range(1, reachable + 1):
                    marginal = max(
                        0.0, previous[stock] - previous[stock - 1]
                    )
                    low, high = 0, nlevels
                    while low < high:
                        middle = (low + high) // 2
                        if levels[middle] <= marginal:
                            low = middle + 1
                        else:
                            high = middle
                    gain = max(
                        0.0, tail_reward[low] - marginal * tail_mass[low]
                    )
                    following[stock] = previous[stock] + gain
                if reachable < limits[0]:
                    unrestricted = (h + 1) * tail_reward[0]
                    for stock in range(reachable + 1, size):
                        following[stock] = unrestricted
            else:
                for state in range(1, size):
                    base = previous[state]
                    differences = tuple(
                        (g, max(0.0, base - previous[neighbor]))
                        for g, neighbor in neighbors[state]
                    )
                    gain = 0.0
                    for probability, vector in rewards:
                        best = 0.0
                        for g, marginal in differences:
                            advantage = vector[g] - marginal
                            if advantage > best:
                                best = advantage
                        gain += probability * best
                    following[state] = base + gain
            previous = following

        return (
            "grid", int(item), tuple(int(k) for k in facilities),
            tuple(int(limit) for limit in limits),
            tuple(int(h) for h in times), float(unit), bytes(packed),
        )

    face_budget = specification["faces"]
    price_unit = largest / 65535.0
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
                        error = upper - means[a] - levels[a] * crossing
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
                        (0.72 * shares[g] + 0.28 / G) * (0.12 + 2.8 * u * u)
                    )
                total = sum(weights)
                load = rate * loads[(f - 2 * G - 1) % len(loads)]
                capacities = [load * weight / total for weight in weights]
                if f % 5 == 0:
                    capacities[f % G] = 0.0

            if f % 4 == 0:
                current = [0.0] * G
            current = _jc_fit(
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
        "envelope", int(item), tuple(int(k) for k in facilities),
        float(price_unit), float(mean_unit), float(noise_unit), bytes(packed),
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
                    row[k] = (
                        float(inst.c[k, i, j]),
                        resource_index.get(k * I + i, -1),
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
        _jc_add(record, (0,) * len(items))
        _jc_add(record, tuple(
            min(row, key=lambda k: row[k][0]) for row in rows
        ))
        for k in sorted(facilities - {0}):
            _jc_add(record, tuple(k if k in row else 0 for row in rows))
            _jc_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))
        _jc_add(record, _jc_route(record, zero_prices))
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
        for _ in range(9):
            work = sum(
                20 * len(record["patterns"])
                + sum(len(resources) for _, resources in record["patterns"])
                for record in records
            )
            sweeps = max(3, min(14, int(1000000 / max(1, work))))
            prices = _jc_fit(records, stocks, prices, temperature, sweeps)
            added = False
            for record in records:
                if _jc_add(record, _jc_route(record, prices)):
                    added = True
            if not added:
                break

    # Calibrate reward vectors using complete-order conditional costs.
    # All other items retain their inventory prices. No fee is apportioned
    # per item, and no facility receives a horizon-wide activation discount.
    by_item = {}
    for record in records:
        best = _jc_route(record, prices)
        _jc_add(record, best)
        for a, row in enumerate(record["rows"]):
            for k in sorted(row):
                proposal = list(best)
                proposal[a] = k
                _jc_add(record, proposal)
                _jc_add(record, _jc_route(record, prices, fixed=(a, k)))

        conditional = [{} for _ in record["items"]]
        for plan, (cost, resources) in zip(
            record["plans"], record["patterns"]
        ):
            score = cost + sum(prices[r] for r in resources)
            for a, k in enumerate(plan):
                resource = record["rows"][a][k][1]
                value = score - (prices[resource] if resource >= 0 else 0.0)
                old = conditional[a].get(k)
                if old is None or value < old:
                    conditional[a][k] = value

        for a, i in enumerate(record["items"]):
            alternatives = conditional[a]
            outside = alternatives[0]
            for k, (_, resource) in record["rows"][a].items():
                if k != 0 and resource < 0:
                    outside = min(outside, alternatives[k])
            values = {
                k: max(0.0, outside - alternatives[k])
                for k, (_, resource) in record["rows"][a].items()
                if resource >= 0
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
        total_stock = sum(inventory)
        impact = expected_reward * min(
            max(1, horizon), total_stock / max(rate, 1e-30)
        )
        specifications.append({
            "item": i,
            "facilities": facilities,
            "inventory": inventory,
            "rewards": rewards,
            "impact": impact,
            "mode": "envelope",
        })

    # Reserve useful coverage first. Accounting includes conservative
    # allowances for pickle metadata, index tuples, and numeric scales.
    B = 8
    available = 224000
    selected = []
    specifications.sort(key=lambda entry: (-entry["impact"], entry["item"]))
    count = len(specifications)

    for rank, specification in enumerate(specifications):
        G = len(specification["facilities"])
        stride = 2 * (G + 1 + B)
        initial_faces = 8 if 3 * rank < count else (
            4 if 3 * rank < 2 * count else 2
        )
        face_limit = 52
        if G == 1:
            face_limit = min(face_limit, 1 + len({
                vector[0] for _, vector in specification["rewards"]
                if vector[0] > 0.0
            }))
        initial_faces = min(initial_faces, face_limit)
        base_cost = 240 + 16 * G + initial_faces * stride
        if base_cost <= available:
            specification["faces"] = initial_faces
            specification["face_limit"] = face_limit
            specification["stride"] = stride
            specification["base_cost"] = base_cost
            available -= base_cost
            selected.append(specification)

    # Upgrade small state spaces to actual online stochastic control:
    # these tables remove the perfect-information allocation advantage
    # inherent in transportation envelopes, especially at low inventory.
    candidates = []
    if horizon > 0:
        for position, specification in enumerate(selected):
            G = len(specification["facilities"])
            limits = tuple(
                min(horizon, int(stock))
                for stock in specification["inventory"]
            )
            size = 1
            for limit in limits:
                size *= limit + 1
                if size > 512:
                    break
            if size > 512:
                continue

            rewards_count = len(specification["rewards"])
            if G == 1:
                work = (
                    horizon * size * (2 + rewards_count.bit_length())
                )
            else:
                work = horizon * size * (1 + G * rewards_count)
            if work > 4000000:
                continue

            desired_times = min(41, max(13, 3600 // size))
            if horizon + 1 <= desired_times:
                times = tuple(range(horizon + 1))
            else:
                times = tuple(sorted(
                    {0, 1, horizon} | {
                        int(horizon * (a / (desired_times - 1)) ** 2 + 0.5)
                        for a in range(desired_times)
                    }
                ))
            grid_cost = (
                240 + 16 * G + 12 * len(times)
                + 3 * size * len(times)
            )
            additional = grid_cost - specification["base_cost"]
            priority = specification["impact"] / (
                max(256, additional + 256) ** 0.65
                * (1.0 + work / 2000000.0) ** 0.25
            )
            candidates.append((
                -priority, specification["item"], position,
                additional, work, limits, times,
            ))

    candidates.sort()
    work_remaining = 26000000
    for _, _, position, additional, work, limits, times in candidates:
        if additional <= available and work <= work_remaining:
            specification = selected[position]
            specification["mode"] = "grid"
            specification["limits"] = limits
            specification["times"] = times
            available -= additional
            work_remaining -= work

    # Allocate remaining envelope resolution with diminishing returns.
    # This avoids spending all refinements on the first few retained items.
    refinable = [
        specification for specification in selected
        if specification["mode"] == "envelope"
    ]
    while refinable:
        best = None
        best_score = -1.0
        following = []
        for specification in refinable:
            if (
                specification["faces"] >= specification["face_limit"]
                or specification["stride"] > available
            ):
                continue
            following.append(specification)
            score = specification["impact"] / (
                specification["stride"] * (specification["faces"] + 2) ** 2
            )
            if score > best_score:
                best_score, best = score, specification
        if best is None:
            break
        best["faces"] += 1
        available -= best["stride"]
        refinable = following

    item_models = tuple(
        _jc_model(specification, horizon, B)
        for specification in sorted(selected, key=lambda entry: entry["item"])
    )

    return Artifact(
        id="joint_continuation",
        description=(
            "One per-item joint-inventory continuation-value approximation. "
            "Complete-order configuration prices calibrate facility reward "
            "vectors without dividing or omitting per-order box fees. "
            "Tractable inventory state spaces use finite-horizon online "
            "Bellman values, preserving nonanticipativity, stochastic "
            "arrivals, and substitution across facilities. Larger state "
            "spaces use compact shared-scenario transportation envelopes "
            "for the same continuation-value purpose. Representation "
            "selection and resolution are instance-specific. Only derived "
            "value models and their decoding coordinates are stored."
        ),
        form=(
            "Data has exactly three keys: schema='joint_continuation_v2', "
            "noise_pairs=B (positive int), items=tuple of tagged records "
            "ordered by item index. Every item has at most one record. "
            "Both record kinds define V_i(h,s), approximate expected future "
            "inventory savings, with s the joint stock of the listed real "
            "facilities. Use h=max(0,T-t-1), counting ALL future periods. "
            "Always set V_i(0,s)=0. "
            "GRID RECORD: ('grid', i, facilities, limits, times, unit, blob). "
            "facilities and limits are length-G tuples; limits[g]>=1. "
            "times is a strictly increasing integer tuple beginning at 0. "
            "unit is a positive float. Define stride[0]=1 and "
            "stride[g]=product_{a<g}(limits[a]+1), and "
            "N=product_g(limits[g]+1). For a queried stock vector define "
            "x[g]=min(limits[g],max(0,int(s[g]))) and "
            "index=sum_g x[g]*stride[g]. blob has exactly "
            "3*N*len(times) bytes. Each consecutive three-byte unsigned "
            "little-endian word decodes as w=blob[o]+256*blob[o+1]+"
            "65536*blob[o+2]. At time knot times[a] and state index, "
            "o=3*(a*N+index), and V=unit*w. Linearly interpolate VALUES "
            "between neighboring time knots; clamp times outside the "
            "stored range to its endpoints. Inventory coordinates are "
            "integer unit counts, not normalized stock fractions. "
            "The table solves the online Bellman recursion for a derived "
            "conditional-reward surrogate; only time interpolation and "
            "24-bit value quantization are applied afterward. "
            "ENVELOPE RECORD: ('envelope', i, facilities, price_unit, "
            "mean_unit, noise_unit, blob). facilities is an ascending "
            "length-G tuple. All three units are positive floats. "
            "blob stores F faces, 2<=F<=52, each 2*(G+1+B) bytes. "
            "Decode each unsigned little-endian uint16 word as "
            "w=blob[o]+256*blob[o+1]. The first G words of a face times "
            "price_unit give pi[f,g]; the next times mean_unit gives mu[f]; "
            "the last B words give z[f,a]=(w-32768)*noise_unit. "
            "For each face form 2*B raw intercepts "
            "max(0,h*mu[f]+sqrt(h)*z[f,a]) and "
            "max(0,h*mu[f]-sqrt(h)*z[f,a]), interleaving plus/minus. "
            "Multiply all intercepts of that face by h*mu[f] divided by "
            "their mean, or use zeros when that mean is zero. Call the "
            "results A[f,m]. Scenario indices and signs MUST be shared "
            "across faces; never sort or resample each face separately. "
            "V_i(h,s)=mean_m min_f(sum_g pi[f,g]*s[g]+A[f,m]). "
            "Use integer available-unit stocks max(0,int(S[k,i])). "
            "COMMON DISPATCH RULE: for every available listed facility g, "
            "opportunity_cost=max(0,V_i(h,s)-V_i(h,s-e_g)). Evaluate BOTH "
            "states using the entire joint stock vector. For grids, clamp "
            "each of these two states separately before lookup; for "
            "envelopes, re-minimize over every face after decrementing. "
            "Facility 0 and unlisted item/facility pairs have zero modeled "
            "opportunity cost. Exclude real facilities with S[k,i]<1. "
            "Optimize the current complete order using actual inst.c plus "
            "these opportunity costs, and charge actual inst.b[k,j] once "
            "for EVERY facility used by THIS order, including facility 0. "
            "The item-level finite differences add because each item "
            "occurs once and the continuation approximation is separable "
            "across items, not across facilities of an item. Do not add "
            "another scarcity, coverage, or horizon multiplier. The two "
            "tags are alternative numerical representations of one main "
            "continuation-value signal, not independent policy signals."
        ),
        data={
            "schema": "joint_continuation_v2",
            "noise_pairs": B,
            "items": item_models,
        },
    )