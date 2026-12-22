# PRESOLVE_PURPOSE: Calibrate stochastic, discrete-inventory reservation-value surfaces from order-level configuration prices, then compress them using adaptive stock knots.
# ARTIFACT_DATA_SCHEMA: Five-key dict: schema:str; horizons:tuple[int,H]; node_bytes:int; resources:tuple[(flat_id:int, offset:int, unit:float, stock_knots_le:bytes),N]; bid_u8:bytes. Each resource stores an H-by-M row-major marginal-value surface, with M=len(stock_knots_le)//node_bytes and decoded bid=unit*bid_u8[offset+h_index*M+stock_index].

def _sv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _sv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    resources = []
    value = 0.0
    for a, k in enumerate(plan):
        cost, resource = record["rows"][a][k]
        value += cost
        if resource >= 0:
            resources.append(resource)
    value += sum(record["fees"][k] for k in set(plan))
    record["seen"].add(plan)
    record["routes"].append(plan)
    record["patterns"].append((value, tuple(resources)))
    return True


def _sv_oracle(record, prices):
    rows = [
        {
            k: cost + (prices[r] if r >= 0 else 0.0)
            for k, (cost, r) in row.items()
        }
        for row in record["rows"]
    ]
    fees = record["fees"]
    facilities = record["facilities"]
    m = len(rows)
    nf = len(facilities)
    if not m:
        return ()

    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else float("inf")
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else float("inf")
    )

    if facility_work <= 24000 and facility_work <= partition_work:
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (value, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    candidate = value + variable
                    if not mask & bit:
                        candidate += fees[k]
                    incumbent = following.get(new_mask)
                    if incumbent is None or candidate < incumbent[0]:
                        following[new_mask] = (candidate, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 36000:
        # A group is a nonempty subset of THIS order shipped by one facility.
        # With nonnegative fees, repeated groups using the same facility can
        # always be merged without increasing the cost.
        size = 1 << m
        infinity = float("inf")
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
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    best_index = min(
        range(len(record["patterns"])),
        key=lambda a: (
            record["patterns"][a][0]
            + sum(prices[r] for r in record["patterns"][a][1])
        ),
    )
    best_plan = record["routes"][best_index]
    best_value = _sv_cost(rows, fees, best_plan)

    variable_plan = tuple(min(row, key=row.get) for row in rows)
    value = _sv_cost(rows, fees, variable_plan)
    if value < best_value:
        best_plan, best_value = variable_plan, value

    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_value = _sv_cost(rows, fees, full)
        selective_value = _sv_cost(rows, fees, selective)
        ranking.append((min(full_value, selective_value), k))
        if full_value < best_value:
            best_plan, best_value = full, full_value
        if selective_value < best_value:
            best_plan, best_value = selective, selective_value

    ranking.sort()
    candidates = {k for _, k in ranking[:24]}
    candidates.update(best_plan)
    candidates.update(variable_plan)
    candidates.add(0)

    for _ in range(min(6, m + 2)):
        current = best_plan
        current_value = best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        for a, old_k in enumerate(current):
            for k, variable in rows[a].items():
                if k == old_k:
                    continue
                delta = variable - rows[a][old_k]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old_k]) == 1:
                    delta -= fees[old_k]
                if current_value + delta < best_value - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _sv_cost(rows, fees, proposal)
                    if value < best_value - 1e-10:
                        best_plan, best_value = proposal, value

        for k in candidates:
            proposal = list(current)
            for old_k, indices in groups.items():
                if old_k == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old_k])
                    for a in indices if k in rows[a]
                ]
                moved = [a for a, delta in eligible if delta < 0.0]
                delta = sum(d for _, d in eligible if d < 0.0)
                if len(moved) == len(indices):
                    delta -= fees[old_k]
                if delta >= 0.0:
                    moved, delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = sum(d for _, d in eligible) - fees[old_k]
                    if full_delta < delta:
                        moved = list(indices)
                for a in moved:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _sv_cost(rows, fees, proposal)
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

        for closed in groups:
            allowed = (set(groups) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a in groups[closed]:
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _sv_cost(rows, fees, proposal)
                if value < best_value - 1e-10:
                    best_plan, best_value = proposal, value

        if best_plan == current:
            break
    return best_plan


def _sv_load(groups, price, temperature):
    result = 0.0
    scaled = price / temperature
    for mass, gap, on_weight, off_weight in groups:
        z = gap - scaled
        if z >= 0.0:
            attenuation = 2.718281828459045 ** (-min(z, 700.0))
            probability = on_weight / (
                on_weight + off_weight * attenuation
            )
        else:
            attenuation = 2.718281828459045 ** max(z, -700.0)
            numerator = on_weight * attenuation
            probability = numerator / (numerator + off_weight)
        result += mass * probability
    return result


def _sv_fit(records, stocks, multiplier, prices, temperature, sweeps):
    # Coordinate maximization of an entropy-smoothed configuration-LP dual.
    # Every column is a complete order with its own complete box charges.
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
        for r, on_indices in membership.items():
            on_set = set(on_indices)
            off_indices = tuple(
                a for a in range(len(patterns)) if a not in on_set
            )
            links[r].append((d, tuple(on_indices), off_indices))

    active = [r for r, entries in enumerate(links) if entries]
    for r, entries in enumerate(links):
        if not entries:
            prices[r] = 0.0

    for sweep in range(sweeps):
        largest_change = 0.0
        order = active if sweep % 2 == 0 else reversed(active)
        for r in order:
            old_price = prices[r]
            capacity = multiplier * stocks[r]
            maximum_load = sum(records[d]["mass"] for d, _, _ in links[r])

            if capacity >= maximum_load:
                new_price = 0.0
            else:
                groups = []
                for d, on_indices, off_indices in links[r]:
                    values = scores[d]
                    on_min = min(values[a] for a in on_indices)
                    off_min = min(values[a] for a in off_indices)
                    on_weight = sum(
                        2.718281828459045 ** (
                            -min(700.0, max(
                                0.0, (values[a] - on_min) / temperature
                            ))
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(700.0, max(
                                0.0, (values[a] - off_min) / temperature
                            ))
                        )
                        for a in off_indices
                    )
                    groups.append((
                        records[d]["mass"],
                        (off_min - on_min + old_price) / temperature,
                        on_weight,
                        off_weight,
                    ))

                if _sv_load(groups, 0.0, temperature) <= capacity:
                    new_price = 0.0
                else:
                    low = 0.0
                    high = max(
                        temperature,
                        old_price,
                        temperature * (
                            max(group[1] for group in groups) + 40.0
                        ),
                    )
                    while _sv_load(groups, high, temperature) > capacity:
                        high *= 2.0
                    for _ in range(20):
                        middle = 0.5 * (low + high)
                        if _sv_load(groups, middle, temperature) > capacity:
                            low = middle
                        else:
                            high = middle
                    new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on_indices, _ in links[r]:
                    for a in on_indices:
                        scores[d][a] += delta

        if largest_change <= max(1e-9, 0.005 * temperature):
            break
    return prices


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    T = max(0, int(inst.T))
    horizon = float(T)

    demand_classes = {}
    for q, order in enumerate(inst.order_types):
        items = tuple(sorted(int(i) for i in order))
        if not items:
            continue
        for j in range(J):
            mass = horizon * float(inst.lam[q, j])
            if mass > 0.0:
                key = (items, j)
                demand_classes[key] = demand_classes.get(key, 0.0) + mass

    item_demand = {}
    for (items, _), mass in demand_classes.items():
        for i in items:
            item_demand[i] = item_demand.get(i, 0.0) + mass

    resource_index = {}
    resource_ids = []
    stocks = []
    total_stock = {}
    upper_values = []
    for k in range(1, K):
        for i in sorted(item_demand):
            stock = float(inst.S[k, i])
            # A resource with at least T units cannot become scarce during
            # this horizon: each item occurs at most once in an order.
            if 0.0 < stock < horizon:
                resource_index[k * I + i] = len(stocks)
                resource_ids.append(k * I + i)
                stocks.append(stock)
                upper_values.append(0.0)
                total_stock[i] = total_stock.get(i, 0.0) + stock

    low = 0.03125
    high = 8.0
    for i, stock in total_stock.items():
        low = min(low, 0.15 * item_demand[i] / stock)
    for r, flat_id in enumerate(resource_ids):
        high = max(high, item_demand[flat_id % I] / stocks[r])
    low = max(low, 1e-12)

    grid_values = [
        low, (low * 0.0625) ** 0.5,
        0.0625, 0.125, 0.25, 0.4, 0.55, 0.7, 0.85,
        1.0, 1.15, 1.35, 1.6, 2.0, 2.75, 4.0, 8.0,
    ]
    if high > 8.0:
        grid_values.extend(((8.0 * high) ** 0.5, high))
    multipliers = tuple(sorted(set(grid_values)))

    records = []
    weighted_savings = 0.0
    expected_items = 0.0
    zero_prices = [0.0] * len(stocks)

    for (items, j), mass in sorted(demand_classes.items()):
        rows = []
        facilities = {0}
        for i in items:
            row = {0: (float(inst.c[0, i, j]), -1)}
            for k in range(1, K):
                if float(inst.S[k, i]) > 0.0:
                    r = resource_index.get(k * I + i, -1)
                    row[k] = (float(inst.c[k, i, j]), r)
                    facilities.add(k)
                    if r >= 0:
                        if len(items) == 1:
                            bound = (
                                float(inst.c[0, i, j])
                                + float(inst.b[0, j])
                                - float(inst.c[k, i, j])
                                - float(inst.b[k, j])
                            )
                        else:
                            # Replacing only this unit by fallback gives a
                            # valid upper bound on its physical cost saving.
                            bound = (
                                float(inst.c[0, i, j])
                                - float(inst.c[k, i, j])
                                + max(0.0, float(inst.b[0, j]))
                                + max(0.0, -float(inst.b[k, j]))
                            )
                        upper_values[r] = max(upper_values[r], bound)
            rows.append(row)

        facilities = tuple(sorted(facilities))
        fees = {k: float(inst.b[k, j]) for k in facilities}
        record = {
            "rows": rows,
            "fees": fees,
            "facilities": facilities,
            "mass": mass,
            "seen": set(),
            "routes": [],
            "patterns": [],
        }
        _sv_add(record, (0,) * len(items))
        variable_rows = [
            {k: pair[0] for k, pair in row.items()} for row in rows
        ]
        _sv_add(record, tuple(
            min(row, key=row.get) for row in variable_rows
        ))

        ranked = []
        for k in facilities:
            if k:
                plan = tuple(k if k in row else 0 for row in rows)
                ranked.append((_sv_cost(variable_rows, fees, plan), k, plan))
        ranked.sort()
        for _, k, plan in ranked[:14]:
            _sv_add(record, plan)
            _sv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))

        best = _sv_oracle(record, zero_prices)
        _sv_add(record, best)

        # Expose inexpensive substitutions early, rather than waiting for
        # dual iterations to discover every alternative stocked location.
        for a, row in enumerate(variable_rows):
            alternatives = sorted(row, key=row.get)[:3]
            if 0 not in alternatives:
                alternatives.append(0)
            for k in alternatives:
                if k != best[a]:
                    proposal = list(best)
                    proposal[a] = k
                    _sv_add(record, proposal)

        fallback_cost = record["patterns"][0][0]
        lower_bound = (
            sum(min(row.values()) for row in variable_rows)
            + sum(min(0.0, fee) for fee in fees.values())
        )
        weighted_savings += mass * max(0.0, fallback_cost - lower_bound)
        expected_items += mass * len(items)
        records.append(record)

    temperature = max(
        1e-7, 0.005 * weighted_savings / max(expected_items, 1e-12)
    )
    prices = [0.0] * len(stocks)
    table = [None] * len(multipliers)

    if stocks and records:
        for g in range(len(multipliers) - 1, -1, -1):
            multiplier = multipliers[g]
            for _ in range(4):
                work = 0
                for record in records:
                    participating = set()
                    for _, resources in record["patterns"]:
                        participating.update(resources)
                    work += len(participating) * (
                        len(record["patterns"]) + 20
                    )
                sweeps = max(2, min(9, 600000 // max(1, work)))
                prices = _sv_fit(
                    records, stocks, multiplier, prices, temperature, sweeps
                )
                added = False
                for record in records:
                    if _sv_add(record, _sv_oracle(record, prices)):
                        added = True
                if not added:
                    break
            prices = _sv_fit(
                records, stocks, multiplier, prices, temperature, 3
            )
            table[g] = list(prices)

        # Revisit all capacities with the enriched common configuration pool.
        for g in range(len(multipliers) - 1, -1, -1):
            table[g] = _sv_fit(
                records, stocks, multipliers[g], table[g], temperature, 3
            )
    else:
        table = [[0.0] * len(stocks) for _ in multipliers]

    profiles = []
    value_threshold = max(1e-10, temperature * 0.001)

    for r, flat_id in enumerate(resource_ids):
        bound = upper_values[r]
        if bound <= value_threshold:
            continue

        values = [
            min(bound, max(0.0, table[g][r]))
            for g in range(len(multipliers))
        ]

        # Inverting a marginal-value curve requires monotonicity. Pool
        # adjacent violations rather than taking a conservatively biased
        # running maximum of noisy or nonunique configuration-LP duals.
        blocks = []
        for g, value in enumerate(values):
            blocks.append([value, 1, g, g + 1])
            while (
                len(blocks) > 1
                and blocks[-2][0] / blocks[-2][1]
                < blocks[-1][0] / blocks[-1][1]
            ):
                right = blocks.pop()
                left = blocks.pop()
                blocks.append([
                    left[0] + right[0],
                    left[1] + right[1],
                    left[2],
                    right[3],
                ])
        for total, count, start, stop in blocks:
            average = total / count
            for g in range(start, stop):
                values[g] = average

        # Interpret the inverse fluid curve as a virtual savings-offer
        # distribution. Its total per-period probability never exceeds the
        # unconditional arrival probability of an order containing this item.
        item_rate = min(1.0, item_demand[flat_id % I] / horizon)
        previous_rate = 0.0
        previous_value = values[0]
        offers = []

        for multiplier, value in zip(multipliers, values):
            rate = min(item_rate, multiplier * stocks[r] / horizon)
            if rate >= item_rate:
                value = 0.0
            increment = rate - previous_rate
            if increment > 1e-15:
                # Two-point quadrature preserves the area under each linear
                # segment and avoids artificial large reward atoms.
                rewards = (
                    0.75 * previous_value + 0.25 * value,
                    0.25 * previous_value + 0.75 * value,
                )
                for reward in rewards:
                    if reward > value_threshold:
                        probability = 0.5 * increment
                        if (
                            offers
                            and abs(offers[-1][0] - reward)
                            <= 1e-10 * max(1.0, reward)
                        ):
                            offers[-1] = (
                                offers[-1][0],
                                offers[-1][1] + probability,
                            )
                        else:
                            offers.append((reward, probability))
            previous_rate = rate
            previous_value = value
            if rate >= item_rate:
                break

        if not offers:
            continue
        maximum_stock = max(1, min(T, int(stocks[r])))
        total_rate = sum(probability for _, probability in offers)
        score = (
            offers[0][0]
            * min(stocks[r], horizon * total_rate)
        )
        if score > 0.0:
            profiles.append({
                "id": flat_id,
                "offers": tuple(offers),
                "rate": total_rate,
                "stock": maximum_stock,
                "score": score,
            })

    profiles.sort(key=lambda profile: (-profile["score"], profile["id"]))

    fractions = (
        (1.0 / 64.0, 1.0 / 32.0, 1.0 / 16.0, 0.125,
         0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
        if len(profiles) <= 500 else
        (1.0 / 64.0, 1.0 / 16.0, 0.125, 0.25, 0.5, 0.75, 1.0)
    )
    horizons = tuple(sorted(set(
        [0, min(T, 1), min(T, 2), min(T, 4)]
        + [min(T, max(0, int(T * fraction + 0.5)))
           for fraction in fractions]
        + [T]
    )))
    H = len(horizons)

    largest_stock = max(
        (profile["stock"] for profile in profiles), default=1
    )
    node_bytes = max(1, (largest_stock.bit_length() + 7) // 8)

    # The bound includes conservative pickle overhead for every resource,
    # plus room outside this budget for the schema and Artifact metadata.
    budget = 218000
    retained = []
    used_budget = 0
    for profile in profiles:
        count = min(profile["stock"], 4)
        required = 80 + count * (H + node_bytes)
        if used_budget + required <= budget:
            profile["knots"] = count
            retained.append(profile)
            used_budget += required

    for _ in range(32):
        changed = False
        for profile in retained:
            if (
                profile["knots"] < min(profile["stock"], 36)
                and used_budget + H + node_bytes <= budget
            ):
                profile["knots"] += 1
                used_budget += H + node_bytes
                changed = True
        if not changed:
            break

    # Estimate the amount of scalar DP work before choosing its internal
    # stock-grid resolution. Storage knots are selected separately below.
    step_work = 0.0
    for profile in retained:
        rate = profile["rate"]
        if rate > 0.25:
            step_work += horizon
        else:
            step_work += 4.0 * horizon * rate + 2.0 * H
    internal_limit = max(
        32, min(256, int(24000000.0 / max(1.0, step_work)))
    )

    packed = bytearray()
    specifications = []

    for profile in sorted(retained, key=lambda entry: entry["id"]):
        maximum_stock = profile["stock"]
        target_knots = profile["knots"]
        limit = max(internal_limit, target_knots + 4)

        if maximum_stock <= limit:
            stock_nodes = list(range(1, maximum_stock + 1))
        else:
            dense = min(16, max(4, limit // 3))
            node_set = set(range(1, dense + 1))
            remaining = max(2, limit - dense)
            ratio = float(maximum_stock) / dense
            for a in range(1, remaining + 1):
                node_set.add(min(
                    maximum_stock,
                    max(dense + 1, int(
                        dense * ratio ** (float(a) / remaining) + 0.5
                    )),
                ))
            node_set.add(maximum_stock)
            stock_nodes = sorted(node_set)

        widths = []
        previous = 0
        for stock in stock_nodes:
            widths.append(stock - previous)
            previous = stock

        offers = profile["offers"]
        rate = profile["rate"]
        top_reward = offers[0][0]
        count = len(stock_nodes)
        marginal = [0.0] * count
        surfaces = []
        time = 0.0

        # For unit stock spacing and a one-period step, this is the exact
        # Bernoulli-offer marginal Bellman recurrence:
        # p_new(s) = p(s) + F(p(s)) - F(p(s-1)),
        # F(x) = sum_a probability_a * max(reward_a-x, 0).
        #
        # Sparse stock spacing uses an upwind approximation. Rare offers use
        # a second-order Poissonized time step to avoid scanning thousands
        # of almost certainly empty periods. Time remains calendar periods.
        base_step = 1.0 if rate > 0.25 else 0.5 / max(rate, 1e-300)

        for target in horizons:
            while time < target - 1e-10:
                dt = min(base_step, target - time)
                passes = 1 if dt <= 1.0 + 1e-12 else 2
                original = marginal
                trial = marginal

                for stage in range(passes):
                    pointer = 0
                    cumulative_rate = 0.0
                    cumulative_reward = 0.0
                    previous_gain = 0.0
                    updated = []
                    previous_updated = top_reward

                    for a, price in enumerate(trial):
                        while (
                            pointer < len(offers)
                            and offers[pointer][0] > price
                        ):
                            reward, probability = offers[pointer]
                            cumulative_rate += probability
                            cumulative_reward += reward * probability
                            pointer += 1
                        gain = max(
                            0.0, cumulative_reward - cumulative_rate * price
                        )
                        new_price = price + (
                            dt * (gain - previous_gain) / widths[a]
                        )
                        new_price = min(
                            previous_updated, max(0.0, new_price)
                        )
                        updated.append(new_price)
                        previous_updated = new_price
                        previous_gain = gain

                    if passes == 2 and stage == 0:
                        trial = updated
                    elif passes == 2:
                        marginal = [
                            0.5 * (old + new)
                            for old, new in zip(original, updated)
                        ]
                    else:
                        marginal = updated

                time += dt

                # Once every represented inventory state has essentially
                # reached the largest possible offer, further integration
                # has negligible decision value.
                if (
                    marginal
                    and marginal[-1] >= top_reward * (1.0 - 1e-10)
                ):
                    marginal = [top_reward] * count
                    time = float(target)

            surfaces.append([
                marginal[a] if stock <= target else 0.0
                for a, stock in enumerate(stock_nodes)
            ])

        # Select knots by the largest interpolation error over ALL stored
        # horizons. This spends bytes around actual stochastic transitions,
        # rather than uniformly sampling stock ratios.
        if count <= target_knots:
            selected = list(range(count))
        else:
            selected = [0, count - 1]
            while len(selected) < target_knots:
                best_error = -1.0
                best_index = None
                for left, right in zip(selected, selected[1:]):
                    denominator = float(stock_nodes[right] - stock_nodes[left])
                    for a in range(left + 1, right):
                        weight = (
                            stock_nodes[a] - stock_nodes[left]
                        ) / denominator
                        error = 0.0
                        for row in surfaces:
                            prediction = (
                                (1.0 - weight) * row[left]
                                + weight * row[right]
                            )
                            error = max(error, abs(row[a] - prediction))
                        if error > best_error:
                            best_error = error
                            best_index = a
                if best_index is None:
                    break
                selected.append(best_index)
                selected.sort()

        largest_bid = max(
            (row[a] for row in surfaces for a in selected),
            default=0.0,
        )
        unit = largest_bid / 255.0 if largest_bid > 0.0 else 1.0
        offset = len(packed)
        knot_bytes = bytearray()
        for a in selected:
            knot_bytes.extend(
                int(stock_nodes[a]).to_bytes(node_bytes, "little")
            )
        for row in surfaces:
            for a in selected:
                encoded = int(row[a] / unit + 0.5)
                packed.append(min(255, max(0, encoded)))

        specifications.append((
            int(profile["id"]),
            int(offset),
            float(unit),
            bytes(knot_bytes),
        ))

    data = {
        "schema": "stochastic_inventory_surface_v1",
        "horizons": horizons,
        "node_bytes": node_bytes,
        "resources": tuple(specifications),
        "bid_u8": bytes(packed),
    }

    return Artifact(
        id="stochastic_inventory_bids",
        description=(
            "Compressed marginal future-inventory values indexed by remaining "
            "calendar periods and live resource stock. Order-level, "
            "column-generated configuration prices are inverted into virtual "
            "savings-offer distributions; approximate discrete-inventory "
            "Bellman recurrences then account for stochastic demand and the "
            "option value of retaining individual units. Adaptive stock knots "
            "preserve the important transitions. All configuration costs "
            "include variable shipping and one box fee for each facility used "
            "by that order, including fallback. Stored values are opportunity "
            "costs, not substitutes for actual shipping or box charges."
        ),
        form=(
            "A dict with exactly five keys. "
            "'schema' is 'stochastic_inventory_surface_v1'. "
            "'horizons' is an ascending tuple of H integer future-period "
            "counts, including 0 and inst.T. "
            "'node_bytes' is a positive integer W. "
            "'resources' is an ascending tuple of N records "
            "(flat_id, offset, unit, stock_knots_le). "
            "flat_id=k*I+i with I=inst.S.shape[1] and k>0. "
            "stock_knots_le is bytes containing M strictly increasing "
            "positive integer stock knots, each encoded as an unsigned "
            "W-byte little-endian integer; M=len(stock_knots_le)//W. "
            "offset is a byte offset into 'bid_u8'; unit is a positive float. "
            "'bid_u8' is bytes containing each resource's H-by-M row-major "
            "surface: value(g,a)=unit*bid_u8[offset+g*M+a]. "
            "The value approximates V(h,s)-V(h,s-1), the future saving "
            "protected by retaining one unit with h future periods and "
            "s units currently available. At dispatch use h=max(0,T-t-1) "
            "and s=S[k,i], not the arrival count and not normalized demand. "
            "Use zero when h=0 or s>h. Otherwise linearly interpolate in "
            "stock and horizon, clamping to stored endpoints. Facility 0 "
            "and unlisted resources have zero bid; resources incapable of "
            "becoming scarce are omitted, and size-limited storage retains "
            "the largest estimated value impacts. Add the queried bid to "
            "each real item's shipping cost in an order-level optimizer. "
            "Charge inst.b[k,j] exactly once for every facility actually "
            "used by the current order, including facility 0. "
            "No activation history or cross-order box discount is represented."
        ),
        data=data,
    )