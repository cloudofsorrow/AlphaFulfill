# PRESOLVE_PURPOSE: Compute stochastic, finite-horizon marginal inventory values from exact-cost whole-order configurations, smoothing fluid scarcity thresholds with per-period opportunity uncertainty.
# ARTIFACT_DATA_SCHEMA: dict(schema:str, horizon_grid:tuple[int,H], resources:tuple[(flat_id:int, stock_nodes:tuple[int,B_r], price_scale:float)], bid_u8:bytes). Resources are sorted by flat_id=k*I+i. Each resource occupies H*B_r consecutive bytes, horizon-major then stock-major; decoded_bid=price_scale*(byte/255)**2.

def _si_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    cost = 0.0
    resources = []
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        cost += variable
        if resource >= 0:
            resources.append(resource)
    # This set belongs to this order only, including its fallback box.
    cost += sum(record["fees"][k] for k in set(plan))
    record["seen"].add(plan)
    record["routes"].append(plan)
    record["patterns"].append((cost, tuple(resources)))
    return True


def _si_oracle(record, prices):
    rows = [
        {
            k: variable + (prices[r] if r >= 0 else 0.0)
            for k, (variable, r) in row.items()
        }
        for row in record["rows"]
    ]
    fees = record["fees"]
    facilities = record["facilities"]
    m = len(rows)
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

    if facility_work <= 45000 and facility_work <= partition_work:
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (old_cost, old_plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = old_cost + variable
                    if not mask & bit:
                        value += fees[k]
                    incumbent = following.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        following[new_mask] = (value, old_plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 45000:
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

    index = min(
        range(len(record["patterns"])),
        key=lambda a: (
            record["patterns"][a][0]
            + sum(prices[r] for r in record["patterns"][a][1])
        ),
    )
    best = record["routes"][index]
    best_cost = (
        sum(rows[a][k] for a, k in enumerate(best))
        + sum(fees[k] for k in set(best))
    )

    variable_plan = tuple(min(row, key=row.get) for row in rows)
    value = (
        sum(rows[a][k] for a, k in enumerate(variable_plan))
        + sum(fees[k] for k in set(variable_plan))
    )
    if value < best_cost:
        best, best_cost = variable_plan, value

    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        smallest = infinity
        for plan in (full, selective):
            value = (
                sum(rows[a][destination] for a, destination in enumerate(plan))
                + sum(fees[destination] for destination in set(plan))
            )
            smallest = min(smallest, value)
            if value < best_cost:
                best, best_cost = plan, value
        ranking.append((smallest, k))
    ranking.sort()

    proposed = {k for _, k in ranking[:24]}
    proposed.update(best)
    proposed.update(variable_plan)
    proposed.add(0)
    proposed = tuple(sorted(proposed))

    for _ in range(min(7, m + 2)):
        current = best
        current_cost = best_cost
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
                if current_cost + delta < best_cost - 1e-10:
                    plan = list(current)
                    plan[a] = k
                    best, best_cost = tuple(plan), current_cost + delta

        # Star moves allow multiple old boxes to disappear simultaneously.
        for k in proposed:
            plan = list(current)
            for old_k, indices in groups.items():
                if old_k == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old_k])
                    for a in indices if k in rows[a]
                ]
                if not eligible:
                    continue

                selected = [a for a, delta in eligible if delta < 0.0]
                selected_delta = sum(
                    delta for _, delta in eligible if delta < 0.0
                )
                if len(selected) == len(indices):
                    selected_delta -= fees[old_k]
                if selected_delta >= 0.0:
                    selected, selected_delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = (
                        sum(delta for _, delta in eligible) - fees[old_k]
                    )
                    if full_delta < selected_delta:
                        selected = list(indices)
                for a in selected:
                    plan[a] = k

            plan = tuple(plan)
            value = (
                sum(rows[a][destination] for a, destination in enumerate(plan))
                + sum(fees[destination] for destination in set(plan))
            )
            if value < best_cost - 1e-10:
                best, best_cost = plan, value

        for closed, indices in groups.items():
            allowed = (set(groups) | {0}) - {closed}
            plan = list(current)
            feasible = True
            for a in indices:
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                plan[a] = min(alternatives, key=rows[a].get)
            if feasible:
                plan = tuple(plan)
                value = (
                    sum(
                        rows[a][destination]
                        for a, destination in enumerate(plan)
                    )
                    + sum(fees[destination] for destination in set(plan))
                )
                if value < best_cost - 1e-10:
                    best, best_cost = plan, value

        if best == current:
            break
    return best


def _si_fit(records, stocks, multiplier, prices, temperature, sweeps):
    # Entropy-smoothed configuration-LP dual. A column is an entire order,
    # with item costs and each actually used facility's per-order box fee.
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

    active = []
    for r, entries in enumerate(links):
        if entries:
            active.append(r)
        else:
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
                            -min(
                                745.0,
                                max(0.0, (values[a] - on_min) / temperature),
                            )
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                745.0,
                                max(0.0, (values[a] - off_min) / temperature),
                            )
                        )
                        for a in off_indices
                    )
                    groups.append((
                        records[d]["mass"],
                        off_min - on_min + old_price,
                        on_weight,
                        off_weight,
                    ))

                low = 0.0
                high = max(
                    temperature,
                    old_price,
                    max(group[1] for group in groups) + 64.0 * temperature,
                )
                for iteration in range(24):
                    trial = 0.0 if iteration == 0 else 0.5 * (low + high)
                    load = 0.0
                    for mass, gap, on_weight, off_weight in groups:
                        z = (gap - trial) / temperature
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
                            probability = numerator / (
                                numerator + off_weight
                            )
                        load += mass * probability

                    if load <= capacity:
                        high = trial
                        if trial == 0.0:
                            break
                    else:
                        low = trial
                new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on_indices, _ in links[r]:
                    for a in on_indices:
                        scores[d][a] += delta

        if largest_change <= max(1e-9, 0.008 * temperature):
            break
    return prices


def _si_law(grid, values, stock, horizon, event_rate, upper_bound):
    # Interpret the fluid marginal-value frontier as an inverse opportunity
    # demand curve. It is a reduced approximation, not raw arrival data.
    # Pooled-adjacent-violators removes nonmonotone coordinate-dual noise.
    if horizon <= 0 or event_rate <= 0.0 or upper_bound <= 0.0:
        return []

    blocks = []
    previous_capacity = 0.0
    previous_value = min(upper_bound, max(0.0, values[0]))

    for multiplier, value in zip(grid, values):
        raw_capacity = multiplier * stock / horizon
        capacity = min(event_rate, raw_capacity)
        value = min(upper_bound, max(0.0, value))

        if raw_capacity > event_rate and raw_capacity > previous_capacity:
            weight = (
                (event_rate - previous_capacity)
                / (raw_capacity - previous_capacity)
            )
            value = previous_value + weight * (value - previous_value)

        width = capacity - previous_capacity
        if width > 0.0:
            # Two quadrature atoms retain more of a sharp scarcity transition.
            for reward in (
                0.75 * previous_value + 0.25 * value,
                0.25 * previous_value + 0.75 * value,
            ):
                mass = 0.5 * width
                blocks.append([mass, mass * reward])
                while (
                    len(blocks) >= 2
                    and blocks[-2][1] * blocks[-1][0]
                    < blocks[-1][1] * blocks[-2][0]
                ):
                    right = blocks.pop()
                    blocks[-1][0] += right[0]
                    blocks[-1][1] += right[1]

        previous_capacity = capacity
        previous_value = value
        if capacity >= event_rate:
            break

    law = []
    for mass, weighted_reward in blocks:
        reward = weighted_reward / mass
        if reward <= max(1e-12, upper_bound * 1e-9):
            continue
        if law and abs(law[-1][0] - reward) <= upper_bound * 0.001:
            old_reward, old_mass = law[-1]
            combined_mass = old_mass + mass
            law[-1] = (
                (old_reward * old_mass + reward * mass) / combined_mass,
                combined_mass,
            )
        else:
            law.append((reward, mass))
    return law


def _si_surface(law, horizons, stock_nodes, work_limit, tail_cache):
    last_horizon = horizons[-1]
    maximum_stock = stock_nodes[-1]
    number_nodes = len(stock_nodes)

    if (
        maximum_stock <= 4000
        and last_horizon * (maximum_stock + len(law)) <= work_limit
    ):
        # Exact Bernoulli-period Bellman recursion for the fitted opportunity
        # law. Zero reward includes no-arrival periods and unused opportunities.
        #
        # M(h,s) = M(h-1,s) + F(M(h-1,s)) - F(M(h-1,s-1)),
        # F(x) = E[(reward-x)+], with F(M(h,0)) defined as zero.
        marginal = [0.0] * (maximum_stock + 1)
        result = []
        next_snapshot = 0

        for h in range(1, last_horizon + 1):
            atom = 0
            probability = 0.0
            weighted_reward = 0.0
            previous_gain = 0.0
            previous_new_value = float("inf")

            for s in range(1, min(maximum_stock, h) + 1):
                old_value = marginal[s]
                while atom < len(law) and law[atom][0] > old_value:
                    reward, mass = law[atom]
                    probability += mass
                    weighted_reward += mass * reward
                    atom += 1

                gain = max(0.0, weighted_reward - probability * old_value)
                new_value = max(0.0, old_value + gain - previous_gain)
                new_value = min(previous_new_value, new_value)
                marginal[s] = new_value
                previous_gain = gain
                previous_new_value = new_value

            if h == horizons[next_snapshot]:
                result.extend(marginal[s] for s in stock_nodes)
                next_snapshot += 1
                if next_snapshot == len(horizons):
                    break
        return result

    # Large state spaces use the stochastic order-statistic approximation:
    # E[value of the s-th best future opportunity].
    # It shares the same fluid limit and is exact for a single reward level.
    result = [0.0] * (len(horizons) * number_nodes)
    cumulative_probability = 0.0

    for a, (reward, mass) in enumerate(law):
        cumulative_probability = min(1.0, cumulative_probability + mass)
        following_reward = law[a + 1][0] if a + 1 < len(law) else 0.0
        reward_increment = max(0.0, reward - following_reward)
        if reward_increment <= 0.0:
            continue
        probability = cumulative_probability

        for g, h in enumerate(horizons):
            key = (h, probability, stock_nodes)
            tails = tail_cache.get(key)
            if tails is None:
                if probability >= 1.0:
                    tails = tuple(1.0 if s <= h else 0.0 for s in stock_nodes)
                elif probability <= 0.0:
                    tails = (0.0,) * number_nodes
                else:
                    mean = h * probability
                    variance = mean * (1.0 - probability)

                    if (
                        variance > 100.0
                        and mean > 20.0
                        and h - mean > 20.0
                    ):
                        # Continuity and first-order skewness correction.
                        sigma = variance ** 0.5
                        computed = []
                        for s in stock_nodes:
                            if s > h:
                                computed.append(0.0)
                                continue
                            z = (s - 0.5 - mean) / sigma
                            x = abs(z)
                            u = 1.0 / (1.0 + 0.2316419 * x)
                            density = (
                                0.3989422804014327
                                * 2.718281828459045 ** (
                                    -min(745.0, 0.5 * x * x)
                                )
                            )
                            small_tail = density * u * (
                                0.319381530 + u * (
                                    -0.356563782 + u * (
                                        1.781477937 + u * (
                                            -1.821255978 + u * 1.330274429
                                        )
                                    )
                                )
                            )
                            tail = small_tail if z >= 0.0 else 1.0 - small_tail
                            tail -= (
                                (1.0 - 2.0 * probability)
                                * (1.0 - z * z)
                                * density / (6.0 * sigma)
                            )
                            computed.append(min(1.0, max(0.0, tail)))
                        tails = tuple(computed)
                    else:
                        # Stable binomial probabilities relative to the mode;
                        # no factorials, huge powers, or underflow at P(N=0).
                        mode = min(h, int((h + 1) * probability))
                        odds = probability / (1.0 - probability)
                        below = [1.0]
                        weight = 1.0
                        k = mode
                        while k > 0:
                            weight *= k / ((h - k + 1) * odds)
                            k -= 1
                            below.append(weight)
                            if weight < 1e-15:
                                break
                        left = mode - len(below) + 1
                        weights = below[::-1]

                        weight = 1.0
                        k = mode
                        while k < h:
                            weight *= (h - k) * odds / (k + 1)
                            k += 1
                            weights.append(weight)
                            if weight < 1e-15:
                                break

                        total = sum(weights)
                        suffix = [0.0] * (len(weights) + 1)
                        for n in range(len(weights) - 1, -1, -1):
                            suffix[n] = suffix[n + 1] + weights[n]
                        right = left + len(weights) - 1

                        tails = tuple(
                            1.0 if s <= left else (
                                0.0 if s > right else suffix[s - left] / total
                            )
                            for s in stock_nodes
                        )

                if len(tail_cache) < 12000:
                    tail_cache[key] = tails

            offset = g * number_nodes
            for n, tail in enumerate(tails):
                result[offset + n] += reward_increment * tail

    return result


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))

    demand_classes = {}
    item_rate = {}
    for q, order in enumerate(inst.order_types):
        items = tuple(sorted(int(i) for i in order))
        if not items:
            continue
        for j in range(J):
            probability = float(inst.lam[q, j])
            if probability <= 0.0:
                continue
            key = (items, j)
            demand_classes[key] = demand_classes.get(key, 0.0) + probability
            for i in items:
                item_rate[i] = item_rate.get(i, 0.0) + probability

    resource_index = {}
    resource_ids = []
    stocks = []
    total_item_stock = {}
    upper_bounds = []
    infinity = float("inf")

    for k in range(1, K):
        for i in sorted(item_rate):
            stock = float(inst.S[k, i])
            if 0.0 < stock < infinity:
                flat_id = k * I + i
                resource_index[flat_id] = len(stocks)
                resource_ids.append(flat_id)
                stocks.append(stock)
                upper_bounds.append(0.0)
                total_item_stock[i] = total_item_stock.get(i, 0.0) + stock

    low = 0.03125
    high = 4.0
    critical = []
    for i, stock in total_item_stock.items():
        expected = horizon * item_rate[i]
        if expected > 0.0:
            ratio = expected / stock
            low = min(low, 0.1 * ratio)
            critical.append(ratio)
    for flat_id, stock in zip(resource_ids, stocks):
        high = max(high, horizon * item_rate[flat_id % I] / stock)
    low = max(1e-9, low)

    grid_values = [
        low, low ** 0.5, 0.125, 0.25, 0.5, 0.75,
        1.0, 1.25, 1.6, 2.0, 3.0, 4.0,
        high ** 0.5, high ** 0.75, high,
    ]
    critical.sort()
    if critical:
        for fraction in (0.25, 0.5, 0.75):
            grid_values.append(critical[int(fraction * (len(critical) - 1))])
    grid = tuple(sorted(set(
        value for value in grid_values if low <= value <= high
    )))

    records = []
    weighted_savings = 0.0
    expected_items = 0.0
    zero_prices = [0.0] * len(stocks)

    if horizon > 0:
        for (items, j), probability in sorted(demand_classes.items()):
            rows = []
            facilities = {0}
            for i in items:
                row = {0: (float(inst.c[0, i, j]), -1)}
                for k in range(1, K):
                    if float(inst.S[k, i]) <= 0.0:
                        continue
                    r = resource_index.get(k * I + i, -1)
                    variable = float(inst.c[k, i, j])
                    row[k] = (variable, r)
                    facilities.add(k)
                    if r >= 0:
                        # Replacing this one unit with fallback gives a valid
                        # upper bound on its marginal inventory value.
                        replacement_bound = (
                            float(inst.c[0, i, j]) - variable
                            + max(0.0, float(inst.b[0, j]))
                            + max(0.0, -float(inst.b[k, j]))
                        )
                        upper_bounds[r] = max(
                            upper_bounds[r], replacement_bound
                        )
                rows.append(row)

            facilities = tuple(sorted(facilities))
            fees = {k: float(inst.b[k, j]) for k in facilities}
            record = {
                "rows": rows,
                "fees": fees,
                "facilities": facilities,
                "mass": horizon * probability,
                "seen": set(),
                "routes": [],
                "patterns": [],
            }
            _si_add(record, (0,) * len(items))
            _si_add(record, tuple(
                min(row, key=lambda k: row[k][0]) for row in rows
            ))

            ranking = []
            for k in facilities:
                if k == 0:
                    continue
                plan = tuple(k if k in row else 0 for row in rows)
                value = (
                    sum(rows[a][destination][0]
                        for a, destination in enumerate(plan))
                    + sum(fees[destination] for destination in set(plan))
                )
                ranking.append((value, k, plan))
            ranking.sort()

            for _, k, plan in ranking[:12]:
                _si_add(record, plan)
                _si_add(record, tuple(
                    k if k in row and row[k][0] < row[0][0] else 0
                    for row in rows
                ))
            _si_add(record, _si_oracle(record, zero_prices))

            lower_bound = (
                sum(min(entry[0] for entry in row.values()) for row in rows)
                + sum(min(0.0, fee) for fee in fees.values())
            )
            weighted_savings += record["mass"] * max(
                0.0, record["patterns"][0][0] - lower_bound
            )
            expected_items += record["mass"] * len(items)
            records.append(record)

    temperature = max(
        1e-7, 0.01 * weighted_savings / max(1e-12, expected_items)
    )
    prices = [0.0] * len(stocks)
    table = [[0.0] * len(stocks) for _ in grid]

    if stocks and records:
        for g in range(len(grid) - 1, -1, -1):
            for _ in range(3):
                work = 0
                for record in records:
                    participating = set()
                    for _, resources in record["patterns"]:
                        participating.update(resources)
                    work += len(participating) * (
                        len(record["patterns"]) + 24
                    )
                sweeps = max(2, min(6, 450000 // max(1, work)))
                prices = _si_fit(
                    records, stocks, grid[g], prices, temperature, sweeps
                )
                added = False
                for record in records:
                    if _si_add(record, _si_oracle(record, prices)):
                        added = True
                if not added:
                    break
            prices = _si_fit(
                records, stocks, grid[g], prices, temperature, 3
            )
            table[g] = list(prices)

        # All capacity regimes see the same enriched configuration pool.
        for g in range(len(grid)):
            table[g] = _si_fit(
                records, stocks, grid[g], table[g], temperature, 3
            )

    active = []
    for r, flat_id in enumerate(resource_ids):
        if horizon <= 0 or stocks[r] < 1.0:
            continue
        law = _si_law(
            grid,
            [row[r] for row in table],
            stocks[r],
            horizon,
            min(1.0, item_rate[flat_id % I]),
            upper_bounds[r],
        )
        if not law:
            continue

        rate = min(1.0, sum(mass for _, mass in law))
        mean = horizon * rate
        deviation = (max(0.0, mean * (1.0 - rate))) ** 0.5
        cap = min(
            int(stocks[r]),
            horizon + 1,
            max(1, int(mean + 7.0 * deviation + 9.0)),
        )
        impact = law[0][0] * min(stocks[r], mean)
        active.append({
            "id": flat_id,
            "law": law,
            "cap": cap,
            "impact": impact,
        })

    if horizon > 0:
        horizon_grid = sorted(set(
            min(horizon, max(1, value))
            for value in (
                1, 2, 4, 8,
                int(0.025 * horizon + 0.5),
                int(0.06 * horizon + 0.5),
                int(0.125 * horizon + 0.5),
                int(0.25 * horizon + 0.5),
                int(0.45 * horizon + 0.5),
                int(0.7 * horizon + 0.5),
                horizon,
            )
        ))
    else:
        horizon_grid = [0]

    # Resource-local square-root quantization preserves small bids while
    # allowing a two-dimensional value surface within the artifact limit.
    node_budget = 14
    while True:
        total_nodes = 0
        for entry in active:
            cap = entry["cap"]
            if cap <= node_budget:
                nodes = tuple(range(1, cap + 1))
            else:
                dense = min(3, node_budget - 2)
                nodes_set = set(range(1, dense + 1))
                remaining = node_budget - dense
                for a in range(1, remaining + 1):
                    nodes_set.add(
                        dense + max(
                            1,
                            int(
                                (cap - dense) * (a / remaining) ** 2 + 0.5
                            ),
                        )
                    )
                nodes = tuple(sorted(nodes_set))
            entry["nodes"] = nodes
            total_nodes += len(nodes)

        estimated_bytes = (
            4000 + 28 * len(active)
            + (len(horizon_grid) + 6) * total_nodes
        )
        if estimated_bytes <= 230000:
            break
        if node_budget > 4:
            node_budget -= 1
        elif len(horizon_grid) > 5:
            horizon_grid = [
                h for a, h in enumerate(horizon_grid)
                if a % 2 == 0 or a == len(horizon_grid) - 1
            ]
        else:
            retained = []
            used_bytes = 4000
            for entry in sorted(
                active, key=lambda entry: entry["impact"], reverse=True
            ):
                needed = (
                    28 + (len(horizon_grid) + 6) * len(entry["nodes"])
                )
                if used_bytes + needed <= 230000:
                    retained.append(entry)
                    used_bytes += needed
            active = retained
            break

    horizon_grid = tuple(horizon_grid)
    active.sort(key=lambda entry: entry["id"])
    work_limit = max(25000, 40000000 // max(1, len(active)))
    tail_cache = {}
    packed = bytearray()
    resource_schema = []

    for entry in active:
        nodes = entry["nodes"]
        values = _si_surface(
            entry["law"], horizon_grid, nodes, work_limit, tail_cache
        )
        scale = max(values, default=0.0)
        if scale <= 0.0:
            continue

        resource_schema.append((int(entry["id"]), nodes, float(scale)))
        for value in values:
            code = int(
                255.0 * (min(1.0, max(0.0, value / scale))) ** 0.5 + 0.5
            )
            packed.append(min(255, max(0, code)))

    return Artifact(
        id="stochastic_inventory_bids",
        description=(
            "Finite-horizon marginal inventory-value surfaces, indexed by "
            "actual remaining periods and live unit stock. Whole-order "
            "configuration optimization first learns fluid scarcity frontiers "
            "with exact item costs and per-order box fees, including fallback. "
            "Monotone inverse frontiers define fitted opportunity laws; "
            "Bernoulli-period inventory Bellman recursions incorporate demand "
            "uncertainty and no-arrival periods. Large state spaces use a "
            "binomial order-statistic approximation. The resulting single "
            "signal is the opportunity cost of consuming one inventory unit."
        ),
        form=(
            "dict with four keys. 'schema': 'stochastic_inventory_bids_v2'. "
            "'horizon_grid': ascending tuple of H integer future-period counts; "
            "normally positive, with (0,) allowed for a zero-length instance. "
            "'resources': tuple of N records sorted by flat_id. Each record "
            "is (flat_id, stock_nodes, price_scale), where flat_id=k*I+i, "
            "I=inst.S.shape[1], k>0; stock_nodes is an ascending tuple of B_r "
            "positive integer live-stock query points; price_scale is a "
            "positive float. 'bid_u8': bytes of length H*sum_r(B_r). "
            "Resource r starts at offset H*sum_{u<r}(B_u). Its byte at "
            "offset+g*B_r+a decodes as "
            "price_scale*(byte/255.0)**2 and estimates "
            "V(horizon_grid[g],stock_nodes[a])"
            "-V(horizon_grid[g],stock_nodes[a]-1), in cost units. "
            "At dispatch use h=max(0,T-t-1), because the current arrival is "
            "already known, and s=S[k,i] BEFORE consuming its unit. "
            "Interpolate linearly in stock count and future-period count; "
            "include the implicit all-zero row at h=0 and clamp h above the "
            "largest stored horizon. For feasible s below the first stock "
            "node use that node; above the last stock node use zero. "
            "The last stock node is initial stock or a negligible-tail cutoff. "
            "Facility 0 and unlisted resources have zero inventory bid; "
            "size pruning retains the largest estimated value impacts. "
            "Add interpolated bids to real-facility item costs when optimizing "
            "the complete current order. They are opportunity costs only: "
            "still charge inst.c for every item and inst.b exactly once for "
            "each facility actually used by that order, including facility 0. "
            "No facility's box fee is ever treated as paid for later orders."
        ),
        data={
            "schema": "stochastic_inventory_bids_v2",
            "horizon_grid": horizon_grid,
            "resources": tuple(resource_schema),
            "bid_u8": bytes(packed),
        },
    )