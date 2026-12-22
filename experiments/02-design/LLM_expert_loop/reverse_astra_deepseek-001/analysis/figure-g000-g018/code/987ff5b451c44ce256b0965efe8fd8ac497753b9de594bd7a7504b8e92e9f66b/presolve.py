# PRESOLVE_PURPOSE: Learn stochastic, finite-horizon marginal inventory values from order-level configuration prices, including every order's shipping costs and every used facility's box fee.
# ARTIFACT_DATA_SCHEMA: dict(schema:str, periods:tuple[int,H], resource_axes:tuple[(resource_id:int, stock_knots:tuple[int,L_r]),N], price_unit:float, bids_u16le:bytes). Resources encode k*I+i. Packed values are resource-major, then period-major, then stock-major; each unsigned little-endian value times price_unit estimates V_r(h,s)-V_r(h,s-1).

def _sv_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False
    resources = []
    cost = 0.0
    for a, k in enumerate(plan):
        variable, resource = record["rows"][a][k]
        cost += variable
        if resource >= 0:
            resources.append(resource)
    cost += sum(record["fees"][k] for k in set(plan))
    record["seen"].add(plan)
    record["routes"].append(plan)
    record["patterns"].append((cost, tuple(resources)))
    return True


def _sv_oracle(record, prices):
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
        if nf <= 13 else infinity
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
            next_states = {}
            for mask, (old_cost, old_plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = old_cost + variable
                    if not (mask & bit):
                        value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        next_states[new_mask] = (
                            value, old_plan + (k,)
                        )
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 45000:
        # A group is a nonempty subset shipped by one facility for this order.
        # With nonnegative fees, repeated groups using one facility can merge.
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
            best = infinity
            chosen = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best = value
                    chosen = group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best
            choices[mask] = chosen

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
    best_cost = (
        sum(rows[a][k] for a, k in enumerate(best_plan))
        + sum(fees[k] for k in set(best_plan))
    )

    variable_plan = tuple(min(row, key=row.get) for row in rows)
    variable_cost = (
        sum(rows[a][k] for a, k in enumerate(variable_plan))
        + sum(fees[k] for k in set(variable_plan))
    )
    if variable_cost < best_cost:
        best_plan, best_cost = variable_plan, variable_cost

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_value = (
            sum(rows[a][v] for a, v in enumerate(full))
            + sum(fees[v] for v in set(full))
        )
        selective_value = (
            sum(rows[a][v] for a, v in enumerate(selective))
            + sum(fees[v] for v in set(selective))
        )
        ranked.append((min(full_value, selective_value), k))
        if full_value < best_cost:
            best_plan, best_cost = full, full_value
        if selective_value < best_cost:
            best_plan, best_cost = selective, selective_value

    ranked.sort()
    candidates = {k for _, k in ranked[:32]}
    candidates.update(variable_plan)
    candidates.update(best_plan)
    candidates.add(0)
    candidates = tuple(sorted(candidates))

    for _ in range(min(7, m + 2)):
        current = best_plan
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
                    proposal = list(current)
                    proposal[a] = k
                    best_plan = tuple(proposal)
                    best_cost = current_cost + delta

        # Star moves can open one box and close several other boxes.
        for k in candidates:
            proposal = list(current)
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
                    selected = []
                    selected_delta = 0.0

                if len(eligible) == len(indices):
                    full_delta = (
                        sum(delta for _, delta in eligible) - fees[old_k]
                    )
                    if full_delta < selected_delta:
                        selected = list(indices)
                        selected_delta = full_delta

                for a in selected:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = (
                sum(rows[a][v] for a, v in enumerate(proposal))
                + sum(fees[v] for v in set(proposal))
            )
            if value < best_cost - 1e-10:
                best_plan, best_cost = proposal, value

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
                value = (
                    sum(rows[a][v] for a, v in enumerate(proposal))
                    + sum(fees[v] for v in set(proposal))
                )
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        if best_plan == current:
            break

    return best_plan


def _sv_load(groups, price, temperature):
    total = 0.0
    scaled_price = price / temperature
    for mass, gap, on_weight, off_weight in groups:
        z = gap - scaled_price
        if z >= 0.0:
            attenuation = 2.718281828459045 ** (-min(z, 745.0))
            probability = on_weight / (
                on_weight + off_weight * attenuation
            )
        else:
            attenuation = 2.718281828459045 ** max(z, -745.0)
            numerator = on_weight * attenuation
            probability = numerator / (numerator + off_weight)
        total += mass * probability
    return total


def _sv_fit(records, stocks, multiplier, prices, temperature, sweeps):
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
        resource_order = active if sweep % 2 == 0 else reversed(active)
        for r in resource_order:
            old_price = prices[r]
            capacity = multiplier * stocks[r]
            maximum_load = sum(
                records[d]["mass"] for d, _, _ in links[r]
            )

            if capacity >= maximum_load:
                new_price = 0.0
            else:
                groups = []
                for d, on_indices, off_indices in links[r]:
                    values = scores[d]
                    on_minimum = min(values[a] for a in on_indices)
                    off_minimum = min(values[a] for a in off_indices)
                    on_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                max(
                                    0.0,
                                    (values[a] - on_minimum) / temperature,
                                ),
                                745.0,
                            )
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                max(
                                    0.0,
                                    (values[a] - off_minimum) / temperature,
                                ),
                                745.0,
                            )
                        )
                        for a in off_indices
                    )
                    groups.append((
                        records[d]["mass"],
                        (off_minimum - on_minimum + old_price)
                        / temperature,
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
                    for _ in range(23):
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

        if largest_change <= max(1e-9, 0.008 * temperature):
            break

    return prices


def _sv_surface(
    multipliers, curve, initial_stock, horizon, item_rate,
    periods, stock_axis, work_limit
):
    # Interpret a nonincreasing fluid bid curve as an inverse demand curve:
    # x * initial_stock / horizon is an effective per-period demand quantile.
    # Probability-weighted isotonic regression removes dual degeneracy and
    # ensures that the resulting one-resource stochastic model is concave.
    blocks = []
    left = 0.0
    rate = min(1.0, max(0.0, item_rate))
    for g, value in enumerate(curve):
        if g + 1 < len(curve):
            right = min(
                rate,
                (multipliers[g] * multipliers[g + 1]) ** 0.5
                * initial_stock / max(1, horizon),
            )
        else:
            right = rate
        right = max(left, right)
        mass = right - left
        left = right
        if mass <= 0.0:
            continue

        blocks.append([mass, mass * max(0.0, value)])
        while len(blocks) >= 2:
            previous = blocks[-2]
            current = blocks[-1]
            if previous[1] / previous[0] >= current[1] / current[0]:
                break
            blocks[-2:] = [[
                previous[0] + current[0],
                previous[1] + current[1],
            ]]

    offers = []
    for mass, weighted_value in blocks:
        value = weighted_value / mass
        if value > 1e-12:
            if offers and abs(value - offers[-1][0]) <= 1e-12:
                offers[-1] = (offers[-1][0], offers[-1][1] + mass)
            else:
                offers.append((value, mass))

    width = len(stock_axis)
    if not offers or horizon <= 0:
        return [0.0] * (len(periods) * width)

    effective_rate = sum(mass for _, mass in offers)
    mean = horizon * effective_rate
    deviation = (mean * max(0.0, 1.0 - effective_rate)) ** 0.5
    capacity = min(
        stock_axis[-1],
        horizon,
        max(1, int(mean + 10.0 * deviation + 16.0)),
    )

    if horizon * capacity <= work_limit:
        # Exact Bernoulli Bellman recursion for the derived offer process.
        #
        # F(z) = sum_l probability_l * max(reward_l - z, 0).
        # M_h(s) = M_{h-1}(s) + F(M_{h-1}(s))
        #                            - F(M_{h-1}(s-1)).
        #
        # Unused probability is a no-offer period, not a removed period.
        marginal = [0.0] * (capacity + 1)
        output = []
        period_index = 0
        if periods and periods[0] == 0:
            output.extend([0.0] * width)
            period_index = 1

        maximum_value = offers[0][0]
        for h in range(1, horizon + 1):
            pointer = 0
            active_probability = 0.0
            active_reward = 0.0
            previous_excess = 0.0
            previous_new = maximum_value

            for s in range(1, min(h, capacity) + 1):
                old = marginal[s]
                while (
                    pointer < len(offers)
                    and offers[pointer][0] > old
                ):
                    reward, probability = offers[pointer]
                    active_probability += probability
                    active_reward += probability * reward
                    pointer += 1
                excess = max(
                    0.0, active_reward - active_probability * old
                )
                new = old + excess - previous_excess
                new = min(previous_new, max(0.0, new))
                marginal[s] = new
                previous_new = new
                previous_excess = excess

            if period_index < len(periods) and h == periods[period_index]:
                output.extend(
                    marginal[s] if s <= capacity else 0.0
                    for s in stock_axis
                )
                period_index += 1

        return output

    # Large-state approximation: the marginal value of the best s realized
    # offers. This is exact for one reward class and a stochastic relaxation
    # for multiple reward classes. It avoids an unbounded O(T * stock) solve.
    # Binomial tails retain the original number of periods.
    layers = []
    cumulative_rate = 0.0
    for a, (reward, probability) in enumerate(offers):
        cumulative_rate = min(1.0, cumulative_rate + probability)
        next_reward = offers[a + 1][0] if a + 1 < len(offers) else 0.0
        increment = max(0.0, reward - next_reward)
        if increment > 0.0:
            layers.append((increment, cumulative_rate))

    output = []
    for h in periods:
        previous_value = offers[0][0]
        for s in stock_axis:
            value = 0.0
            if h > 0 and s <= h:
                for increment, probability in layers:
                    if probability <= 0.0:
                        continue
                    if probability >= 1.0:
                        tail = 1.0
                    else:
                        mu = h * probability
                        failure_mean = h * (1.0 - probability)
                        if mu < 35.0 and probability <= 0.5:
                            term = (1.0 - probability) ** h
                            cdf = term
                            ratio = probability / (1.0 - probability)
                            for count in range(1, min(s, h + 1)):
                                term *= (h - count + 1) * ratio / count
                                cdf += term
                                if cdf >= 1.0 - 1e-14:
                                    break
                            tail = max(0.0, 1.0 - cdf)
                        elif failure_mean < 35.0 and probability >= 0.5:
                            failures_allowed = h - s
                            term = probability ** h
                            cdf = term
                            ratio = (1.0 - probability) / probability
                            for count in range(1, failures_allowed + 1):
                                term *= (h - count + 1) * ratio / count
                                cdf += term
                                if cdf >= 1.0 - 1e-14:
                                    break
                            tail = min(1.0, cdf)
                        else:
                            sd = (
                                h * probability * (1.0 - probability)
                            ) ** 0.5
                            z = (s - 0.5 - mu) / sd
                            if z >= 9.0:
                                tail = 0.0
                            elif z <= -9.0:
                                tail = 1.0
                            else:
                                absolute = abs(z)
                                u = 1.0 / (1.0 + 0.2316419 * absolute)
                                density = (
                                    0.3989422804014327
                                    * 2.718281828459045
                                    ** (-0.5 * absolute * absolute)
                                )
                                positive_tail = density * u * (
                                    0.319381530
                                    + u * (
                                        -0.356563782
                                        + u * (
                                            1.781477937
                                            + u * (
                                                -1.821255978
                                                + u * 1.330274429
                                            )
                                        )
                                    )
                                )
                                tail = (
                                    positive_tail if z >= 0.0
                                    else 1.0 - positive_tail
                                )
                                tail -= (
                                    (1.0 - 2.0 * probability)
                                    * (1.0 - z * z) * density
                                    / (6.0 * sd)
                                )
                                tail = min(1.0, max(0.0, tail))
                    value += increment * tail

            value = min(previous_value, max(0.0, value))
            output.append(value)
            previous_value = value

    return output


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))

    demand_classes = {}
    item_demand = {}
    for q, order in enumerate(inst.order_types):
        items = tuple(sorted(int(i) for i in order))
        if not items:
            continue
        for j in range(J):
            mass = horizon * float(inst.lam[q, j])
            if mass > 0.0:
                key = (items, j)
                demand_classes[key] = demand_classes.get(key, 0.0) + mass

    for (items, _), mass in demand_classes.items():
        for i in items:
            item_demand[i] = item_demand.get(i, 0.0) + mass

    resource_index = {}
    resource_ids = []
    stocks = []
    item_stock = {}
    upper_bounds = []
    high_multiplier = 4.0

    for k in range(1, K):
        for i in sorted(item_demand):
            stock = float(inst.S[k, i])
            if 0.0 < stock < 1e300:
                resource_index[k * I + i] = len(stocks)
                resource_ids.append(k * I + i)
                stocks.append(stock)
                upper_bounds.append(0.0)
                item_stock[i] = item_stock.get(i, 0.0) + stock
                high_multiplier = max(
                    high_multiplier, item_demand[i] / stock
                )

    low_multiplier = 0.0625
    for i, stock in item_stock.items():
        low_multiplier = min(
            low_multiplier, 0.25 * item_demand[i] / stock
        )
    low_multiplier = max(1e-12, low_multiplier)

    # More resolution near the initial capacity-to-demand balance.
    multipliers = tuple(sorted(set((
        low_multiplier,
        (0.25 * low_multiplier) ** 0.5,
        0.25,
        0.4,
        0.6,
        0.8,
        1.0,
        1.25,
        1.6,
        2.0,
        high_multiplier ** 0.5,
        high_multiplier ** 0.75,
        high_multiplier,
    ))))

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
                stock = float(inst.S[k, i])
                if stock <= 0.0:
                    continue
                r = resource_index.get(k * I + i, -1)
                row[k] = (float(inst.c[k, i, j]), r)
                facilities.add(k)
                if r >= 0:
                    # Replacing this one item by fallback is always feasible.
                    # This bounds its true marginal inventory value, including
                    # adding fallback's box and possibly losing a negative fee.
                    bound = (
                        float(inst.c[0, i, j])
                        - float(inst.c[k, i, j])
                        + max(0.0, float(inst.b[0, j]))
                        + max(0.0, -float(inst.b[k, j]))
                    )
                    upper_bounds[r] = max(upper_bounds[r], bound)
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
        _sv_add(
            record,
            tuple(
                min(row, key=lambda k: row[k][0])
                for row in rows
            ),
        )

        ranked = []
        for k in facilities:
            if k == 0:
                continue
            plan = tuple(k if k in row else 0 for row in rows)
            value = (
                sum(rows[a][v][0] for a, v in enumerate(plan))
                + sum(fees[v] for v in set(plan))
            )
            ranked.append((value, k, plan))
        ranked.sort()

        for _, k, plan in ranked[:24]:
            _sv_add(record, plan)
            _sv_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))

        _sv_add(record, _sv_oracle(record, zero_prices))
        fallback_cost = record["patterns"][0][0]
        lower_bound = (
            sum(min(entry[0] for entry in row.values()) for row in rows)
            + sum(min(0.0, fee) for fee in fees.values())
        )
        weighted_savings += mass * max(0.0, fallback_cost - lower_bound)
        expected_items += mass * len(items)
        records.append(record)

    temperature = max(
        1e-7, 0.005 * weighted_savings / max(expected_items, 1e-12)
    )

    table = [None] * len(multipliers)
    prices = [0.0] * len(stocks)

    if records and stocks:
        for g in range(len(multipliers) - 1, -1, -1):
            for _ in range(3):
                work = 0
                for record in records:
                    participating = set()
                    for _, resources in record["patterns"]:
                        participating.update(resources)
                    work += len(participating) * (
                        len(record["patterns"]) + 23
                    )
                sweeps = max(2, min(9, 650000 // max(1, work)))
                prices = _sv_fit(
                    records, stocks, multipliers[g], prices,
                    temperature, sweeps,
                )
                added = False
                for record in records:
                    if _sv_add(record, _sv_oracle(record, prices)):
                        added = True
                if not added:
                    break

            table[g] = list(_sv_fit(
                records, stocks, multipliers[g], prices, temperature, 4
            ))
            prices = list(table[g])

        # All capacity levels benefit from the final shared configuration pool.
        for g, multiplier in enumerate(multipliers):
            table[g] = _sv_fit(
                records, stocks, multiplier, table[g], temperature, 4
            )
            table[g] = [
                min(upper_bounds[r], max(0.0, value))
                for r, value in enumerate(table[g])
            ]
    else:
        table = [[0.0] * len(stocks) for _ in multipliers]

    maxima = [
        max(table[g][r] for g in range(len(multipliers)))
        for r in range(len(stocks))
    ]
    retained = [
        r for r, value in enumerate(maxima)
        if value > max(1e-10, temperature * 0.001)
    ]
    retained.sort(
        key=lambda r: (
            maxima[r]
            * min(stocks[r], item_demand[resource_ids[r] % I]),
            -resource_ids[r],
        ),
        reverse=True,
    )

    periods = tuple(sorted(set(
        min(horizon, max(0, int(round(value))))
        for value in (
            0, 1, 2, 4, 8,
            horizon * 0.03125,
            horizon * 0.0625,
            horizon * 0.125,
            horizon * 0.25,
            horizon * 0.4,
            horizon * 0.6,
            horizon * 0.8,
            horizon,
        )
    )))

    # State knots are interpolation coordinates, not copies of initial stock.
    # Dense small-stock knots resolve the last few units; geometric knots
    # cover larger inventories. States far beyond any plausible demand have
    # negligible marginal value and need no storage.
    maximum_states = {}
    for r in retained:
        i = resource_ids[r] % I
        rate = min(1.0, item_demand[i] / max(1, horizon))
        mean = horizon * rate
        deviation = (mean * max(0.0, 1.0 - rate)) ** 0.5
        maximum_states[r] = max(
            1,
            min(
                int(stocks[r]),
                max(1, horizon),
                max(1, int(mean + 10.0 * deviation + 16.0)),
            ),
        )

    selected_axes = {}
    maximum_knots = 15
    while True:
        selected_axes = {}
        estimated_bytes = 2500
        for r in retained:
            maximum_state = maximum_states[r]
            if maximum_state <= maximum_knots:
                axis = tuple(range(1, maximum_state + 1))
            elif maximum_knots >= 6:
                axis_set = {1, 2, 3, maximum_state}
                remaining = maximum_knots - 3
                for a in range(1, remaining + 1):
                    axis_set.add(max(
                        1,
                        min(
                            maximum_state,
                            int(round(
                                3.0 * (maximum_state / 3.0)
                                ** (a / remaining)
                            )),
                        ),
                    ))
                axis = tuple(sorted(axis_set))
            else:
                axis = tuple(sorted(set(
                    max(
                        1,
                        min(
                            maximum_state,
                            int(round(
                                maximum_state
                                ** (a / (maximum_knots - 1))
                            )),
                        ),
                    )
                    for a in range(maximum_knots)
                )))
            selected_axes[r] = axis
            estimated_bytes += (
                24 + 8 * len(axis) + 2 * len(periods) * len(axis)
            )

        if estimated_bytes <= 220000 or maximum_knots <= 3:
            break
        maximum_knots -= 1

    if estimated_bytes > 220000:
        kept = []
        used_bytes = 2500
        for r in retained:
            axis = selected_axes[r]
            required = 24 + 8 * len(axis) + 2 * len(periods) * len(axis)
            if used_bytes + required <= 220000:
                kept.append(r)
                used_bytes += required
        retained = kept

    retained.sort(key=lambda r: resource_ids[r])
    largest_bid = max((maxima[r] for r in retained), default=0.0)
    price_unit = largest_bid / 65535.0 if largest_bid > 0.0 else 1.0
    work_limit = max(30000, 36000000 // max(1, len(retained)))

    packed = bytearray()
    resource_axes = []
    for r in retained:
        axis = selected_axes[r]
        i = resource_ids[r] % I
        curve = [table[g][r] for g in range(len(multipliers))]
        surface = _sv_surface(
            multipliers,
            curve,
            stocks[r],
            horizon,
            item_demand[i] / max(1, horizon),
            periods,
            axis,
            work_limit,
        )

        # Enforce the value-function shape after approximation/roundoff:
        # marginal values increase with future time and decrease with stock.
        width = len(axis)
        for a in range(len(periods)):
            for z in range(width):
                offset = a * width + z
                value = max(0.0, surface[offset])
                if a > 0:
                    value = max(value, surface[offset - width])
                if z > 0:
                    value = min(value, surface[offset - 1])
                surface[offset] = min(maxima[r], value)

        resource_axes.append((int(resource_ids[r]), axis))
        for value in surface:
            encoded = min(65535, max(0, int(value / price_unit + 0.5)))
            packed.append(encoded & 255)
            packed.append(encoded >> 8)

    return Artifact(
        id="stochastic_inventory_bids",
        description=(
            "Finite-horizon marginal inventory-value surfaces. Order-level "
            "configuration optimization first learns scarcity-adjusted inverse "
            "demand curves with exact per-order shipping and box accounting. "
            "Probability-weighted monotone curves then define effective "
            "Bernoulli opportunity streams. Their marginal values are computed "
            "by finite-horizon Bellman recursion, with a binomial-tail "
            "large-state relaxation when necessary. Unlike a fluid stock-ratio "
            "bid alone, these surfaces distinguish one remaining unit from "
            "many units at the same coverage ratio and account for stochastic "
            "demand and the number of future periods."
        ),
        form=(
            "Exactly five keys. 'schema' is "
            "'stochastic_inventory_marginals_v1'. "
            "'periods' is an ascending tuple of H nonnegative integer future "
            "period counts, including 0 and inst.T. "
            "'resource_axes' is an ascending tuple of N entries "
            "(resource_id, stock_knots); resource_id=k*I+i, "
            "I=inst.S.shape[1], k>0; stock_knots is an ascending tuple of "
            "L_r positive integers. "
            "'price_unit' is a positive float. "
            "'bids_u16le' is bytes of length "
            "2*H*sum_r(L_r). Resource r starts at byte offset "
            "2*H*sum_{u<r}(L_u). Its value at period index a and stock "
            "index z is price_unit times the unsigned little-endian integer "
            "at start+2*(a*L_r+z). "
            "A value estimates V_r(h,s)-V_r(h,s-1), the future opportunity "
            "cost of consuming one unit when pre-consumption stock is s. "
            "At dispatch use h=max(0,T-t-1) and s=S[k,i], NOT s-1. "
            "Interpolate linearly between bracketing period and stock knots. "
            "For h above the last period knot clamp to that knot. "
            "For positive s below the first stock knot use that first knot. "
            "For s above the last stock knot use zero: omitted upper states "
            "are either unreachable or beyond a conservative demand tail. "
            "Facility 0 and unlisted resources have zero inventory bid; "
            "h=0 always has zero bid. "
            "Add these bids to item shipping costs during complete-order "
            "assignment optimization, exclude out-of-stock real facilities, "
            "and still charge inst.b[k,j] once for EACH facility actually "
            "used by the CURRENT order, including fallback. "
            "All demand fitting uses unconditional inst.lam probabilities; "
            "no-arrival periods remain part of the horizon. "
            "The effective-stream decomposition is an approximation to the "
            "network problem, not an alternative simulator cost model."
        ),
        data={
            "schema": "stochastic_inventory_marginals_v1",
            "periods": periods,
            "resource_axes": tuple(resource_axes),
            "price_unit": float(price_unit),
            "bids_u16le": bytes(packed),
        },
    )