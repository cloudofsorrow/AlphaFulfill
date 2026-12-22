# PRESOLVE_PURPOSE: Approximate inventory continuation costs with configuration-fluid shadow-price cuts, preserving per-order box fees.
# ARTIFACT_DATA_SCHEMA: dict: shape=(K,I,R,L) ints; resource_ids=8*R bytes, little-endian uint64 k*I+i; price_unit=float>0; price_codes=2*L*R bytes, row-major little-endian uint16; intercepts=tuple[L] floats. V(S,h)=max_l(h*intercepts[l]-price_unit*sum_r(code[l,r]*S[k_r,i_r])).

def _fluid_add_route(record, assignment):
    assignment = tuple(assignment)
    if assignment in record["seen"]:
        return False

    used = set()
    resources = []
    cost = 0.0
    for position, facility in enumerate(assignment):
        resource, variable_cost = record["choices"][position][facility]
        cost += variable_cost
        used.add(facility)
        if resource >= 0:
            resources.append(resource)

    # Every configuration represents ONE order. Fallback also pays its box fee.
    cost += sum(record["fees"][facility] for facility in used)
    record["patterns"].append((cost, tuple(resources), assignment))
    record["seen"].add(assignment)
    return True


def _fluid_price_order(record, prices):
    choices = record["choices"]
    fees = record["fees"]
    facilities = record["facilities"]
    m = len(choices)

    if not m:
        return ()

    best_pattern = min(
        record["patterns"],
        key=lambda pattern: (
            pattern[0] + sum(prices[r] for r in pattern[1]),
            pattern[2],
        ),
    )
    if record["full"]:
        return best_pattern[2]

    adjusted = []
    for options in choices:
        adjusted.append({
            facility: variable_cost + (prices[r] if r >= 0 else 0.0)
            for facility, (r, variable_cost) in options.items()
        })

    # Exact order-level configuration pricing when subset DP is affordable.
    if m <= 8 and len(facilities) * (3 ** m) <= 24000:
        size = 1 << m
        fallback_sums = [0.0] * size
        dp = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            position = bit.bit_length() - 1
            fallback_sums[mask] = (
                fallback_sums[mask ^ bit] + adjusted[position][0]
            )
            dp[mask] = fallback_sums[mask] + fees[0]

        history = []
        infinity = float("inf")
        for facility in facilities:
            if facility == 0:
                continue

            available = 0
            for position in range(m):
                if facility in adjusted[position]:
                    available |= 1 << position
            if not available:
                continue

            subset_sums = [0.0] * size
            for mask in range(1, size):
                bit = mask & -mask
                position = bit.bit_length() - 1
                subset_sums[mask] = (
                    subset_sums[mask ^ bit]
                    + adjusted[position].get(facility, infinity)
                )

            next_dp = dp[:]
            take = [0] * size
            box_fee = fees[facility]
            for mask in range(1, size):
                allowed = mask & available
                subset = allowed
                best = next_dp[mask]
                best_subset = 0
                while subset:
                    value = dp[mask ^ subset] + subset_sums[subset] + box_fee
                    if value < best:
                        best = value
                        best_subset = subset
                    subset = (subset - 1) & allowed
                next_dp[mask] = best
                take[mask] = best_subset
            dp = next_dp
            history.append((facility, take))

        assignment = [0] * m
        mask = size - 1
        for facility, take in reversed(history):
            subset = take[mask]
            remaining_subset = subset
            while remaining_subset:
                bit = remaining_subset & -remaining_subset
                assignment[bit.bit_length() - 1] = facility
                remaining_subset ^= bit
            mask ^= subset
        return tuple(assignment)

    # For large orders, generate feasible configurations by deterministic
    # facility-consolidation descent. Their costs remain exact; only the
    # configuration search is restricted.
    cheapest_items = tuple(
        min(options, key=lambda k: (options[k], k))
        for options in adjusted
    )
    best_assignment = best_pattern[2]
    best_value = best_pattern[0] + sum(prices[r] for r in best_pattern[1])

    for start in (best_assignment, cheapest_items):
        current = list(start)
        for _ in range(8):
            groups = {}
            for position, facility in enumerate(current):
                groups.setdefault(facility, []).append(position)

            best_change = -1e-10
            best_target = None
            best_moves = ()

            for target in facilities:
                moves = []
                change = 0.0
                cheapest_nonempty = None

                for source, positions in groups.items():
                    if source == target:
                        continue

                    feasible = [
                        position for position in positions
                        if target in adjusted[position]
                    ]
                    if not feasible:
                        continue

                    deltas = {
                        position: (
                            adjusted[position][target]
                            - adjusted[position][source]
                        )
                        for position in feasible
                    }
                    negative = [
                        position for position in feasible
                        if deltas[position] < 0.0
                    ]

                    subsets = []
                    if negative:
                        subsets.append(tuple(negative))
                    else:
                        position = min(
                            feasible, key=lambda p: (deltas[p], p)
                        )
                        subsets.append((position,))

                    if len(feasible) == len(positions):
                        subsets.append(tuple(feasible))

                    # A negative source box fee can favor leaving an item there.
                    if len(negative) == len(positions) and len(negative) > 1:
                        leave = max(
                            negative, key=lambda p: (deltas[p], p)
                        )
                        subsets.append(tuple(
                            position for position in negative
                            if position != leave
                        ))

                    group_change = 0.0
                    group_moves = ()
                    for subset in subsets:
                        delta = sum(deltas[position] for position in subset)
                        if len(subset) == len(positions):
                            delta -= fees[source]

                        if (
                            cheapest_nonempty is None
                            or delta < cheapest_nonempty[0]
                        ):
                            cheapest_nonempty = (delta, subset)

                        if delta < group_change:
                            group_change = delta
                            group_moves = subset

                    change += group_change
                    moves.extend(group_moves)

                if moves:
                    if target not in groups:
                        change += fees[target]
                elif (
                    target not in groups
                    and fees[target] < 0.0
                    and cheapest_nonempty is not None
                ):
                    change = cheapest_nonempty[0] + fees[target]
                    moves = list(cheapest_nonempty[1])
                else:
                    continue

                if change < best_change:
                    best_change = change
                    best_target = target
                    best_moves = tuple(moves)

            if best_target is None:
                break
            for position in best_moves:
                current[position] = best_target

        used = set(current)
        value = (
            sum(adjusted[position][facility]
                for position, facility in enumerate(current))
            + sum(fees[facility] for facility in used)
        )
        if value < best_value:
            best_value = value
            best_assignment = tuple(current)

    return best_assignment


def _fluid_evaluate(records, capacities, multipliers, x, epsilon):
    prices = [
        coordinate * multiplier
        for coordinate, multiplier in zip(x, multipliers)
    ]
    objective = sum(
        capacity * price for capacity, price in zip(capacities, prices)
    )
    gradient = [
        capacity * multiplier
        for capacity, multiplier in zip(capacities, multipliers)
    ]

    for record in records:
        patterns = record["patterns"]
        values = [
            cost + sum(prices[r] for r in resources)
            for cost, resources, _ in patterns
        ]
        minimum = min(values)

        # Quadratic simplex smoothing stabilizes the dual optimization.
        # It is NOT included in configuration costs or exported intercepts.
        eligible = sorted(
            (value - minimum, index)
            for index, value in enumerate(values)
            if value - minimum < epsilon
        )

        total = epsilon
        count = 0
        for delta, _ in eligible:
            if count and delta >= total / count:
                break
            total += delta
            count += 1
        threshold = total / count

        smoothed_minimum = minimum
        probability = record["probability"]
        for delta, index in eligible[:count]:
            weight = max(0.0, (threshold - delta) / epsilon)
            smoothed_minimum += (
                weight * delta + 0.5 * epsilon * weight * weight
            )
            flow = probability * weight
            for resource in patterns[index][1]:
                gradient[resource] -= flow * multipliers[resource]

        objective -= probability * smoothed_minimum

    return objective, gradient


def _fluid_optimize(
    records, capacities, multipliers, epsilon, initial, iterations, max_order
):
    if not capacities:
        return []

    x = [
        price / multiplier
        for price, multiplier in zip(initial, multipliers)
    ]
    y = x[:]
    best_x = x[:]
    best_objective, _ = _fluid_evaluate(
        records, capacities, multipliers, x, epsilon
    )
    momentum = 1.0
    step = epsilon / max(2.0, 2.0 * max_order)

    for iteration in range(iterations):
        value_y, gradient_y = _fluid_evaluate(
            records, capacities, multipliers, y, epsilon
        )
        step *= 1.25

        while True:
            candidate = [
                max(0.0, coordinate - step * gradient)
                for coordinate, gradient in zip(y, gradient_y)
            ]
            delta = [
                new - old for new, old in zip(candidate, y)
            ]
            candidate_value, _ = _fluid_evaluate(
                records, capacities, multipliers, candidate, epsilon
            )
            quadratic_bound = (
                value_y
                + sum(g * d for g, d in zip(gradient_y, delta))
                + sum(d * d for d in delta) / (2.0 * step)
            )
            tolerance = 1e-11 * max(1.0, abs(value_y))
            if candidate_value <= quadratic_bound + tolerance:
                break
            step *= 0.5
            if step < 1e-30:
                return [
                    coordinate * multiplier
                    for coordinate, multiplier in zip(best_x, multipliers)
                ]

        if candidate_value < best_objective:
            best_objective = candidate_value
            best_x = candidate[:]

        movement = [
            new - old for new, old in zip(candidate, x)
        ]
        restart = sum(
            (old_y - new) * change
            for old_y, new, change in zip(y, candidate, movement)
        ) > 0.0

        if restart:
            momentum = 1.0
            next_y = candidate[:]
        else:
            next_momentum = (
                1.0 + (1.0 + 4.0 * momentum * momentum) ** 0.5
            ) / 2.0
            extrapolation = (momentum - 1.0) / next_momentum
            next_y = [
                new + extrapolation * change
                for new, change in zip(candidate, movement)
            ]
            momentum = next_momentum

        x = candidate
        y = next_y

        if iteration >= 10:
            movement_squared = sum(change * change for change in movement)
            if movement_squared <= 1e-13 * (
                1.0 + sum(coordinate * coordinate for coordinate in x)
            ):
                break

    return [
        coordinate * multiplier
        for coordinate, multiplier in zip(best_x, multipliers)
    ]


def _fluid_fit_cut(
    records, capacities, multipliers, epsilon, initial, iterations, max_order
):
    prices = list(initial)
    for refinement in range(3):
        count = iterations if refinement == 0 else max(12, iterations // 2)
        prices = _fluid_optimize(
            records, capacities, multipliers, epsilon,
            prices, count, max_order
        )

        added = False
        for record in records:
            if not record["full"]:
                assignment = _fluid_price_order(record, prices)
                if _fluid_add_route(record, assignment):
                    added = True
        if not added:
            break
    return prices


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(1.0, float(inst.T))

    # Rates are unconditional per-period probabilities. In particular, they
    # are not renormalized by the probability that an arrival occurs.
    arrivals = []
    item_rates = [0.0] * I
    for q, order in enumerate(inst.order_types):
        items = tuple(int(item) for item in order)
        for j in range(J):
            probability = float(inst.lam[q, j])
            if probability > 0.0:
                arrivals.append((items, j, probability))
                for item in items:
                    item_rates[item] += probability

    resources = []
    resource_index = {}
    capacities = []
    multipliers = []
    for facility in range(1, K):
        for item in range(I):
            stock = float(inst.S[facility, item])
            if stock >= 1.0 and item_rates[item] > 0.0:
                resource_index[(facility, item)] = len(resources)
                resources.append((facility, item))
                capacities.append(stock / horizon)
                multipliers.append(
                    1.0 / max(item_rates[item], 1e-12) ** 0.5
                )

    resource_count = len(resources)
    zero_prices = [0.0] * resource_count
    records = []
    savings_scale = 0.0
    cost_magnitude = 0.0
    arrival_mass = 0.0
    max_order = 1

    for items, region, probability in arrivals:
        choices = []
        available_facilities = {0}
        for item in items:
            options = {0: (-1, float(inst.c[0, item, region]))}
            for facility in range(1, K):
                resource = resource_index.get((facility, item))
                if resource is not None:
                    options[facility] = (
                        resource, float(inst.c[facility, item, region])
                    )
                    available_facilities.add(facility)
            choices.append(options)

        facilities = tuple(sorted(available_facilities))
        fees = {
            facility: float(inst.b[facility, region])
            for facility in facilities
        }
        combinations = 1
        for options in choices:
            combinations *= len(options)
            if combinations > 128:
                break

        record = {
            "probability": probability,
            "choices": tuple(choices),
            "fees": fees,
            "facilities": facilities,
            "patterns": [],
            "seen": set(),
            "full": combinations <= 128,
        }

        _fluid_add_route(record, (0,) * len(items))
        fallback_cost = record["patterns"][0][0]

        if record["full"]:
            assignments = [()]
            for options in choices:
                assignments = [
                    prefix + (facility,)
                    for prefix in assignments
                    for facility in options
                ]
            for assignment in assignments:
                _fluid_add_route(record, assignment)
        else:
            for facility in facilities:
                if facility:
                    _fluid_add_route(
                        record,
                        tuple(
                            facility if facility in options else 0
                            for options in choices
                        ),
                    )
            _fluid_add_route(
                record,
                tuple(
                    min(options, key=lambda k: (options[k][1], k))
                    for options in choices
                ),
            )
            _fluid_add_route(
                record, _fluid_price_order(record, zero_prices)
            )

        minimum_cost = min(pattern[0] for pattern in record["patterns"])
        savings_scale += probability * max(
            0.0, fallback_cost - minimum_cost
        )
        cost_magnitude += (
            probability * 0.5 * (abs(fallback_cost) + abs(minimum_cost))
        )
        arrival_mass += probability
        max_order = max(max_order, len(items))
        records.append(record)

    denominator = max(arrival_mass, 1e-12)
    epsilon = max(
        1e-7,
        0.015 * savings_scale / denominator,
        1e-8 * cost_magnitude / denominator,
    )
    pattern_count = sum(len(record["patterns"]) for record in records)
    iterations = max(
        24, min(72, 1800000 // max(1, pattern_count))
    )

    # The zero-price cut supplies the unconstrained per-period cost and
    # guarantees V(S, 0) == 0 for nonnegative real inventory.
    price_bank = [zero_prices[:]]
    baseline_prices = zero_prices[:]

    if resource_count and records:
        warm_start = zero_prices[:]
        for factor in (4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.0):
            scaled_capacities = [
                factor * capacity for capacity in capacities
            ]
            warm_start = _fluid_fit_cut(
                records, scaled_capacities, multipliers, epsilon,
                warm_start, iterations, max_order
            )
            price_bank.append(warm_start[:])
            if factor == 1.0:
                baseline_prices = warm_start[:]

        # Additional fluid sensitivity cuts represent uneven depletion,
        # rather than assuming that every facility loses stock proportionally.
        maximum_prices = [
            max(prices[r] for prices in price_bank)
            for r in range(resource_count)
        ]
        facility_scores = {}
        item_scores = {}
        for r, (facility, item) in enumerate(resources):
            score = maximum_prices[r] * min(
                capacities[r], item_rates[item]
            )
            facility_scores[facility] = (
                facility_scores.get(facility, 0.0) + score
            )
            item_scores[item] = item_scores.get(item, 0.0) + score

        important_facilities = sorted(
            (facility for facility, score in facility_scores.items()
             if score > 0.0),
            key=lambda facility: (-facility_scores[facility], facility),
        )[:4]
        important_items = sorted(
            (item for item, score in item_scores.items() if score > 0.0),
            key=lambda item: (-item_scores[item], item),
        )[:2]

        for facility in important_facilities:
            stressed = [
                capacity * (0.25 if resources[r][0] == facility else 1.0)
                for r, capacity in enumerate(capacities)
            ]
            price_bank.append(_fluid_fit_cut(
                records, stressed, multipliers, epsilon,
                baseline_prices, iterations, max_order
            ))

        for item in important_items:
            stressed = [
                capacity * (0.25 if resources[r][1] == item else 1.0)
                for r, capacity in enumerate(capacities)
            ]
            price_bank.append(_fluid_fit_cut(
                records, stressed, multipliers, epsilon,
                baseline_prices, iterations, max_order
            ))

    # Bounded, dependency-free serialization. The coefficient payload is at
    # most 220000 bytes, leaving ample room below the full Artifact limit.
    maximum_prices = [
        max(prices[r] for prices in price_bank)
        for r in range(resource_count)
    ]
    selected = [
        r for r in range(resource_count) if maximum_prices[r] > 0.0
    ]
    maximum_resources = 220000 // (8 + 2 * len(price_bank))

    if len(selected) > maximum_resources:
        selected = sorted(
            selected,
            key=lambda r: (
                -maximum_prices[r] * (
                    horizon * min(
                        capacities[r], item_rates[resources[r][1]]
                    )
                ) ** 0.5,
                r,
            ),
        )[:maximum_resources]
    selected.sort()

    largest_price = max(
        (maximum_prices[r] for r in selected), default=0.0
    )
    price_unit = largest_price / 65535.0 if largest_price > 0.0 else 1.0

    packed_rows = []
    quantized_prices = []
    seen_rows = set()
    for prices in price_bank:
        codes = [
            min(65535, max(0, int(prices[r] / price_unit + 0.5)))
            for r in selected
        ]
        packed = b"".join(code.to_bytes(2, "little") for code in codes)
        if packed in seen_rows:
            continue
        seen_rows.add(packed)
        packed_rows.append(packed)

        decoded = [0.0] * resource_count
        for r, code in zip(selected, codes):
            decoded[r] = code * price_unit
        quantized_prices.append(decoded)

    # Reprice after quantization and resource truncation. Exported intercepts
    # use ONLY actual configuration costs, never the numerical regularizer.
    for prices in quantized_prices:
        for record in records:
            if not record["full"]:
                _fluid_add_route(
                    record, _fluid_price_order(record, prices)
                )

    intercepts = []
    for prices in quantized_prices:
        intercept = 0.0
        for record in records:
            intercept += record["probability"] * min(
                cost + sum(prices[r] for r in route_resources)
                for cost, route_resources, _ in record["patterns"]
            )
        intercepts.append(float(intercept))

    resource_ids = b"".join(
        (resources[r][0] * I + resources[r][1]).to_bytes(8, "little")
        for r in selected
    )

    return Artifact(
        id="fluid_value_cuts",
        description=(
            "Max-affine deterministic-fluid continuation-cost approximation "
            "built from inventory shadow prices and feasible order "
            "configurations. Configuration costs charge every item and each "
            "used facility's box fee once per order, including fallback. "
            "Use true current-order cost plus V(S-consumption, T-t-1) to "
            "value an allocation. Demand rates are unconditional per period. "
            "Small-order pricing is exact; large-order configuration search "
            "is restricted and deterministic."
        ),
        form=(
            "dict with exactly five keys: "
            "shape: tuple of Python ints (K,I,R,L), with K including fallback; "
            "resource_ids: bytes of length 8*R, containing sorted little-endian "
            "uint64 flattened real-resource IDs k*I+i; "
            "price_unit: positive Python float; "
            "price_codes: bytes of length 2*L*R, little-endian uint16 "
            "coefficients in row-major (L,R) order; "
            "intercepts: tuple of L Python floats, expected cost per period. "
            "Decode code[l,r] with int.from_bytes at offset 2*(l*R+r). "
            "For nonnegative real stock and h>=0, "
            "V(S,h)=max_l(h*intercepts[l]-price_unit*"
            "sum_r(code[l,r]*S[k_r,i_r])). "
            "Omitted resources have zero coefficients; never include S[0,:]. "
            "The first coefficient row is zero, so V(S,0)=0. "
            "For a current allocation, use its post-allocation stock and "
            "h=max(0,T-t-1). The cuts are a restricted-configuration fluid "
            "surrogate, not an exact stochastic value function."
        ),
        data={
            "shape": (K, I, len(selected), len(packed_rows)),
            "resource_ids": resource_ids,
            "price_unit": float(price_unit),
            "price_codes": b"".join(packed_rows),
            "intercepts": tuple(intercepts),
        },
    )