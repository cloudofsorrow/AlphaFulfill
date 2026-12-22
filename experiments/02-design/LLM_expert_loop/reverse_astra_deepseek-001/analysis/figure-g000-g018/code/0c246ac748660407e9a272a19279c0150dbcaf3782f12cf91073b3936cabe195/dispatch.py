# DISPATCH_STRATEGY: Minimize exact per-order shipping and box costs plus a
# demand-variance-smoothed continuation potential built from the artifact's
# max-affine cuts. Mean-preserving nonnegative demand shocks soften fluid
# stockout cliffs. Exact small-space search, shadow-price subset DP, convex
# supporting-price iterations, and order-level consolidation refine allocations.
# Missing or invalid artifacts explicitly use feasible current-cost optimization.

def _af_normal(x):
    if x <= -9.0:
        return 0.0, 0.0
    if x >= 9.0:
        return 1.0, 0.0
    density = 0.3989422804014327 * (
        2.718281828459045 ** (-0.5 * x * x)
    )
    z = abs(x)
    a = 1.0 / (1.0 + 0.2316419 * z)
    tail = density * a * (
        0.319381530 + a * (
            -0.356563782 + a * (
                1.781477937 + a * (-1.821255978 + a * 1.330274429)
            )
        )
    )
    return (tail if x < 0.0 else 1.0 - tail), density


def _af_decode(data, K, I, S, items, h):
    if type(data) is not dict:
        return None
    shape = data.get("shape")
    if (
        type(shape) is not tuple or len(shape) != 4
        or any(type(v) is not int for v in shape)
    ):
        return None
    aK, aI, R, L = shape
    if (
        aK != K or aI != I or I < 1
        or R < 0 or R > (K - 1) * I
        or L < 1 or L > 32
        or R * (8 + 2 * L) > 220000
    ):
        return None

    ids = data.get("resource_ids")
    codes = data.get("price_codes")
    unit = data.get("price_unit")
    intercepts = data.get("intercepts")
    infinity = float("inf")
    if (
        type(ids) is not bytes or len(ids) != 8 * R
        or type(codes) is not bytes or len(codes) != 2 * L * R
        or type(unit) is not float or not 0.0 < unit < infinity
        or not unit * 65535.0 * max(1, len(items)) < infinity
        or type(intercepts) is not tuple or len(intercepts) != L
        or any(
            type(v) is not float or not -infinity < v < infinity
            for v in intercepts
        )
        or any(codes[:2 * R])
    ):
        return None

    tolerance = 1e-8 * max(1.0, abs(intercepts[0]))
    if any(v < intercepts[0] - tolerance for v in intercepts):
        return None

    wanted = set(items)
    stocks = []
    resource_items = []
    targets = []
    prices = {}
    peaks = {}
    previous = I - 1

    for r in range(R):
        offset = 8 * r
        resource = int.from_bytes(ids[offset:offset + 8], "little")
        if resource <= previous or resource >= K * I:
            return None
        previous = resource
        facility, item = divmod(resource, I)
        stock = float(S[facility, item])
        if not -infinity < stock < infinity:
            return None
        stocks.append(max(0.0, stock))
        resource_items.append(item)
        if item not in peaks:
            peaks[item] = [0] * L
        if item in wanted and stock >= 1.0:
            targets.append(resource)
            prices[resource] = [0.0] * L
        else:
            targets.append(-1)

    if h == 0:
        return [0.0], {}, [0.0]

    bases = []
    for ell in range(L):
        offset = 2 * ell * R
        charge = 0.0
        for r in range(R):
            start = offset + 2 * r
            code = int.from_bytes(codes[start:start + 2], "little")
            charge += code * stocks[r]
            resource = targets[r]
            if resource >= 0:
                prices[resource][ell] = unit * code
            peak = peaks[resource_items[r]]
            if code > peak[ell]:
                peak[ell] = code
        base = h * intercepts[ell] - unit * charge
        if not -infinity < base < infinity:
            return None
        bases.append(base)

    # Estimate the variability of each cut's nonnegative demand-cost uplift.
    # These are unconditional period probabilities: no-arrival periods have
    # zero exposure and are not removed from the horizon.
    probabilities = inst.lam.sum(axis=1)
    Q = len(inst.order_types)
    if Q <= 96:
        samples = [
            (q, float(probabilities[q]))
            for q in range(Q) if probabilities[q] > 0.0
        ]
    else:
        mass = float(probabilities.sum())
        samples_by_type = {}
        if mass > 0.0:
            step = mass / 96.0
            cursor = 0
            cumulative = float(probabilities[0])
            for s in range(96):
                target = (s + 0.5) * step
                while cursor + 1 < Q and cumulative < target:
                    cursor += 1
                    cumulative += float(probabilities[cursor])
                samples_by_type[cursor] = (
                    samples_by_type.get(cursor, 0.0) + step
                )
        samples = list(samples_by_type.items())

    means = [0.0] * L
    seconds = [0.0] * L
    for order_type, probability in samples:
        exposure = [0.0] * L
        for item in inst.order_types[order_type]:
            peak = peaks.get(int(item))
            if peak is not None:
                for ell in range(1, L):
                    exposure[ell] += peak[ell]
        for ell in range(1, L):
            value = exposure[ell]
            means[ell] += probability * value
            seconds[ell] += probability * value * value

    noise = [0.0] * L
    for ell in range(1, L):
        uplift = max(0.0, intercepts[ell] - intercepts[0])
        if not uplift < infinity:
            return None
        mean = means[ell]
        variance = max(0.0, seconds[ell] - mean * mean)
        if uplift <= 0.0 or mean <= 0.0 or variance <= 0.0:
            continue

        sigma = uplift * ((h * variance) ** 0.5 / mean)
        expected_uplift = h * uplift
        if not (
            0.0 <= sigma < infinity
            and 0.0 <= expected_uplift < infinity
        ):
            return None
        if sigma == 0.0:
            continue
        noise[ell] = sigma

        # A Gaussian approximation must not invent extra expected demand
        # when future demand is rare. Match the mean of its positive part.
        # The zero-price cut supplies the corresponding nonnegative floor.
        ratio = expected_uplift / sigma
        if ratio < 4.0:
            low, high = -9.0, max(0.0, ratio)
            for _ in range(20):
                middle = 0.5 * (low + high)
                cdf, density = _af_normal(middle)
                if middle * cdf + density < ratio:
                    low = middle
                else:
                    high = middle
            correction = sigma * (0.5 * (low + high) - ratio)
            bases[ell] += min(0.0, correction)

    baseline = max(bases)
    bases = [value - baseline for value in bases]
    if any(not -infinity < value < infinity for value in bases):
        return None

    return bases, prices, noise


def _af_value(route, options, fees, bases, noise):
    values = list(bases)
    cost = 0.0
    if route is not None:
        used = set()
        for position, facility in enumerate(route):
            variable, prices = options[position][facility]
            cost += variable
            used.add(facility)
            for ell in range(len(values)):
                values[ell] += prices[ell]
        # This set belongs only to the current order. Fallback pays a box too.
        cost += sum(fees[facility] for facility in used)

    L = len(values)
    weights = [0.0] * L
    if noise[-1] == 0.0:
        active = max(range(L), key=lambda ell: values[ell])
        weights[active] = 1.0
        return cost + values[active], cost, values, weights

    # Integrate the upper envelope of affine functions of a common standard
    # normal demand shock. Noise slopes are sorted once by dispatch.
    hull = []
    starts = []
    for ell in range(L):
        if hull and noise[ell] == noise[hull[-1]]:
            if values[ell] <= values[hull[-1]]:
                continue
            hull.pop()
            starts.pop()

        crossing = -float("inf")
        while hull:
            old = hull[-1]
            crossing = (
                (values[old] - values[ell]) / (noise[ell] - noise[old])
            )
            if crossing > starts[-1]:
                break
            hull.pop()
            starts.pop()
        if not hull:
            crossing = -float("inf")
        hull.append(ell)
        starts.append(crossing)

    expectation = 0.0
    low_cdf, low_density = 0.0, 0.0
    for position, ell in enumerate(hull):
        if position + 1 == len(hull):
            high_cdf, high_density = 1.0, 0.0
        else:
            high_cdf, high_density = _af_normal(starts[position + 1])
        probability = max(0.0, high_cdf - low_cdf)
        weights[ell] = probability
        expectation += (
            probability * values[ell]
            + noise[ell] * (low_density - high_density)
        )
        low_cdf, low_density = high_cdf, high_density

    return cost + expectation, cost, values, weights


def _af_refine(route, options, fees, bases, noise, rounds=6, budget=40000):
    current = tuple(route)
    L = len(bases)
    facilities = sorted({k for row in options for k in row})
    remaining = min(2500, max(64, budget // max(1, L)))

    for _ in range(rounds):
        value, cost, cut_values, weights = _af_value(
            current, options, fees, bases, noise
        )
        tolerance = 1e-9 * max(1.0, abs(value))
        groups = {}
        for position, facility in enumerate(current):
            groups.setdefault(facility, []).append(position)
        counts = {facility: len(positions) for facility, positions in groups.items()}
        adjusted = [
            {
                facility: variable + sum(
                    weight * price for weight, price in zip(weights, prices)
                )
                for facility, (variable, prices) in row.items()
            }
            for row in options
        ]

        proposals = []

        # Consolidation proposals cross barriers created by per-order boxes.
        for target in facilities:
            all_moves = []
            guided = []
            cheapest_nonempty = None
            for source, positions in groups.items():
                if source == target:
                    continue
                feasible = [p for p in positions if target in options[p]]
                if not feasible:
                    continue
                all_moves.extend((p, target) for p in feasible)
                deltas = {
                    p: adjusted[p][target] - adjusted[p][source]
                    for p in feasible
                }
                negative = [p for p in feasible if deltas[p] < 0.0]
                variants = []
                if negative:
                    variants.append(negative)
                else:
                    variants.append([min(feasible, key=lambda p: deltas[p])])
                if len(feasible) == len(positions):
                    variants.append(feasible)
                if (
                    fees[source] < 0.0
                    and len(negative) == len(positions)
                    and len(negative) > 1
                ):
                    leave = max(negative, key=lambda p: deltas[p])
                    variants.append([p for p in negative if p != leave])

                best_delta = 0.0
                selected = ()
                for subset in variants:
                    delta = sum(deltas[p] for p in subset)
                    if len(subset) == len(positions):
                        delta -= fees[source]
                    moves = tuple((p, target) for p in subset)
                    if cheapest_nonempty is None or delta < cheapest_nonempty[0]:
                        cheapest_nonempty = (delta, moves)
                    if delta < best_delta:
                        best_delta, selected = delta, moves
                guided.extend(selected)

                if len(feasible) == len(positions) and len(positions) > 1:
                    proposals.append(tuple((p, target) for p in positions))

            if all_moves:
                proposals.append(tuple(all_moves))
            if guided:
                proposals.append(tuple(guided))
            elif target not in groups and fees[target] < 0.0:
                if cheapest_nonempty is not None:
                    proposals.append(cheapest_nonempty[1])
            if len(proposals) >= remaining:
                break

        # Close one box by distributing its items among several other boxes.
        if len(proposals) < remaining:
            for source, positions in groups.items():
                if len(positions) < 2:
                    continue
                opened = set(groups)
                opened.remove(source)
                moves = []
                for position in sorted(positions, key=lambda p: len(options[p])):
                    candidates = [
                        facility for facility in options[position]
                        if facility != source
                    ]
                    if not candidates:
                        moves = []
                        break
                    target = min(
                        candidates,
                        key=lambda k: (
                            adjusted[position][k]
                            + (0.0 if k in opened else fees[k]),
                            k,
                        ),
                    )
                    moves.append((position, target))
                    opened.add(target)
                if moves:
                    proposals.append(tuple(moves))
                if len(proposals) >= remaining:
                    break

        if len(proposals) < remaining:
            for position, source in enumerate(current):
                for target in options[position]:
                    if target != source:
                        proposals.append(((position, target),))
                        if len(proposals) >= remaining:
                            break
                if len(proposals) >= remaining:
                    break

        # Exchanges can balance continuation exposure without opening boxes.
        if len(current) <= 32 and len(proposals) < remaining:
            for a in range(len(current)):
                for b in range(a + 1, len(current)):
                    ka, kb = current[a], current[b]
                    if (
                        ka != kb and kb in options[a] and ka in options[b]
                    ):
                        proposals.append(((a, kb), (b, ka)))
                    if len(proposals) >= remaining:
                        break
                if len(proposals) >= remaining:
                    break

        best_value = value
        best_moves = None
        seen = set()
        for moves in proposals[:remaining]:
            remaining -= 1
            key = tuple(sorted(moves))
            if key in seen:
                continue
            seen.add(key)
            trial_values = list(cut_values)
            change = 0.0
            changes = {}
            for position, target in moves:
                source = current[position]
                old_variable, old_prices = options[position][source]
                new_variable, new_prices = options[position][target]
                change += new_variable - old_variable
                changes[source] = changes.get(source, 0) - 1
                changes[target] = changes.get(target, 0) + 1
                for ell in range(L):
                    trial_values[ell] += new_prices[ell] - old_prices[ell]
            for facility, delta in changes.items():
                before = counts.get(facility, 0)
                after = before + delta
                if before == 0 and after > 0:
                    change += fees[facility]
                elif before > 0 and after == 0:
                    change -= fees[facility]

            # Convex supporting-price lower bound safely rejects bad moves.
            lower = value + change + sum(
                weights[ell] * (trial_values[ell] - cut_values[ell])
                for ell in range(L)
            )
            if lower >= best_value - tolerance:
                continue
            continuation = _af_value(
                None, (), (), trial_values, noise
            )[0]
            candidate_value = cost + change + continuation
            if candidate_value < best_value - tolerance:
                best_value = candidate_value
                best_moves = moves

        if best_moves is None:
            break
        trial = list(current)
        for position, target in best_moves:
            trial[position] = target
        current = tuple(trial)
        if remaining <= 0:
            break

    return current


def _af_oracle(options, fees, weights):
    adjusted = [
        {
            facility: variable + sum(
                weight * price for weight, price in zip(weights, prices)
            )
            for facility, (variable, prices) in row.items()
        }
        for row in options
    ]
    m = len(options)
    facilities = sorted({k for row in options for k in row})

    if m <= 9 and (len(facilities) - 1) * (3 ** m) <= 60000:
        size = 1 << m
        sums = [0.0] * size
        dp = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            position = bit.bit_length() - 1
            sums[mask] = sums[mask ^ bit] + adjusted[position][0]
            dp[mask] = sums[mask] + fees[0]

        history = []
        infinity = float("inf")
        for facility in facilities:
            if facility == 0:
                continue
            available = 0
            for position in range(m):
                if facility in adjusted[position]:
                    available |= 1 << position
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
            for mask in range(1, size):
                allowed = mask & available
                subset = allowed
                best = next_dp[mask]
                while subset:
                    candidate = (
                        dp[mask ^ subset] + subset_sums[subset] + fees[facility]
                    )
                    if candidate < best:
                        best = candidate
                        take[mask] = subset
                    subset = (subset - 1) & allowed
                next_dp[mask] = best
            dp = next_dp
            history.append((facility, take))

        assignment = [0] * m
        mask = size - 1
        for facility, take in reversed(history):
            subset = take[mask]
            bits = subset
            while bits:
                bit = bits & -bits
                assignment[bit.bit_length() - 1] = facility
                bits ^= bit
            mask ^= subset
        return tuple(assignment), True

    cheapest = tuple(
        min(row, key=lambda k: (row[k], k == 0, k))
        for row in adjusted
    )
    best_route = cheapest
    best_value = (
        sum(adjusted[p][k] for p, k in enumerate(cheapest))
        + sum(fees[k] for k in set(cheapest))
    )

    for facility in facilities:
        trial = tuple(
            facility if facility in row else cheapest[position]
            for position, row in enumerate(adjusted)
        )
        value = (
            sum(adjusted[p][k] for p, k in enumerate(trial))
            + sum(fees[k] for k in set(trial))
        )
        if value < best_value:
            best_route, best_value = trial, value

    ordering = sorted(range(m), key=lambda p: (len(adjusted[p]), p))
    for order in (ordering, ordering[::-1]):
        opened = set()
        trial = [0] * m
        for position in order:
            row = adjusted[position]
            facility = min(
                row,
                key=lambda k: (
                    row[k] + (0.0 if k in opened else fees[k]),
                    k == 0, k,
                ),
            )
            trial[position] = facility
            opened.add(facility)
        value = (
            sum(adjusted[p][k] for p, k in enumerate(trial))
            + sum(fees[k] for k in opened)
        )
        if value < best_value:
            best_route, best_value = tuple(trial), value

    scalar_options = [
        {k: (value, (0.0,)) for k, value in row.items()}
        for row in adjusted
    ]
    return _af_refine(
        best_route, scalar_options, fees, [0.0], [0.0],
        rounds=5, budget=12000,
    ), False


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    items = tuple(int(item) for item in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    decoded = _af_decode(data, K, I, S, items, h)
    if decoded is None:
        # Explicit recovery only for absent or invalid guidance.
        bases, resource_prices, noise = [0.0], {}, [0.0]
    else:
        bases, resource_prices, noise = decoded

    L = len(bases)
    ordering = sorted(range(L), key=lambda ell: (noise[ell], ell))
    bases = [bases[ell] for ell in ordering]
    noise = [noise[ell] for ell in ordering]
    zero = (0.0,) * L
    fees = [float(inst.b[k, j]) for k in range(K)]
    options = []
    for item in items:
        row = {0: (float(inst.c[0, item, j]), zero)}
        for facility in range(1, K):
            if S[facility, item] >= 1.0:
                prices = resource_prices.get(facility * I + item)
                row[facility] = (
                    float(inst.c[facility, item, j]),
                    zero if prices is None else tuple(
                        prices[ell] for ell in ordering
                    ),
                )
        options.append(row)

    m = len(items)
    combinations = 1
    for row in options:
        combinations *= len(row)
        if combinations > 2500:
            break

    if combinations <= 2500 and combinations * m * L <= 150000:
        keys = [
            tuple(sorted(row, key=lambda k: (k == 0, k)))
            for row in options
        ]
        digits = [0] * m
        best_route = (0,) * m
        best_value = float("inf")
        while True:
            route = tuple(keys[p][digits[p]] for p in range(m))
            value = _af_value(route, options, fees, bases, noise)[0]
            if value < best_value:
                best_route, best_value = route, value
            position = m - 1
            while position >= 0:
                digits[position] += 1
                if digits[position] < len(keys[position]):
                    break
                digits[position] = 0
                position -= 1
            if position < 0:
                break
        return {item: int(k) for item, k in zip(items, best_route)}

    base_value, _, _, initial_weights = _af_value(
        None, (), (), bases, noise
    )
    route, exact = _af_oracle(options, fees, initial_weights)
    value, cost, values, _ = _af_value(
        route, options, fees, bases, noise
    )
    lower = base_value + cost + sum(
        initial_weights[ell] * (values[ell] - bases[ell])
        for ell in range(L)
    )
    tolerance = 1e-8 * max(1.0, abs(value), abs(cost))
    if exact and value - lower <= tolerance:
        return {item: int(k) for item, k in zip(items, route)}

    candidates = {route: value}
    fallback = (0,) * m
    candidates[fallback] = _af_value(
        fallback, options, fees, bases, noise
    )[0]

    if L > 1:
        immediate, _ = _af_oracle(options, fees, [0.0] * L)
        candidates[immediate] = _af_value(
            immediate, options, fees, bases, noise
        )[0]

    best_route = min(candidates, key=lambda a: (candidates[a], a))
    best_value, point_cost, point_values, _ = _af_value(
        best_route, options, fees, bases, noise
    )

    facilities = {k for row in options for k in row}
    dp_work = (
        (len(facilities) - 1) * (3 ** m) if m <= 9 else 60001
    )
    estimated_work = (
        max(1000, dp_work) if dp_work <= 60000
        else max(1000, 16 * sum(len(row) for row in options))
    )
    call_limit = min(7, max(3, 260000 // estimated_work))

    # Supporting-price iterations operate on a fractional continuation vector,
    # but every stored candidate and the returned allocation are integral.
    # Exact scalar solves also supply valid lower bounds for this surrogate.
    for _ in range(max(1, call_limit - 2)):
        point_continuation, _, _, weights = _af_value(
            None, (), (), point_values, noise
        )
        trial, exact = _af_oracle(options, fees, weights)
        trial_value, trial_cost, trial_values, trial_weights = _af_value(
            trial, options, fees, bases, noise
        )
        candidates[trial] = trial_value
        if trial_value < best_value:
            best_value, best_route = trial_value, trial

        dc = trial_cost - point_cost
        direction = [
            trial_values[ell] - point_values[ell] for ell in range(L)
        ]
        derivative = dc + sum(
            weights[ell] * direction[ell] for ell in range(L)
        )
        lower = point_cost + point_continuation + derivative
        tolerance = 1e-8 * max(1.0, abs(best_value), abs(trial_cost))
        if exact and best_value - lower <= tolerance:
            break
        if derivative >= -tolerance:
            break

        end_derivative = dc + sum(
            trial_weights[ell] * direction[ell] for ell in range(L)
        )
        if end_derivative <= 0.0:
            step = 1.0
        else:
            low, high = 0.0, 1.0
            for _ in range(10):
                middle = 0.5 * (low + high)
                mixed_values = [
                    point_values[ell] + middle * direction[ell]
                    for ell in range(L)
                ]
                mixed_weights = _af_value(
                    None, (), (), mixed_values, noise
                )[3]
                slope = dc + sum(
                    mixed_weights[ell] * direction[ell]
                    for ell in range(L)
                )
                if slope < 0.0:
                    low = middle
                else:
                    high = middle
            step = 0.5 * (low + high)

        point_cost += step * dc
        point_values = [
            point_values[ell] + step * direction[ell]
            for ell in range(L)
        ]

    ranked = sorted(candidates, key=lambda a: (candidates[a], a))
    best_route = ranked[0]
    best_value = candidates[best_route]
    for position, seed in enumerate(ranked[:2]):
        trial = _af_refine(
            seed, options, fees, bases, noise,
            rounds=7,
            budget=40000 if position == 0 else 22000,
        )
        value = _af_value(trial, options, fees, bases, noise)[0]
        if value < best_value:
            best_route, best_value = trial, value

    return {item: int(k) for item, k in zip(items, best_route)}