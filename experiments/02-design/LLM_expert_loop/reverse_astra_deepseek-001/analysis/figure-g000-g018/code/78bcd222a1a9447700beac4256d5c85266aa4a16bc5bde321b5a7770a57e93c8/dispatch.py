# DISPATCH_STRATEGY: Minimize exact current-order shipping/box cost plus the
# artifact's max-affine V(S-consumption, T-t-1). Enumerate small assignment
# spaces; otherwise generate shadow-price configurations and refine them
# against the full max-affine objective. Invalid artifacts explicitly use a
# feasible, order-level current-cost policy; terminal orders need no continuation.

def _cuts_decode(data, K, I, S, items, h):
    if not isinstance(data, dict):
        return None

    shape = data.get("shape")
    if (
        type(shape) is not tuple
        or len(shape) != 4
        or any(type(x) is not int for x in shape)
    ):
        return None

    aK, aI, R, L = shape
    if (
        aK != K or aI != I
        or R < 0 or R > max(0, (K - 1) * I)
        or L < 1 or L > 32
        or R * (8 + 2 * L) > 220000
    ):
        return None

    resource_ids = data.get("resource_ids")
    codes = data.get("price_codes")
    unit = data.get("price_unit")
    intercepts = data.get("intercepts")
    infinity = float("inf")

    if (
        type(resource_ids) is not bytes
        or type(codes) is not bytes
        or len(resource_ids) != 8 * R
        or len(codes) != 2 * L * R
        or type(unit) is not float
        or not (0.0 < unit < infinity)
        or not (unit * 65535.0 < infinity)
        or type(intercepts) is not tuple
        or len(intercepts) != L
    ):
        return None

    if any(
        type(x) is not float or not (-infinity < x < infinity)
        for x in intercepts
    ):
        return None
    if any(codes[:2 * R]):
        return None

    tolerance = 1e-8 * max(1.0, abs(intercepts[0]))
    if any(x < intercepts[0] - tolerance for x in intercepts):
        return None

    wanted = set(items)
    stocks = []
    targets = []
    prices = {}
    previous = I - 1

    for r in range(R):
        offset = 8 * r
        resource = int.from_bytes(resource_ids[offset:offset + 8], "little")
        if resource <= previous or resource >= K * I:
            return None
        previous = resource

        facility, item = divmod(resource, I)
        stock = float(S[facility, item])
        if not (-infinity < stock < infinity):
            return None
        stocks.append(max(0.0, stock))

        if item in wanted and stock >= 1.0:
            targets.append(resource)
            prices[resource] = [0.0] * L
        else:
            targets.append(-1)

    # With feasible nonnegative post-stock, the zero coefficient row makes
    # V(S, 0) exactly zero, regardless of the other cuts.
    if h == 0:
        return [0.0], {}

    bases = []
    for ell in range(L):
        offset = 2 * ell * R
        stock_charge = 0.0
        for r in range(R):
            start = offset + 2 * r
            code = int.from_bytes(codes[start:start + 2], "little")
            stock_charge += code * stocks[r]
            resource = targets[r]
            if resource >= 0:
                prices[resource][ell] = unit * code

        base = h * intercepts[ell] - unit * stock_charge
        if not (-infinity < base < infinity):
            return None
        bases.append(base)

    # Removing this allocation-independent constant improves numerical scale.
    baseline = max(bases)
    bases = [value - baseline for value in bases]
    if any(not (-infinity < value < infinity) for value in bases):
        return None

    return bases, {resource: tuple(row) for resource, row in prices.items()}


def _cuts_value(route, options, fees, bases):
    values = list(bases)
    cost = 0.0
    used = set()

    for position, facility in enumerate(route):
        variable, prices = options[position][facility]
        cost += variable
        used.add(facility)
        for ell in range(len(values)):
            values[ell] += prices[ell]

    # Every evaluation is for one order, including its fallback box if used.
    cost += sum(fees[facility] for facility in used)
    return cost + max(values), cost, values


def _cuts_descent(route, options, fees, bases, rounds=8, budget=50000):
    current = tuple(route)
    L = len(bases)
    facilities = sorted({k for row in options for k in row})
    effort = max(1, L * sum(len(row) for row in options))
    rounds = min(rounds, max(1, budget // effort))

    for _ in range(rounds):
        value, cost, cut_values = _cuts_value(
            current, options, fees, bases
        )
        tolerance = 1e-10 * max(1.0, abs(value))
        best_value = value
        best_route = None
        active = max(range(L), key=lambda ell: cut_values[ell])

        groups = {}
        for position, facility in enumerate(current):
            groups.setdefault(facility, []).append(position)

        # Exact nonlinear evaluation of all feasible single-item exchanges.
        for position, source in enumerate(current):
            old_variable, old_prices = options[position][source]
            for target, (new_variable, new_prices) in options[position].items():
                if target == source:
                    continue

                change = new_variable - old_variable
                if target not in groups:
                    change += fees[target]
                if len(groups[source]) == 1:
                    change -= fees[source]

                candidate_value = cost + change + max(
                    cut_values[ell] + new_prices[ell] - old_prices[ell]
                    for ell in range(L)
                )
                if candidate_value < best_value - tolerance:
                    trial = list(current)
                    trial[position] = target
                    best_value = candidate_value
                    best_route = tuple(trial)

        # Consolidation proposals can cross box-fee barriers that individual
        # item moves cannot. Shadow prices propose moves; the full V scores them.
        for target in facilities:
            all_moves = []
            guided_moves = []

            for source, positions in groups.items():
                if source == target:
                    continue

                feasible = [
                    p for p in positions if target in options[p]
                ]
                if not feasible:
                    continue
                all_moves.extend(feasible)

                deltas = {}
                for p in feasible:
                    new_variable, new_prices = options[p][target]
                    old_variable, old_prices = options[p][source]
                    deltas[p] = (
                        new_variable - old_variable
                        + new_prices[active] - old_prices[active]
                    )

                negative = [p for p in feasible if deltas[p] < 0.0]
                subsets = []
                if negative:
                    subsets.append(negative)
                if len(feasible) == len(positions):
                    subsets.append(feasible)

                # Preserve correct behavior even for negative box fees.
                if (
                    fees[source] < 0.0
                    and len(negative) == len(positions)
                    and len(negative) > 1
                ):
                    leave = max(negative, key=lambda p: (deltas[p], p))
                    subsets.append([p for p in negative if p != leave])

                best_delta = 0.0
                selected = ()
                for subset in subsets:
                    delta = sum(deltas[p] for p in subset)
                    if len(subset) == len(positions):
                        delta -= fees[source]
                    if delta < best_delta:
                        best_delta = delta
                        selected = subset
                guided_moves.extend(selected)

            previous_moves = None
            for moves in (all_moves, guided_moves):
                if not moves:
                    continue
                move_key = tuple(sorted(moves))
                if move_key == previous_moves:
                    continue
                previous_moves = move_key

                trial = list(current)
                for position in moves:
                    trial[position] = target
                trial = tuple(trial)
                candidate_value = _cuts_value(
                    trial, options, fees, bases
                )[0]
                if candidate_value < best_value - tolerance:
                    best_value = candidate_value
                    best_route = trial

        # Closing a box may require redistributing its items to several
        # facilities rather than consolidating at just one.
        for source, positions in groups.items():
            if len(positions) < 2:
                continue

            opened = set(groups)
            opened.remove(source)
            trial = list(current)
            feasible = True

            for position in positions:
                target = None
                target_value = float("inf")
                for facility, (variable, prices) in options[position].items():
                    if facility == source:
                        continue
                    adjusted = variable + prices[active]
                    if facility not in opened:
                        adjusted += fees[facility]
                    if adjusted < target_value:
                        target_value = adjusted
                        target = facility

                if target is None:
                    feasible = False
                    break
                trial[position] = target
                opened.add(target)

            if feasible:
                trial = tuple(trial)
                candidate_value = _cuts_value(
                    trial, options, fees, bases
                )[0]
                if candidate_value < best_value - tolerance:
                    best_value = candidate_value
                    best_route = trial

        if best_route is None:
            break
        current = best_route

    return current


def _cuts_linear(options, fees, weights, dp_limit=50000):
    # This is a configuration-generation oracle. Shadow prices are opportunity
    # costs, not additional simulator charges; final scoring uses _cuts_value.
    adjusted = []
    for row in options:
        adjusted.append({
            facility: variable + sum(
                weight * price for weight, price in zip(weights, prices)
            )
            for facility, (variable, prices) in row.items()
        })

    m = len(options)
    facilities = sorted({k for row in adjusted for k in row})

    if m <= 8 and (len(facilities) - 1) * (3 ** m) <= dp_limit:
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
            fee = fees[facility]

            for mask in range(1, size):
                allowed = mask & available
                subset = allowed
                best = next_dp[mask]
                while subset:
                    candidate = dp[mask ^ subset] + subset_sums[subset] + fee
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
            remaining = subset
            while remaining:
                bit = remaining & -remaining
                assignment[bit.bit_length() - 1] = facility
                remaining ^= bit
            mask ^= subset

        return tuple(assignment), True

    scalar_options = [
        {facility: (value, (0.0,)) for facility, value in row.items()}
        for row in adjusted
    ]
    cheapest = tuple(
        min(row, key=lambda facility: (row[facility], facility))
        for row in adjusted
    )
    best_route = cheapest
    best_value = _cuts_value(
        best_route, scalar_options, fees, [0.0]
    )[0]

    for facility in facilities:
        trial = tuple(
            facility if facility in row else cheapest[position]
            for position, row in enumerate(adjusted)
        )
        value = _cuts_value(trial, scalar_options, fees, [0.0])[0]
        if value < best_value:
            best_value = value
            best_route = trial

    opened = set()
    sequential = []
    for row in adjusted:
        facility = min(
            row,
            key=lambda k: (
                row[k] + (0.0 if k in opened else fees[k]), k
            ),
        )
        sequential.append(facility)
        opened.add(facility)

    sequential = tuple(sequential)
    value = _cuts_value(sequential, scalar_options, fees, [0.0])[0]
    if value < best_value:
        best_route = sequential

    best_route = _cuts_descent(
        best_route, scalar_options, fees, [0.0],
        rounds=6, budget=18000,
    )
    return best_route, False


def dispatch(q, j, S, rng, artifact, t, T):
    # Only artifact extraction is guarded. Schema rejection is explicit below;
    # optimization errors are not silently converted to an artifact-free policy.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    items = tuple(int(item) for item in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    decoded = _cuts_decode(data, K, I, S, items, h)

    if decoded is None:
        # Explicit invalid/missing-artifact recovery: retain exact per-order
        # costs and feasibility, but do not invent or trust corrupted prices.
        bases, resource_prices = [0.0], {}
    else:
        bases, resource_prices = decoded

    L = len(bases)
    zero = (0.0,) * L
    fees = [float(inst.b[k, j]) for k in range(K)]
    options = []

    for item in items:
        row = {0: (float(inst.c[0, item, j]), zero)}
        for facility in range(1, K):
            if S[facility, item] >= 1:
                row[facility] = (
                    float(inst.c[facility, item, j]),
                    resource_prices.get(facility * I + item, zero),
                )
        options.append(row)

    # Discard only cuts that provably cannot dominate for any feasible
    # allocation of this order. All coefficients are nonnegative.
    upper = [
        sum(
            max(entry[1][ell] for entry in row.values())
            for row in options
        )
        for ell in range(L)
    ]
    keep = [
        ell for ell in range(L)
        if bases[ell] + upper[ell] >= -1e-9
    ]

    if len(keep) != L:
        bases = [bases[ell] for ell in keep]
        upper = [upper[ell] for ell in keep]
        options = [
            {
                facility: (
                    variable, tuple(prices[ell] for ell in keep)
                )
                for facility, (variable, prices) in row.items()
            }
            for row in options
        ]
        L = len(bases)

    m = len(items)
    combinations = 1
    for row in options:
        combinations *= len(row)
        if combinations > 6000:
            break

    # Exact minimization of the entire max-affine objective when affordable.
    if combinations <= 6000 and combinations * m * L <= 300000:
        keys = [tuple(sorted(row)) for row in options]
        digits = [0] * m
        best_route = None
        best_value = float("inf")

        while True:
            route = tuple(keys[p][digits[p]] for p in range(m))
            value = _cuts_value(route, options, fees, bases)[0]
            if value < best_value:
                best_value = value
                best_route = route

            position = m - 1
            while position >= 0:
                digits[position] += 1
                if digits[position] < len(keys[position]):
                    break
                digits[position] = 0
                position -= 1
            if position < 0:
                break

        return {
            item: int(facility)
            for item, facility in zip(items, best_route)
        }

    facilities = {k for row in options for k in row}
    option_count = sum(len(row) for row in options)
    dp_work = (
        (len(facilities) - 1) * (3 ** m)
        if m <= 8 else 50001
    )
    estimated_work = (
        max(1, dp_work) if dp_work <= 50000
        else max(1000, 12 * option_count)
    )
    call_limit = min(10, max(3, 240000 // estimated_work))
    if L == 1:
        call_limit = 1

    active = max(range(L), key=lambda ell: bases[ell])
    priority = sorted(
        range(L),
        key=lambda ell: (-(bases[ell] + upper[ell]), -bases[ell], ell),
    )
    mixture = [0.0] * L
    mixture[active] = 1.0
    last_values = list(bases)
    seen_weights = set()
    pure_used = set()

    fallback = (0,) * m
    candidates = {
        fallback: _cuts_value(fallback, options, fees, bases)[0]
    }

    for iteration in range(call_limit):
        untried = [ell for ell in priority if ell not in pure_used]

        if iteration == 0:
            weights = list(mixture)
        elif iteration == 1:
            weights = [0.0] * L
        elif iteration % 3 == 0 and untried:
            weights = [0.0] * L
            weights[untried[0]] = 1.0
        else:
            worst = max(range(L), key=lambda ell: last_values[ell])
            weights = [0.5 * weight for weight in mixture]
            weights[worst] += 0.5
            mixture = list(weights)

        weight_key = tuple(weights)
        if weight_key in seen_weights:
            if not untried:
                break
            weights = [0.0] * L
            weights[untried[0]] = 1.0
            weight_key = tuple(weights)
            if weight_key in seen_weights:
                break

        seen_weights.add(weight_key)
        for ell, weight in enumerate(weights):
            if weight == 1.0:
                pure_used.add(ell)

        route, exact_linear = _cuts_linear(options, fees, weights)
        value, _, last_values = _cuts_value(route, options, fees, bases)
        candidates[route] = value

        # An exact scalar oracle is also globally optimal for the max-affine
        # objective if its weighted cuts attain their maximum at that route.
        if exact_linear and abs(sum(weights) - 1.0) <= 1e-12:
            gap = max(last_values) - sum(
                weight * cut for weight, cut in zip(weights, last_values)
            )
            if gap <= 1e-9 * max(1.0, abs(value)):
                return {
                    item: int(facility)
                    for item, facility in zip(items, route)
                }

    ranked = sorted(candidates, key=lambda route: (candidates[route], route))
    best_route = ranked[0]
    best_value = candidates[best_route]

    for seed in ranked[:2]:
        route = _cuts_descent(
            seed, options, fees, bases, rounds=8, budget=50000
        )
        value = _cuts_value(route, options, fees, bases)[0]
        if value < best_value:
            best_value = value
            best_route = route

    return {
        item: int(facility)
        for item, facility in zip(items, best_route)
    }