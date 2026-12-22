# DISPATCH_STRATEGY: Use the artifact's learned scarcity debits as the primary
# inventory-value signal. Separate shared item scarcity from facility scarcity,
# rebalance against live inventory and remaining periods, and cap reservation
# values using unconditional future-demand tails. Minimize these planning
# values plus exact current-order shipping and used-facility box costs, using
# bounded exact optimization or multi-start consolidation and box-closing moves.
# Invalid artifacts explicitly provide zero learned debit; no state is retained.

def _dispatch_decode(data, K, I, J, items, j):
    debits = [{} for _ in items]
    if not isinstance(data, dict):
        return debits

    shape = data.get("shape")
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or not all(isinstance(x, int) for x in shape)
        or tuple(shape) != (K, I, J)
    ):
        return debits

    width = data.get("index_bytes")
    expected = max(1, (max(0, K * I * J - 1).bit_length() + 7) // 8)
    if not isinstance(width, int) or width != expected:
        return debits

    scale = data.get("score_scale")
    if not isinstance(scale, (int, float)):
        return debits
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError):
        return debits
    if not 0.0 < scale < float("inf"):
        return debits

    entries = data.get("entries")
    stride = width + 4
    if (
        not isinstance(entries, (bytes, bytearray))
        or len(entries) > 232000
        or len(entries) % stride
    ):
        return debits

    count = len(entries) // stride
    samples = min(12, count)
    previous = -1
    for h in range(samples):
        position = h * (count - 1) // max(1, samples - 1)
        offset = position * stride
        index = int.from_bytes(entries[offset:offset + width], "little")
        if not I * J <= index < K * I * J or index <= previous:
            return debits
        previous = index

    for r, i in enumerate(items):
        fallback = float(inst.c[0, i, j])
        for k in range(1, K):
            if float(inst.S[k, i]) <= 0.0:
                continue

            index = (k * I + i) * J + j
            left, right = 0, count
            while left < right:
                middle = (left + right) // 2
                offset = middle * stride
                key = int.from_bytes(entries[offset:offset + width], "little")
                if key < index:
                    left = middle + 1
                else:
                    right = middle

            # A missing record means raw shipping savings, hence zero debit.
            if left == count:
                continue
            offset = left * stride
            key = int.from_bytes(entries[offset:offset + width], "little")
            if key != index:
                continue

            code = int.from_bytes(
                entries[offset + width:offset + stride],
                "little",
                signed=True,
            )
            priority = code * scale
            if -float("inf") < priority < float("inf"):
                raw = fallback - float(inst.c[k, i, j])
                debit = max(0.0, raw - priority)
                if debit < float("inf"):
                    debits[r][k] = debit

    return debits


def _dispatch_tail(periods, probability, stock):
    """P(Binomial(periods, probability) >= stock), with bounded approximation."""
    if stock <= 0:
        return 1.0
    if periods <= 0 or stock > periods or probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0

    # Reflect high-probability binomials to keep the recurrence stable.
    if probability > 0.5:
        return max(
            0.0,
            min(
                1.0,
                1.0 - _dispatch_tail(
                    periods, 1.0 - probability, periods - stock + 1
                ),
            ),
        )

    mean = periods * probability
    variance = mean * (1.0 - probability)
    deviation = variance ** 0.5

    if stock < mean - 10.0 * deviation:
        return 1.0
    if stock > mean + 12.0 * deviation + 12.0:
        return 0.0

    if mean <= 60.0 and stock <= 180:
        mass = (1.0 - probability) ** periods
        cumulative = 0.0
        ratio = probability / (1.0 - probability)
        for x in range(stock):
            cumulative += mass
            mass *= ((periods - x) / (x + 1.0)) * ratio
        return max(0.0, min(1.0, 1.0 - cumulative))

    # Continuity-corrected normal tail, with a first-order skew correction.
    z = (stock - 0.5 - mean) / max(1.0e-12, deviation)
    absolute = abs(z)
    u = 1.0 / (1.0 + 0.2316419 * absolute)
    density = 0.3989422804014327 * (
        2.718281828459045 ** (-0.5 * absolute * absolute)
    )
    upper = density * u * (
        0.319381530
        + u * (
            -0.356563782
            + u * (1.781477937 + u * (-1.821255978 + u * 1.330274429))
        )
    )
    tail = upper if z >= 0.0 else 1.0 - upper
    tail -= (
        (1.0 - 2.0 * probability)
        * (1.0 - z * z)
        * density
        / (6.0 * max(1.0e-12, deviation))
    )
    return max(0.0, min(1.0, tail))


def _dispatch_cost(values, fees, plan):
    # Planning debits reside in values; boxes are charged only once per
    # facility actually shipping this order, including facility zero.
    return (
        sum(values[r][k] for r, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _dispatch_exact(values, fees, facilities, facility_subsets):
    n = len(values)
    infinity = float("inf")

    if facility_subsets:
        # Exact for nonnegative box fees: enumerate allowed facility sets.
        # Every candidate is scored using its actual used facilities.
        size = 1 << len(facilities)
        minima = [None] * size
        owners = [None] * size
        minima[0] = [infinity] * n
        owners[0] = [-1] * n
        best_plan = (0,) * n
        best_value = _dispatch_cost(values, fees, best_plan)

        columns = [
            [row.get(k, infinity) for row in values]
            for k in facilities
        ]
        for mask in range(1, size):
            bit = mask & -mask
            position = bit.bit_length() - 1
            parent = mask ^ bit
            k = facilities[position]
            column = columns[position]
            costs = minima[parent][:]
            plan = owners[parent][:]

            for r in range(n):
                value = column[r]
                if value < costs[r] or (
                    value == costs[r] and value < infinity
                    and plan[r] == 0 and k != 0
                ):
                    costs[r] = value
                    plan[r] = k

            minima[mask] = costs
            owners[mask] = plan
            variable = sum(costs)
            if variable == infinity:
                continue

            value = variable + sum(fees[k] for k in set(plan))
            if value < best_value - 1.0e-10:
                best_value = value
                best_plan = tuple(plan)

        return best_plan

    # Item-subset DP also handles negative box fees exactly.
    size = 1 << n
    full = size - 1
    dp = [infinity] * size
    dp[0] = 0.0
    history = []

    for k in facilities:
        available = 0
        unit = [0.0] * n
        for r, row in enumerate(values):
            if k in row:
                available |= 1 << r
                unit[r] = row[k]
        if not available:
            continue

        subset_cost = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            subset_cost[mask] = (
                subset_cost[mask ^ bit] + unit[bit.bit_length() - 1]
            )

        updated = dp[:]
        chosen = [0] * size
        for mask, base in enumerate(dp):
            if base == infinity:
                continue
            free = available & (full ^ mask)
            subset = free
            while subset:
                destination = mask | subset
                candidate = base + subset_cost[subset] + fees[k]
                if candidate < updated[destination]:
                    updated[destination] = candidate
                    chosen[destination] = subset
                subset = (subset - 1) & free

        dp = updated
        history.append((k, chosen))

    plan = [0] * n
    mask = full
    for k, chosen in reversed(history):
        subset = chosen[mask]
        mask ^= subset
        while subset:
            bit = subset & -subset
            plan[bit.bit_length() - 1] = k
            subset ^= bit
    return tuple(plan)


def _dispatch_improve(values, fees, seed, targets, passes):
    plan = list(seed)
    targets = sorted(set(targets).union(plan))

    for _ in range(passes):
        groups = {}
        for r, k in enumerate(plan):
            groups.setdefault(k, []).append(r)

        winning_gain = 1.0e-10
        winning_moves = None

        # Close a box by distributing its items among already-used facilities.
        # Unlike a one-target move, this can eliminate a fragmented source box.
        open_targets = sorted(groups, key=lambda k: (fees[k], k))[:64]
        for source, members in groups.items():
            gain = fees[source]
            moves = []
            feasible = True
            for r in members:
                alternatives = [
                    k for k in open_targets
                    if k != source and k in values[r]
                ]
                if not alternatives:
                    feasible = False
                    break
                target = min(
                    alternatives,
                    key=lambda k: (values[r][k], k == 0, k),
                )
                gain += values[r][source] - values[r][target]
                moves.append((r, target))
            if feasible and gain > winning_gain:
                winning_gain = gain
                winning_moves = tuple(moves)

        # Consolidate any profitable collection of source groups into a target.
        for target in targets:
            options = []
            for source, members in groups.items():
                if source == target:
                    continue

                changes = [
                    (values[r][source] - values[r][target], r)
                    for r in members if target in values[r]
                ]
                if not changes:
                    continue

                best_gain = None
                best_members = None
                if len(members) > 1:
                    partial = [entry for entry in changes if entry[0] > 0.0]
                    if len(partial) == len(members):
                        omit = min(partial, key=lambda entry: entry[0])[1]
                        partial = [entry for entry in partial if entry[1] != omit]
                    elif not partial:
                        partial = [max(changes, key=lambda entry: entry[0])]
                    if partial:
                        best_gain = sum(entry[0] for entry in partial)
                        best_members = tuple(entry[1] for entry in partial)

                if len(changes) == len(members):
                    gain = sum(entry[0] for entry in changes) + fees[source]
                    if best_gain is None or gain > best_gain:
                        best_gain = gain
                        best_members = tuple(members)

                if best_gain is not None:
                    options.append((best_gain, best_members))

            if not options:
                continue
            selected = [entry for entry in options if entry[0] > 0.0]
            if not selected:
                selected = [max(options, key=lambda entry: entry[0])]

            gain = sum(entry[0] for entry in selected)
            if target not in groups:
                gain -= fees[target]

            if gain > winning_gain:
                winning_gain = gain
                winning_moves = tuple(
                    (r, target)
                    for _, members in selected
                    for r in members
                )

        if winning_moves is None:
            break
        for r, target in winning_moves:
            plan[r] = target

    return tuple(plan)


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    K = int(inst.n_facilities)
    I = len(inst.S[0])
    J = len(inst.b[0])
    items = tuple(int(i) for i in inst.order_types[q])
    j = int(j)
    learned = _dispatch_decode(data, K, I, J, items, j)
    if not items:
        return {}

    horizon = max(0, int(T))
    future = max(0, horizon - int(t) - 1)
    fraction = future / float(max(1, horizon - 1))
    fees = tuple(float(inst.b[k, j]) for k in range(K))

    # Item occurrences in distinct periods are Bernoulli. These rates are
    # unconditional: no-arrival periods are never removed from the horizon.
    rates = {i: 0.0 for i in items}
    if future > 0 and any(any(row.values()) for row in learned):
        type_rates = inst.lam.sum(axis=1)
        for order_index, pattern in enumerate(inst.order_types):
            probability = float(type_rates[order_index])
            if probability <= 0.0:
                continue
            for i in pattern:
                if i in rates:
                    rates[i] += probability
        for i in rates:
            rates[i] = max(0.0, min(1.0, rates[i]))

    values = []
    facilities = {0}

    for r, i in enumerate(items):
        row = {0: float(inst.c[0, i, j])}
        active = [
            k for k in range(1, K)
            if float(S[k, i]) >= 1.0
        ]

        prices = {}
        caps = {}
        initial_total = 0.0
        live_total = 0.0
        initial_stock = {}
        live_stock = {}

        if future > 0 and rates[i] > 0.0:
            for k in range(1, K):
                initial = max(0.0, float(inst.S[k, i]))
                if initial <= 0.0:
                    continue

                # More than a horizon's stock cannot affect scarcity.
                initial = min(initial, float(horizon + 1))
                live = min(
                    max(0.0, float(S[k, i])),
                    float(horizon + 1),
                )
                initial_stock[k] = initial
                live_stock[k] = live
                initial_total += initial
                live_total += live

                cap = 0.0
                base = learned[r].get(k, 0.0)
                if base > 0.0:
                    for region in range(J):
                        # Upper bound on replacing one future real shipment.
                        # This bounds a planning value, not a charged item fee.
                        bound = (
                            float(inst.c[0, i, region])
                            - float(inst.c[k, i, region])
                            + max(0.0, float(inst.b[0, region]))
                            + max(0.0, -float(inst.b[k, region]))
                        )
                        cap = max(cap, bound)
                caps[k] = cap
                prices[k] = min(cap, base)

        shared = min(prices.values(), default=0.0)
        pool_multiplier = 0.0
        shared_value = 0.0
        if shared > 0.0 and live_total > 0.0:
            pool_balance = (
                (initial_total + 0.5) / (live_total + 0.5) * fraction
            )
            pool_multiplier = min(2.5, max(0.0, pool_balance) ** 0.6)
            pool_tail = _dispatch_tail(
                future, rates[i], int(live_total)
            )
            shared_value = min(
                shared * pool_multiplier,
                min(caps.values()) * pool_tail,
            )

        tails = {}
        for k in active:
            live = float(S[k, i])
            debit = 0.0
            base = prices.get(k, 0.0)

            if base > 0.0 and live < future + 1:
                initial = initial_stock[k]
                balance = (
                    (initial + 0.5) / (live + 0.5) * fraction
                )
                multiplier = min(2.5, max(0.0, balance) ** 0.6)

                # Most of a common fallback-avoidance price follows pooled
                # inventory. Retain a smaller facility-balancing component.
                debit = (
                    (base - shared) * multiplier
                    + shared_value
                    + 0.30 * shared * (multiplier - pool_multiplier)
                )

                units = int(live)
                if units not in tails:
                    tails[units] = _dispatch_tail(
                        future, rates[i], units
                    )
                debit = max(0.0, min(debit, caps[k] * tails[units]))

            # The last period has no future-stock penalty. Live feasibility
            # is enforced here, independently of all artifact contents.
            row[k] = float(inst.c[k, i, j]) + debit
            facilities.add(k)

        values.append(row)

    n = len(items)
    facilities = sorted(facilities)
    if n == 1:
        chosen = min(
            values[0],
            key=lambda k: (values[0][k] + fees[k], k == 0, k),
        )
        return {items[0]: int(chosen)}

    F = len(facilities)
    item_work = F * (3 ** n) if n <= 10 else float("inf")
    facility_work = (
        2 * n * (1 << F)
        if F <= 13 and all(fees[k] >= 0.0 for k in facilities)
        else float("inf")
    )
    if min(item_work, facility_work) <= 180000:
        plan = _dispatch_exact(
            values, fees, facilities, facility_work < item_work
        )
        return {i: int(k) for i, k in zip(items, plan)}

    independent = tuple(
        min(row, key=lambda k: (row[k], k == 0, k))
        for row in values
    )
    fallback = (0,) * n
    common = set(values[0])
    for row in values[1:]:
        common.intersection_update(row)
    single = min(
        common,
        key=lambda k: (
            sum(row[k] for row in values) + fees[k],
            k == 0,
            k,
        ),
    )
    single_plan = (single,) * n

    potential = {
        k: sum(
            max(0.0, row[0] - row[k])
            for row in values if k in row
        ) - fees[k]
        for k in facilities
    }
    ranked = sorted(facilities, key=lambda k: (-potential[k], k))
    if F <= 64:
        targets = facilities
    else:
        preferred = set(independent).union((0, single))
        targets = sorted(
            preferred, key=lambda k: (-potential[k], k)
        )[:64]
        included = set(targets)
        for k in ranked:
            if len(targets) >= 64:
                break
            if k not in included:
                targets.append(k)
                included.add(k)

    pair_pool = list(dict.fromkeys([0, single] + ranked[:8]))
    pair_best = single_plan
    pair_value = _dispatch_cost(values, fees, pair_best)
    for left in range(len(pair_pool)):
        a = pair_pool[left]
        for right in range(left + 1, len(pair_pool)):
            b = pair_pool[right]
            candidate = []
            for row in values:
                if a in row and b in row:
                    candidate.append(a if row[a] <= row[b] else b)
                elif a in row:
                    candidate.append(a)
                elif b in row:
                    candidate.append(b)
                else:
                    break
            if len(candidate) != n:
                continue
            candidate = tuple(candidate)
            value = _dispatch_cost(values, fees, candidate)
            if value < pair_value:
                pair_value = value
                pair_best = candidate

    seeds = sorted(
        {independent, fallback, single_plan, pair_best},
        key=lambda plan: (_dispatch_cost(values, fees, plan), plan),
    )
    best_plan = seeds[0]
    best_value = _dispatch_cost(values, fees, best_plan)

    for seed in seeds:
        target_count = len(set(targets).union(seed))
        work = n * (target_count + min(64, len(set(seed))))
        passes = max(
            1, min(8, 160000 // max(1, len(seeds) * work))
        )
        candidate = _dispatch_improve(
            values, fees, seed, targets, passes
        )
        value = _dispatch_cost(values, fees, candidate)
        if value < best_value - 1.0e-10:
            best_plan = candidate
            best_value = value

    return {i: int(k) for i, k in zip(items, best_plan)}