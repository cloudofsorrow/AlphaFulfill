# DISPATCH_STRATEGY: Use artifact priorities as the primary inventory-value
# signal, rebalance their implied scarcity debits against live stock and time,
# and cap reservation value by remaining stochastic item demand. Minimize
# adjusted item costs plus exact current-order box fees using bounded exact
# optimization or multi-start consolidation, facility closure, and replacement.
# Malformed artifacts explicitly supply zero learned debit; no state is cached.

def _dispatch_layout(data, K, I, J):
    if not isinstance(data, dict):
        return None
    shape = data.get("shape")
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        return None
    if not all(isinstance(x, int) for x in shape):
        return None
    if tuple(shape) != (K, I, J):
        return None

    width = data.get("index_bytes")
    expected = max(1, (max(0, K * I * J - 1).bit_length() + 7) // 8)
    if not isinstance(width, int) or width != expected:
        return None

    scale = data.get("score_scale")
    if not isinstance(scale, (int, float)):
        return None
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError):
        return None
    if not 0.0 < scale < float("inf"):
        return None

    entries = data.get("entries")
    if not isinstance(entries, (bytes, bytearray)):
        return None
    stride = width + 4
    if len(entries) > 232000 or len(entries) % stride:
        return None

    count = len(entries) // stride
    samples = min(13, count)
    previous = -1
    for h in range(samples):
        position = h * (count - 1) // max(1, samples - 1)
        offset = position * stride
        index = int.from_bytes(entries[offset:offset + width], "little")
        if not I * J <= index < K * I * J or index <= previous:
            return None
        previous = index
    return entries, width, stride, count, scale


def _dispatch_priority(layout, index, default):
    if layout is None:
        return default
    entries, width, stride, count, scale = layout
    left, right = 0, count
    while left < right:
        middle = (left + right) // 2
        offset = middle * stride
        key = int.from_bytes(entries[offset:offset + width], "little")
        if key < index:
            left = middle + 1
        else:
            right = middle

    if left == count:
        return default
    offset = left * stride
    if int.from_bytes(entries[offset:offset + width], "little") != index:
        return default
    code = int.from_bytes(
        entries[offset + width:offset + stride], "little", signed=True
    )
    priority = code * scale
    if not -float("inf") < priority < float("inf"):
        return default
    return priority


def _dispatch_demand_tail(periods, probability, stock):
    """Approximate P(Binomial(periods, probability) >= stock), bounded work."""
    need = int(stock)
    if need <= 0:
        return 1.0
    if need > periods or probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0

    p = probability
    mean = periods * p

    # Exact short recurrences cover the important low-inventory endgame.
    if mean <= 64.0 and need <= 256 and p < 0.95:
        term = (1.0 - p) ** periods
        cumulative = term
        ratio = p / (1.0 - p)
        for a in range(1, need):
            term *= (periods - a + 1) * ratio / a
            cumulative += term
        return min(1.0, max(0.0, 1.0 - cumulative))

    failures = periods - need
    if periods * (1.0 - p) <= 64.0 and failures <= 256:
        term = p ** periods
        cumulative = term
        ratio = (1.0 - p) / p
        for a in range(1, failures + 1):
            term *= (periods - a + 1) * ratio / a
            cumulative += term
        return min(1.0, max(0.0, cumulative))

    # Continuity-corrected normal approximation, with a conservative cushion.
    variance = mean * (1.0 - p)
    z = (need - 0.5 - mean) / max(1.0e-12, variance ** 0.5)
    x = abs(z)
    h = 1.0 / (1.0 + 0.2316419 * x)
    tail = (
        0.3989422804014327
        * (2.718281828459045 ** (-0.5 * x * x))
        * h
        * (
            0.319381530
            + h * (
                -0.356563782
                + h * (1.781477937 + h * (-1.821255978 + h * 1.330274429))
            )
        )
    )
    probability = tail if z >= 0.0 else 1.0 - tail
    return min(1.0, max(0.0, 1.03 * probability + 0.002))


def _dispatch_exact(values, fees, facilities):
    """Choose the smaller exact formulation, or report that it exceeds budget."""
    n = len(values)
    infinity = float("inf")
    facilities = sorted(facilities, key=lambda k: (k == 0, k))
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    # Safe dominance is based on adjusted costs for this complete order.
    # Keep fallback explicitly so every reduced problem remains feasible.
    m = len(facilities)
    if nonnegative and m * m * n <= 60000:
        kept = set(facilities)
        rank = {k: r for r, k in enumerate(facilities)}
        for a in reversed(facilities):
            if a == 0 or a not in kept:
                continue
            for b in facilities:
                if b == a or b not in kept or fees[b] > fees[a]:
                    continue
                dominates = True
                strict = fees[b] < fees[a]
                for row in values:
                    ca = row.get(a, infinity)
                    cb = row.get(b, infinity)
                    if cb > ca:
                        dominates = False
                        break
                    if cb < ca:
                        strict = True
                if dominates and (strict or rank[b] < rank[a]):
                    kept.remove(a)
                    break
        facilities = [k for k in facilities if k in kept]

    m = len(facilities)
    if m == 1:
        return (facilities[0],) * n

    item_work = m * (3 ** n) if n <= 10 else infinity
    facility_work = (n + 2) * (1 << m) if nonnegative and m <= 16 else infinity
    if min(item_work, facility_work) > 260000:
        return None

    if facility_work < item_work:
        # With nonnegative fees, minimizing over all facility subsets is exact:
        # an optimal subset never needs to pay for an unused facility.
        size = 1 << m
        previous = [0] * size
        bit_index = [0] * size
        totals = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            rest = mask ^ bit
            r = bit.bit_length() - 1
            previous[mask] = rest
            bit_index[mask] = r
            totals[mask] = totals[rest] + fees[facilities[r]]

        for row in values:
            unit = [row.get(k, infinity) for k in facilities]
            minimum = [infinity] * size
            for mask in range(1, size):
                cost = unit[bit_index[mask]]
                earlier = minimum[previous[mask]]
                if earlier < cost:
                    cost = earlier
                minimum[mask] = cost
                totals[mask] += cost

        mask = min(range(1, size), key=lambda a: (totals[a], a))
        selected = [k for r, k in enumerate(facilities) if mask & (1 << r)]
        return tuple(
            min(
                (k for k in selected if k in row),
                key=lambda k: (row[k], k == 0, k),
            )
            for row in values
        )

    # Facility-layer item-subset DP also handles negative box fees exactly:
    # every charged box must receive a nonempty subset of this order.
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
    """Exact-gain consolidation, closure, and one-new-facility replacement."""
    plan = list(seed)
    targets = sorted(set(targets).union(plan))
    infinity = float("inf")

    for _ in range(passes):
        groups = {}
        for r, k in enumerate(plan):
            groups.setdefault(k, []).append(r)

        # Best destination among boxes already used by this order, excluding
        # the item's current facility. These are also closure alternatives.
        alternative_cost = [infinity] * len(plan)
        alternative_k = [-1] * len(plan)
        for r, row in enumerate(values):
            source = plan[r]
            for k in groups:
                if k != source and k in row and row[k] < alternative_cost[r]:
                    alternative_cost[r] = row[k]
                    alternative_k[r] = k

        winning_gain = 1.0e-10
        winning_moves = None

        for source, members in groups.items():
            if all(alternative_k[r] >= 0 for r in members):
                gain = fees[source] + sum(
                    values[r][source] - alternative_cost[r] for r in members
                )
                if gain > winning_gain:
                    winning_gain = gain
                    winning_moves = tuple((r, alternative_k[r]) for r in members)

        for target in targets:
            new_box = target not in groups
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

                # A proper subset does not remove the source's current box.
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

                # Close one source, distributing its items among incumbents
                # and at most one newly opened box. This escapes consolidation
                # local optima without double-counting removed box fees.
                if new_box and len(members) > 1:
                    gain = fees[source]
                    moves = []
                    uses_target = False
                    feasible = True
                    for r in members:
                        destination = alternative_k[r]
                        cost = alternative_cost[r]
                        if target in values[r] and values[r][target] < cost:
                            destination = target
                            cost = values[r][target]
                        if destination < 0:
                            feasible = False
                            break
                        uses_target = uses_target or destination == target
                        gain += values[r][source] - cost
                        moves.append((r, destination))
                    if feasible:
                        if uses_target:
                            gain -= fees[target]
                        if gain > winning_gain:
                            winning_gain = gain
                            winning_moves = tuple(moves)

            if not options:
                continue
            selected = [entry for entry in options if entry[0] > 0.0]
            if not selected:
                # A negative-fee box still must ship at least one item.
                selected = [max(options, key=lambda entry: entry[0])]
            gain = sum(entry[0] for entry in selected)
            if new_box:
                gain -= fees[target]
            if gain > winning_gain:
                winning_gain = gain
                winning_moves = tuple(
                    (r, target) for _, members in selected for r in members
                )

        if winning_moves is None:
            break
        for r, destination in winning_moves:
            plan[r] = destination

    return tuple(plan)


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    K = int(inst.n_facilities)
    I = len(inst.S[0])
    J = len(inst.b[0])
    layout = _dispatch_layout(data, K, I, J)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    j = int(j)
    horizon = max(0, int(T))
    future = max(0, horizon - int(t) - 1)
    initial_future = max(1, horizon - 1)
    fees = tuple(float(inst.b[k, j]) for k in range(K))

    values = []
    pending = []
    facilities = {0}
    wanted = set()

    for r, i in enumerate(items):
        fallback_cost = float(inst.c[0, i, j])
        row = {0: fallback_cost}
        for k in range(1, K):
            live = float(S[k, i])
            if live < 1.0:
                continue
            actual = float(inst.c[k, i, j])
            saving = fallback_cost - actual
            priority = _dispatch_priority(
                layout, (k * I + i) * J + j, saving
            )
            learned = max(0.0, saving - priority)
            row[k] = actual
            facilities.add(k)
            if future > 0 and live < future + 1 and learned > 0.0:
                pending.append((r, i, k, live, learned))
                wanted.add(i)
        values.append(row)

    # Only a bounded scan is allowed. If the instance is too large, p=1 is
    # the conservative demand envelope; artifact-based pricing still applies.
    rates = None
    if wanted and len(inst.order_types) * max(1, J + len(wanted)) <= 24000:
        rates = {i: 0.0 for i in wanted}
        work = 0
        for order_index, order in enumerate(inst.order_types):
            work += len(order)
            if work > 80000:
                rates = None
                break
            shared = wanted.intersection(order)
            if shared:
                mass = sum(float(inst.lam[order_index, region]) for region in range(J))
                for i in shared:
                    rates[i] += mass
        if rates is not None:
            rates = {i: min(1.0, max(0.0, p)) for i, p in rates.items()}

    tail_cache = {}
    fallback_box_bounds = tuple(
        max(0.0, float(inst.b[0, region])) for region in range(J)
    )

    for r, i, k, live, learned in pending:
        initial_stock = max(0.0, float(inst.S[k, i]))
        balance = (
            (initial_stock + 0.5) / (live + 0.5)
            * (float(future) / initial_future)
        )
        multiplier = min(3.0, max(0.0, balance) ** 0.8)

        # This is a bound on future opportunity value, not an item-level
        # allocation of box fees. Actual boxes are evaluated only per order.
        cap = 0.0
        for region in range(J):
            bound = (
                float(inst.c[0, i, region])
                - float(inst.c[k, i, region])
                + fallback_box_bounds[region]
                + max(0.0, -float(inst.b[k, region]))
            )
            cap = max(cap, bound)

        risk = 1.0
        if rates is not None:
            key = (i, int(live))
            if key not in tail_cache:
                tail_cache[key] = _dispatch_demand_tail(future, rates[i], live)
            risk = tail_cache[key]

        # If fewer than live future occurrences of this item arrive, consuming
        # one unit now cannot exhaust this facility's stock for those orders.
        debit = min(cap * risk, min(cap, learned) * multiplier)
        values[r][k] += max(0.0, debit)

    n = len(items)
    facilities = sorted(facilities)

    if n == 1:
        row = values[0]
        chosen = min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
        return {items[0]: int(chosen)}

    plan = _dispatch_exact(values, fees, facilities)
    if plan is not None:
        return {i: int(k) for i, k in zip(items, plan)}

    def objective(candidate):
        # Complete current-order cost plus explicit inventory planning debits.
        # Fallback pays its box whenever, and only whenever, it ships an item.
        return (
            sum(values[r][k] for r, k in enumerate(candidate))
            + sum(fees[k] for k in set(candidate))
        )

    independent = tuple(
        min(row, key=lambda k: (row[k], k == 0, k)) for row in values
    )
    fallback = (0,) * n
    common = set(values[0])
    for row in values[1:]:
        common.intersection_update(row)
    single = min(
        common,
        key=lambda k: (sum(row[k] for row in values) + fees[k], k == 0, k),
    )
    single_plan = (single,) * n

    potential = {
        k: sum(
            max(0.0, row[0] - row[k]) for row in values if k in row
        ) - fees[k]
        for k in facilities
    }
    ranked = sorted(facilities, key=lambda k: (-potential[k], k == 0, k))

    if len(facilities) <= 64:
        targets = facilities
    else:
        preferred = set(independent)
        preferred.update((0, single))
        targets = sorted(preferred, key=lambda k: (-potential[k], k))[:64]
        included = set(targets)
        for k in ranked:
            if len(targets) >= 64:
                break
            if k not in included:
                targets.append(k)
                included.add(k)

    pair_pool = list(dict.fromkeys([0, single] + ranked[:10]))
    pair_best = single_plan
    pair_value = objective(pair_best)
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
            value = objective(candidate)
            if value < pair_value:
                pair_best, pair_value = candidate, value

            # For negative fees, using both boxes can beat independent choices.
            used = set(candidate)
            if len(used) == 1:
                unused = b if a in used else a
                if fees[unused] < 0.0:
                    eligible = [
                        r for r, row in enumerate(values) if unused in row
                    ]
                    if eligible:
                        r = min(
                            eligible,
                            key=lambda r: (
                                values[r][unused] - values[r][candidate[r]], r
                            ),
                        )
                        changed = list(candidate)
                        changed[r] = unused
                        changed = tuple(changed)
                        value = objective(changed)
                        if value < pair_value:
                            pair_best, pair_value = changed, value

    seeds = sorted(
        {independent, fallback, single_plan, pair_best},
        key=lambda candidate: (objective(candidate), candidate),
    )
    best_plan = seeds[0]
    best_value = objective(best_plan)

    for seed in seeds:
        target_count = len(set(targets).union(seed))
        passes = max(1, min(8, 80000 // max(1, n * target_count)))
        candidate = _dispatch_improve(values, fees, seed, targets, passes)
        value = objective(candidate)
        if value < best_value - 1.0e-10:
            best_plan, best_value = candidate, value

    return {i: int(k) for i, k in zip(items, best_plan)}