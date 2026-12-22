# DISPATCH_STRATEGY: Decode the artifact's scarcity-adjusted priorities, adapt
# their implied inventory debits to live stock and remaining periods, and
# minimize item costs plus those planning debits and exact per-order box fees.
# Use exact order-level optimization for small problems and bounded multi-start
# consolidation otherwise. Invalid artifacts explicitly use zero learned debit.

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
    except (ValueError, TypeError, OverflowError):
        return None
    if not (0.0 < scale < float("inf")):
        return None

    entries = data.get("entries")
    if not isinstance(entries, (bytes, bytearray)):
        return None
    stride = width + 4
    if len(entries) > 232000 or len(entries) % stride:
        return None

    count = len(entries) // stride

    # Bounded structural checks; individual lookups also require an exact key.
    samples = min(9, count)
    previous = -1
    for h in range(samples):
        position = h * (count - 1) // max(1, samples - 1)
        offset = position * stride
        index = int.from_bytes(entries[offset:offset + width], "little")
        if not (I * J <= index < K * I * J) or index <= previous:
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
    key = int.from_bytes(entries[offset:offset + width], "little")
    if key != index:
        return default

    code = int.from_bytes(
        entries[offset + width:offset + stride], "little", signed=True
    )
    priority = code * scale
    if not (-float("inf") < priority < float("inf")):
        return default
    return priority


def _dispatch_exact(values, fees, facilities):
    """Facility-layer subset DP: each used facility pays its box exactly once."""
    n = len(values)
    size = 1 << n
    full = size - 1
    infinity = float("inf")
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
        fee = fees[k]
        for mask, base in enumerate(dp):
            if base == infinity:
                continue
            free = available & (full ^ mask)
            subset = free
            while subset:
                destination = mask | subset
                candidate = base + subset_cost[subset] + fee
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
    """Exact-gain, one-target consolidation moves on complete order plans."""
    plan = list(seed)
    targets = sorted(set(targets).union(plan))

    for _ in range(passes):
        groups = {}
        for r, k in enumerate(plan):
            groups.setdefault(k, []).append(r)

        winning_gain = 1.0e-10
        winning_target = None
        winning_moves = None

        for target in targets:
            options = []
            for source, members in groups.items():
                if source == target:
                    continue

                changes = []
                for r in members:
                    if target in values[r]:
                        changes.append(
                            (values[r][source] - values[r][target], r)
                        )
                if not changes:
                    continue

                best_gain = None
                best_moves = None

                # A proper subset leaves this order's source box in use.
                if len(members) > 1:
                    partial = [entry for entry in changes if entry[0] > 0.0]
                    if len(partial) == len(members):
                        omit = min(partial, key=lambda entry: entry[0])[1]
                        partial = [entry for entry in partial if entry[1] != omit]
                    elif not partial:
                        partial = [max(changes, key=lambda entry: entry[0])]
                    if partial:
                        best_gain = sum(entry[0] for entry in partial)
                        best_moves = tuple(entry[1] for entry in partial)

                # Moving the whole source group removes its current-order box.
                if len(changes) == len(members):
                    gain = sum(entry[0] for entry in changes) + fees[source]
                    if best_gain is None or gain > best_gain:
                        best_gain = gain
                        best_moves = tuple(members)

                if best_gain is not None:
                    options.append((best_gain, best_moves))

            if not options:
                continue

            selected = [entry for entry in options if entry[0] > 0.0]
            if not selected:
                # Opening a negative-fee box still requires shipping an item.
                selected = [max(options, key=lambda entry: entry[0])]

            gain = sum(entry[0] for entry in selected)
            if target not in groups:
                gain -= fees[target]

            if gain > winning_gain:
                winning_gain = gain
                winning_target = target
                winning_moves = tuple(
                    r for _, members in selected for r in members
                )

        if winning_target is None:
            break
        for r in winning_moves:
            plan[r] = winning_target

    return tuple(plan)


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed interface data triggers the explicit zero-debit mode.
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
    facilities = {0}

    for i in items:
        fallback_cost = float(inst.c[0, i, j])
        row = {0: fallback_cost}

        for k in range(1, K):
            live = float(S[k, i])
            if live < 1.0:
                continue

            actual_cost = float(inst.c[k, i, j])
            raw_saving = fallback_cost - actual_cost
            index = (k * I + i) * J + j
            priority = _dispatch_priority(layout, index, raw_saving)
            learned_debit = max(0.0, raw_saving - priority)
            debit = 0.0

            if learned_debit > 0.0 and future > 0 and live < future + 1:
                # This is an opportunity-value bound, not a charged box cost.
                # It also limits the influence of numerically corrupted scores.
                cap = 0.0
                for region in range(J):
                    replacement_bound = (
                        float(inst.c[0, i, region])
                        - float(inst.c[k, i, region])
                        + max(0.0, float(inst.b[0, region]))
                        + max(0.0, -float(inst.b[k, region]))
                    )
                    cap = max(cap, replacement_bound)

                initial_stock = max(0.0, float(inst.S[k, i]))
                balance = (
                    (initial_stock + 0.5) / (live + 0.5)
                    * (float(future) / initial_future)
                )
                multiplier = min(2.5, max(0.0, balance) ** 0.6)
                debit = min(cap, min(cap, learned_debit) * multiplier)

            # With no future periods, or enough stock for every remaining
            # period including this one, no inventory opportunity cost remains.
            row[k] = actual_cost + debit
            facilities.add(k)

        values.append(row)

    n = len(items)
    facilities = sorted(facilities)

    if n == 1:
        row = values[0]
        chosen = min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
        return {items[0]: int(chosen)}

    if n <= 9 and len(facilities) * (3 ** n) <= 180000:
        plan = _dispatch_exact(values, fees, facilities)
        return {i: int(k) for i, k in zip(items, plan)}

    def objective(plan):
        # Exactly one current-order box fee for every facility actually used,
        # including fallback. Values additionally contain planning debits.
        return (
            sum(values[r][k] for r, k in enumerate(plan))
            + sum(fees[k] for k in set(plan))
        )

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
        key=lambda k: (sum(row[k] for row in values) + fees[k], k == 0, k)
    )
    single_plan = (single,) * n

    # Rank facility targets by artifact-adjusted potential against fallback.
    potential = {}
    for k in facilities:
        potential[k] = (
            sum(
                max(0.0, row[0] - row[k])
                for row in values if k in row
            )
            - fees[k]
        )
    ranked = sorted(facilities, key=lambda k: (-potential[k], k))

    if len(facilities) <= 64:
        targets = facilities
    else:
        preferred = set(independent)
        preferred.update((0, single))
        targets = sorted(preferred, key=lambda k: (-potential[k], k))[:64]
        selected_targets = set(targets)
        for k in ranked:
            if len(targets) >= 64:
                break
            if k not in selected_targets:
                targets.append(k)
                selected_targets.add(k)

    # A small two-facility search supplies another complete, fee-aware seed.
    pair_pool = list(dict.fromkeys([0, single] + ranked[:8]))
    pair_best = single_plan
    pair_value = objective(pair_best)
    for left in range(len(pair_pool)):
        a = pair_pool[left]
        for right in range(left + 1, len(pair_pool)):
            b = pair_pool[right]
            candidate = []
            feasible = True
            for row in values:
                if a in row and b in row:
                    candidate.append(a if row[a] <= row[b] else b)
                elif a in row:
                    candidate.append(a)
                elif b in row:
                    candidate.append(b)
                else:
                    feasible = False
                    break
            if feasible:
                candidate = tuple(candidate)
                value = objective(candidate)
                if value < pair_value:
                    pair_value = value
                    pair_best = candidate

    seeds = sorted(
        {independent, fallback, single_plan, pair_best},
        key=lambda plan: (objective(plan), plan),
    )
    best_plan = seeds[0]
    best_value = objective(best_plan)

    for seed in seeds:
        target_count = len(set(targets).union(seed))
        passes = max(1, min(8, 120000 // max(1, n * target_count)))
        candidate = _dispatch_improve(values, fees, seed, targets, passes)
        value = objective(candidate)
        if value < best_value - 1.0e-10:
            best_plan = candidate
            best_value = value

    return {i: int(k) for i, k in zip(items, best_plan)}