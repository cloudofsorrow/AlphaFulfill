# DISPATCH_STRATEGY: Decode the artifact's single joint-inventory value model
# for each item at h=T-t-1. Add exact one-unit continuation losses to actual
# shipping costs, then optimize the complete order with every used facility's
# per-order box fee, using exact small-state DP and bounded search otherwise.


def _jv_marginals(record, item, S, h, K, B):
    if h <= 0:
        return {}

    _, facilities, kind, payload = record
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return {}
    if len(facilities) >= K:
        return {}
    if any(not isinstance(k, int) or not 1 <= k < K for k in facilities):
        return {}
    if any(a >= b for a, b in zip(facilities, facilities[1:])):
        return {}
    if not isinstance(payload, (tuple, list)) or len(payload) != 4:
        return {}
    if not isinstance(kind, str):
        return {}

    infinity = float("inf")
    stocks = [float(S[k, item]) for k in facilities]
    if any(not 0.0 <= s < infinity for s in stocks):
        return {}
    active = [g for g, s in enumerate(stocks) if s >= 1.0]
    if not active:
        return {}

    G = len(facilities)

    if kind == "bellman":
        caps, times, unit, blob = payload
        if not isinstance(caps, (tuple, list)) or len(caps) != G:
            return {}
        if not isinstance(times, (tuple, list)) or not 2 <= len(times) <= 24:
            return {}
        horizon = int(inst.T)
        if any(not isinstance(x, int) or not 0 <= x <= horizon for x in caps):
            return {}
        if any(not isinstance(x, int) for x in times):
            return {}
        if times[0] != 0 or times[-1] != horizon:
            return {}
        if any(a >= b for a, b in zip(times, times[1:])):
            return {}

        unit = float(unit)
        if not 0.0 < unit < infinity:
            return {}
        if not isinstance(blob, (bytes, bytearray)):
            return {}

        strides = []
        N = 1
        for cap in caps:
            strides.append(N)
            N *= cap + 1
            if N > 512:
                return {}
        if len(blob) != 2 * len(times) * N:
            return {}

        coordinates = [
            min(caps[g], max(0, int(stocks[g]))) for g in range(G)
        ]
        state = sum(coordinates[g] * strides[g] for g in range(G))

        left = 0
        while left + 1 < len(times) and times[left + 1] <= h:
            left += 1
        right = min(left + 1, len(times) - 1)
        weight = (
            (h - times[left]) / (times[right] - times[left])
            if right != left else 0.0
        )

        result = {}
        for g in active:
            # Decrement the live stock before clamping to the table rectangle.
            after_coordinate = min(
                caps[g], max(0, int(stocks[g] - 1.0))
            )
            after_state = state + (
                after_coordinate - coordinates[g]
            ) * strides[g]
            if after_state == state:
                result[facilities[g]] = 0.0
                continue

            differences = []
            for knot in (left, right):
                if times[knot] == 0:
                    differences.append(0.0)
                else:
                    p = 2 * (knot * N + state)
                    r = 2 * (knot * N + after_state)
                    differences.append(
                        blob[p] + 256 * blob[p + 1]
                        - blob[r] - 256 * blob[r + 1]
                    )
            loss = unit * (
                (1.0 - weight) * differences[0]
                + weight * differences[1]
            )
            if not -infinity < loss < infinity:
                return {}
            result[facilities[g]] = max(0.0, loss)
        return result

    if kind != "envelope" or not isinstance(B, int) or not 1 <= B <= 64:
        return {}

    price_unit, mean_unit, noise_unit, blob = payload
    price_unit = float(price_unit)
    mean_unit = float(mean_unit)
    noise_unit = float(noise_unit)
    if any(
        not 0.0 < u < infinity
        for u in (price_unit, mean_unit, noise_unit)
    ):
        return {}
    if not isinstance(blob, (bytes, bytearray)):
        return {}

    W = G + 1 + B
    if len(blob) % (2 * W):
        return {}
    F = len(blob) // (2 * W)
    if not 2 <= F <= 52:
        return {}

    words = [
        blob[p] + 256 * blob[p + 1] for p in range(0, len(blob), 2)
    ]
    M = 2 * B
    root_h = h ** 0.5
    faces = []
    before_minima = [infinity] * M

    for f in range(F):
        offset = f * W
        prices = [words[offset + g] * price_unit for g in range(G)]
        stock_value = sum(prices[g] * stocks[g] for g in range(G))
        target = h * words[offset + G] * mean_unit
        if not 0.0 <= stock_value < infinity or not 0.0 <= target < infinity:
            return {}

        raw = []
        for a in range(B):
            deviation = (
                root_h * (words[offset + G + 1 + a] - 32768) * noise_unit
            )
            if not -infinity < deviation < infinity:
                return {}
            # The same (scenario, sign) indexing is retained for every face.
            raw.append(max(0.0, target + deviation))
            raw.append(max(0.0, target - deviation))

        raw_mean = sum(raw) / M
        if not 0.0 <= raw_mean < infinity:
            return {}
        scale = target / raw_mean if raw_mean > 0.0 else 0.0
        values = [stock_value + r * scale for r in raw]
        if any(not 0.0 <= value < infinity for value in values):
            return {}

        faces.append((prices, values))
        for a, value in enumerate(values):
            if value < before_minima[a]:
                before_minima[a] = value

    result = {}
    for g in active:
        difference = 0.0
        for a in range(M):
            # Re-minimize over ALL faces after consuming the entire unit.
            after = min(values[a] - prices[g] for prices, values in faces)
            difference += before_minima[a] - after
        loss = difference / M
        if not -infinity < loss < infinity:
            return {}
        result[facilities[g]] = max(0.0, loss)
    return result


def _jv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jv_polish(rows, fees, start, targets):
    current = tuple(start)
    current_cost = _jv_cost(rows, fees, current)
    m = len(rows)
    edges = sum(len(row) for row in rows)
    rounds = max(
        1, min(7, 80000 // max(1, 3 * edges + len(targets) * m + m * m))
    )

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        best, best_cost = current, current_cost

        # Individual moves account for both opening and closing box fees.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - rows[a][old]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old]) == 1:
                    delta -= fees[old]
                if current_cost + delta < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    value = _jv_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = tuple(proposal), value

        # Consolidate arbitrary profitable subsets of existing shipping groups.
        destinations = tuple(dict.fromkeys(tuple(targets) + tuple(groups)))
        for k in destinations:
            proposal = list(current)
            changed = False
            forced_change = float("inf")
            forced_indices = ()

            for old, indices in groups.items():
                if old == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old])
                    for a in indices if k in rows[a]
                ]
                if not eligible:
                    continue

                negative = [(a, d) for a, d in eligible if d < 0.0]
                # This option must leave the old facility in use.
                if len(negative) == len(indices):
                    keep = max(negative, key=lambda entry: entry[1])[0]
                    negative = [(a, d) for a, d in negative if a != keep]

                options = [(0.0, ())]
                if negative:
                    options.append((
                        sum(d for _, d in negative),
                        tuple(a for a, _ in negative),
                    ))
                if len(eligible) == len(indices):
                    options.append((
                        sum(d for _, d in eligible) - fees[old],
                        tuple(indices),
                    ))
                a_single, d_single = min(eligible, key=lambda entry: entry[1])
                if len(indices) == 1:
                    d_single -= fees[old]
                options.append((d_single, (a_single,)))

                change, moved = min(options, key=lambda entry: entry[0])
                if change < -1e-12:
                    for a in moved:
                        proposal[a] = k
                    changed = True

                for change, moved in options:
                    if moved and change < forced_change:
                        forced_change, forced_indices = change, moved

            # Also permit opening a negative-fee facility with a nonempty group.
            if (
                not changed and k not in groups and fees[k] < 0.0
                and forced_indices
            ):
                for a in forced_indices:
                    proposal[a] = k
                changed = True

            if changed:
                value = _jv_cost(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best, best_cost = tuple(proposal), value

        # Close a facility and rebuild its whole group, charging new boxes once.
        for closed, indices in groups.items():
            proposal = list(current)
            opened = set(groups)
            opened.remove(closed)
            feasible = True
            for a in sorted(indices, key=lambda x: len(rows[x])):
                alternatives = [k for k in rows[a] if k != closed]
                if not alternatives:
                    feasible = False
                    break
                k = min(
                    alternatives,
                    key=lambda k: (
                        rows[a][k] + (0.0 if k in opened else fees[k]),
                        k == 0, k,
                    ),
                )
                proposal[a] = k
                opened.add(k)
            if feasible:
                value = _jv_cost(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best, best_cost = tuple(proposal), value

        if best == current:
            break
        current, current_cost = best, best_cost

    return current


def _jv_search(rows, fees, incumbent):
    """Bounded assignment search with valid, shared-box lower bounds."""
    m = len(rows)
    facilities = sorted({k for row in rows for k in row})
    if m > 32 or len(facilities) > 64 or any(fees[k] < 0.0 for k in facilities):
        return incumbent

    priorities = []
    for a, row in enumerate(rows):
        costs = sorted(value + fees[k] for k, value in row.items())
        regret = costs[1] - costs[0] if len(costs) > 1 else float("inf")
        priorities.append((-regret, len(row), a))
    order = [entry[2] for entry in sorted(priorities)]
    ordered_rows = [rows[a] for a in order]
    bits = {k: 1 << a for a, k in enumerate(facilities)}

    counts = [None] * (m + 1)
    counts[m] = {}
    suffix_min = [0.0] * (m + 1)
    for d in range(m - 1, -1, -1):
        counts[d] = dict(counts[d + 1])
        for k in ordered_rows[d]:
            counts[d][k] = counts[d].get(k, 0) + 1
        suffix_min[d] = suffix_min[d + 1] + min(ordered_rows[d].values())

    best_plan = tuple(incumbent)
    best_cost = _jv_cost(rows, fees, best_plan)
    stack = [(0, 0, 0.0, ())]
    seen = {}
    work = 0
    budget = 65000

    while stack and work < budget:
        depth, mask, cost, partial = stack.pop()
        if cost + suffix_min[depth] >= best_cost - 1e-10:
            continue

        key = (depth, mask)
        previous = seen.get(key)
        if previous is not None and previous <= cost:
            continue
        if previous is not None or len(seen) < 12000:
            seen[key] = cost

        # An unopened nonnegative box fee can be spread across all remaining
        # items eligible to use it. Any actual completion pays at least this.
        shares = {
            k: (0.0 if mask & bits[k] else fees[k] / count)
            for k, count in counts[depth].items()
        }
        lower = cost
        for row in ordered_rows[depth:]:
            lower += min(value + shares[k] for k, value in row.items())
            work += len(row)
        if lower >= best_cost - 1e-10 or work >= budget:
            continue

        branches = []
        for k, variable in ordered_rows[depth].items():
            new_mask = mask | bits[k]
            new_cost = cost + variable
            if not mask & bits[k]:
                new_cost += fees[k]
            work += 1
            if new_cost + suffix_min[depth + 1] >= best_cost - 1e-10:
                continue

            following = partial + (k,)
            if depth + 1 == m:
                plan = [0] * m
                for a, facility in zip(order, following):
                    plan[a] = facility
                best_plan, best_cost = tuple(plan), new_cost
            else:
                branches.append((
                    new_cost, k == 0, k, new_mask, following
                ))

        branches.sort(reverse=True)
        for new_cost, _, _, new_mask, following in branches:
            stack.append((depth + 1, new_mask, new_cost, following))

    return best_plan


def _jv_route(rows, fees):
    # Safe item-option dominance: switching to a standalone alternative costs
    # no more than its variable cost plus its nonnegative opening fee.
    reduced = []
    for row in rows:
        ceiling = min(value + max(0.0, fees[k]) for k, value in row.items())
        reduced.append({
            k: value for k, value in row.items()
            if fees[k] < 0.0 or value <= ceiling + 1e-12
        })
    rows = reduced
    m = len(rows)
    if m == 1:
        row = rows[0]
        return (min(row, key=lambda k: (row[k] + fees[k], k == 0, k)),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows) if nf <= 15 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m) // 2
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= min(200000, partition_work):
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
                    previous = following.get(new_mask)
                    if previous is None or value < previous[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 200000:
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

    standalone = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
        for row in rows
    )
    variable = tuple(
        min(row, key=lambda k: (row[k], k == 0, k)) for row in rows
    )
    fallback = tuple(
        0 if 0 in row else standalone[a] for a, row in enumerate(rows)
    )
    seeds = {standalone, variable, fallback}
    ranked = []

    for k in facilities:
        full = tuple(
            k if k in row else standalone[a] for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[standalone[a]] else standalone[a]
            for a, row in enumerate(rows)
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_jv_cost(rows, fees, full), _jv_cost(rows, fees, selective)),
            k,
        ))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:28])
    scored = sorted(
        ((_jv_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]
    for _, start in scored[:3]:
        proposal = _jv_polish(rows, fees, start, targets)
        value = _jv_cost(rows, fees, proposal)
        if value < best_cost:
            best_cost, best_plan = value, proposal

    return _jv_search(rows, fees, best_plan)


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed artifact containers are treated as absent guidance.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    wanted = set(items)
    models = {}
    duplicates = set()
    B = 0

    if (
        isinstance(data, dict)
        and isinstance(data.get("schema"), str)
        and data.get("schema") == "adaptive_joint_values_v2"
    ):
        candidate_B = data.get("noise_pairs")
        if isinstance(candidate_B, int) and 1 <= candidate_B <= 64:
            B = candidate_B
        records = data.get("items")
        if (
            isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if not isinstance(item, int) or item not in wanted:
                    continue
                if item in models or item in duplicates:
                    models.pop(item, None)
                    duplicates.add(item)
                else:
                    models[item] = record

    rows = []
    infinity = float("inf")
    for item in items:
        opportunities = {}
        record = models.get(item)
        if record is not None and h > 0:
            try:
                opportunities = _jv_marginals(record, item, S, h, K, B)
            except (TypeError, ValueError, OverflowError, IndexError):
                # Reject this malformed record, not other valid item models.
                opportunities = {}

        row = {}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                value = float(inst.c[k, item, j]) + opportunities.get(k, 0.0)
                if -infinity < value < infinity:
                    row[k] = value
        # Fallback has zero modeled opportunity cost, but pays its actual box.
        row[0] = float(inst.c[0, item, j])
        rows.append(row)

    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _jv_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}