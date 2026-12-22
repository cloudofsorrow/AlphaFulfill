# DISPATCH_STRATEGY: Interpolate the artifact's marginal inventory bids at
# h=max(0,T-t-1) and live pre-consumption stock. Optimize whole-order variable
# costs plus those bids and one box fee per actually used facility, including
# fallback. Use exact configuration optimization when small, otherwise bounded
# multistart local search. Invalid artifacts explicitly receive zero bids.

def _inventory_bids(artifact, items, S, h, K, I):
    # None denotes invalid guidance; {} denotes valid, possibly zero, bids.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        return None

    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "stochastic_inventory_bids_v2":
        return None

    horizons = data.get("horizon_grid")
    resources = data.get("resources")
    packed = data.get("bid_u8")
    if not isinstance(horizons, (tuple, list)) or not 1 <= len(horizons) <= 64:
        return None
    if not isinstance(resources, (tuple, list)):
        return None
    if len(resources) > max(0, (K - 1) * I):
        return None
    if not isinstance(packed, (bytes, bytearray)):
        return None

    previous = -1
    for value in horizons:
        if type(value) is not int or value < 0 or value <= previous:
            return None
        previous = value

    H = len(horizons)
    if h <= 0 or horizons[-1] == 0:
        # There is no opportunity cost beyond the horizon.
        return {}

    if h >= horizons[-1]:
        gl = gh = H - 1
        horizon_weight = 0.0
    else:
        gh = 0
        while horizons[gh] < h:
            gh += 1
        gl = gh - 1
        lower_horizon = horizons[gl] if gl >= 0 else 0
        horizon_weight = (
            (h - lower_horizon) / (horizons[gh] - lower_horizon)
        )

    wanted = set(items)
    bids = {}
    offset = 0
    previous_id = -1
    infinity = float("inf")

    for record in resources:
        if not isinstance(record, (tuple, list)) or len(record) != 3:
            return None
        flat_id, nodes, scale = record
        if (
            type(flat_id) is not int
            or flat_id <= previous_id
            or not I <= flat_id < K * I
        ):
            return None
        previous_id = flat_id

        if not isinstance(nodes, (tuple, list)) or not 1 <= len(nodes) <= 64:
            return None
        previous_node = 0
        for node in nodes:
            if type(node) is not int or node <= previous_node:
                return None
            previous_node = node

        if not isinstance(scale, (int, float)):
            return None
        try:
            scale = float(scale)
        except (ValueError, TypeError, OverflowError):
            return None
        if not 0.0 < scale < infinity:
            return None

        B = len(nodes)
        next_offset = offset + H * B
        if next_offset > len(packed):
            return None

        k, i = divmod(flat_id, I)
        if i in wanted:
            stock = float(S[k, i])
            if 1.0 <= stock <= nodes[-1]:
                a = 0
                while a + 1 < B and nodes[a + 1] <= stock:
                    a += 1
                if stock <= nodes[0] or a == B - 1:
                    z = a
                    stock_weight = 0.0
                else:
                    z = a + 1
                    stock_weight = (
                        (stock - nodes[a]) / (nodes[z] - nodes[a])
                    )

                values = []
                for g in (gl, gh):
                    if g < 0 or horizons[g] == 0:
                        values.append(0.0)
                    else:
                        base = offset + g * B
                        left = (packed[base + a] / 255.0) ** 2
                        right = (packed[base + z] / 255.0) ** 2
                        values.append(scale * (
                            (1.0 - stock_weight) * left
                            + stock_weight * right
                        ))
                bid = (
                    (1.0 - horizon_weight) * values[0]
                    + horizon_weight * values[1]
                )
                if bid > 0.0:
                    bids[flat_id] = bid
            # Stock above the final node has zero bid by the artifact schema.
        offset = next_offset

    if offset != len(packed):
        return None
    return bids


def _configuration_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _exact_configuration(rows, fees, facilities):
    m = len(rows)
    nf = len(facilities)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    if min(facility_work, partition_work) > 160000:
        return None

    if facility_work <= partition_work:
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
                        # This fee is local to the current order.
                        value += fees[k]
                    incumbent = following.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        following[new_mask] = (value, old_plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # With nonnegative fees, an optimum partitions the items into facility
    # groups; using the same facility in two groups cannot improve the optimum.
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


def _refine_configuration(rows, fees, initial, candidates, rounds):
    plan = list(initial)
    tolerance = 1e-10

    for _ in range(rounds):
        starting_cost = _configuration_cost(rows, fees, plan)
        counts = {}
        for k in plan:
            counts[k] = counts.get(k, 0) + 1

        # Sequential single-item moves account for both opening and removing
        # boxes within this order, not across orders.
        for a, row in enumerate(rows):
            old = plan[a]
            destination = old
            best_delta = 0.0
            closing_credit = fees[old] if counts[old] == 1 else 0.0
            for k, variable in row.items():
                if k == old:
                    continue
                delta = variable - row[old] - closing_credit
                if counts.get(k, 0) == 0:
                    delta += fees[k]
                if delta < best_delta - tolerance:
                    destination, best_delta = k, delta
            if destination != old:
                plan[a] = destination
                counts[old] -= 1
                counts[destination] = counts.get(destination, 0) + 1

        current = tuple(plan)
        current_cost = _configuration_cost(rows, fees, current)
        best, best_cost = current, current_cost
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Star moves can consolidate several existing boxes into one.
        for target in candidates:
            proposal = list(current)
            moved = False
            activation = None

            for old, indices in groups.items():
                if old == target:
                    continue
                eligible = [
                    (a, rows[a][target] - rows[a][old])
                    for a in indices if target in rows[a]
                ]
                if not eligible:
                    continue

                options = []
                negative = [(a, d) for a, d in eligible if d < 0.0]
                if len(negative) == len(indices):
                    # A proper partial move keeps the old box. This matters
                    # when fees happen to be negative.
                    leave = max(negative, key=lambda entry: entry[1])[0]
                    negative = [(a, d) for a, d in negative if a != leave]
                if negative:
                    options.append((
                        sum(d for _, d in negative),
                        tuple(a for a, _ in negative),
                    ))
                if len(indices) > 1:
                    a, delta = min(eligible, key=lambda entry: entry[1])
                    options.append((delta, (a,)))
                if len(eligible) == len(indices):
                    options.append((
                        sum(d for _, d in eligible) - fees[old],
                        tuple(indices),
                    ))

                delta, selected = min(options, key=lambda entry: entry[0])
                if activation is None or delta < activation[0]:
                    activation = (delta, selected)
                if delta < -tolerance:
                    for a in selected:
                        proposal[a] = target
                    moved = True

            if not moved and target not in groups and activation is not None:
                # Also permits a negative target fee to justify a move.
                for a in activation[1]:
                    proposal[a] = target
                moved = True

            if moved:
                proposal = tuple(proposal)
                value = _configuration_cost(rows, fees, proposal)
                if value < best_cost - tolerance:
                    best, best_cost = proposal, value

        # Closing a box may require redistributing its items among several
        # already-used facilities, rather than moving them to one target.
        closable = sorted(groups, key=lambda k: fees[k], reverse=True)[:24]
        for closed in closable:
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
                value = _configuration_cost(rows, fees, proposal)
                if value < best_cost - tolerance:
                    best, best_cost = proposal, value

        plan = list(best)
        if best_cost >= starting_cost - tolerance:
            break

    return tuple(plan)


def _heuristic_configuration(rows, fees, facilities):
    m = len(rows)
    fallback = (0,) * m
    variable = tuple(min(row, key=row.get) for row in rows)

    coverage = {k: 0 for k in facilities}
    for row in rows:
        for k in row:
            coverage[k] += 1
    shared_fee = tuple(
        min(row, key=lambda k: row[k] + fees[k] / coverage[k])
        for row in rows
    )

    best = min(
        (fallback, variable, shared_fee),
        key=lambda plan: _configuration_cost(rows, fees, plan),
    )
    best_cost = _configuration_cost(rows, fees, best)

    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        local_cost = float("inf")
        for proposal in (full, selective):
            value = _configuration_cost(rows, fees, proposal)
            local_cost = min(local_cost, value)
            if value < best_cost:
                best, best_cost = proposal, value
        ranking.append((local_cost, k))
    ranking.sort()

    if len(facilities) <= 64:
        candidates = facilities
    else:
        candidate_set = {0}
        candidate_set.update(k for _, k in ranking[:32])
        for proposal in (best, variable, shared_fee):
            for k in proposal:
                if len(candidate_set) >= 64:
                    break
                candidate_set.add(k)
        candidates = tuple(sorted(candidate_set))

    seeds = []
    for proposal in (best, variable, shared_fee, fallback):
        if proposal not in seeds:
            seeds.append(proposal)

    work_per_round = (
        2 * sum(len(row) for row in rows)
        + 3 * m * len(candidates)
    )
    rounds = max(
        1, min(5, 180000 // max(1, len(seeds) * work_per_round))
    )
    for seed in seeds:
        proposal = _refine_configuration(
            rows, fees, seed, candidates, rounds
        )
        value = _configuration_cost(rows, fees, proposal)
        if value < best_cost:
            best, best_cost = proposal, value
    return best


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)

    bids = _inventory_bids(artifact, items, S, h, K, I)
    if bids is None:
        # Explicit emergency behavior for absent or structurally invalid data.
        # Normal operation uses the decoded artifact bids without rescaling.
        bids = {}

    if not items:
        return {}

    rows = []
    participating = {0}
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + bids.get(k * I + i, 0.0)
                participating.add(k)
        rows.append(row)

    facilities = tuple(sorted(participating))
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _exact_configuration(rows, fees, facilities)
    if plan is None:
        plan = _heuristic_configuration(rows, fees, facilities)

    # Every real destination came from a live-stock-feasible row. Unique items
    # ensure that this order cannot consume the same resource more than once.
    return {i: int(k) for i, k in zip(items, plan)}