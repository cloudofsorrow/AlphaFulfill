# DISPATCH_STRATEGY: Decode the artifact once per relevant item into a local,
# artifact-only cache. Recompute its joint-inventory continuation differences
# from live stock and the remaining calendar periods. Optimize the complete
# order's actual item costs plus those differences and one box fee per used
# facility, using exact dynamic programming when small and bounded joint
# reassignment search otherwise. Invalid models receive zero continuation cost.

def _jie_decode(record, K, B, xp):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None

    _, facilities, price_unit, mean_unit, noise_unit, blob = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 0 < G < K:
        return None

    previous = 0
    for k in facilities:
        if type(k) is not int or not previous < k < K:
            return None
        previous = k

    units = (price_unit, mean_unit, noise_unit)
    infinity = float("inf")
    for unit in units:
        if not isinstance(unit, (int, float)):
            return None
        try:
            value = float(unit)
        except (ValueError, OverflowError):
            return None
        if not 0.0 < value < infinity or value * 65535.0 == infinity:
            return None
    price_unit, mean_unit, noise_unit = map(float, units)

    if not isinstance(blob, (bytes, bytearray)):
        return None
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return None
    F = len(blob) // stride
    if not 2 <= F <= 52:
        return None

    facilities = tuple(facilities)
    if xp is not None:
        words = xp.frombuffer(blob, dtype="<u2").reshape(F, width)
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        deviations = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * noise_unit
        return facilities, prices, means, deviations

    prices, means, deviations = [], [], []
    for f in range(F):
        offset = f * stride
        words = [
            blob[p] + 256 * blob[p + 1]
            for p in range(offset, offset + stride, 2)
        ]
        prices.append(tuple(word * price_unit for word in words[:G]))
        means.append(words[G] * mean_unit)
        deviations.append(tuple(
            (word - 32768) * noise_unit for word in words[G + 1:]
        ))
    return facilities, tuple(prices), tuple(means), tuple(deviations)


def _jie_opportunities(model, item, S, h, B, xp):
    if model is None or h <= 0:
        return {}

    facilities, prices, means, deviations = model
    stocks = [float(S[k, item]) for k in facilities]
    infinity = float("inf")
    if any(not 0.0 <= stock < infinity for stock in stocks):
        return {}
    active = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not active:
        return {}

    root_h = h ** 0.5

    if xp is not None:
        # Temporary arrays depend on S and h; none enter the decode cache.
        with xp.errstate(over="ignore", invalid="ignore", divide="ignore"):
            expected = h * means
            noise = root_h * deviations
            intercepts = xp.concatenate((
                xp.maximum(0.0, expected[:, None] + noise),
                xp.maximum(0.0, expected[:, None] - noise),
            ), axis=1)
            averages = intercepts.mean(axis=1)
            if not (
                bool(xp.isfinite(expected).all())
                and bool(xp.isfinite(averages).all())
            ):
                return {}

            scales = xp.divide(
                expected,
                averages,
                out=xp.zeros_like(expected),
                where=averages > 0.0,
            )
            intercepts *= scales[:, None]

            inventory_terms = prices @ xp.asarray(stocks, dtype=float)
            values = inventory_terms[:, None] + intercepts
            if not bool(xp.isfinite(values).all()):
                return {}

            baseline = values.min(axis=0)
            opportunities = {}
            # Each depletion re-minimizes over every face. Blocks bound
            # temporary memory while retaining correlated scenario indices.
            for start in range(0, len(active), 16):
                indices = active[start:start + 16]
                depleted = (
                    values[:, :, None]
                    - prices[:, indices][:, None, :]
                ).min(axis=0)
                losses = (
                    baseline[:, None] - depleted
                ).mean(axis=0)
                if not bool(xp.isfinite(losses).all()):
                    return {}
                for g, loss in zip(indices, losses):
                    opportunities[facilities[g]] = max(0.0, float(loss))
            return opportunities

    # Dependency-free implementation of the identical envelope calculation.
    scenario_count = 2 * B
    values = []
    for face, mean, deviations_row in zip(prices, means, deviations):
        expected = h * mean
        if not 0.0 <= expected < infinity:
            return {}
        scaled_noise = [root_h * z for z in deviations_row]
        if any(not -infinity < z < infinity for z in scaled_noise):
            return {}

        intercepts = [
            max(0.0, expected + z) for z in scaled_noise
        ] + [
            max(0.0, expected - z) for z in scaled_noise
        ]
        average = sum(value / scenario_count for value in intercepts)
        if not 0.0 <= average < infinity:
            return {}
        scale = expected / average if average > 0.0 else 0.0

        inventory_term = sum(
            price * stock for price, stock in zip(face, stocks)
        )
        row = [
            inventory_term + value * scale for value in intercepts
        ]
        if any(not 0.0 <= value < infinity for value in row):
            return {}
        values.append(row)

    baseline = [
        min(row[m] for row in values) for m in range(scenario_count)
    ]
    opportunities = {}
    for g in active:
        depleted = [infinity] * scenario_count
        for face, row in zip(prices, values):
            slope = face[g]
            for m, value in enumerate(row):
                candidate = value - slope
                if candidate < depleted[m]:
                    depleted[m] = candidate
        loss = sum(
            (baseline[m] - depleted[m]) / scenario_count
            for m in range(scenario_count)
        )
        if not -infinity < loss < infinity:
            return {}
        opportunities[facilities[g]] = max(0.0, loss)
    return opportunities


def _jie_cost(rows, fees, plan):
    return (
        sum(row[k] for row, k in zip(rows, plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_search(rows, fees, facilities):
    m = len(rows)
    fallback = (0,) * m
    seeds = {
        fallback,
        tuple(min(row, key=row.get) for row in rows),
        tuple(
            min(row, key=lambda k: row[k] + fees[k])
            for row in rows
        ),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(
                _jie_cost(rows, fees, full),
                _jie_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        (_jie_cost(rows, fees, plan), plan) for plan in seeds
    )
    best_cost, best_plan = scored[0]

    rounds = max(
        1,
        min(
            6,
            90000 // max(1, m * (len(facilities) + len(targets))),
        ),
    )
    for initial_cost, initial_plan in scored[:2]:
        current, current_cost = initial_plan, initial_cost
        for _ in range(rounds):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            # Single-item moves include opening and closing this order's boxes.
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if current_cost + delta < candidate_cost - 1e-10:
                        proposal = list(current)
                        proposal[a] = k
                        proposal = tuple(proposal)
                        value = _jie_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            # Jointly move profitable subsets or entire shipping groups to
            # a target facility, accounting for every eliminated box.
            for k in targets:
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    chosen = [a for a, delta in eligible if delta < 0.0]
                    change = sum(
                        delta for _, delta in eligible if delta < 0.0
                    )
                    if len(chosen) == len(indices):
                        change -= fees[old]
                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k

                proposal = tuple(proposal)
                value = _jie_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Closing a box may require distributing its items among several
            # other facilities rather than moving them as a single bundle.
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
                    value = _jie_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _jie_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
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
    budget = 48000

    if facility_work <= min(budget, partition_work):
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
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= budget:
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
            if not group:
                return (0,) * m
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    return _jie_search(rows, fees, facilities)


def dispatch(q, j, S, rng, artifact, t, T):
    # Missing or structurally corrupted artifacts are handled explicitly.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)

    # NumPy may be supplied by the execution namespace. No imports or
    # persistent caches are needed; the alternate path uses the same model.
    try:
        xp = np
    except NameError:
        xp = None

    models = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "joint_inventory_envelopes_v1"
            and type(pairs) is int
            and 1 <= pairs <= 128
            and isinstance(records, (tuple, list))
            and len(records) <= I
        ):
            B = pairs
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                item = record[0]
                if type(item) is int and item in wanted and item not in models:
                    models[item] = record

    # This cache contains only deterministic artifact decoding, never stock,
    # time-dependent values, allocations, or information from earlier orders.
    decode_cache = {}
    rows = []
    used_candidates = {0}
    for item in items:
        if item in models and item not in decode_cache:
            decode_cache[item] = _jie_decode(models[item], K, B, xp)

        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h, B, xp
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j])
                    + opportunities.get(k, 0.0)
                )
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _jie_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}