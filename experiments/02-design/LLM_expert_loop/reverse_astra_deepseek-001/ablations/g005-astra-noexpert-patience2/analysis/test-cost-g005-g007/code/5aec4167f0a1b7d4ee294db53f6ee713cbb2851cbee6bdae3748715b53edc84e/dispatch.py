# DISPATCH_STRATEGY: Use the artifact's whole-unit continuation differences at
# h=max(0,T-t-1) as inventory opportunity costs. Jointly optimize item costs plus
# actual per-order box fees, using exact small-order DP and bounded joint local
# search otherwise. Invalid or missing records contribute zero continuation value.

def _ov_bellman(record, item, S, K, h, T):
    if len(record) != 6:
        return {}
    axes, knots, unit, blob = record[2:]
    infinity = float("inf")
    if (
        not isinstance(axes, (tuple, list))
        or not 1 <= len(axes) <= K - 1
        or not isinstance(knots, (tuple, list))
        or not 2 <= len(knots) <= 64
        or not isinstance(unit, float)
        or not 0.0 < unit < infinity
        or not isinstance(blob, (bytes, bytearray))
        or not 0 < len(blob) <= 262144
    ):
        return {}
    previous = -1
    for knot in knots:
        if type(knot) is not int or knot <= previous:
            return {}
        previous = knot
    if knots[0] != 0 or knots[-1] != T or h > T:
        return {}

    seen = set()
    groups = []
    N = 1
    state = 0
    for axis in axes:
        if not isinstance(axis, (tuple, list)) or len(axis) != 2:
            return {}
        facilities, cap = axis
        if (
            not isinstance(facilities, (tuple, list))
            or not facilities
            or type(cap) is not int
            or not 1 <= cap <= T
        ):
            return {}
        total = 0
        for k in facilities:
            if type(k) is not int or not 1 <= k < K or k in seen:
                return {}
            seen.add(k)
            stock = float(S[k, item])
            if stock != stock:
                return {}
            # Saturation preserves both the capped state and the over-cap test.
            if stock >= cap + 1:
                total += cap + 1
            elif stock > 0.0:
                total += int(stock)
        stride = N
        state += min(cap, total) * stride
        groups.append((facilities, cap, total, stride))
        N *= cap + 1
        if N > len(blob) // (3 * len(knots)):
            return {}
    if len(blob) != 3 * N * len(knots):
        return {}

    low, high = 0, len(knots) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if knots[middle] <= h:
            low = middle
        else:
            high = middle
    weight = (h - knots[low]) / float(knots[high] - knots[low])

    offset_low = 3 * (low * N + state)
    offset_high = 3 * (high * N + state)
    base_low = (
        blob[offset_low]
        + 256 * blob[offset_low + 1]
        + 65536 * blob[offset_low + 2]
    )
    base_high = (
        blob[offset_high]
        + 256 * blob[offset_high + 1]
        + 65536 * blob[offset_high + 2]
    )
    result = {}
    for facilities, cap, total, stride in groups:
        if total == 0 or total > cap:
            continue
        offset = offset_low - 3 * stride
        neighbor_low = (
            blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
        )
        offset = offset_high - 3 * stride
        neighbor_high = (
            blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
        )
        marginal = unit * (
            (1.0 - weight) * (base_low - neighbor_low)
            + weight * (base_high - neighbor_high)
        )
        if not -infinity < marginal < infinity:
            return {}
        marginal = max(0.0, marginal)
        for k in facilities:
            if float(S[k, item]) >= 1.0:
                result[k] = marginal
    return result


def _ov_dual(record, item, S, K, h, B):
    if len(record) != 5 or not 1 <= B <= 64:
        return {}
    facilities, units, blob = record[2:]
    infinity = float("inf")
    if (
        not isinstance(facilities, (tuple, list))
        or not 1 <= len(facilities) <= K - 1
        or not isinstance(units, (tuple, list))
        or len(units) != 3
        or not isinstance(blob, (bytes, bytearray))
        or not 0 < len(blob) <= 262144
    ):
        return {}
    if any(
        not isinstance(unit, float) or not 0.0 < unit < infinity
        for unit in units
    ):
        return {}
    stocks = []
    previous = 0
    for k in facilities:
        if type(k) is not int or not previous < k < K:
            return {}
        previous = k
        stock = float(S[k, item])
        if not 0.0 <= stock < infinity:
            return {}
        stocks.append(stock)

    G = len(facilities)
    width = 2 * (G + 1 + B)
    if len(blob) % width:
        return {}
    F = len(blob) // width
    if not 1 <= F <= 256:
        return {}
    if not any(stock >= 1.0 for stock in stocks):
        return {}

    price_unit, mean_unit, noise_unit = units
    scenarios = 2 * B
    root_h = h ** 0.5
    base = [infinity] * scenarios
    faces = []

    for f in range(F):
        start = f * width
        slopes = []
        stock_score = 0.0
        for g, stock in enumerate(stocks):
            offset = start + 2 * g
            price = (blob[offset] + 256 * blob[offset + 1]) * price_unit
            if not 0.0 <= price < infinity:
                return {}
            slopes.append(price)
            stock_score += price * stock
        if not 0.0 <= stock_score < infinity:
            return {}

        offset = start + 2 * G
        mean = h * ((blob[offset] + 256 * blob[offset + 1]) * mean_unit)
        if not 0.0 <= mean < infinity:
            return {}

        raw = []
        for a in range(B):
            offset = start + 2 * (G + 1 + a)
            word = blob[offset] + 256 * blob[offset + 1]
            deviation = root_h * ((word - 32768) * noise_unit)
            if not -infinity < deviation < infinity:
                return {}
            # Scenario a and its sign retain identical positions on every face.
            raw.append(max(0.0, mean + deviation))
            raw.append(max(0.0, mean - deviation))

        raw_mean = sum(raw) / scenarios
        if not 0.0 <= raw_mean < infinity:
            return {}
        factor = mean / raw_mean if raw_mean > 0.0 else 0.0
        scores = [stock_score + value * factor for value in raw]
        if any(not 0.0 <= value < infinity for value in scores):
            return {}
        for m, score in enumerate(scores):
            if score < base[m]:
                base[m] = score
        faces.append((slopes, scores))

    gaps = [
        (slopes, [score - base[m] for m, score in enumerate(scores)])
        for slopes, scores in faces
    ]
    result = {}
    for g, k in enumerate(facilities):
        if stocks[g] < 1.0:
            continue
        differences = [0.0] * scenarios
        for slopes, face_gaps in gaps:
            price = slopes[g]
            if price <= 0.0:
                continue
            for m, gap in enumerate(face_gaps):
                difference = price - gap
                if difference > differences[m]:
                    differences[m] = difference
        marginal = sum(differences) / scenarios
        if not 0.0 <= marginal < infinity:
            return {}
        result[k] = marginal
    return result


def _ov_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _ov_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    exact_budget = 180000

    if mask_work <= min(exact_budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, prefix) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, prefix + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= exact_budget:
        size = 1 << m
        indices = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = sum(1 << a for a, row in enumerate(rows) if k in row)
            sums = [0.0] * size
            for mask in range(1, size):
                if mask & ~available:
                    continue
                bit = mask & -mask
                a = indices[bit]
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
                plan[indices[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Large orders: feasible complete-order seeds, followed by bounded
    # opening, closing, consolidation, and individual reassignment moves.
    fallback = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = {fallback, independent, boxed}
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        completed = tuple(
            k if k in row else boxed[a] for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[boxed[a]] else boxed[a]
            for a, row in enumerate(rows)
        )
        candidates = (full, completed, selective)
        seeds.update(candidates)
        ranked.append((
            min(_ov_cost(rows, fees, plan) for plan in candidates), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    pair_targets = [k for _, k in ranked if k != 0][:12]

    for left in range(len(pair_targets)):
        for right in range(left + 1, len(pair_targets)):
            ka, kb = pair_targets[left], pair_targets[right]
            full, selective = [], []
            for row in rows:
                available = [k for k in (ka, kb) if k in row]
                full.append(min(available, key=row.get) if available else 0)
                selective.append(min(available + [0], key=row.get))
            seeds.add(tuple(full))
            seeds.add(tuple(selective))

    scored = sorted(
        ((_ov_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        if not -infinity < start_cost < infinity:
            continue
        current, current_cost = start, start_cost
        for _ in range(5):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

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
                        value = _ov_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            for target in sorted(set(targets) | set(groups) | {0}):
                proposal = list(current)
                for old, positions in groups.items():
                    if old == target:
                        continue
                    eligible = [
                        (a, rows[a][target] - rows[a][old])
                        for a in positions if target in rows[a]
                    ]
                    partial = [(a, delta) for a, delta in eligible if delta < 0.0]
                    if partial and len(partial) == len(positions):
                        partial.remove(max(partial, key=lambda entry: entry[1]))

                    chosen = ()
                    change = 0.0
                    partial_change = sum(delta for _, delta in partial)
                    if partial_change < change:
                        chosen = tuple(a for a, _ in partial)
                        change = partial_change
                    if len(eligible) == len(positions):
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = positions
                    for a in chosen:
                        proposal[a] = target

                proposal = tuple(proposal)
                value = _ov_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            for closed, positions in groups.items():
                allowed = (set(groups) | {0}) - {closed}
                proposal = list(current)
                feasible = True
                for a in positions:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(alternatives, key=rows[a].get)
                if feasible:
                    proposal = tuple(proposal)
                    value = _ov_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    horizon = int(T)
    h = max(0, horizon - int(t) - 1)

    # Recover only from malformed artifact access. Valid continuation models
    # are evaluated directly, without an artifact-free alternative policy.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    records = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        raw_records = data.get("items")
        raw_B = data.get("noise_pairs")
        if type(raw_B) is int and 1 <= raw_B <= 64:
            B = raw_B
        if (
            isinstance(schema, str)
            and schema == "online_network_values_v2"
            and isinstance(raw_records, (tuple, list))
            and len(raw_records) <= int(S.shape[1])
        ):
            wanted = set(items)
            for record in raw_records:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) in (5, 6)
                    and type(record[0]) is int
                    and record[0] in wanted
                ):
                    item = record[0]
                    if item in records:
                        # Duplicate item records violate the schema.
                        records[item] = None
                    else:
                        records[item] = record

    rows = []
    for item in items:
        opportunity = {}
        record = records.get(item)
        if h > 0 and record is not None and isinstance(record[1], str):
            if record[1] == "bellman":
                opportunity = _ov_bellman(
                    record, item, S, K, h, horizon
                )
            elif record[1] == "dual":
                opportunity = _ov_dual(record, item, S, K, h, B)

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )
        rows.append(row)

    if not rows:
        return {}
    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _ov_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}