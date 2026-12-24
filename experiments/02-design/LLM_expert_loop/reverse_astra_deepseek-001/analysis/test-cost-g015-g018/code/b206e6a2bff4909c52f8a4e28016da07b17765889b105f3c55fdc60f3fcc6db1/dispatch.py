# DISPATCH_STRATEGY: Use the artifact's joint-stock continuation finite differences
# at h=max(0,T-t-1) as item/facility opportunity costs. Optimize each complete
# order, charging every used facility's box fee once for THIS order. Use exact
# small-order dynamic programming and bounded order-level local search otherwise.
# Decode only into invocation-local caches; malformed models contribute zero
# continuation cost, while valid models remain the primary allocation guidance.

def _od_bracket(axis, x):
    if x <= axis[0]:
        return 0, 0, 0.0
    last = len(axis) - 1
    if x >= axis[last]:
        return last, last, 0.0
    low, high = 0, last
    while high - low > 1:
        middle = (low + high) // 2
        if axis[middle] <= x:
            low = middle
        else:
            high = middle
    if x == axis[low]:
        return low, low, 0.0
    return low, high, (x - axis[low]) / (axis[high] - axis[low])


def _od_decode(record, B, K, H):
    """Validate and decode artifact-only information, never current inventory."""
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, raw_pools, encoding, payload = record
    if not isinstance(encoding, str):
        return None
    if not isinstance(raw_pools, (tuple, list)) or not raw_pools:
        return None
    if len(raw_pools) >= K:
        return None
    if not isinstance(payload, (tuple, list)) or len(payload) != 4:
        return None

    pools, seen = [], set()
    for pool in raw_pools:
        if not isinstance(pool, (tuple, list)) or not pool:
            return None
        members = []
        previous = 0
        for k in pool:
            if not isinstance(k, (int, np.integer)):
                return None
            k = int(k)
            if not (previous < k < K) or k in seen:
                return None
            previous = k
            seen.add(k)
            members.append(k)
        pools.append(tuple(members))
    pools = tuple(pools)
    G = len(pools)
    blob = payload[3]
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if len(blob) > 300000:
        return None

    if encoding == "envelope":
        width = G + 1 + B
        if len(blob) % (2 * width):
            return None
        F = len(blob) // (2 * width)
        if not 2 <= F <= 64:
            return None
        try:
            units = tuple(float(x) for x in payload[:3])
        except (TypeError, ValueError, OverflowError):
            return None
        if any(not (0.0 < x < float("inf")) for x in units):
            return None

        words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
        prices = words[:, :G] * units[0]
        means = words[:, G] * units[1]
        deviations = (words[:, G + 1:] - 32768.0) * units[2]
        if not (
            np.isfinite(prices).all()
            and np.isfinite(means).all()
            and np.isfinite(deviations).all()
        ):
            return None
        return pools, encoding, (prices, means, deviations)

    if encoding != "grid_bellman":
        return None

    raw_axes, raw_knots, raw_unit, _ = payload
    if not isinstance(raw_axes, (tuple, list)) or len(raw_axes) != G:
        return None
    if not isinstance(raw_knots, (tuple, list)) or not raw_knots:
        return None

    axes, strides, N = [], [], 1
    for axis in raw_axes:
        if not isinstance(axis, (tuple, list)) or not axis:
            return None
        if len(axis) > 100000:
            return None
        previous = -1
        converted = []
        for coordinate in axis:
            if not isinstance(coordinate, (int, np.integer)):
                return None
            coordinate = int(coordinate)
            if not previous < coordinate <= H:
                return None
            converted.append(coordinate)
            previous = coordinate
        if converted[0] != 0:
            return None
        strides.append(N)
        N *= len(converted)
        if N > 100000:
            return None
        axes.append(tuple(converted))

    knots, previous = [], -1
    for coordinate in raw_knots:
        if not isinstance(coordinate, (int, np.integer)):
            return None
        coordinate = int(coordinate)
        if not previous < coordinate <= H:
            return None
        knots.append(coordinate)
        previous = coordinate
    if knots[0] != 0 or knots[-1] != H:
        return None
    if len(blob) != 3 * N * len(knots):
        return None
    try:
        unit = float(raw_unit)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0.0 < unit < float("inf")):
        return None

    codes = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 3).astype(float)
    values = (
        codes[:, 0] + 256.0 * codes[:, 1] + 65536.0 * codes[:, 2]
    ) * unit
    if not np.isfinite(values).all():
        return None
    table = values.reshape(len(knots), N)
    return pools, encoding, (tuple(axes), tuple(knots), tuple(strides), table)


def _od_opportunities(model, item, S, h):
    if model is None or h <= 0:
        return {}
    pools, encoding, decoded = model
    stocks, eligible = [], []
    for g, pool in enumerate(pools):
        total = 0
        usable = []
        for k in pool:
            stock = float(S[k, item])
            if not (-float("inf") < stock < float("inf")):
                return {}
            total += max(0, int(stock))
            if stock >= 1.0:
                usable.append(k)
        stocks.append(total)
        if usable:
            eligible.append((g, tuple(usable)))
    if not eligible:
        return {}

    answer = {}
    if encoding == "envelope":
        prices, means, deviations = decoded
        centers = h * means
        noise = (h ** 0.5) * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, centers[:, None] + noise),
                np.maximum(0.0, centers[:, None] - noise),
            ),
            axis=1,
        )
        averages = np.mean(intercepts, axis=1)
        scale = np.divide(
            centers, averages, out=np.zeros_like(centers), where=averages > 0.0
        )
        intercepts *= scale[:, None]
        inventory_terms = prices.dot(np.asarray(stocks, dtype=float))
        face_values = inventory_terms[:, None] + intercepts
        if not np.isfinite(face_values).all():
            return {}

        # The same aligned scenarios are used before and after consumption.
        baseline = np.min(face_values, axis=0)
        for g, members in eligible:
            depleted = np.min(face_values - prices[:, g, None], axis=0)
            loss = max(0.0, float(np.mean(baseline - depleted)))
            for k in members:
                answer[k] = loss
        return answer

    axes, knots, strides, table = decoded
    low, high, fraction = _od_bracket(knots, h)
    if low == high:
        calendar_values = table[low]
    else:
        calendar_values = (
            (1.0 - fraction) * table[low] + fraction * table[high]
        )

    base_bands = [
        _od_bracket(axis, stock) for axis, stock in zip(axes, stocks)
    ]
    depleted_bands = {}
    for g, _ in eligible:
        # Deplete ACTUAL pooled stock before clamping to the compressed axis.
        band = _od_bracket(axes[g], stocks[g] - 1)
        if band != base_bands[g]:
            depleted_bands[g] = band

    evaluations = {}
    for changed in [-1] + list(depleted_bands):
        vertices = [(0, 1.0)]
        for g, stride in enumerate(strides):
            band = depleted_bands[g] if g == changed else base_bands[g]
            left, right, weight = band
            if left == right:
                shift = left * stride
                if shift:
                    vertices = [(index + shift, mass) for index, mass in vertices]
            else:
                left_shift, right_shift = left * stride, right * stride
                following = []
                for index, mass in vertices:
                    following.append((index + left_shift, mass * (1.0 - weight)))
                    following.append((index + right_shift, mass * weight))
                vertices = following
        evaluations[changed] = float(sum(
            mass * calendar_values[index] for index, mass in vertices
        ))

    baseline = evaluations[-1]
    for g, members in eligible:
        loss = max(0.0, baseline - evaluations.get(g, baseline))
        for k in members:
            answer[k] = loss
    return answer


def _od_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _od_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        ),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows) if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # These masks track facilities used by this order only.
    if mask_work <= min(50000, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = value, plan + (k,)
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 50000:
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
                sums[mask] = sums[mask ^ bit] + rows[bit_index[bit]][k]
                value = sums[mask] + fees[k]
                if value < group_cost[mask]:
                    group_cost[mask] = value
                    group_facility[mask] = k

        values, choices = [infinity] * size, [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            rest = mask ^ root
            subset = rest
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask], choices[mask] = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & rest

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Large orders: bounded multi-start search over complete assignments.
    base = (0,) * m
    seeds = {
        base,
        tuple(min(row, key=row.get) for row in rows),
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.update((full, selective))
        ranked.append((
            min(
                _od_cost(rows, fees, full),
                _od_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_od_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:2]:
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
                        value = _od_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            for k in sorted(set(targets) | set(groups)):
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    negative = [(a, delta) for a, delta in eligible if delta < 0.0]
                    chosen = [a for a, _ in negative]
                    shipping_change = sum(delta for _, delta in negative)
                    change = shipping_change
                    if len(chosen) == len(indices):
                        change -= fees[old]
                        if fees[old] < 0.0 and len(chosen) > 1:
                            leave, leave_delta = max(
                                negative, key=lambda entry: entry[1]
                            )
                            partial = shipping_change - leave_delta
                            if partial < change:
                                chosen = [a for a in chosen if a != leave]
                                change = partial
                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = sum(delta for _, delta in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _od_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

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
                    value = _od_cost(rows, fees, proposal)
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
    h = max(0, int(T) - int(t) - 1)

    # Only malformed interface objects trigger this explicit recovery path.
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError):
        data = None

    models = {}
    decode_cache = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        noise_pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "compressed_online_values_v3"
            and isinstance(noise_pairs, (int, np.integer))
            and 1 <= int(noise_pairs) <= 256
            and isinstance(records, (tuple, list))
            and len(records) <= int(inst.S.shape[1])
        ):
            B = int(noise_pairs)
            needed = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if not isinstance(item, (int, np.integer)):
                    continue
                item = int(item)
                if item in needed:
                    # Duplicate records are malformed; do not choose arbitrarily.
                    models[item] = record if item not in models else None

    rows = []
    for item in items:
        if h > 0 and models.get(item) is not None:
            if item not in decode_cache:
                decode_cache[item] = _od_decode(
                    models[item], B, K, max(0, int(inst.T) - 1)
                )
            opportunities = _od_opportunities(
                decode_cache[item], item, S, h
            )
        else:
            opportunities = {}

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = float(inst.c[k, item, j]) + opportunities.get(k, 0.0)
        rows.append(row)

    fees = {
        k: float(inst.b[k, j])
        for k in {k for row in rows for k in row}
    }
    plan = _od_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}