# DISPATCH_STRATEGY: Use artifact continuation marginals at h=T-t-1 as additive
# inventory opportunity costs; optimize complete-order shipping and per-used-
# facility box fees with exact small-order DP and bounded joint local search.
# Artifact decoding is cached only within this dispatch call, never across orders.


def _oj_bracket(nodes, value):
    if value <= nodes[0]:
        return 0, 0, 0.0
    last = len(nodes) - 1
    if value >= nodes[last]:
        return last, last, 0.0
    lo, hi = 0, last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if nodes[mid] <= value:
            lo = mid
        else:
            hi = mid
    return lo, hi, (value - nodes[lo]) / (nodes[hi] - nodes[lo])


def _oj_decode(record, B, K, H):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None

    _, facilities, encoding, payload = record
    if (
        not isinstance(facilities, (tuple, list))
        or not 1 <= len(facilities) < K
        or not isinstance(encoding, str)
        or not isinstance(payload, (tuple, list))
        or len(payload) != 4
    ):
        return None

    previous = 0
    for k in facilities:
        if not isinstance(k, (int, np.integer)) or not previous < k < K:
            return None
        previous = int(k)
    facilities = tuple(int(k) for k in facilities)
    G = len(facilities)

    blob = payload[3]
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > 1048576:
        return None

    if encoding == "envelope":
        if not 1 <= B <= 128:
            return None
        units = payload[:3]
        for unit in units:
            if not isinstance(unit, (int, float, np.integer, np.floating)):
                return None
            if not 0.0 < float(unit) < float("inf"):
                return None

        width = G + 1 + B
        if len(blob) % (2 * width):
            return None
        F = len(blob) // (2 * width)
        if not 2 <= F <= 64:
            return None

        words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
        prices = words[:, :G] * float(units[0])
        means = words[:, G] * float(units[1])
        deviations = (words[:, G + 1:] - 32768.0) * float(units[2])
        if not (
            np.all(np.isfinite(prices))
            and np.all(np.isfinite(means))
            and np.all(np.isfinite(deviations))
        ):
            return None
        return encoding, facilities, (prices, means, deviations)

    if encoding not in ("scalar_marginal", "bellman"):
        return None

    coordinates, knots, unit, _ = payload
    if (
        not isinstance(coordinates, (tuple, list))
        or not coordinates
        or not isinstance(knots, (tuple, list))
        or not knots
        or not isinstance(unit, (int, float, np.integer, np.floating))
        or not 0.0 < float(unit) < float("inf")
    ):
        return None

    previous = -1
    for knot in knots:
        if not isinstance(knot, (int, np.integer)) or not previous < knot <= H:
            return None
        previous = int(knot)
    if knots[0] != 0 or knots[-1] != H:
        return None
    knots = tuple(int(x) for x in knots)
    unit = float(unit)

    if encoding == "scalar_marginal":
        if G != 1:
            return None
        previous = 0
        for node in coordinates:
            if not isinstance(node, (int, np.integer)) or node <= previous:
                return None
            previous = int(node)
        if coordinates[0] != 1:
            return None
        L = len(coordinates)
        if len(blob) != 2 * L * len(knots):
            return None
        table = np.frombuffer(blob, dtype="<u2").reshape(len(knots), L)
        return encoding, facilities, (
            tuple(int(x) for x in coordinates), knots, unit, table
        )

    if G < 2 or len(coordinates) != G:
        return None
    strides = []
    N = 1
    for width in coordinates:
        if not isinstance(width, (int, np.integer)) or width < 1:
            return None
        strides.append(N)
        N *= int(width)
        if 3 * N > len(blob):
            return None
    if len(blob) != 3 * N * len(knots):
        return None
    table = np.frombuffer(blob, dtype=np.uint8).reshape(len(knots), N, 3)
    return encoding, facilities, (
        tuple(int(x) for x in coordinates),
        knots,
        unit,
        table,
        tuple(strides),
    )


def _oj_opportunities(model, item, S, h):
    if model is None or h <= 0:
        return {}

    encoding, facilities, payload = model

    if encoding == "scalar_marginal":
        nodes, knots, unit, table = payload
        k = facilities[0]
        stock = float(S[k, item])
        if not stock >= 1.0 or stock >= nodes[-1] + 1:
            return {}
        n = int(stock)
        a, b, stock_weight = _oj_bracket(nodes, n)
        r, u, time_weight = _oj_bracket(knots, h)

        lower = (
            (1.0 - stock_weight) * float(table[r, a])
            + stock_weight * float(table[r, b])
        )
        upper = (
            (1.0 - stock_weight) * float(table[u, a])
            + stock_weight * float(table[u, b])
        )
        value = ((1.0 - time_weight) * lower + time_weight * upper) * unit
        return {k: max(0.0, value)} if value < float("inf") else {}

    if encoding == "bellman":
        shape, knots, unit, table, strides = payload
        stocks = [float(S[k, item]) for k in facilities]
        coordinates = [
            int(min(shape[g] - 1, max(0.0, stock)))
            for g, stock in enumerate(stocks)
        ]
        index = sum(x * stride for x, stride in zip(coordinates, strides))
        indices = [index]
        feasible = []

        for g, stock in enumerate(stocks):
            if stock >= 1.0:
                # Deplete the actual stock before clamping to the table.
                depleted = int(min(shape[g] - 1, max(0.0, stock - 1.0)))
                indices.append(
                    index + (depleted - coordinates[g]) * strides[g]
                )
                feasible.append(facilities[g])
        if not feasible:
            return {}

        r, u, weight = _oj_bracket(knots, h)
        cells = table[r, indices, :].astype(float)
        lower = cells[:, 0] + 256.0 * cells[:, 1] + 65536.0 * cells[:, 2]
        if r == u:
            values = lower * unit
        else:
            cells = table[u, indices, :].astype(float)
            upper = cells[:, 0] + 256.0 * cells[:, 1] + 65536.0 * cells[:, 2]
            values = ((1.0 - weight) * lower + weight * upper) * unit

        if not np.all(np.isfinite(values)):
            return {}
        return {
            k: max(0.0, float(values[0] - values[a + 1]))
            for a, k in enumerate(feasible)
        }

    prices, means, deviations = payload
    stocks = np.asarray([float(S[k, item]) for k in facilities], dtype=float)
    if not np.all(np.isfinite(stocks)):
        return {}
    active = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not active:
        return {}

    targets = float(h) * means
    noise = float(h) ** 0.5 * deviations
    intercepts = np.concatenate(
        (
            np.maximum(0.0, targets[:, None] + noise),
            np.maximum(0.0, targets[:, None] - noise),
        ),
        axis=1,
    )
    averages = intercepts.mean(axis=1)
    alignment = np.divide(
        targets,
        averages,
        out=np.zeros_like(targets),
        where=averages > 0.0,
    )
    intercepts *= alignment[:, None]

    # All listed facilities participate, including those with zero stock.
    face_values = prices.dot(stocks)[:, None] + intercepts
    if not np.all(np.isfinite(face_values)):
        return {}
    baseline = face_values.min(axis=0)

    result = {}
    for start in range(0, len(active), 8):
        selected = active[start:start + 8]
        # Re-minimize over every face for every depleted state, using the
        # identical aligned scenarios rather than an active-face slope.
        depleted = (
            face_values[:, :, None]
            - prices[:, selected][:, None, :]
        ).min(axis=0)
        marginal = (baseline[:, None] - depleted).mean(axis=0)
        for a, g in enumerate(selected):
            value = float(marginal[a])
            if -float("inf") < value < float("inf"):
                result[facilities[g]] = max(0.0, value)
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_route(rows, fees):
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
        if nf <= 12 and m <= 64 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # The mask records facilities used by this order only.
    if mask_work <= min(100000, partition_work):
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
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= 100000:
        size = 1 << m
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
                a = bit.bit_length() - 1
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
            rest = mask ^ root
            subset = rest
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask] = value
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & rest

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: jointly open, consolidate, and close shipping groups.
    # Every proposal is scored with exactly one fee per actually used facility.
    base = tuple(min(row, key=row.get) for row in rows)
    charged = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = {base, charged, (0,) * m}
    ranked = []
    for k in facilities:
        plan = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        ranked.append((_oj_cost(rows, fees, plan), k))
    ranked.sort()
    for _, k in ranked[:4]:
        seeds.add(tuple(
            k if k in row else base[a] for a, row in enumerate(rows)
        ))

    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_oj_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start_plan in scored[:3]:
        current, current_cost = start_plan, start_cost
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
                        candidate = tuple(proposal)
                        candidate_cost = _oj_cost(rows, fees, candidate)

            for k in set(targets) | set(groups):
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    negative = [(a, d) for a, d in eligible if d < 0.0]
                    chosen = [a for a, _ in negative]
                    shipping_change = sum(d for _, d in negative)
                    change = shipping_change
                    if len(chosen) == len(indices):
                        change -= fees[old]

                    if (
                        fees[old] < 0.0
                        and len(chosen) == len(indices)
                        and len(chosen) > 1
                    ):
                        leave, leave_delta = max(negative, key=lambda entry: entry[1])
                        partial = shipping_change - leave_delta
                        if partial < change:
                            chosen = [a for a in chosen if a != leave]
                            change = partial

                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = sum(d for _, d in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k

                proposal = tuple(proposal)
                value = _oj_cost(rows, fees, proposal)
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
                    value = _oj_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Invalid artifacts explicitly receive zero modeled continuation values;
    # valid artifacts supply the complete, unmodified continuation signal.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])
    H = max(0, int(T) - 1)
    h = max(0, int(T) - int(t) - 1)
    models = {}
    decode_cache = {}
    B = 0

    if isinstance(data, dict):
        schema = data.get("schema")
        records = data.get("items")
        valid_schema = isinstance(schema, str) and schema == "online_joint_values_v3"
        if valid_schema and isinstance(records, (tuple, list)) and len(records) <= I:
            raw_B = data.get("noise_pairs")
            if isinstance(raw_B, (int, np.integer)) and 1 <= raw_B <= 128:
                B = int(raw_B)
            needed = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if (
                    isinstance(item, (int, np.integer))
                    and int(item) in needed
                    and int(item) not in models
                ):
                    models[int(item)] = record

    fees = [float(inst.b[k, j]) for k in range(K)]
    rows = []
    for item in items:
        opportunity = {}
        if h > 0 and item in models:
            if item not in decode_cache:
                # Contains only deterministic artifact decoding, never S or h.
                decode_cache[item] = _oj_decode(models[item], B, K, H)
            opportunity = _oj_opportunities(decode_cache[item], item, S, h)

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
        rows.append(row)

    plan = _oj_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}