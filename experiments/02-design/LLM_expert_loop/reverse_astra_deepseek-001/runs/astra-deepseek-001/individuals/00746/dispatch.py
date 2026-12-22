# DISPATCH_STRATEGY: Decode the artifact's online continuation model into exact
# one-unit opportunity costs, then optimize the complete order's shipping costs
# plus those costs and one box fee per used facility (including fallback).
# Use exact subset/partition optimization when small, bounded joint local search
# otherwise. Decoded per-item arrays are cached only within this dispatch call;
# malformed records contribute no modeled opportunity cost.

def _oj_bracket(axis, value):
    if value <= axis[0]:
        return 0, 0, 0.0
    if value >= axis[-1]:
        last = len(axis) - 1
        return last, last, 0.0
    low, high = 0, len(axis) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if axis[middle] <= value:
            low = middle
        else:
            high = middle
    return low, high, (value - axis[low]) / (axis[high] - axis[low])


def _oj_decode(record, B, K, horizon):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    _, facilities, kind, axes, units, blob = record
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return None
    if not all(
        isinstance(k, (int, np.integer)) and 0 < k < K
        for k in facilities
    ):
        return None
    facilities = tuple(int(k) for k in facilities)
    if any(a >= b for a, b in zip(facilities, facilities[1:])):
        return None
    G = len(facilities)
    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return None
    if not isinstance(axes, (tuple, list)):
        return None
    if not isinstance(units, (tuple, list)):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if not blob or len(blob) % 2 or len(blob) > 1048576:
        return None

    try:
        units = tuple(float(u) for u in units)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(0.0 < u < float("inf") for u in units):
        return None

    if kind == "envelope":
        if len(axes) != 0 or len(units) != 3 or not 1 <= B <= 256:
            return None
        width = G + 1 + B
        if len(blob) % (2 * width):
            return None
        F = len(blob) // (2 * width)
        if not 2 <= F <= 64:
            return None
        words = np.frombuffer(blob, dtype="<u2").astype(float).reshape(F, width)
        prices = words[:, :G] * units[0]
        means = words[:, G] * units[1]
        deviations = (words[:, G + 1:] - 32768.0) * units[2]
        if not (
            np.all(np.isfinite(prices))
            and np.all(np.isfinite(means))
            and np.all(np.isfinite(deviations))
        ):
            return None
        return facilities, kind, (), (prices, means, deviations)

    if len(axes) != 2 or len(units) != 1:
        return None
    times, second = axes
    if not isinstance(times, (tuple, list)) or len(times) < 2:
        return None
    if not isinstance(second, (tuple, list)) or not second:
        return None
    if not all(isinstance(x, (int, np.integer)) for x in times):
        return None
    if not all(isinstance(x, (int, np.integer)) for x in second):
        return None
    times = tuple(int(x) for x in times)
    second = tuple(int(x) for x in second)
    if times[0] != 0 or times[-1] != horizon:
        return None
    if any(a >= b for a, b in zip(times, times[1:])):
        return None

    if kind == "scalar":
        if G != 1 or second[0] != 1:
            return None
        if any(a >= b for a, b in zip(second, second[1:])):
            return None
        width = len(second)
        metadata = (times, second)
    else:
        if len(second) != G or any(cap < 0 for cap in second):
            return None
        strides = []
        width = 1
        maximum_width = len(blob) // (2 * len(times))
        for cap in second:
            strides.append(width)
            width *= cap + 1
            if width > maximum_width:
                return None
        metadata = (times, second, tuple(strides))

    if len(blob) != 2 * len(times) * width:
        return None
    table = (
        np.frombuffer(blob, dtype="<u2").astype(float)
        .reshape(len(times), width) * units[0]
    )
    if not np.all(np.isfinite(table)):
        return None
    return facilities, kind, metadata, table


def _oj_opportunity(i, S, h, records, B, cache, K, horizon):
    if h <= 0:
        return {}
    if i not in cache:
        # This cache contains artifact-derived data only, never live stock.
        # It is created afresh by dispatch and cannot survive an order.
        cache[i] = _oj_decode(records.get(i), B, K, horizon)
    decoded = cache[i]
    if decoded is None:
        return {}

    facilities, kind, metadata, payload = decoded
    if kind == "scalar":
        k = facilities[0]
        live = float(S[k, i])
        # For nonnegative stock, live >= h+1 iff floor(live) > h.
        if not 1.0 <= live < h + 1:
            return {}
        stock = int(live)
        times, nodes = metadata
        a, b, wt = _oj_bracket(times, h)
        c, d, ws = _oj_bracket(nodes, stock)
        lower = (1.0 - ws) * payload[a, c] + ws * payload[a, d]
        upper = (1.0 - ws) * payload[b, c] + ws * payload[b, d]
        value = float((1.0 - wt) * lower + wt * upper)
        return {k: value} if 0.0 < value < float("inf") else {}

    if kind == "joint":
        times, caps, strides = metadata
        state = []
        live = []
        for k, cap in zip(facilities, caps):
            stock = float(S[k, i])
            live.append(stock)
            if stock >= cap:
                state.append(cap)
            elif stock >= 0.0:
                state.append(int(stock))
            else:
                state.append(0)
        index = sum(stride * stock for stride, stock in zip(strides, state))
        a, b, weight = _oj_bracket(times, h)
        result = {}
        for g, k in enumerate(facilities):
            if state[g] == 0 or not 1.0 <= live[g] < h + 1:
                continue
            predecessor = index - strides[g]
            lower = payload[a, index] - payload[a, predecessor]
            upper = payload[b, index] - payload[b, predecessor]
            value = float((1.0 - weight) * lower + weight * upper)
            if 0.0 < value < float("inf"):
                result[k] = value
        return result

    prices, means, deviations = payload
    stocks = np.asarray([float(S[k, i]) for k in facilities], dtype=float)
    if not np.all(np.isfinite(stocks)):
        return {}
    eligible = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not eligible:
        return {}

    # The signs and scenario indices remain shared across every face.
    expected = h * means
    noise = (h ** 0.5) * deviations
    intercepts = np.maximum(
        0.0,
        np.concatenate(
            (expected[:, None] + noise, expected[:, None] - noise),
            axis=1,
        ),
    )
    averages = np.mean(intercepts, axis=1)
    scales = np.divide(
        expected, averages, out=np.zeros_like(expected), where=averages > 0.0
    )
    intercepts *= scales[:, None]
    scores = (prices @ stocks)[:, None] + intercepts
    if not np.all(np.isfinite(scores)):
        return {}

    base_value = float(np.mean(np.min(scores, axis=0)))
    result = {}
    # Bound temporary storage while re-minimizing over ALL faces after depletion.
    chunk_size = max(1, 262144 // max(1, scores.size))
    for start in range(0, len(eligible), chunk_size):
        indices = eligible[start:start + chunk_size]
        depleted_scores = scores[:, :, None] - prices[:, indices][:, None, :]
        depleted_values = np.mean(np.min(depleted_scores, axis=0), axis=0)
        for g, depleted_value in zip(indices, depleted_values):
            value = max(0.0, base_value - float(depleted_value))
            if 0.0 < value < float("inf"):
                result[facilities[g]] = value
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    nonnegative_fees = all(fees[k] >= 0.0 for k in facilities)

    subset_work = (1 << nf) * (m + 1) if nf <= 17 else infinity
    partition_work = nf * (1 << m) + 3 ** m if m <= 10 else infinity

    if (
        nonnegative_fees
        and subset_work <= 400000
        and subset_work <= 12 * partition_work
    ):
        # Exact facility-subset optimization. With nonnegative fees, an
        # unnecessary selected facility can always be removed at no extra cost.
        size = 1 << nf
        minima = np.full((size, m), infinity, dtype=float)
        fee_sums = np.zeros(size, dtype=float)
        for a, k in enumerate(facilities):
            bit = 1 << a
            variables = np.asarray(
                [row.get(k, infinity) for row in rows], dtype=float
            )
            minima[bit:2 * bit] = np.minimum(minima[:bit], variables[None, :])
            fee_sums[bit:2 * bit] = fee_sums[:bit] + fees[k]
        objectives = np.sum(minima, axis=1) + fee_sums
        mask = int(np.argmin(objectives))
        selected = [k for a, k in enumerate(facilities) if mask & (1 << a)]
        return tuple(
            min((k for k in selected if k in row), key=row.get)
            for row in rows
        )

    if nonnegative_fees and partition_work <= 300000:
        # Exact item-partition optimization. Each group pays its facility's
        # per-order fee; groups at the same facility can be merged.
        size = 1 << m
        group_cost = np.full(size, infinity, dtype=float)
        group_facility = np.zeros(size, dtype=int)
        for k in facilities:
            sums = np.zeros(size, dtype=float)
            for a, row in enumerate(rows):
                bit = 1 << a
                sums[bit:2 * bit] = sums[:bit] + row.get(k, infinity)
            candidates = sums + fees[k]
            better = candidates < group_cost
            group_cost[better] = candidates[better]
            group_facility[better] = k
        group_cost = group_cost.tolist()
        group_facility = group_facility.tolist()
        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            best = infinity
            chosen = 0
            while True:
                group = subset | root
                candidate = group_cost[group] + values[mask ^ group]
                if candidate < best:
                    best, chosen = candidate, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask], choices[mask] = best, chosen
        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    mask_work = (
        (1 << nf) * sum(len(row) for row in rows) if nf <= 12 else infinity
    )
    if mask_work <= 200000:
        # This exact formulation also supports signed box fees: the fee is
        # charged only on the first item assigned to a facility in this order.
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    next_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    previous = following.get(next_mask)
                    if previous is None or value < previous[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # Bounded complete-order search for larger combinatorial problems.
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
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_oj_cost(rows, fees, full), _oj_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_oj_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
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
                        value = _oj_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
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
                    chosen = [a for a, delta in eligible if delta < 0.0]
                    change = sum(delta for _, delta in eligible if delta < 0.0)
                    if len(chosen) == len(indices):
                        change -= fees[old]
                    if change >= 0.0:
                        chosen, change = [], 0.0
                    if len(eligible) == len(indices):
                        full_change = sum(delta for _, delta in eligible) - fees[old]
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
                    alternatives = [k for k in allowed if k in rows[a]]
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
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    horizon = int(inst.T)
    h = max(0, int(T) - int(t) - 1)
    wanted = set(items)
    records = {}
    B = 0

    # Validate the container explicitly. Missing/corrupt guidance is distinct
    # from a normal artifact: valid records always drive the inventory charges.
    if isinstance(data, dict):
        schema = data.get("schema")
        source = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(source, (tuple, list))
        ):
            noise_pairs = data.get("noise_pairs")
            if (
                isinstance(noise_pairs, (int, np.integer))
                and 1 <= noise_pairs <= 256
            ):
                B = int(noise_pairs)
            # A valid artifact has at most one record per instance item.
            for record in source[:int(S.shape[1])]:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 6
                    and isinstance(record[0], (int, np.integer))
                ):
                    i = int(record[0])
                    if i in wanted and i not in records:
                        records[i] = record

    decode_cache = {}
    rows = []
    available_facilities = {0}
    for i in items:
        opportunity = _oj_opportunity(
            i, S, h, records, B, decode_cache, K, horizon
        )
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + opportunity.get(k, 0.0)
                available_facilities.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in available_facilities}
    plan = _oj_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}