# DISPATCH_STRATEGY: Use the artifact's decoded one-unit continuation costs at
# h=max(0,T-t-1), then optimize the complete order's shipping costs plus those
# costs and fresh per-used-facility box fees. Use exact bounded-size dynamic
# programs, otherwise bounded multistart order-level improvement. Static
# envelope arrays are decoded once per item in an invocation-local cache;
# neither inventory nor any cross-order state is cached.

def _oj_bracket(axis, value):
    if value <= axis[0]:
        return 0, 0, 0.0
    last = len(axis) - 1
    if value >= axis[last]:
        return last, last, 0.0
    low, high = 0, last
    while high - low > 1:
        middle = (low + high) // 2
        if axis[middle] <= value:
            low = middle
        else:
            high = middle
    return low, high, (value - axis[low]) / (axis[high] - axis[low])


def _oj_decode(record, noise_pairs, K, horizon):
    # Invalid records are rejected explicitly; valid records are not replaced
    # by a different continuation policy.
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    _, facilities, kind, axes, units, blob = record
    integer_types = (int, np.integer)

    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return None
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return None
    if any(not isinstance(k, integer_types) for k in facilities):
        return None
    facilities = tuple(int(k) for k in facilities)
    if any(k <= 0 or k >= K for k in facilities):
        return None
    if any(a >= b for a, b in zip(facilities, facilities[1:])):
        return None
    G = len(facilities)

    if not isinstance(axes, (tuple, list)):
        return None
    if not isinstance(units, (tuple, list)):
        return None
    if len(units) != (3 if kind == "envelope" else 1):
        return None
    try:
        units = tuple(float(u) for u in units)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not (0.0 < u <= 1e250) for u in units):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if not blob or len(blob) % 2 or len(blob) > 2000000:
        return None

    if kind == "envelope":
        if len(axes) != 0:
            return None
        width = G + 1 + noise_pairs
        if len(blob) % (2 * width):
            return None
        faces = len(blob) // (2 * width)
        if not 2 <= faces <= 64:
            return None
        words = np.frombuffer(blob, dtype="<u2").reshape(faces, width)
        numeric = words.astype(float)
        prices = numeric[:, :G] * units[0]
        means = numeric[:, G] * units[1]
        deviations = (numeric[:, G + 1:] - 32768.0) * units[2]
        return facilities, kind, (prices, means, deviations)

    if len(axes) != 2:
        return None
    times, second_axis = axes
    if not isinstance(times, (tuple, list)) or len(times) < 2:
        return None
    if not isinstance(second_axis, (tuple, list)) or not second_axis:
        return None
    if any(not isinstance(v, integer_types) for v in times):
        return None
    if any(not isinstance(v, integer_types) for v in second_axis):
        return None
    times = tuple(int(v) for v in times)
    second_axis = tuple(int(v) for v in second_axis)
    if times[0] != 0 or times[-1] != horizon:
        return None
    if any(a >= b for a, b in zip(times, times[1:])):
        return None

    if kind == "scalar":
        if G != 1 or second_axis[0] != 1:
            return None
        if any(a >= b for a, b in zip(second_axis, second_axis[1:])):
            return None
        size = len(second_axis)
        if len(blob) != 2 * len(times) * size:
            return None
        table = np.frombuffer(blob, dtype="<u2").reshape(len(times), size)
        return facilities, kind, (times, second_axis, units[0], table)

    if len(second_axis) != G or any(cap < 0 for cap in second_axis):
        return None
    strides = []
    size = 1
    for cap in second_axis:
        strides.append(size)
        size *= cap + 1
        if size > len(blob) // 2:
            return None
    if len(blob) != 2 * len(times) * size:
        return None
    table = np.frombuffer(blob, dtype="<u2").reshape(len(times), size)
    return facilities, kind, (
        times, second_axis, tuple(strides), units[0], table
    )


def _oj_opportunity(i, record, noise_pairs, K, horizon, h, S, decode_cache):
    if h <= 0 or record is None:
        return {}

    # Cache only artifact-derived static arrays, and only within this arrival.
    # All facilities' depletion evaluations below share this single decode.
    if i not in decode_cache:
        decode_cache[i] = _oj_decode(record, noise_pairs, K, horizon)
    decoded = decode_cache[i]
    if decoded is None:
        return {}
    facilities, kind, payload = decoded

    if kind == "scalar":
        times, stocks, unit, table = payload
        k = facilities[0]
        live = float(S[k, i])
        if not live >= 1.0 or live >= h + 1:
            return {}
        stock = int(live)
        ta, tb, wt = _oj_bracket(times, h)
        sa, sb, ws = _oj_bracket(stocks, stock)
        first = (
            (1.0 - ws) * float(table[ta, sa])
            + ws * float(table[ta, sb])
        )
        second = (
            (1.0 - ws) * float(table[tb, sa])
            + ws * float(table[tb, sb])
        )
        # This encoding already contains marginals, not total values.
        return {k: max(0.0, ((1.0 - wt) * first + wt * second) * unit)}

    if kind == "joint":
        times, caps, strides, unit, table = payload
        live = [float(S[k, i]) for k in facilities]
        stocks = [
            0 if not value > 0.0
            else cap if value >= cap
            else int(value)
            for value, cap in zip(live, caps)
        ]
        index = sum(stride * stock for stride, stock in zip(strides, stocks))
        ta, tb, weight = _oj_bracket(times, h)
        result = {}
        for g, k in enumerate(facilities):
            if not live[g] >= 1.0 or live[g] >= h + 1 or stocks[g] < 1:
                continue
            predecessor = index - strides[g]
            first = int(table[ta, index]) - int(table[ta, predecessor])
            second = int(table[tb, index]) - int(table[tb, predecessor])
            result[k] = max(
                0.0, ((1.0 - weight) * first + weight * second) * unit
            )
        return result

    prices, means, deviations = payload
    stocks = np.asarray([float(S[k, i]) for k in facilities], dtype=float)
    if not bool(np.all(np.isfinite(stocks))):
        # Such stocks cannot occur in a valid finite-stock envelope record.
        return {}
    stocks = np.maximum(stocks, 0.0)
    centers = float(h) * means
    noise = (float(h) ** 0.5) * deviations
    intercepts = np.concatenate((
        np.maximum(0.0, centers[:, None] + noise),
        np.maximum(0.0, centers[:, None] - noise),
    ), axis=1)
    raw_means = np.mean(intercepts, axis=1)
    factors = np.divide(
        centers, raw_means, out=np.zeros_like(centers), where=raw_means > 0.0
    )
    intercepts *= factors[:, None]

    face_values = (prices @ stocks)[:, None] + intercepts
    if not bool(np.all(np.isfinite(face_values))):
        return {}
    current_values = np.min(face_values, axis=0)
    result = {}
    for g, k in enumerate(facilities):
        if stocks[g] >= 1.0:
            # Re-minimize every shared scenario over ALL faces after depletion.
            depleted_values = np.min(
                face_values - prices[:, g, None], axis=0
            )
            marginal = float(np.mean(current_values - depleted_values))
            if 0.0 < marginal < float("inf"):
                result[k] = marginal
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
    budget = 120000
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= min(budget, partition_work):
        # A facility bit means it ships an item of THIS order.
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

    if partition_work <= budget:
        # With nonnegative fees, merging groups using the same facility
        # cannot increase cost, so the item-partition DP is exact.
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [-1] * size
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
                if group_facility[mask] < 0 or value < group_cost[mask]:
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
                if group_facility[group] >= 0:
                    value = group_cost[group] + values[mask ^ group]
                    if choices[mask] == 0 or value < values[mask]:
                        values[mask] = value
                        choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder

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

    # Large orders: bounded multistart search, always scored as complete orders.
    base = tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows)
    seeds = {
        base,
        tuple(0 for _ in rows),
        tuple(min(row, key=row.get) for row in rows),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_oj_cost(rows, fees, full), _oj_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])

    for ordering in (range(m), range(m - 1, -1, -1)):
        plan = [0] * m
        used = set()
        for a in ordering:
            row = rows[a]
            k = min(
                row, key=lambda k: row[k] + (0.0 if k in used else fees[k])
            )
            plan[a] = k
            used.add(k)
        seeds.add(tuple(plan))

    scored = sorted(
        ((_oj_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for _, start in scored[:3]:
        current = start
        current_cost = _oj_cost(rows, fees, current)
        for _ in range(5):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            # Single-item moves include both opening and closing box fees.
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
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            # Jointly consolidate profitable subsets or complete shipping groups.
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

            # Closing one box may require distributing its items among others.
            for closed, indices in groups.items():
                allowed = (set(groups) | set(targets) | {0}) - {closed}
                used = set(groups) - {closed}
                proposal = list(current)
                feasible = True
                for a in indices:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    k = min(
                        alternatives,
                        key=lambda k: rows[a][k] + (
                            0.0 if k in used else fees[k]
                        ),
                    )
                    proposal[a] = k
                    used.add(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _oj_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current, current_cost = candidate, candidate_cost
        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    horizon = int(T)
    h = max(0, horizon - int(t) - 1)

    # Missing/malformed artifacts explicitly yield immediate-cost optimization.
    # In normal operation, every valid matching record supplies the primary
    # inventory continuation signal without any additional scaling.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    records = {}
    noise_pairs = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        B = data.get("noise_pairs")
        entries = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(B, (int, np.integer))
            and 1 <= int(B) <= 256
            and isinstance(entries, (tuple, list))
        ):
            noise_pairs = int(B)
            wanted = set(items)
            for record in entries:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 6
                    and isinstance(record[0], (int, np.integer))
                ):
                    i = int(record[0])
                    if i in wanted:
                        if i in records:
                            records[i] = None
                        else:
                            records[i] = record

    if not items:
        return {}

    decode_cache = {}
    rows = []
    for i in items:
        opportunity = _oj_opportunity(
            i, records.get(i), noise_pairs, K, horizon, h, S, decode_cache
        )
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + opportunity.get(k, 0.0)
        rows.append(row)

    used_candidates = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _oj_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}