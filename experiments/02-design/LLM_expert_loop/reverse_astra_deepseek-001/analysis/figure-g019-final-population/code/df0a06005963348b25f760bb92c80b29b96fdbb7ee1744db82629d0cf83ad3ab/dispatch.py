# DISPATCH_STRATEGY: Decode the artifact's finite-horizon continuation values
# at h=T-t-1, then optimize the complete order's shipping costs plus inventory
# opportunity costs and one fresh box fee per used facility, including fallback.
# Use exact dynamic programming when tractable and bounded multistart
# order-level improvement otherwise. Decode caches are local to this call only.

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
    weight = (value - axis[low]) / (axis[high] - axis[low])
    return low, high, float(weight)


def _oj_decode(record, noise_pairs, facility_count, horizon):
    # Invalid records are explicitly treated as unavailable guidance.
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    _, facilities, kind, axes, units, blob = record
    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return None
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return None
    if not all(isinstance(k, (int, np.integer)) for k in facilities):
        return None
    facilities = tuple(int(k) for k in facilities)
    if (
        facilities[0] < 1
        or facilities[-1] >= facility_count
        or any(a >= b for a, b in zip(facilities, facilities[1:]))
    ):
        return None
    if not isinstance(axes, (tuple, list)):
        return None
    if not isinstance(units, (tuple, list)):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if not blob or len(blob) % 2 or len(blob) > 1000000:
        return None

    expected_units = 3 if kind == "envelope" else 1
    if len(units) != expected_units:
        return None
    try:
        units = tuple(float(u) for u in units)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(
        not np.isfinite(u) or u <= 0.0 or not np.isfinite(u * 65535.0)
        for u in units
    ):
        return None

    G = len(facilities)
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
        prices = words[:, :G].astype(float) * units[0]
        means = words[:, G].astype(float) * units[1]
        deviations = (words[:, G + 1:].astype(float) - 32768.0) * units[2]
        return {
            "facilities": facilities,
            "kind": kind,
            "prices": prices,
            "means": means,
            "deviations": deviations,
        }

    if len(axes) != 2:
        return None
    times, second = axes
    if not isinstance(times, (tuple, list)) or len(times) < 2:
        return None
    if not isinstance(second, (tuple, list)) or not second:
        return None
    if not all(isinstance(v, (int, np.integer)) for v in times):
        return None
    if not all(isinstance(v, (int, np.integer)) for v in second):
        return None
    times = tuple(int(v) for v in times)
    second = tuple(int(v) for v in second)
    if (
        times[0] != 0
        or times[-1] != horizon
        or any(a >= b for a, b in zip(times, times[1:]))
    ):
        return None

    if kind == "scalar":
        if (
            G != 1
            or second[0] != 1
            or second[-1] > horizon
            or any(a >= b for a, b in zip(second, second[1:]))
        ):
            return None
        size = len(second)
        strides = ()
    else:
        if len(second) != G or any(c < 0 or c > horizon for c in second):
            return None
        size = 1
        strides = []
        for cap in second:
            strides.append(size)
            size *= cap + 1
            if size > len(blob) // 2:
                return None
        strides = tuple(strides)

    if len(blob) != 2 * len(times) * size:
        return None
    table = np.frombuffer(blob, dtype="<u2").reshape(len(times), size)
    return {
        "facilities": facilities,
        "kind": kind,
        "times": times,
        "second": second,
        "strides": strides,
        "unit": units[0],
        "table": table,
    }


def _oj_opportunity(i, record, S, h, horizon, noise_pairs, K, cache):
    if h <= 0 or record is None:
        return {}
    if i not in cache:
        # Only artifact-derived static arrays enter this item-keyed cache.
        # It is created inside dispatch and never survives an arrival.
        cache[i] = _oj_decode(record, noise_pairs, K, horizon)
    model = cache[i]
    if model is None:
        return {}

    facilities = model["facilities"]
    stocks = [float(S[k, i]) for k in facilities]
    if not all(np.isfinite(s) for s in stocks):
        return {}
    kind = model["kind"]

    if kind == "scalar":
        if stocks[0] < 1.0:
            return {}
        stock = int(stocks[0])
        if stock > h:
            return {}
        r0, r1, alpha = _oj_bracket(model["times"], h)
        c0, c1, beta = _oj_bracket(model["second"], stock)
        table = model["table"]
        v0 = (
            (1.0 - beta) * float(table[r0, c0])
            + beta * float(table[r0, c1])
        )
        v1 = (
            (1.0 - beta) * float(table[r1, c0])
            + beta * float(table[r1, c1])
        )
        # The scalar table already contains one-unit marginal values.
        value = ((1.0 - alpha) * v0 + alpha * v1) * model["unit"]
        return {facilities[0]: max(0.0, value)}

    if kind == "joint":
        caps = model["second"]
        strides = model["strides"]
        state = [
            min(cap, max(0, int(stock)))
            for cap, stock in zip(caps, stocks)
        ]
        index = sum(stride * s for stride, s in zip(strides, state))
        r0, r1, alpha = _oj_bracket(model["times"], h)
        table = model["table"]
        v0 = float(table[r0, index])
        v1 = float(table[r1, index])
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0 or int(stocks[g]) > h or state[g] < 1:
                continue
            predecessor = index - strides[g]
            d0 = v0 - float(table[r0, predecessor])
            d1 = v1 - float(table[r1, predecessor])
            difference = (1.0 - alpha) * d0 + alpha * d1
            result[k] = max(0.0, difference) * model["unit"]
        return result

    # Cached prices/means/deviations are never modified. Only the horizon
    # intercepts and current-stock finite differences are computed here.
    prices = model["prices"]
    means = model["means"]
    deviations = model["deviations"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        target = float(h) * means
        spread = (float(h) ** 0.5) * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, target[:, None] + spread),
                np.maximum(0.0, target[:, None] - spread),
            ),
            axis=1,
        )
        average = np.mean(intercepts, axis=1)
        if not np.all(np.isfinite(intercepts)) or not np.all(np.isfinite(average)):
            return {}
        scale = np.divide(
            target, average, out=np.zeros_like(target), where=average > 0.0
        )
        intercepts *= scale[:, None]
        face_values = (
            prices @ np.asarray(stocks, dtype=float)
        )[:, None] + intercepts
        if not np.all(np.isfinite(face_values)):
            return {}
        value = float(np.mean(np.min(face_values, axis=0)))
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            # Re-minimize all faces using the same scenarios after depletion.
            depleted = float(np.mean(np.min(
                face_values - prices[:, g, None], axis=0
            )))
            difference = value - depleted
            if np.isfinite(difference):
                result[k] = max(0.0, difference)
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    exact_budget = 220000

    if mask_work <= min(exact_budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: 0.0}
        layers = []
        for row in rows:
            following = {}
            parents = {}
            for mask, cost in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    candidate = cost + variable
                    if not mask & bit:
                        candidate += fees[k]
                    if new_mask not in following or candidate < following[new_mask]:
                        following[new_mask] = candidate
                        parents[new_mask] = (mask, k)
            states = following
            layers.append(parents)
        mask = min(states, key=states.get)
        plan = [0] * m
        for a in range(m - 1, -1, -1):
            mask, plan[a] = layers[a][mask]
        return tuple(plan)

    if partition_work <= exact_budget:
        # With nonnegative fees, repeated groups using one facility can
        # always be merged; this partition DP therefore has an exact optimum.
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
                candidate = sums[mask] + fees[k]
                if candidate < group_cost[mask]:
                    group_cost[mask] = candidate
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
                candidate = group_cost[group] + values[mask ^ group]
                if candidate < values[mask]:
                    values[mask] = candidate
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

    # Bounded search for larger orders; every comparison uses complete-order
    # costs, never amortized or previously-paid box fees.
    base = (0,) * m
    seeds = {
        base,
        tuple(min(row, key=row.get) for row in rows),
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranking.append((
            min(_oj_cost(rows, fees, full), _oj_cost(rows, fees, selective)),
            k,
        ))
    ranking.sort()
    targets = tuple(k for _, k in ranking[:24])
    scored = sorted(
        ((_oj_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: (entry[0], entry[1]),
    )
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        current, current_cost = start, start_cost
        for _ in range(6):
            candidate, candidate_cost = current, current_cost
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            # Individual moves account for both opening and closing boxes.
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    value = current_cost + delta
                    if value < candidate_cost - 1e-10:
                        proposal = list(current)
                        proposal[a] = k
                        candidate = tuple(proposal)
                        candidate_cost = _oj_cost(rows, fees, candidate)

            # Open/consolidate into a facility with coordinated item moves.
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

            # Close a box and redistribute its items among other used boxes
            # (or fallback, whose fee is charged if it becomes used).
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
            current = candidate
            current_cost = _oj_cost(rows, fees, current)

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        # Recovery is restricted to an unavailable/malformed artifact.
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    horizon = max(0, int(T))
    h = max(0, horizon - int(t) - 1)
    records = {}
    noise_pairs = 0

    if isinstance(data, dict):
        schema = data.get("schema")
        raw_records = data.get("items")
        raw_pairs = data.get("noise_pairs")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(raw_pairs, (int, np.integer))
            and 1 <= int(raw_pairs) <= 4096
            and isinstance(raw_records, (tuple, list))
            and len(raw_records) <= int(inst.S.shape[1])
        ):
            noise_pairs = int(raw_pairs)
            wanted = set(items)
            for record in raw_records:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 6
                    and isinstance(record[0], (int, np.integer))
                ):
                    i = int(record[0])
                    if i in wanted:
                        # Duplicate item encodings are ambiguous corruption.
                        records[i] = record if i not in records else None

    # No state, stock snapshots, or decoded arrays persist across orders.
    decode_cache = {}
    rows = []
    available_facilities = {0}
    for i in items:
        opportunity = _oj_opportunity(
            i, records.get(i), S, h, horizon, noise_pairs, K, decode_cache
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