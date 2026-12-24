# DISPATCH_STRATEGY: Decode the artifact's finite-horizon marginal continuation
# values using all relevant live stocks. Minimize shipping plus those marginals
# and a fresh box fee per used facility, using exact small-order DPs and bounded
# order-level refinement otherwise. Invalid artifact records contribute zero
# modeled opportunity cost; they never bypass inventory feasibility checks.

def _jd_word(blob, index):
    offset = 2 * index
    return blob[offset] + 256 * blob[offset + 1]


def _jd_bracket(axis, value):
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
    weight = (value - axis[low]) / (axis[high] - axis[low])
    return low, high, weight


def _jd_marginals(record, item, S, h, K, B):
    if h <= 0 or not isinstance(record, (tuple, list)) or len(record) != 6:
        return {}

    index, facilities, kind, axes, units, blob = record
    if type(index) is not int or index != item:
        return {}
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return {}
    if any(type(k) is not int or not 0 < k < K for k in facilities):
        return {}
    if any(a >= b for a, b in zip(facilities, facilities[1:])):
        return {}
    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return {}
    if not isinstance(axes, (tuple, list)):
        return {}
    if not isinstance(units, (tuple, list)):
        return {}
    if not isinstance(blob, (bytes, bytearray)):
        return {}
    if not blob or len(blob) % 2 or len(blob) > 1048576:
        return {}

    G = len(facilities)
    expected_units = 3 if kind == "envelope" else 1
    if len(units) != expected_units:
        return {}
    try:
        units = tuple(float(value) for value in units)
    except (TypeError, ValueError, OverflowError):
        return {}
    infinity = float("inf")
    if any(not 0.0 < value < infinity for value in units):
        return {}

    if kind in ("scalar", "joint"):
        if len(axes) != 2:
            return {}
        times, stock_axis = axes
        if not isinstance(times, (tuple, list)) or len(times) < 2:
            return {}
        if any(type(value) is not int for value in times):
            return {}
        if times[0] != 0 or times[-1] != int(inst.T):
            return {}
        if any(a >= b for a, b in zip(times, times[1:])):
            return {}
        if not isinstance(stock_axis, (tuple, list)) or not stock_axis:
            return {}
        if any(type(value) is not int for value in stock_axis):
            return {}

        lo, hi, weight = _jd_bracket(times, h)
        unit = units[0]

        if kind == "scalar":
            if G != 1 or stock_axis[0] != 1:
                return {}
            if any(a >= b for a, b in zip(stock_axis, stock_axis[1:])):
                return {}
            if stock_axis[-1] > int(inst.T):
                return {}
            width = len(stock_axis)
            if len(blob) != 2 * len(times) * width:
                return {}

            live = float(S[facilities[0], item])
            if not 1.0 <= live < infinity:
                return {}
            stock = int(live)
            if stock > h:
                return {}

            left, right, fraction = _jd_bracket(stock_axis, stock)
            v00 = _jd_word(blob, lo * width + left)
            v01 = _jd_word(blob, lo * width + right)
            v10 = _jd_word(blob, hi * width + left)
            v11 = _jd_word(blob, hi * width + right)
            lower = v00 + fraction * (v01 - v00)
            upper = v10 + fraction * (v11 - v10)
            value = (lower + weight * (upper - lower)) * unit
            if not 0.0 <= value < infinity:
                return {}
            return {facilities[0]: value}

        caps = stock_axis
        if len(caps) != G or any(cap < 0 for cap in caps):
            return {}
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= cap + 1
            if size > len(blob) // 2:
                return {}
        if len(blob) != 2 * len(times) * size:
            return {}

        live_stocks = [float(S[k, item]) for k in facilities]
        coordinates = []
        for live, cap in zip(live_stocks, caps):
            if live != live:
                return {}
            if live <= 0.0:
                coordinates.append(0)
            elif live >= cap:
                coordinates.append(cap)
            else:
                coordinates.append(int(live))
        flat = sum(stride * stock for stride, stock in zip(strides, coordinates))
        base_lo = _jd_word(blob, lo * size + flat)
        base_hi = _jd_word(blob, hi * size + flat)
        result = {}

        for g, k in enumerate(facilities):
            live = live_stocks[g]
            if not 1.0 <= live < infinity or int(live) > h:
                continue
            if coordinates[g] == 0:
                continue
            predecessor = flat - strides[g]
            difference_lo = base_lo - _jd_word(blob, lo * size + predecessor)
            difference_hi = base_hi - _jd_word(blob, hi * size + predecessor)
            value = (
                difference_lo + weight * (difference_hi - difference_lo)
            ) * unit
            if -infinity < value < infinity:
                result[k] = max(0.0, value)
        return result

    if axes or type(B) is not int or not 1 <= B <= 128:
        return {}
    width = G + 1 + B
    if len(blob) % (2 * width):
        return {}
    faces_count = len(blob) // (2 * width)
    if not 2 <= faces_count <= 64:
        return {}

    stocks = np.asarray([float(S[k, item]) for k in facilities], dtype=float)
    if not bool(np.all(np.isfinite(stocks))):
        return {}
    stocks = np.maximum(stocks, 0.0)

    # Decoding creates new arrays; neither the blob nor live inventory is changed.
    words = np.frombuffer(blob, dtype="<u2").reshape(faces_count, width)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slopes = words[:, :G].astype(float) * units[0]
        means = words[:, G].astype(float) * units[1]
        deviations = (words[:, G + 1:].astype(float) - 32768.0) * units[2]
        target_means = h * means
        noise = (h ** 0.5) * deviations
        intercepts = np.maximum(
            0.0,
            np.concatenate(
                (target_means[:, None] + noise,
                 target_means[:, None] - noise),
                axis=1,
            ),
        )
        raw_means = np.mean(intercepts, axis=1)
        if not (
            bool(np.all(np.isfinite(slopes)))
            and bool(np.all(np.isfinite(target_means)))
            and bool(np.all(np.isfinite(raw_means)))
        ):
            return {}

        normalization = np.divide(
            target_means,
            raw_means,
            out=np.zeros_like(target_means),
            where=raw_means > 0.0,
        )
        intercepts *= normalization[:, None]
        face_values = (slopes @ stocks)[:, None] + intercepts
        if not bool(np.all(np.isfinite(face_values))):
            return {}

        scenario_values = np.min(face_values, axis=0)
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            depleted_values = np.min(
                face_values - slopes[:, g:g + 1], axis=0
            )
            value = float(np.mean(scenario_values - depleted_values))
            if -infinity < value < infinity:
                result[k] = max(0.0, value)
        return result


def _jd_score(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jd_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        ),)

    facilities = sorted(
        {k for row in rows for k in row},
        key=lambda k: (k == 0, k),
    )
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows) * max(1, m // 12)
        if nf <= 16 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    budget = 90000

    # Exact assignment DP: a facility's fee is paid on its first use in
    # this order only. This also handles negative fees correctly.
    if mask_work <= min(budget, partition_work):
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

    # Exact item-partition DP for nonnegative box fees. Groups assigned to
    # the same facility can be merged without increasing the objective.
    if partition_work <= budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [None] * size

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
                if group_facility[mask] is None or value < group_cost[mask]:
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
                if group_facility[group] is not None:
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

    # Larger orders: multiple complete-order seeds followed by bounded
    # single-item moves, facility consolidation, and facility closure.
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
            min(_jd_score(rows, fees, full),
                _jd_score(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_jd_score(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        current, current_cost = start, start_cost
        for _ in range(4):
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
                        value = _jd_score(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            for target in targets:
                proposal = list(current)
                for old, indices in groups.items():
                    if old == target:
                        continue
                    eligible = [
                        (a, rows[a][target] - rows[a][old])
                        for a in indices if target in rows[a]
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
                        proposal[a] = target
                proposal = tuple(proposal)
                value = _jd_score(rows, fees, proposal)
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
                    value = _jd_score(rows, fees, proposal)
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
    h = max(0, int(T) - int(t) - 1)

    # Missing/corrupted metadata is explicitly distinguished from a valid
    # model. Valid records supply the primary inventory valuation.
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError, KeyError, IndexError):
        data = None

    records = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        raw_records = data.get("items")
        noise_pairs = data.get("noise_pairs")
        valid_metadata = (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(raw_records, (tuple, list))
            and type(noise_pairs) is int
            and 1 <= noise_pairs <= 128
        )
        if valid_metadata:
            B = noise_pairs
            wanted = set(items)
            for record in raw_records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                index = record[0]
                if type(index) is int and index in wanted:
                    # Duplicate records are ambiguous, so reject that item.
                    if index in records:
                        records[index] = None
                    else:
                        records[index] = record

    if not items:
        return {}

    rows = []
    infinity = float("inf")
    for item in items:
        record = records.get(item)
        opportunity = (
            _jd_marginals(record, item, S, h, K, B)
            if record is not None and h > 0 else {}
        )
        row = {}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                shipping = float(inst.c[k, item, j])
                value = shipping + opportunity.get(k, 0.0)
                # Nonfinite decoded arithmetic is corruption, not a usable bid.
                row[k] = value if -infinity < value < infinity else shipping
        row[0] = float(inst.c[0, item, j])
        rows.append(row)

    used_candidates = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _jd_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}