# DISPATCH_STRATEGY: Decode the artifact's continuation signal at h=T-t-1;
# optimize actual shipping plus inventory opportunity costs and one box fee
# per used facility per order. Use exact DP for small problems and bounded
# box-aware multi-start improvement otherwise. Invalid records explicitly
# contribute zero continuation; valid records are always used without rescaling.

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
    weight = float(value - axis[low]) / float(axis[high] - axis[low])
    return low, high, weight


def _oj_opportunity(record, item, S, h, K, B, horizon):
    if h <= 0 or not isinstance(record, (tuple, list)) or len(record) != 6:
        return {}

    record_item, facilities, kind, axes, units, blob = record
    integer_types = (int, np.integer)
    if not isinstance(record_item, integer_types) or int(record_item) != item:
        return {}
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return {}
    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return {}
    if not isinstance(axes, (tuple, list)):
        return {}
    if not isinstance(units, (tuple, list)):
        return {}
    if not isinstance(blob, (bytes, bytearray)) or len(blob) % 2:
        return {}

    previous = 0
    for k in facilities:
        if not isinstance(k, integer_types) or not previous < k < K:
            return {}
        previous = int(k)
    facilities = tuple(int(k) for k in facilities)
    G = len(facilities)

    try:
        scales = tuple(float(u) for u in units)
    except (TypeError, ValueError, OverflowError):
        return {}
    if any(not (0.0 < u < float("inf")) for u in scales):
        return {}

    if kind in ("scalar", "joint"):
        if len(axes) != 2 or len(scales) != 1:
            return {}
        times, stock_axis = axes
        if not isinstance(times, (tuple, list)) or not times:
            return {}
        if not isinstance(stock_axis, (tuple, list)) or not stock_axis:
            return {}
        if any(not isinstance(x, integer_types) for x in times):
            return {}
        if any(not isinstance(x, integer_types) for x in stock_axis):
            return {}
        if times[0] != 0 or times[-1] != horizon:
            return {}
        if any(times[a] >= times[a + 1] for a in range(len(times) - 1)):
            return {}
        left, right, time_weight = _oj_bracket(times, h)
        unit = scales[0]

        if kind == "scalar":
            if G != 1 or stock_axis[0] != 1:
                return {}
            if any(
                stock_axis[a] >= stock_axis[a + 1]
                for a in range(len(stock_axis) - 1)
            ):
                return {}
            width = len(stock_axis)
            if len(blob) != 2 * len(times) * width:
                return {}

            live = float(S[facilities[0], item])
            if not (1.0 <= live < float("inf")):
                return {}
            stock = int(live)
            if stock > h:
                return {}

            low, high, stock_weight = _oj_bracket(stock_axis, stock)
            words = np.frombuffer(blob, dtype="<u2")
            a = (
                (1.0 - stock_weight) * int(words[left * width + low])
                + stock_weight * int(words[left * width + high])
            )
            b = (
                (1.0 - stock_weight) * int(words[right * width + low])
                + stock_weight * int(words[right * width + high])
            )
            value = ((1.0 - time_weight) * a + time_weight * b) * unit
            if not (0.0 <= value < float("inf")):
                return {}
            return {facilities[0]: value}

        caps = stock_axis
        if len(caps) != G or any(cap < 0 for cap in caps):
            return {}
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= int(cap) + 1
            if size > len(blob) // 2:
                return {}
        if len(blob) != 2 * len(times) * size:
            return {}

        live_stocks = [float(S[k, item]) for k in facilities]
        stocks = []
        for live, cap in zip(live_stocks, caps):
            if 0.0 <= live < float("inf"):
                stocks.append(min(int(cap), int(live)))
            else:
                stocks.append(int(cap) if live > 0.0 else 0)
        index = sum(stride * stock for stride, stock in zip(strides, stocks))
        words = np.frombuffer(blob, dtype="<u2")
        left_index = left * size + index
        right_index = right * size + index
        result = {}
        for g, k in enumerate(facilities):
            live = live_stocks[g]
            if not (1.0 <= live < float("inf")) or int(live) > h:
                continue
            if stocks[g] < 1:
                continue
            step = strides[g]
            a = int(words[left_index]) - int(words[left_index - step])
            b = int(words[right_index]) - int(words[right_index - step])
            value = max(0.0, ((1.0 - time_weight) * a + time_weight * b) * unit)
            if value < float("inf"):
                result[k] = value
        return result

    if len(axes) != 0 or len(scales) != 3:
        return {}
    if not isinstance(B, integer_types) or B <= 0:
        return {}
    B = int(B)
    width = G + 1 + B
    if len(blob) % (2 * width):
        return {}
    faces = len(blob) // (2 * width)
    if not 2 <= faces <= 64:
        return {}

    stocks = np.asarray([float(S[k, item]) for k in facilities], dtype=float)
    if not np.all(np.isfinite(stocks)) or np.any(stocks < 0.0):
        return {}

    words = np.frombuffer(blob, dtype="<u2").reshape(faces, width)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slopes = words[:, :G].astype(float) * scales[0]
        means = words[:, G].astype(float) * scales[1]
        deviations = (words[:, G + 1:].astype(float) - 32768.0) * scales[2]
        targets = float(h) * means
        shocks = (float(h) ** 0.5) * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, targets[:, None] + shocks),
                np.maximum(0.0, targets[:, None] - shocks),
            ),
            axis=1,
        )
        average = np.mean(intercepts, axis=1)
        correction = np.divide(
            targets, average, out=np.zeros_like(targets), where=average > 0.0
        )
        intercepts = intercepts * correction[:, None]
        values = (slopes @ stocks)[:, None] + intercepts
        if not np.all(np.isfinite(values)):
            return {}

        baseline = np.min(values, axis=0)
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            # Re-minimize every scenario over every face after depletion.
            depleted = np.min(values - slopes[:, g, None], axis=0)
            value = float(np.mean(baseline - depleted))
            if 0.0 <= value < float("inf"):
                result[k] = value
            elif value < 0.0:
                result[k] = 0.0
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_improve(rows, fees, start, targets, sweeps):
    current = tuple(start)
    current_cost = _oj_cost(rows, fees, current)

    for _ in range(sweeps):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        candidate, candidate_cost = current, current_cost

        # Single-item moves account for opening and closing this order's boxes.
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

        # Consolidate several source groups into one destination, paying its
        # box fee only once. Whole-group moves can justify uphill item moves.
        destinations = sorted(set(targets) | set(groups))
        for k in destinations:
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

        # Close one box, potentially distributing its items among other boxes.
        for closed, indices in groups.items():
            allowed = (set(groups) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a in indices:
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(
                    alternatives,
                    key=lambda k: (rows[a][k], k == 0, k),
                )
            if feasible:
                proposal = tuple(proposal)
                value = _oj_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

        if candidate == current:
            break
        current, current_cost = candidate, candidate_cost

    return current_cost, current


def _oj_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        k = min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        )
        return (k,)

    facilities = sorted(
        {k for row in rows for k in row},
        key=lambda k: (k == 0, k),
    )
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 15 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    budget = 250000

    # Facility-mask DP is exact, including when some box fees are negative.
    if mask_work <= min(budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    next_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(next_mask)
                    if old is None or value < old[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # For nonnegative fees, an optimal partition never needs two separately
    # charged groups at the same facility: merging them is no more expensive.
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
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: bounded multi-start search, always evaluated with the
    # complete order objective rather than independent per-item box charges.
    fallback = (0,) * m
    variable_plan = tuple(
        min(row, key=lambda k: (row[k], k == 0, k)) for row in rows
    )
    standalone_plan = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
        for row in rows
    )
    seed_scores = {}
    for plan in (fallback, variable_plan, standalone_plan):
        seed_scores[plan] = _oj_cost(rows, fees, plan)

    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_cost = _oj_cost(rows, fees, full)
        selective_cost = _oj_cost(rows, fees, selective)
        seed_scores[full] = full_cost
        seed_scores[selective] = selective_cost
        ranking.append((min(full_cost, selective_cost), k))

    ranking.sort()
    targets = tuple(k for _, k in ranking[:24])
    scored = sorted(
        ((cost, plan) for plan, cost in seed_scores.items()),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]
    work = (
        sum(len(row) for row in rows)
        + m * (len(targets) + m + 4)
    )
    sweeps = max(1, min(6, 180000 // max(1, 3 * work)))
    for _, start in scored[:3]:
        value, plan = _oj_improve(rows, fees, start, targets, sweeps)
        if value < best_cost:
            best_cost, best_plan = value, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

    # Only malformed interface data takes this explicit safety path. It uses
    # the same box-aware optimizer, with no invented continuation estimates.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    records = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        supplied_B = data.get("noise_pairs")
        supplied_records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(supplied_B, (int, np.integer))
            and supplied_B > 0
            and isinstance(supplied_records, (tuple, list))
        ):
            B = int(supplied_B)
            wanted = set(items)
            for record in supplied_records:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 6
                    and isinstance(record[0], (int, np.integer))
                ):
                    item = int(record[0])
                    if item in wanted and item not in records:
                        records[item] = record

    if not items:
        return {}

    rows = []
    for item in items:
        opportunity = {}
        if h > 0 and item in records:
            opportunity = _oj_opportunity(
                records[item], item, S, h, K, B, int(inst.T)
            )

        row = {}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
        # Fallback never consumes a modeled real-stock resource.
        row[0] = float(inst.c[0, item, j])
        rows.append(row)

    used_candidates = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _oj_route(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}