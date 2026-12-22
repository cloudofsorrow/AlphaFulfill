# DISPATCH_STRATEGY: Decode the artifact's continuation costs at h=T-t-1,
# then optimize complete-order shipping plus a fresh fee for every used
# facility. Use exact small-instance DPs and bounded consolidation search
# otherwise. Explicitly invalid or missing artifact records contribute zero.

def _dispatch_bracket(axis, value):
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
    return low, high, float(weight)


def _dispatch_continuation(record, item, S, h, B, K):
    if h <= 0:
        return {}

    _, facilities, kind, axes, units, blob = record
    sequences = (tuple, list)
    integers = (int, np.integer)

    if not isinstance(facilities, sequences) or not facilities:
        return {}
    if len(facilities) >= K:
        return {}
    previous = 0
    for k in facilities:
        if not isinstance(k, integers) or not previous < k < K:
            return {}
        previous = int(k)
    facilities = tuple(int(k) for k in facilities)
    G = len(facilities)

    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return {}
    if not isinstance(axes, sequences) or not isinstance(units, sequences):
        return {}
    expected_units = 3 if kind == "envelope" else 1
    if len(units) != expected_units:
        return {}
    if not all(
        isinstance(u, (int, float, np.integer, np.floating)) for u in units
    ):
        return {}
    try:
        scales = tuple(float(u) for u in units)
    except (TypeError, ValueError, OverflowError):
        return {}
    if not all(np.isfinite(u) and u > 0.0 for u in scales):
        return {}

    if not isinstance(blob, (bytes, bytearray)):
        return {}
    if not blob or len(blob) % 2 or len(blob) > 1048576:
        return {}
    words = np.frombuffer(blob, dtype="<u2")

    if kind in ("scalar", "joint"):
        if len(axes) != 2:
            return {}
        times, second_axis = axes
        if not isinstance(times, sequences) or not isinstance(second_axis, sequences):
            return {}
        if not times or len(times) > len(words):
            return {}
        if not all(isinstance(x, integers) for x in times):
            return {}
        times = tuple(int(x) for x in times)
        if times[0] != 0 or times[-1] != int(inst.T):
            return {}
        if any(a >= b for a, b in zip(times, times[1:])):
            return {}
        if not all(isinstance(x, integers) for x in second_axis):
            return {}
        second_axis = tuple(int(x) for x in second_axis)
        left, right, weight = _dispatch_bracket(times, h)

        if kind == "scalar":
            if G != 1 or not second_axis or second_axis[0] != 1:
                return {}
            if any(a >= b for a, b in zip(second_axis, second_axis[1:])):
                return {}
            width = len(second_axis)
            if len(words) != len(times) * width:
                return {}

            live = float(S[facilities[0], item])
            if not live >= 1.0 or live >= h + 1:
                return {}
            stock = int(live)
            lo, hi, fraction = _dispatch_bracket(second_axis, stock)
            v_left = (
                (1.0 - fraction) * int(words[left * width + lo])
                + fraction * int(words[left * width + hi])
            )
            v_right = (
                (1.0 - fraction) * int(words[right * width + lo])
                + fraction * int(words[right * width + hi])
            )
            value = (
                (1.0 - weight) * v_left + weight * v_right
            ) * scales[0]
            if not np.isfinite(value):
                return {}
            return {facilities[0]: max(0.0, float(value))}

        caps = second_axis
        if len(caps) != G or any(cap < 0 for cap in caps):
            return {}
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= cap + 1
            if size > len(words):
                return {}
        if len(words) != len(times) * size:
            return {}

        stocks = []
        live_stocks = []
        flat = 0
        for g, k in enumerate(facilities):
            live = float(S[k, item])
            if live != live:
                return {}
            live_stocks.append(live)
            if live <= 0.0:
                stock = 0
            elif live >= caps[g]:
                stock = caps[g]
            else:
                stock = int(live)
            stocks.append(stock)
            flat += strides[g] * stock

        result = {}
        for g, k in enumerate(facilities):
            live = live_stocks[g]
            if live < 1.0 or live >= h + 1 or stocks[g] == 0:
                continue
            predecessor = flat - strides[g]
            d_left = (
                int(words[left * size + flat])
                - int(words[left * size + predecessor])
            )
            d_right = (
                int(words[right * size + flat])
                - int(words[right * size + predecessor])
            )
            value = (
                (1.0 - weight) * d_left + weight * d_right
            ) * scales[0]
            if not np.isfinite(value):
                return {}
            result[k] = max(0.0, float(value))
        return result

    if len(axes) != 0:
        return {}
    width = G + 1 + B
    if len(words) % width:
        return {}
    faces = len(words) // width
    if not 2 <= faces <= 64:
        return {}

    stocks = np.asarray(
        [float(S[k, item]) for k in facilities], dtype=float
    )
    if not np.all(np.isfinite(stocks)):
        return {}

    decoded = words.reshape(faces, width).astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slopes = decoded[:, :G] * scales[0]
        means = decoded[:, G] * scales[1]
        deviations = (decoded[:, G + 1:] - 32768.0) * scales[2]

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
        normalization = np.divide(
            expected,
            averages,
            out=np.zeros_like(expected),
            where=averages > 0.0,
        )
        intercepts = intercepts * normalization[:, None]
        potentials = (slopes @ stocks)[:, None] + intercepts

        if (
            not np.all(np.isfinite(slopes))
            or not np.all(np.isfinite(intercepts))
            or not np.all(np.isfinite(potentials))
        ):
            return {}

        baseline = np.min(potentials, axis=0)
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            depleted = np.min(
                potentials - slopes[:, g, None], axis=0
            )
            value = float(np.mean(baseline - depleted))
            if not np.isfinite(value):
                return {}
            result[k] = max(0.0, value)
    return result


def _dispatch_score(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _dispatch_plan(rows, fees):
    m = len(rows)
    if m == 1:
        k = min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        )
        return (k,)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    row_work = sum(len(row) for row in rows)
    mask_work = (1 << nf) * row_work if nf <= 14 else infinity
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # State records the facilities used by this order only.
    if mask_work <= min(120000, partition_work):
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

    # With nonnegative fees, an optimal partition need not use a facility
    # in multiple groups: merging those groups cannot increase its cost.
    if partition_work <= 120000:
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
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: bounded multistart search, always scoring complete
    # assignments with their actual distinct-facility fees.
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
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(
                _dispatch_score(rows, fees, full),
                _dispatch_score(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_dispatch_score(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]
    work = row_work + m * (len(targets) + min(m, nf))
    passes = max(1, min(5, 180000 // max(1, 3 * work)))

    for _, start in scored[:2]:
        current = start
        current_cost = _dispatch_score(rows, fees, current)
        for _ in range(passes):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            candidate = current
            candidate_cost = current_cost
            best_delta = 0.0
            move = None
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if delta < best_delta - 1e-10:
                        best_delta = delta
                        move = (a, k)
            if move is not None:
                proposal = list(current)
                proposal[move[0]] = move[1]
                proposal = tuple(proposal)
                value = _dispatch_score(rows, fees, proposal)
                if value < candidate_cost:
                    candidate, candidate_cost = proposal, value

            # Open or consolidate into one destination, allowing entire
            # source groups to move when that saves their box fee.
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
                value = _dispatch_score(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Close a facility and redistribute its items among facilities
            # already used by this order, or the always-feasible fallback.
            active = set(groups) | {0}
            for closed, indices in groups.items():
                allowed = active - {closed}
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
                    value = _dispatch_score(rows, fees, proposal)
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

    # A missing or structurally corrupted artifact explicitly has no usable
    # continuation records. Valid records are never replaced by a separate
    # inventory policy.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    records = None
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        noise_pairs = data.get("noise_pairs")
        candidate_records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(noise_pairs, (int, np.integer))
            and 1 <= noise_pairs <= 256
            and isinstance(candidate_records, (tuple, list))
            and len(candidate_records) <= int(S.shape[1])
        ):
            records = candidate_records
            B = int(noise_pairs)

    if not items:
        return {}

    relevant = {}
    ambiguous = set()
    wanted = set(items)
    if records is not None and h > 0:
        for record in records:
            if not isinstance(record, (tuple, list)) or len(record) != 6:
                continue
            index = record[0]
            if not isinstance(index, (int, np.integer)):
                continue
            index = int(index)
            if index not in wanted or index in ambiguous:
                continue
            if index in relevant:
                del relevant[index]
                ambiguous.add(index)
            else:
                relevant[index] = record

    rows = []
    for item in items:
        opportunity = {}
        if item in relevant:
            opportunity = _dispatch_continuation(
                relevant[item], item, S, h, B, K
            )

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                shipping = float(inst.c[k, item, j])
                value = shipping + opportunity.get(k, 0.0)
                # Numerical corruption must not remove a feasible facility.
                row[k] = float(value) if np.isfinite(value) else shipping
        rows.append(row)

    fees = {
        k: float(inst.b[k, j])
        for k in {k for row in rows for k in row}
    }
    plan = _dispatch_plan(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}