# DISPATCH_STRATEGY: Decode the artifact's seven-field Bellman or shared-scenario
# face records into live-stock continuation opportunities. Opportunities are
# exactly zero when h=0 or the original floored stock exceeds h. Optimize each
# complete order using c plus these opportunities and one recurring box fee per
# used facility, including fallback. Use exact bounded-size dynamic programs,
# otherwise bounded multistart consolidation search. Missing or invalid records
# contribute zero opportunity; no additional scarcity multiplier is applied.


def _jc_positive_unit(value):
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if 0.0 < value < float("inf") else None


def _jc_opportunities(record, item, S, h, H, K, B):
    if h == 0 or not isinstance(record, (tuple, list)) or len(record) != 7:
        return {}

    tag, record_item, facilities, field3, field4, field5, blob = record
    integer_types = (int, np.integer)
    if (
        not isinstance(tag, str)
        or tag not in ("bellman", "faces")
        or not isinstance(record_item, integer_types)
        or int(record_item) != item
        or not isinstance(facilities, (tuple, list))
        or not 1 <= len(facilities) < K
        or not isinstance(blob, (bytes, bytearray))
    ):
        return {}

    checked_facilities = []
    previous = 0
    for k in facilities:
        if not isinstance(k, integer_types) or not previous < k < K:
            return {}
        previous = int(k)
        checked_facilities.append(previous)
    facilities = tuple(checked_facilities)
    G = len(facilities)

    # Preserve the original live floor for the mandatory n[g] > h test.
    n = []
    for k in facilities:
        stock = float(S[k, item])
        if 0.0 < stock < float("inf"):
            n.append(int(stock))
        elif stock == float("inf"):
            n.append(h + 1)
        else:
            n.append(0)
    u = [min(stock, h) for stock in n]
    eligible = [g for g in range(G) if 1 <= n[g] <= h]
    if not eligible:
        return {}

    if tag == "bellman":
        caps, times = field3, field4
        unit = _jc_positive_unit(field5)
        if (
            unit is None
            or not isinstance(caps, (tuple, list))
            or len(caps) != G
            or not isinstance(times, (tuple, list))
            or not 2 <= len(times) <= 48
            or H < 1
        ):
            return {}

        previous = -1
        for time in times:
            if (
                not isinstance(time, integer_types)
                or not previous < time <= H
            ):
                return {}
            previous = int(time)
        if times[0] != 0 or times[-1] != H:
            return {}

        strides = []
        states = 1
        maximum_states = len(blob) // (2 * len(times))
        for cap in caps:
            if (
                not isinstance(cap, integer_types)
                or cap < 1
                or cap > maximum_states
            ):
                return {}
            strides.append(states)
            states *= int(cap) + 1
            if states > maximum_states:
                return {}
        if len(blob) != 2 * len(times) * states:
            return {}
        if any(blob[:2 * states]):
            return {}

        x = [min(u[g], int(caps[g])) for g in range(G)]
        index = sum(x[g] * strides[g] for g in range(G))

        left = 0
        while left + 1 < len(times) and times[left + 1] <= h:
            left += 1
        right = min(left + 1, len(times) - 1)
        weight = (
            0.0 if left == right
            else (h - int(times[left])) / float(times[right] - times[left])
        )

        offset = 2 * (left * states + index)
        base_left = blob[offset] + 256 * blob[offset + 1]
        offset = 2 * (right * states + index)
        base_right = blob[offset] + 256 * blob[offset + 1]

        result = {}
        for g in eligible:
            # Decrement the original floor before either truncation.
            depleted = min(n[g] - 1, h, int(caps[g]))
            depleted_index = index - (x[g] - depleted) * strides[g]
            if depleted_index == index:
                continue

            offset = 2 * (left * states + depleted_index)
            lower_left = blob[offset] + 256 * blob[offset + 1]
            offset = 2 * (right * states + depleted_index)
            lower_right = blob[offset] + 256 * blob[offset + 1]

            # Difference of values interpolated at the same two time knots.
            opportunity = unit * (
                (1.0 - weight) * (base_left - lower_left)
                + weight * (base_right - lower_right)
            )
            if not -float("inf") < opportunity < float("inf"):
                return {}
            result[facilities[g]] = max(0.0, opportunity)
        return result

    price_unit = _jc_positive_unit(field3)
    mean_unit = _jc_positive_unit(field4)
    noise_unit = _jc_positive_unit(field5)
    if price_unit is None or mean_unit is None or noise_unit is None:
        return {}

    width = G + 1 + B
    row_bytes = 2 * width
    if len(blob) % row_bytes:
        return {}
    F = len(blob) // row_bytes
    if not 2 <= F <= 64:
        return {}

    words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slopes = words[:, :G] * price_unit
        means = words[:, G] * mean_unit
        target_means = h * means
        deviations = (
            (words[:, G + 1:] - 32768.0) * noise_unit * (h ** 0.5)
        )

        # All faces use the same scenario and sign ordering.
        intercepts = np.concatenate(
            (
                np.maximum(0.0, target_means[:, None] + deviations),
                np.maximum(0.0, target_means[:, None] - deviations),
            ),
            axis=1,
        )
        average = intercepts.mean(axis=1)
        if not (
            np.isfinite(slopes).all()
            and np.isfinite(target_means).all()
            and np.isfinite(intercepts).all()
            and np.isfinite(average).all()
        ):
            return {}

        factors = np.divide(
            target_means,
            average,
            out=np.zeros_like(average),
            where=average > 0.0,
        )
        intercepts *= factors[:, None]
        values = (
            (slopes @ np.asarray(u, dtype=float))[:, None] + intercepts
        )
        if not np.isfinite(values).all():
            return {}

        scenario_values = np.min(values, axis=0)
        baseline = float(scenario_values.mean())
        if not -float("inf") < baseline < float("inf"):
            return {}

        result = {}
        for g in eligible:
            depleted_coordinate = min(n[g] - 1, h)
            reduction = u[g] - depleted_coordinate
            # Re-minimize over every face after depletion, retaining scenarios.
            depleted_values = np.min(
                values - reduction * slopes[:, g, None], axis=0
            )
            opportunity = baseline - float(depleted_values.mean())
            if not -float("inf") < opportunity < float("inf"):
                return {}
            result[facilities[g]] = max(0.0, opportunity)
    return result


def _jc_order_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jc_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 and m <= 40 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # Exact DP: a mask records facilities used by THIS order only.
    if facility_work <= min(100000, partition_work):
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

    # With nonnegative fees, an optimum partitions items into shipping groups.
    if partition_work <= 100000:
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
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    base = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    # This supplies a starting assignment, not a per-item box-fee objective.
    boxed_seed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = {base, independent, boxed_seed}
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(
                _jc_order_cost(rows, fees, full),
                _jc_order_cost(rows, fees, selective),
            ),
            k,
        ))

    ranked.sort()
    targets = {k for _, k in ranked[:24]}
    targets.add(0)
    scored = sorted(
        ((_jc_order_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    # Fixed numbers of starts and sweeps bound the improvement search.
    for _, start in scored[:3]:
        plan = list(start)
        for sweep in range(6):
            before = tuple(plan)
            counts = {k: 0 for k in facilities}
            for k in plan:
                counts[k] += 1

            ordering = range(m) if sweep % 2 == 0 else range(m - 1, -1, -1)
            for a in ordering:
                old = plan[a]
                selected = old
                best_delta = 0.0
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if counts[k] == 0:
                        delta += fees[k]
                    if counts[old] == 1:
                        delta -= fees[old]
                    if delta < best_delta - 1e-10:
                        selected, best_delta = k, delta
                if selected != old:
                    counts[old] -= 1
                    counts[selected] += 1
                    plan[a] = selected

            current = tuple(plan)
            current_cost = _jc_order_cost(rows, fees, current)
            candidate, candidate_cost = current, current_cost
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            # Consolidate profitable subsets or whole shipping groups.
            for k in sorted(targets | set(groups)):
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
                value = _jc_order_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Close a used facility and redistribute its items feasibly.
            closures = sorted(groups, key=lambda k: fees[k], reverse=True)[:16]
            for closed in closures:
                open_others = set(groups) - {closed}
                alternatives_sets = [open_others]
                if closed != 0 and 0 not in open_others:
                    alternatives_sets.append(open_others | {0})
                for allowed in alternatives_sets:
                    proposal = list(current)
                    feasible = True
                    for a in groups[closed]:
                        alternatives = [k for k in rows[a] if k in allowed]
                        if not alternatives:
                            feasible = False
                            break
                        proposal[a] = min(alternatives, key=rows[a].get)
                    if feasible:
                        proposal = tuple(proposal)
                        value = _jc_order_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
                            candidate, candidate_cost = proposal, value

            if candidate_cost < best_cost:
                best_cost, best_plan = candidate_cost, candidate
            plan = list(candidate)
            if candidate == before:
                break

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    I = int(S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    H = max(0, int(inst.T) - 1)

    # An unreadable artifact is explicitly treated as unavailable guidance.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    records = {}
    B = 12
    if isinstance(data, dict):
        schema = data.get("schema")
        pairs = data.get("noise_pairs")
        raw_records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "joint_continuation_v3"
            and isinstance(pairs, (int, np.integer))
            and 1 <= pairs <= 64
            and isinstance(raw_records, (tuple, list))
            and len(raw_records) <= I
        ):
            B = int(pairs)
            wanted = set(items)
            for record in raw_records:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 7
                    and isinstance(record[1], (int, np.integer))
                    and 0 <= record[1] < I
                ):
                    item = int(record[1])
                    if item in wanted:
                        # Duplicate representations are malformed, not additive.
                        if item in records:
                            records[item] = None
                        else:
                            records[item] = record

    if not items:
        return {}

    rows = []
    available_facilities = {0}
    for item in items:
        opportunity = _jc_opportunities(
            records.get(item), item, S, h, H, K, B
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                available_facilities.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in available_facilities}
    plan = _jc_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}