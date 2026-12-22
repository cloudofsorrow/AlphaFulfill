# DISPATCH_STRATEGY: Use the artifact's exact joint-inventory finite differences
# as continuation costs, with locally cached artifact-only decoding. Optimize
# the complete current order, including every used facility's per-order box
# fee. Safe dominance pruning and vectorized subset enumeration extend exact
# optimization; larger orders use paired-facility seeds and joint box swaps.
# Invalid artifact records explicitly contribute zero modeled continuation cost.

def _jie_decode(record, K, B, xp):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    _, facilities, price_unit, mean_unit, noise_unit, blob = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 0 < G < K:
        return None
    previous = 0
    for k in facilities:
        if type(k) is not int or not previous < k < K:
            return None
        previous = k

    units = (price_unit, mean_unit, noise_unit)
    infinity = float("inf")
    for unit in units:
        if not isinstance(unit, (int, float)):
            return None
        try:
            value = float(unit)
        except (ValueError, OverflowError):
            return None
        if not 0.0 < value < infinity or value * 65535.0 == infinity:
            return None
    price_unit, mean_unit, noise_unit = map(float, units)

    if not isinstance(blob, (bytes, bytearray)):
        return None
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return None
    F = len(blob) // stride
    if not 2 <= F <= 52:
        return None

    facilities = tuple(facilities)
    if xp is not None:
        words = xp.frombuffer(blob, dtype="<u2").reshape(F, width)
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        deviations = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * noise_unit
        return facilities, prices, means, deviations

    prices, means, deviations = [], [], []
    for f in range(F):
        offset = f * stride
        words = [
            blob[p] + 256 * blob[p + 1]
            for p in range(offset, offset + stride, 2)
        ]
        prices.append(tuple(word * price_unit for word in words[:G]))
        means.append(words[G] * mean_unit)
        deviations.append(tuple(
            (word - 32768) * noise_unit for word in words[G + 1:]
        ))
    return facilities, tuple(prices), tuple(means), tuple(deviations)


def _jie_opportunities(model, item, S, h, B, xp):
    if model is None or h <= 0:
        return {}

    facilities, prices, means, deviations = model
    stocks = [float(S[k, item]) for k in facilities]
    infinity = float("inf")
    if any(not 0.0 <= stock < infinity for stock in stocks):
        return {}
    active = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not active:
        return {}

    root_h = h ** 0.5
    if xp is not None:
        with xp.errstate(over="ignore", invalid="ignore", divide="ignore"):
            expected = h * means
            noise = root_h * deviations
            intercepts = xp.concatenate((
                xp.maximum(0.0, expected[:, None] + noise),
                xp.maximum(0.0, expected[:, None] - noise),
            ), axis=1)
            averages = intercepts.mean(axis=1)
            if not (
                bool(xp.isfinite(expected).all())
                and bool(xp.isfinite(averages).all())
            ):
                return {}
            scales = xp.divide(
                expected, averages,
                out=xp.zeros_like(expected),
                where=averages > 0.0,
            )
            intercepts *= scales[:, None]

            # Include the current stocks of every listed facility.
            inventory_terms = prices @ xp.asarray(stocks, dtype=float)
            values = inventory_terms[:, None] + intercepts
            if not bool(xp.isfinite(values).all()):
                return {}

            baseline = values.min(axis=0)
            slack = values - baseline[None, :]
            result = {}
            for start in range(0, len(active), 16):
                indices = active[start:start + 16]
                # baseline - min_f(values[f,m] - prices[f,g]).
                # This re-minimizes over ALL faces, including boundary changes.
                losses = (
                    prices[:, indices][:, None, :] - slack[:, :, None]
                ).max(axis=0).mean(axis=0)
                if not bool(xp.isfinite(losses).all()):
                    return {}
                for g, loss in zip(indices, losses):
                    result[facilities[g]] = max(0.0, float(loss))
            return result

    scenario_count = 2 * B
    values = []
    for face, mean, deviation_row in zip(prices, means, deviations):
        expected = h * mean
        scaled_noise = [root_h * z for z in deviation_row]
        if (
            not 0.0 <= expected < infinity
            or any(not -infinity < z < infinity for z in scaled_noise)
        ):
            return {}
        intercepts = [
            max(0.0, expected + z) for z in scaled_noise
        ] + [
            max(0.0, expected - z) for z in scaled_noise
        ]
        average = sum(v / scenario_count for v in intercepts)
        if not 0.0 <= average < infinity:
            return {}
        scale = expected / average if average > 0.0 else 0.0
        inventory_term = sum(p * s for p, s in zip(face, stocks))
        row = [inventory_term + v * scale for v in intercepts]
        if any(not 0.0 <= v < infinity for v in row):
            return {}
        values.append(row)

    baseline = [
        min(row[a] for row in values) for a in range(scenario_count)
    ]
    result = {}
    for g in active:
        depleted = [infinity] * scenario_count
        for face, row in zip(prices, values):
            slope = face[g]
            for a, value in enumerate(row):
                candidate = value - slope
                if candidate < depleted[a]:
                    depleted[a] = candidate
        loss = sum(
            (baseline[a] - depleted[a]) / scenario_count
            for a in range(scenario_count)
        )
        if not -infinity < loss < infinity:
            return {}
        result[facilities[g]] = max(0.0, loss)
    return result


def _jie_cost(rows, fees, plan):
    return (
        sum(row[k] for row, k in zip(rows, plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_search(rows, fees, facilities):
    m = len(rows)
    infinity = float("inf")
    independent = tuple(min(row, key=row.get) for row in rows)
    base = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = {base, independent}
    if all(0 in row for row in rows):
        seeds.add((0,) * m)

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else base[a]
                     for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_jie_cost(rows, fees, full),
                _jie_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:20])

    # Two facilities can jointly eliminate an expensive fallback box even
    # when neither facility alone gives an improving move.
    pair_count = min(
        len(targets), 16, max(4, int((18000 / max(1, m)) ** 0.5))
    )
    for u in range(pair_count):
        k = targets[u]
        for v in range(u):
            l = targets[v]
            full, selective = [], []
            for a, row in enumerate(rows):
                ck = row.get(k, infinity)
                cl = row.get(l, infinity)
                chosen = k if ck <= cl else l
                if min(ck, cl) == infinity:
                    chosen = base[a]
                full.append(chosen)
                selective.append(
                    chosen if row[chosen] < row[base[a]] else base[a]
                )
            seeds.add(tuple(full))
            seeds.add(tuple(selective))

    scored = sorted(
        (_jie_cost(rows, fees, plan), plan) for plan in seeds
    )
    best_cost, best_plan = scored[0]
    rounds = max(
        1, min(5, 110000 // max(
            1, m * (len(facilities) + 12 * min(m, 8))
        ))
    )
    swap_targets = list(targets[:12])
    if 0 in fees and 0 not in swap_targets:
        swap_targets.append(0)

    for initial_cost, initial in scored[:3]:
        current, current_cost = initial, initial_cost
        for _ in range(rounds):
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
                        candidate_cost = current_cost + delta

            # Contract several current boxes into one target, allowing
            # whole-group moves that are unattractive item by item.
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
                value = _jie_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Close one box and optionally open another. Reoptimize every
            # item's assignment among the remaining boxes, not just the
            # items formerly shipped by the closed facility.
            current_facilities = set(groups)
            for closed in groups:
                remaining = current_facilities - {closed}
                replacements = [None] + [
                    k for k in swap_targets
                    if k != closed and k not in remaining
                ]
                for opened in replacements:
                    allowed = remaining if opened is None else remaining | {opened}
                    if not allowed:
                        continue
                    proposal = []
                    for row in rows:
                        k = min(allowed, key=lambda f: row.get(f, infinity))
                        if k not in row:
                            break
                        proposal.append(k)
                    if len(proposal) != m:
                        continue
                    proposal = tuple(proposal)
                    value = _jie_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            current = candidate
            current_cost = _jie_cost(rows, fees, current)
        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def _jie_route(rows, fees, xp):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    infinity = float("inf")
    facilities = sorted({k for row in rows for k in row})
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    if nonnegative:
        # If an item's variable-plus-opportunity cost alone exceeds another
        # facility's variable cost plus its entire box fee, that assignment
        # cannot be needed by an optimum.
        pruned = []
        for row in rows:
            singleton = min(value + fees[k] for k, value in row.items())
            pruned.append({
                k: value for k, value in row.items()
                if value <= singleton + 1e-10
            })
        rows = pruned
        facilities = sorted({k for row in rows for k in row})

        # A cheaper box that covers every eligible item at no greater
        # adjusted variable cost dominates the more expensive box.
        # The strict ordering prevents simultaneous cyclic eliminations.
        dominators = sorted(facilities, key=lambda k: (fees[k], k))[:16]
        discarded = set()
        for k in facilities:
            for l in dominators:
                if (fees[l], l) >= (fees[k], k):
                    continue
                if all(
                    l in row and row[l] <= row[k]
                    for row in rows if k in row
                ):
                    discarded.add(k)
                    break
        if discarded:
            rows = [
                {k: value for k, value in row.items() if k not in discarded}
                for row in rows
            ]
            facilities = [k for k in facilities if k not in discarded]

    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * m

    partition_work = (
        nf * (1 << m) + 3 ** m
        if nonnegative and m <= 11 else infinity
    )

    # Exact enumeration of this order's facility-use subsets. Vectorization
    # replaces the much larger assignment-to-facility-mask dynamic program.
    enumeration_work = (
        m * (1 << nf)
        if nonnegative and xp is not None and nf <= 18 else infinity
    )
    partition_weighted = (
        nf * (1 << m) + 10 * 3 ** m
        if partition_work < infinity else infinity
    )
    if (
        enumeration_work <= 1100000
        and enumeration_work <= partition_weighted
    ):
        size = 1 << nf
        total = xp.zeros(size, dtype=float)
        for a, k in enumerate(facilities):
            bit = 1 << a
            total[bit:2 * bit] = total[:bit] + fees[k]
        for row in rows:
            minimum = xp.full(size, infinity, dtype=float)
            for a, k in enumerate(facilities):
                bit = 1 << a
                minimum[bit:2 * bit] = xp.minimum(
                    minimum[:bit], row.get(k, infinity)
                )
            total += minimum
        mask = int(total.argmin())
        allowed = [
            k for a, k in enumerate(facilities) if mask & (1 << a)
        ]
        return tuple(
            min((k for k in allowed if k in row), key=row.get)
            for row in rows
        )

    facility_dp_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    if facility_dp_work <= min(100000, partition_work):
        # This form also handles negative fees correctly: a box is charged
        # only on the first assignment to it within the current order.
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

    partition_budget = 270000 if xp is not None else 100000
    if partition_work <= partition_budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}

        if xp is not None:
            # Column mask is an item subset shipped in one box.
            group_table = xp.empty((nf, size), dtype=float)
            group_table[:, 0] = xp.asarray(
                [fees[k] for k in facilities], dtype=float
            )
            for a, row in enumerate(rows):
                bit = 1 << a
                column = xp.asarray(
                    [row.get(k, infinity) for k in facilities],
                    dtype=float,
                )
                group_table[:, bit:2 * bit] = (
                    group_table[:, :bit] + column[:, None]
                )
            indices = group_table.argmin(axis=0)
            group_cost = group_table[indices, xp.arange(size)].tolist()
            group_facility = [facilities[int(a)] for a in indices]
        else:
            group_cost = [infinity] * size
            group_facility = [0] * size
            for k in facilities:
                available = sum(
                    1 << a for a, row in enumerate(rows) if k in row
                )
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

        # A feasible facility-location dual supplies lower bounds for every
        # item subset. It only prunes searches; it never changes item costs.
        slack = {k: fees[k] for k in facilities}
        dual = [min(row.values()) for row in rows]
        ordering = sorted(range(m), key=lambda a: (len(rows[a]), a))
        for a in ordering:
            row = rows[a]
            value = min(variable + slack[k] for k, variable in row.items())
            dual[a] = value
            for k, variable in row.items():
                slack[k] = max(0.0, slack[k] - max(0.0, value - variable))

        lower = [0.0] * size
        values = list(group_cost)
        choices = list(range(size))
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            lower[mask] = lower[remainder] + dual[bit_index[root]]
            if not remainder or values[mask] <= lower[mask] + 1e-10:
                continue
            best = values[mask]
            chosen = mask
            subset = (remainder - 1) & remainder
            while True:
                group = subset | root
                rest = mask ^ group
                if group_cost[group] + lower[rest] < best - 1e-10:
                    value = group_cost[group] + values[rest]
                    if value < best:
                        best, chosen = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask], choices[mask] = best, chosen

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

    return _jie_search(rows, fees, facilities)


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    try:
        xp = np
    except NameError:
        xp = None

    models = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "joint_inventory_envelopes_v1"
            and type(pairs) is int
            and 1 <= pairs <= 128
            and isinstance(records, (tuple, list))
            and len(records) <= I
        ):
            B = pairs
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                item = record[0]
                if type(item) is int and item in wanted and item not in models:
                    models[item] = record

    # Per-call deterministic decoding only: no persistent state, live stocks,
    # horizon-dependent values, or previous decisions enter this cache.
    decode_cache = {}
    rows = []
    candidates = {0}
    for item in items:
        if h > 0 and item in models and item not in decode_cache:
            decode_cache[item] = _jie_decode(models[item], K, B, xp)
        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h, B, xp
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunities.get(k, 0.0)
                )
                candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _jie_route(rows, fees, xp)
    return {item: int(k) for item, k in zip(items, plan)}