# DISPATCH_STRATEGY: Use the artifact's exact, scenario-correlated joint-stock
# finite differences as continuation costs. Decode only relevant items into a
# call-local cache. Optimize actual item costs plus these continuation costs
# and per-order box fees, using safe facility dominance, exact subset/partition
# optimization when bounded, and joint consolidation/open-close search otherwise.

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

    infinity = float("inf")
    units = []
    for unit in (price_unit, mean_unit, noise_unit):
        if not isinstance(unit, (int, float)):
            return None
        try:
            value = float(unit)
        except (ValueError, OverflowError):
            return None
        if not 0.0 < value < infinity or value * 65535.0 == infinity:
            return None
        units.append(value)
    price_unit, mean_unit, noise_unit = units

    if not isinstance(blob, (bytes, bytearray)):
        return None
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return None
    F = len(blob) // stride
    if not 2 <= F <= 52:
        return None

    if xp is not None:
        words = xp.frombuffer(blob, dtype="<u2").reshape(F, width)
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        deviations = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * noise_unit
        return tuple(facilities), prices, means, deviations

    prices, means, deviations = [], [], []
    for f in range(F):
        offset = f * stride
        words = [
            blob[p] + 256 * blob[p + 1]
            for p in range(offset, offset + stride, 2)
        ]
        prices.append(tuple(w * price_unit for w in words[:G]))
        means.append(words[G] * mean_unit)
        deviations.append(tuple(
            (w - 32768) * noise_unit for w in words[G + 1:]
        ))
    return tuple(facilities), tuple(prices), tuple(means), tuple(deviations)


def _jie_opportunities(model, item, S, h, B, xp):
    if model is None or h <= 0:
        return {}

    facilities, prices, means, deviations = model
    infinity = float("inf")
    stocks = [float(S[k, item]) for k in facilities]
    if any(not 0.0 <= stock < infinity for stock in stocks):
        return {}
    active = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not active:
        return {}

    root_h = h ** 0.5
    scenario_count = 2 * B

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
                expected,
                averages,
                out=xp.zeros_like(expected),
                where=averages > 0.0,
            )
            intercepts *= scales[:, None]
            inventory_terms = prices @ xp.asarray(stocks, dtype=float)
            values = inventory_terms[:, None] + intercepts
            if not bool(xp.isfinite(values).all()):
                return {}

            baseline = values.min(axis=0)
            gaps = values - baseline[None, :]
            active_prices = prices[:, active]

            # Exactly:
            # min_f(v_f) - min_f(v_f - pi_fg)
            #     = max_f(pi_fg - (v_f - min_f(v_f))).
            # A face whose gap exceeds every relevant slope in every
            # scenario cannot affect any nonnegative finite difference.
            keep = (
                gaps.min(axis=1) <= active_prices.max(axis=1)
            )
            gaps = gaps[keep]
            active_prices = active_prices[keep]
            if not len(gaps):
                return {facilities[g]: 0.0 for g in active}

            opportunities = {}
            for start in range(0, len(active), 16):
                block = active_prices[:, start:start + 16]
                losses = xp.maximum(
                    0.0,
                    (
                        block[:, :, None] - gaps[:, None, :]
                    ).max(axis=0),
                ).mean(axis=1)
                if not bool(xp.isfinite(losses).all()):
                    return {}
                for g, loss in zip(active[start:start + 16], losses):
                    opportunities[facilities[g]] = float(loss)
            return opportunities

    values = []
    for face, mean, deviation_row in zip(prices, means, deviations):
        expected = h * mean
        if not 0.0 <= expected < infinity:
            return {}
        noise = [root_h * z for z in deviation_row]
        if any(not -infinity < z < infinity for z in noise):
            return {}
        intercepts = [
            max(0.0, expected + z) for z in noise
        ] + [
            max(0.0, expected - z) for z in noise
        ]
        average = sum(v / scenario_count for v in intercepts)
        if not 0.0 <= average < infinity:
            return {}
        scale = expected / average if average > 0.0 else 0.0
        inventory_term = sum(
            price * stock for price, stock in zip(face, stocks)
        )
        row = [inventory_term + v * scale for v in intercepts]
        if any(not 0.0 <= v < infinity for v in row):
            return {}
        values.append(row)

    baseline = [
        min(row[a] for row in values) for a in range(scenario_count)
    ]
    relevant = []
    for face, row in zip(prices, values):
        gaps = [v - base for v, base in zip(row, baseline)]
        if min(gaps) <= max(face[g] for g in active):
            relevant.append((face, gaps))

    opportunities = {}
    for g in active:
        losses = [0.0] * scenario_count
        for face, gaps in relevant:
            slope = face[g]
            if slope <= 0.0:
                continue
            for a, gap in enumerate(gaps):
                loss = slope - gap
                if loss > losses[a]:
                    losses[a] = loss
        loss = sum(v / scenario_count for v in losses)
        if not 0.0 <= loss < infinity:
            return {}
        opportunities[facilities[g]] = loss
    return opportunities


def _jie_cost(rows, fees, plan):
    return (
        sum(row[k] for row, k in zip(rows, plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_search(rows, fees, facilities):
    m = len(rows)
    infinity = float("inf")
    seeds = {
        (0,) * m,
        tuple(min(row, key=row.get) for row in rows),
        tuple(
            min(row, key=lambda k: row[k] + fees[k])
            for row in rows
        ),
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
                _jie_cost(rows, fees, full),
                _jie_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        (_jie_cost(rows, fees, plan), plan) for plan in seeds
    )
    best_cost, best_plan = scored[0]

    work = m * (
        len(facilities)
        + len(targets) * (2 + 2 * min(m, 12))
        + 30 * min(m, 12)
    )
    rounds = max(1, min(5, 120000 // max(1, work)))

    for initial_cost, initial_plan in scored[:2]:
        current, current_cost = initial_plan, initial_cost
        for _ in range(rounds):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            # One-item moves charge newly used boxes and refund boxes
            # emptied by this move, solely within the current order.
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
                        candidate_cost = value

            # Consolidation can justify increasing some item costs to
            # eliminate one or several per-order boxes.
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

            # A closed box may need multiple replacement facilities.
            # Search such exchanges directly rather than requiring an
            # improving sequence of single-item or single-box moves.
            closed_candidates = sorted(
                groups,
                key=lambda k: (-fees[k], -len(groups[k]), k),
            )[:12]
            opened_candidates = [
                k for k in targets if k not in groups
            ]
            pair_targets = opened_candidates[:6]

            for closed in closed_candidates:
                allowed = (set(groups) | {0}) - {closed}
                base = list(current)
                for a in groups[closed]:
                    alternatives = [k for k in rows[a] if k in allowed]
                    base[a] = (
                        min(alternatives, key=rows[a].get)
                        if alternatives else -1
                    )
                base_values = [
                    rows[a][k] if k >= 0 else infinity
                    for a, k in enumerate(base)
                ]

                if all(k >= 0 for k in base):
                    proposal = tuple(base)
                    value = _jie_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

                for k in opened_candidates:
                    proposal = tuple(
                        k if k in row and row[k] <= base_values[a]
                        else base[a]
                        for a, row in enumerate(rows)
                    )
                    if any(k2 < 0 for k2 in proposal):
                        continue
                    value = _jie_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

                for u, k in enumerate(pair_targets):
                    for l in pair_targets[u + 1:]:
                        proposal = list(base)
                        for a, row in enumerate(rows):
                            value = base_values[a]
                            if k in row and row[k] <= value:
                                proposal[a], value = k, row[k]
                            if l in row and row[l] <= value:
                                proposal[a] = l
                        if any(k2 < 0 for k2 in proposal):
                            continue
                        proposal = tuple(proposal)
                        value = _jie_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
                            candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            verified_cost = _jie_cost(rows, fees, candidate)
            if verified_cost >= current_cost - 1e-10:
                break
            current, current_cost = candidate, verified_cost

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
        # Safe for this order: each item is unique, so replacing every
        # shipment from a dominated facility creates no stock conflict.
        # Retaining fallback keeps all subsequent search seeds feasible.
        retained = []
        checked = 0
        for k in sorted(facilities, key=lambda k: (fees[k], k)):
            dominated = False
            if k != 0:
                eligible = [(a, row[k]) for a, row in enumerate(rows) if k in row]
                for other in retained:
                    if checked + len(eligible) > 30000:
                        break
                    checked += len(eligible)
                    if all(
                        rows[a].get(other, infinity) <= value
                        for a, value in eligible
                    ):
                        dominated = True
                        break
            if not dominated:
                retained.append(k)

        if len(retained) < len(facilities):
            keep = set(retained)
            rows = [
                {k: value for k, value in row.items() if k in keep}
                for row in rows
            ]
            facilities = sorted(retained)

    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * m

    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if nonnegative and m <= 11 else infinity
    )
    subset_work = (
        m * (1 << nf)
        if nonnegative and nf <= 17 else infinity
    )

    # For nonnegative fees, minimizing over open subsets is exact:
    # any optimal assignment has a corresponding used-facility subset.
    # An unused facility in a tested subset cannot improve its objective.
    if (
        xp is not None
        and subset_work <= 500000
        and (
            subset_work <= 16 * partition_work
            or partition_work > 180000
        )
    ):
        size = 1 << nf
        variable = xp.empty((size, m), dtype=float)
        box_cost = xp.empty(size, dtype=float)
        variable[0, :] = infinity
        box_cost[0] = 0.0
        for g, k in enumerate(facilities):
            bit = 1 << g
            column = xp.asarray(
                [row.get(k, infinity) for row in rows], dtype=float
            )
            xp.minimum(
                variable[:bit], column,
                out=variable[bit:2 * bit],
            )
            box_cost[bit:2 * bit] = box_cost[:bit] + fees[k]
        with xp.errstate(over="ignore", invalid="ignore"):
            objective = variable.sum(axis=1) + box_cost
        mask = int(objective.argmin())
        opened = [
            k for g, k in enumerate(facilities) if mask & (1 << g)
        ]
        if opened:
            return tuple(
                min(
                    (k for k in opened if k in row),
                    key=lambda k: (row[k], fees[k], k),
                )
                for row in rows
            )

    if (
        xp is None
        and subset_work <= 24000
        and subset_work <= 2 * partition_work
    ):
        size = 1 << nf
        columns = [
            [row.get(k, infinity) for row in rows]
            for k in facilities
        ]
        index = {1 << g: g for g in range(nf)}
        variable = [[infinity] * m]
        box_cost = [0.0] * size
        best_value, best_mask = infinity, 0
        for mask in range(1, size):
            bit = mask & -mask
            g = index[bit]
            previous = mask ^ bit
            vector = [
                min(a, b)
                for a, b in zip(variable[previous], columns[g])
            ]
            variable.append(vector)
            box_cost[mask] = box_cost[previous] + fees[facilities[g]]
            value = sum(vector) + box_cost[mask]
            if value < best_value:
                best_value, best_mask = value, mask
        opened = [
            k for g, k in enumerate(facilities)
            if best_mask & (1 << g)
        ]
        return tuple(
            min(
                (k for k in opened if k in row),
                key=lambda k: (row[k], fees[k], k),
            )
            for row in rows
        )

    if partition_work <= 180000:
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
            best = group_cost[mask]
            chosen = mask
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            while subset:
                subset = (subset - 1) & remainder
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
            values[mask] = best
            choices[mask] = chosen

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

    # This exact used-mask DP also supports negative box fees: a fee is
    # counted only when an item actually starts using that facility.
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    if facility_work <= 100000:
        bits = {k: 1 << g for g, k in enumerate(facilities)}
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

    return _jie_search(rows, fees, facilities)


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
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
                if (
                    type(item) is int
                    and item in wanted
                    and item not in models
                ):
                    models[item] = record

    # Artifact-only decoding is separate from all live-stock evaluation.
    # Nothing is retained across dispatch calls or written into the artifact.
    decode_cache = {}
    rows = []
    candidates = {0}
    for item in items:
        if h > 0 and item in models:
            if item not in decode_cache:
                decode_cache[item] = _jie_decode(models[item], K, B, xp)

        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h, B, xp
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j])
                    + opportunities.get(k, 0.0)
                )
                candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _jie_route(rows, fees, xp)
    return {item: int(k) for item, k in zip(items, plan)}