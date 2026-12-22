# DISPATCH_STRATEGY: Decode the artifact's joint-inventory continuation models
# once per relevant item within this call. Add exact whole-unit future-value
# losses to current item costs, then optimize the entire order with one actual
# box fee per used facility (including fallback). Use exact bounded-size DPs
# where affordable and bounded order-level local search otherwise. Invalid
# artifact records alone receive zero continuation value; no history is cached.

def _onv_decode(record, pairs, facility_count, horizon_end):
    if not isinstance(record, (tuple, list)) or len(record) != 7:
        return None
    tag, item, facilities, a, b, c, blob = record
    if not isinstance(tag, str) or tag not in ("bellman", "envelope"):
        return None
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return None
    previous = 0
    for k in facilities:
        if not isinstance(k, int) or isinstance(k, bool):
            return None
        if not previous < k < facility_count:
            return None
        previous = k
    facilities = tuple(facilities)
    G = len(facilities)
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if not 0 < len(blob) <= 1000000:
        return None

    if tag == "bellman":
        caps, times = a, b
        if not isinstance(caps, (tuple, list)) or len(caps) != G:
            return None
        if not isinstance(times, (tuple, list)) or not times:
            return None
        strides = []
        size = 1
        for cap in caps:
            if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
                return None
            strides.append(size)
            size *= cap + 1
            if size > len(blob) // 3:
                return None
        previous = -1
        for node in times:
            if not isinstance(node, int) or isinstance(node, bool):
                return None
            if node <= previous:
                return None
            previous = node
        if times[0] != 0 or times[-1] != horizon_end:
            return None
        if len(blob) != 3 * size * len(times):
            return None
        try:
            unit = float(c)
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0.0 < unit < float("inf"):
            return None
        if not unit * 16777215.0 < float("inf"):
            return None
        return (
            tag, facilities, tuple(caps), tuple(strides),
            tuple(times), unit, blob, size
        )

    try:
        price_unit, mean_unit, noise_unit = float(a), float(b), float(c)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(
        0.0 < unit < float("inf")
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return None
    width = G + 1 + pairs
    if len(blob) % (2 * width):
        return None
    if not (
        price_unit * 65535.0 < float("inf")
        and mean_unit * 65535.0 * max(1, horizon_end) < float("inf")
        and noise_unit * 32768.0 * max(1, horizon_end) ** 0.5 < float("inf")
    ):
        return None

    # Deterministic decoding only: these objects contain no live stock.
    words = tuple(
        blob[o] | (blob[o + 1] << 8) for o in range(0, len(blob), 2)
    )
    prices, means, deviations = [], [], []
    for offset in range(0, len(words), width):
        prices.append(tuple(
            words[offset + g] * price_unit for g in range(G)
        ))
        means.append(words[offset + G] * mean_unit)
        deviations.append(tuple(
            (words[offset + G + 1 + r] - 32768) * noise_unit
            for r in range(pairs)
        ))
    return (
        tag, facilities, tuple(prices), tuple(means),
        tuple(deviations), pairs
    )


def _onv_opportunities(model, item, S, h):
    if model is None or h <= 0:
        return {}
    facilities = model[1]
    stocks = [max(0, int(S[k, item])) for k in facilities]
    feasible = [g for g, k in enumerate(facilities) if S[k, item] >= 1]
    if not feasible:
        return {}

    if model[0] == "bellman":
        _, _, caps, strides, times, unit, blob, size = model
        clipped = [min(cap, stock) for cap, stock in zip(caps, stocks)]
        state = sum(stride * u for stride, u in zip(strides, clipped))

        left, right = 0, len(times)
        while left < right:
            middle = (left + right) // 2
            if times[middle] < h:
                left = middle + 1
            else:
                right = middle
        upper = min(left, len(times) - 1)
        if times[upper] <= h or upper == 0:
            lower = upper
            weight = 0.0
        else:
            lower = upper - 1
            weight = (h - times[lower]) / (times[upper] - times[lower])

        offset = 3 * (lower * size + state)
        low_code = (
            blob[offset] + 256 * blob[offset + 1]
            + 65536 * blob[offset + 2]
        )
        if lower == upper:
            base = unit * low_code
        else:
            offset = 3 * (upper * size + state)
            high_code = (
                blob[offset] + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )
            base = unit * ((1.0 - weight) * low_code + weight * high_code)

        opportunities = {}
        for g in feasible:
            # Deplete the ORIGINAL stock before clipping. In particular,
            # stock strictly above a cap need not move to an adjacent cell.
            depleted_coordinate = min(caps[g], max(0, stocks[g] - 1))
            depleted_state = (
                state + strides[g] * (depleted_coordinate - clipped[g])
            )
            if depleted_state == state:
                opportunities[facilities[g]] = 0.0
                continue
            offset = 3 * (lower * size + depleted_state)
            low_code = (
                blob[offset] + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )
            if lower == upper:
                depleted_value = unit * low_code
            else:
                offset = 3 * (upper * size + depleted_state)
                high_code = (
                    blob[offset] + 256 * blob[offset + 1]
                    + 65536 * blob[offset + 2]
                )
                depleted_value = unit * (
                    (1.0 - weight) * low_code + weight * high_code
                )
            opportunities[facilities[g]] = max(0.0, base - depleted_value)
        return opportunities

    _, _, prices, means, deviations, pairs = model
    scenario_count = 2 * pairs
    root_h = h ** 0.5
    infinity = float("inf")
    bases = [infinity] * scenario_count
    scores = []

    for price, mean, noise in zip(prices, means, deviations):
        inventory_term = sum(p * stock for p, stock in zip(price, stocks))
        expected = h * mean
        raw = []
        for z in noise:
            delta = root_h * z
            raw.extend((max(0.0, expected + delta),
                        max(0.0, expected - delta)))
        raw_mean = sum(raw) / scenario_count
        if not (
            0.0 <= inventory_term < infinity
            and 0.0 <= expected < infinity
            and 0.0 <= raw_mean < infinity
        ):
            return {}
        correction = expected / raw_mean if raw_mean > 0.0 else 0.0
        score = [inventory_term + r * correction for r in raw]
        if not all(0.0 <= value < infinity for value in score):
            return {}
        scores.append(score)
        for m, value in enumerate(score):
            if value < bases[m]:
                bases[m] = value

    gaps = [
        tuple(value - bases[m] for m, value in enumerate(score))
        for score in scores
    ]
    minimum_gaps = [min(gap) for gap in gaps]
    opportunities = {}
    for g in feasible:
        margins = [0.0] * scenario_count
        for price, gap, minimum_gap in zip(prices, gaps, minimum_gaps):
            slope = price[g]
            if slope <= minimum_gap:
                continue
            for m in range(scenario_count):
                difference = slope - gap[m]
                if difference > margins[m]:
                    margins[m] = difference
        opportunities[facilities[g]] = sum(margins) / scenario_count
    return opportunities


def _onv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _onv_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= min(90000, partition_work):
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

    if partition_work <= 90000:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size
        for k in facilities:
            available = sum(1 << a for a, row in enumerate(rows) if k in row)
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
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # All candidate comparisons below use the same complete-order objective.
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
            min(_onv_cost(rows, fees, full),
                _onv_cost(rows, fees, selective)), k
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_onv_cost(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = scored[0]

    for initial_cost, start in scored[:2]:
        current, current_cost = start, initial_cost
        for _ in range(4):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            # Exact single-item changes, including opening and closing boxes.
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
                        value = _onv_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            # Consolidate several shipping groups into one destination.
            for k in targets:
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    partial = [(a, d) for a, d in eligible if d < 0.0]
                    if partial and len(partial) == len(indices):
                        partial.remove(max(partial, key=lambda entry: entry[1]))
                    chosen = ()
                    change = 0.0
                    partial_change = sum(d for _, d in partial)
                    if partial_change < change:
                        chosen = tuple(a for a, _ in partial)
                        change = partial_change
                    if len(eligible) == len(indices):
                        full_change = sum(d for _, d in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _onv_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Close a box and redistribute its items among existing boxes.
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
                    value = _onv_cost(rows, fees, proposal)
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

    # Failure recovery is restricted to artifact extraction/validation.
    # A valid artifact always supplies the continuation-value signal.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    models = {}
    decode_cache = {}
    pairs = 0
    wanted = set(items)
    if isinstance(data, dict):
        schema = data.get("schema")
        raw_pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_network_values_v2"
            and isinstance(raw_pairs, int)
            and not isinstance(raw_pairs, bool)
            and 1 <= raw_pairs <= 256
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            pairs = raw_pairs
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 7:
                    continue
                item = record[1]
                if (
                    not isinstance(item, int)
                    or isinstance(item, bool)
                    or item not in wanted
                ):
                    continue
                # Conflicting duplicate records are malformed, not two models.
                if item in models:
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    rows = []
    for item in items:
        opportunities = {}
        if h > 0 and models.get(item) is not None:
            if item not in decode_cache:
                decode_cache[item] = _onv_decode(
                    models[item], pairs, K, max(0, int(T) - 1)
                )
            opportunities = _onv_opportunities(
                decode_cache[item], item, S, h
            )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = float(inst.c[k, item, j]) + opportunities.get(k, 0.0)
        rows.append(row)

    used_candidates = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _onv_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}