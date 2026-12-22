# DISPATCH_STRATEGY: Minimize complete-order shipping costs plus exact finite
# differences of the artifact's interpolated continuation values at live stock.
# Charge each used facility's box fee once for this order, including fallback.
# Use exact order-level DP when small; otherwise use bounded beam search and
# multi-item consolidation. Missing or structurally invalid models contribute
# zero continuation cost; valid models are used without extra scaling.


def _oiv_marginals(record, item, S, K, h, H):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, facilities, encoding, payload = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if G == 0 or G >= K:
        return None
    previous = 0
    for k in facilities:
        if type(k) is not int or not previous < k < K:
            return None
        previous = k
    if not isinstance(encoding, str):
        return None
    if not isinstance(payload, (tuple, list)):
        return None

    infinity = float("inf")
    stocks = []
    for k in facilities:
        x = float(S[k, item])
        if not -infinity < x < infinity:
            return None
        stocks.append(max(0, int(x)))
    active = [g for g in range(G) if stocks[g] >= 1]

    if encoding == "joint_bellman":
        if len(payload) != 4:
            return None
        shape, knots, unit, blob = payload
        if not isinstance(shape, (tuple, list)) or len(shape) != G:
            return None
        if not isinstance(unit, (int, float)) or not 0.0 < unit < infinity:
            return None
        if not isinstance(blob, (bytes, bytearray)):
            return None
        if len(blob) > 1000000:
            return None
        strides = []
        N = 1
        for width in shape:
            if type(width) is not int or width <= 0:
                return None
            strides.append(N)
            N *= width
            if N > len(blob) // 3:
                return None
    elif encoding in ("pool_online", "pool_fluid"):
        if len(payload) != 6:
            return None
        knots, price_unit, intercept_unit, F, L, blob = payload
        if type(F) is not int or type(L) is not int:
            return None
        # The fixed presolve uses at most 24 faces and 16 lines.
        if not 1 <= F <= 64 or not 1 <= L <= 64:
            return None
        if not isinstance(price_unit, (int, float)):
            return None
        if not isinstance(intercept_unit, (int, float)):
            return None
        if not 0.0 < price_unit < infinity:
            return None
        if not 0.0 < intercept_unit < infinity:
            return None
        if not isinstance(blob, (bytes, bytearray)):
            return None
        if len(blob) > 1000000:
            return None
        header = 2 * F * G
    else:
        return None

    if not isinstance(knots, (tuple, list)) or not knots:
        return None
    previous = -1
    for knot in knots:
        if type(knot) is not int or knot <= previous:
            return None
        previous = knot
    if knots[0] != 0 or knots[-1] != H or not 0 <= h <= H:
        return None

    if encoding == "joint_bellman":
        if len(blob) != 3 * N * len(knots):
            return None
    else:
        if len(blob) != header + 5 * (len(knots) - 1) * F * L:
            return None

    if h == 0 or not active:
        return {}

    lo, hi = 0, len(knots) - 1
    while lo < hi:
        middle = (lo + hi) // 2
        if knots[middle] < h:
            lo = middle + 1
        else:
            hi = middle
    if knots[lo] == h:
        time_rows = ((lo, 1.0),)
    else:
        upper = lo
        lower = upper - 1
        fraction = (h - knots[lower]) / (knots[upper] - knots[lower])
        time_rows = ((lower, 1.0 - fraction), (upper, fraction))

    before = 0.0
    after = [0.0] * G

    if encoding == "joint_bellman":
        index = sum(
            min(shape[g] - 1, stocks[g]) * strides[g]
            for g in range(G)
        )
        successor_indices = {}
        for g in active:
            # Decrement live stock BEFORE clamping either coordinate.
            old_coordinate = min(shape[g] - 1, stocks[g])
            new_coordinate = min(shape[g] - 1, stocks[g] - 1)
            successor_indices[g] = (
                index + (new_coordinate - old_coordinate) * strides[g]
            )

        for r, weight in time_rows:
            if r == 0:
                continue
            offset = 3 * (r * N + index)
            value = (
                blob[offset]
                + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            ) * unit
            before += weight * value
            for g in active:
                offset = 3 * (r * N + successor_indices[g])
                value = (
                    blob[offset]
                    + 256 * blob[offset + 1]
                    + 65536 * blob[offset + 2]
                ) * unit
                after[g] += weight * value
    else:
        prices = []
        dots = []
        for f in range(F):
            vector = []
            for g in range(G):
                offset = 2 * (f * G + g)
                vector.append(
                    (blob[offset] + 256 * blob[offset + 1]) * price_unit
                )
            prices.append(vector)
            # Zero-stock coordinates remain in the model and price vector.
            dots.append(sum(vector[g] * stocks[g] for g in range(G)))

        total_stock = sum(stocks)
        for r, weight in time_rows:
            if r == 0:
                continue
            row_before = infinity
            row_after = [infinity] * G
            row_start = header + 5 * (r - 1) * F * L

            for f in range(F):
                scalar_before = infinity
                scalar_after = infinity
                offset = row_start + 5 * f * L
                for line in range(L):
                    beta = (
                        blob[offset] + 256 * blob[offset + 1]
                    ) * price_unit
                    alpha = (
                        blob[offset + 2]
                        + 256 * blob[offset + 3]
                        + 65536 * blob[offset + 4]
                    ) * intercept_unit
                    scalar_before = min(
                        scalar_before, alpha + beta * total_stock
                    )
                    scalar_after = min(
                        scalar_after, alpha + beta * (total_stock - 1)
                    )
                    offset += 5

                row_before = min(row_before, dots[f] + scalar_before)
                for g in active:
                    # Re-minimize over ALL faces for every successor state.
                    # The scalar minimum above also includes ALL lines at n-1.
                    value = dots[f] - prices[f][g] + scalar_after
                    row_after[g] = min(row_after[g], value)

            # Interpolate complete minima, not active faces or selected lines.
            before += weight * row_before
            for g in active:
                after[g] += weight * row_after[g]

    if not -infinity < before < infinity:
        return None
    result = {}
    for g in active:
        if not -infinity < after[g] < infinity:
            return None
        difference = before - after[g]
        if not -infinity < difference < infinity:
            return None
        result[facilities[g]] = max(0.0, difference)
    return result


def _oiv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oiv_mask_route(rows, fees, facilities, width):
    bits = {k: 1 << p for p, k in enumerate(facilities)}
    ordering = sorted(
        range(len(rows)),
        key=lambda a: (
            len(rows[a]),
            -(max(rows[a].values()) - min(rows[a].values())),
            a,
        ),
    )
    states = {0: (0.0, ())}
    for a in ordering:
        following = {}
        for mask, (cost, partial) in states.items():
            for k, variable in rows[a].items():
                bit = bits[k]
                new_mask = mask | bit
                value = cost + variable
                if not mask & bit:
                    value += fees[k]
                old = following.get(new_mask)
                if old is None or value < old[0]:
                    following[new_mask] = (value, partial + (k,))
        if width and len(following) > width:
            states = dict(sorted(
                following.items(),
                key=lambda entry: (entry[1][0], entry[0]),
            )[:width])
        else:
            states = following

    _, partial = min(states.values(), key=lambda entry: (entry[0], entry[1]))
    plan = [0] * len(rows)
    for a, k in zip(ordering, partial):
        plan[a] = k
    return tuple(plan)


def _oiv_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(
            rows[0],
            key=lambda k: (rows[0][k] + fees[k], k == 0, k),
        ),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    edge_count = sum(len(row) for row in rows)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * edge_count if nf <= 16 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    exact_budget = 240000

    if partition_work <= min(exact_budget, mask_work):
        size = 1 << m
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
                a = bit.bit_length() - 1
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
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    if mask_work <= exact_budget:
        return _oiv_mask_route(rows, fees, facilities, 0)

    # Bounded search retains the cheapest partial allocation for each set of
    # facilities used by THIS order. No usage history is stored.
    beam_width = max(4, min(96, 120000 // max(1, edge_count)))
    beam_plan = _oiv_mask_route(rows, fees, facilities, beam_width)
    base = tuple(
        min(row, key=lambda k: (row[k], k == 0, k)) for row in rows
    )
    fallback = (0,) * m
    seeds = {
        base,
        fallback,
        beam_plan,
        tuple(
            min(row, key=lambda k: (row[k] + fees[k], k == 0, k))
            for row in rows
        ),
    }
    ranked = []
    for k in facilities:
        centered = tuple(k if k in row else base[a] for a, row in enumerate(rows))
        fallback_centered = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.add(centered)
        seeds.add(fallback_centered)
        seeds.add(selective)
        ranked.append((
            min(
                _oiv_cost(rows, fees, centered),
                _oiv_cost(rows, fees, fallback_centered),
                _oiv_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:32])
    scored = sorted((_oiv_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        current_cost, current = start_cost, start
        for iteration in range(6):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate_cost, candidate = current_cost, current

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
                        value = _oiv_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
                            candidate_cost, candidate = value, proposal

            # Consolidate multiple items together, allowing several old boxes
            # to disappear while opening at most one new box.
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
                        full_change = (
                            sum(delta for _, delta in eligible) - fees[old]
                        )
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k
                proposal = tuple(proposal)
                value = _oiv_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate_cost, candidate = value, proposal

            # Closing a box may require moving its items to different boxes.
            for closed, indices in groups.items():
                allowed = (set(groups) | {0}) - {closed}
                proposal = list(current)
                feasible = True
                opened = set(groups) - {closed}
                for a in sorted(indices, key=lambda a: len(rows[a])):
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    k = min(
                        alternatives,
                        key=lambda k: (
                            rows[a][k] + (0.0 if k in opened else fees[k]),
                            k == 0,
                            k,
                        ),
                    )
                    proposal[a] = k
                    opened.add(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _oiv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate_cost, candidate = value, proposal

            if candidate == current:
                break
            current_cost, current = candidate_cost, candidate

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Explicit malformed-artifact handling; valid records are never replaced
    # by an alternative scarcity rule or artifact-free decision signal.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    H = max(0, int(T) - 1)
    h = max(0, int(T) - int(t) - 1)
    models = {}
    duplicates = set()
    wanted = set(items)

    if isinstance(data, dict):
        schema = data.get("schema")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_inventory_values_v3"
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if type(item) is not int or item not in wanted:
                    continue
                if item in models:
                    duplicates.add(item)
                else:
                    models[item] = record
            for item in duplicates:
                models.pop(item, None)

    rows = []
    for item in items:
        opportunity = {}
        if h > 0 and item in models:
            try:
                decoded = _oiv_marginals(
                    models[item], item, S, K, h, H
                )
            except (TypeError, ValueError, IndexError, OverflowError):
                # Numeric or structural corruption affects only this record.
                decoded = None
            if decoded is not None:
                opportunity = decoded

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j])
                    + opportunity.get(k, 0.0)
                )
        rows.append(row)

    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _oiv_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}