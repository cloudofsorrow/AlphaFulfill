# DISPATCH_STRATEGY: Use the artifact's joint continuation-value finite differences
# at h=max(0,T-t-1) as additive inventory opportunity costs. Optimize the complete
# current order, charging every used facility's box fee once, including fallback.
# Decode models once per item within this call only; retain no cross-order state.
# Small routing problems are solved exactly; larger ones use bounded multistart
# order-level improvement. Invalid models explicitly contribute zero continuation.

def _oj_decode(record, K, H, B):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, facilities, encoding, payload = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if G == 0 or G >= K:
        return None
    if not all(isinstance(k, int) and 0 < k < K for k in facilities):
        return None
    if any(facilities[g] >= facilities[g + 1] for g in range(G - 1)):
        return None
    if not isinstance(encoding, str):
        return None
    if not isinstance(payload, (tuple, list)) or len(payload) != 4:
        return None

    facilities = tuple(facilities)
    blob = payload[3]
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > 1048576:
        return None

    if encoding == "bellman":
        shape, knots, unit, _ = payload
        if not isinstance(shape, (tuple, list)) or len(shape) != G:
            return None
        if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 4096:
            return None
        if not all(isinstance(w, int) and w > 0 for w in shape):
            return None
        if not all(isinstance(x, int) and x >= 0 for x in knots):
            return None
        if knots[0] != 0 or knots[-1] != H:
            return None
        if any(knots[a] >= knots[a + 1] for a in range(len(knots) - 1)):
            return None
        if not isinstance(unit, (int, float)):
            return None
        try:
            unit = float(unit)
        except (ValueError, OverflowError):
            return None
        if not 0.0 < unit < float("inf"):
            return None
        if not unit * 16777215.0 < float("inf"):
            return None

        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width
            if N > 100000:
                return None
        if len(blob) != 3 * N * len(knots):
            return None
        return (
            encoding, facilities,
            (tuple(shape), tuple(knots), unit, blob, tuple(strides), N),
        )

    if encoding != "envelope":
        return None
    if not isinstance(B, int) or not 1 <= B <= 256:
        return None
    units = payload[:3]
    if not all(isinstance(x, (int, float)) for x in units):
        return None
    try:
        price_unit, mean_unit, noise_unit = (float(x) for x in units)
    except (ValueError, OverflowError):
        return None
    if not all(0.0 < x < float("inf")
               for x in (price_unit, mean_unit, noise_unit)):
        return None

    width = G + 1 + B
    face_bytes = 2 * width
    if len(blob) % face_bytes:
        return None
    F = len(blob) // face_bytes
    if not 2 <= F <= 64:
        return None

    # Bulk little-endian decoding; these arrays depend only on the artifact.
    words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
    with np.errstate(all="ignore"):
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        noises = (words[:, G + 1:].astype(float) - 32768.0) * noise_unit
    if not (np.isfinite(prices).all()
            and np.isfinite(means).all()
            and np.isfinite(noises).all()):
        return None
    return encoding, facilities, (prices, means, noises)


def _oj_opportunity(model, item, S, h):
    if model is None or h <= 0:
        return {}
    encoding, facilities, payload = model
    stocks = [float(S[k, item]) for k in facilities]
    available = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not available:
        return {}

    if encoding == "bellman":
        shape, knots, unit, blob, strides, N = payload
        coordinates = [
            int(min(shape[g] - 1, max(0.0, stocks[g])))
            for g in range(len(facilities))
        ]
        index = sum(x * stride for x, stride in zip(coordinates, strides))

        if h >= knots[-1]:
            low = high = len(knots) - 1
            fraction = 0.0
        else:
            low, high = 0, len(knots) - 1
            while high - low > 1:
                middle = (low + high) // 2
                if knots[middle] <= h:
                    low = middle
                else:
                    high = middle
            fraction = (h - knots[low]) / (knots[high] - knots[low])

        offset = 3 * (low * N + index)
        base_low = blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
        if high != low:
            offset = 3 * (high * N + index)
            base_high = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )
        else:
            base_high = base_low

        result = {}
        for g in available:
            # Decrement LIVE stock before clamping to the table's shape.
            depleted_coordinate = int(
                min(shape[g] - 1, max(0.0, stocks[g] - 1.0))
            )
            depleted_index = (
                index + (depleted_coordinate - coordinates[g]) * strides[g]
            )
            if depleted_index == index:
                result[facilities[g]] = 0.0
                continue

            offset = 3 * (low * N + depleted_index)
            after_low = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )
            difference = (1.0 - fraction) * (base_low - after_low)
            if high != low:
                offset = 3 * (high * N + depleted_index)
                after_high = (
                    blob[offset] + 256 * blob[offset + 1]
                    + 65536 * blob[offset + 2]
                )
                difference += fraction * (base_high - after_high)
            result[facilities[g]] = max(0.0, difference * unit)
        return result

    if not all(0.0 <= stock < float("inf") for stock in stocks):
        return {}

    prices, means, noises = payload
    with np.errstate(all="ignore"):
        time_means = float(h) * means
        deviations = (float(h) ** 0.5) * noises
        intercepts = np.concatenate(
            (
                np.maximum(0.0, time_means[:, None] + deviations),
                np.maximum(0.0, time_means[:, None] - deviations),
            ),
            axis=1,
        )
        averages = intercepts.mean(axis=1)
        correction = np.zeros_like(time_means)
        np.divide(time_means, averages, out=correction, where=averages > 0.0)
        intercepts *= correction[:, None]

        # Every listed stock participates, including stocks equal to zero.
        inventory_terms = prices.dot(np.asarray(stocks, dtype=float))
        face_values = inventory_terms[:, None] + intercepts

    if not np.isfinite(face_values).all():
        return {}

    baseline = face_values.min(axis=0)
    result = {}
    # Chunking bounds temporary memory without changing scenario alignment.
    for start in range(0, len(available), 16):
        group = available[start:start + 16]
        with np.errstate(all="ignore"):
            # Re-minimize over ALL faces for each depleted state. This is
            # V(s)-V(s-e_g), not the slope of a currently active face.
            depleted_values = (
                face_values[:, None, :] - prices[:, group, None]
            ).min(axis=0)
            differences = (baseline[None, :] - depleted_values).mean(axis=1)
        if not np.isfinite(differences).all():
            return {}
        for g, difference in zip(group, differences):
            result[facilities[g]] = max(0.0, float(difference))
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * m
    nonnegative_fees = all(fees[k] >= 0.0 for k in facilities)
    infinity = float("inf")

    mask_work = m * (1 << nf) if nf <= 17 else infinity
    partition_work = (
        nf * (1 << m) + 8 * (3 ** m) if m <= 11 else infinity
    )
    partition_allowed = (
        nonnegative_fees and m <= 11
        and nf * (1 << m) <= 240000
    )
    mask_allowed = nonnegative_fees and mask_work <= 240000

    if mask_allowed or partition_allowed:
        matrix = np.asarray(
            [[row.get(k, infinity) for k in facilities] for row in rows],
            dtype=float,
        )
        fee_vector = np.asarray([fees[k] for k in facilities], dtype=float)

        if mask_allowed and (
            not partition_allowed or mask_work <= partition_work
        ):
            # Enumerate facility subsets. Nonnegative fees make unused
            # selected facilities harmless: an optimal actual used set
            # is itself enumerated.
            size = 1 << nf
            minima = np.full((size, m), infinity, dtype=float)
            box_sums = np.zeros(size, dtype=float)
            for d in range(nf):
                bit = 1 << d
                np.minimum(
                    minima[:bit], matrix[:, d],
                    out=minima[bit:2 * bit],
                )
                box_sums[bit:2 * bit] = box_sums[:bit] + fee_vector[d]
            scores = minima.sum(axis=1) + box_sums
            selected_mask = int(np.argmin(scores))
            selected = [d for d in range(nf) if selected_mask & (1 << d)]
            choices = np.argmin(matrix[:, selected], axis=1)
            return tuple(facilities[selected[int(a)]] for a in choices)

        # Exact partition of the order's items into shipment groups.
        # With nonnegative fees, repeated use of the same facility across
        # groups cannot improve the optimum; such groups can be merged.
        size = 1 << m
        group_values = np.zeros((size, nf), dtype=float)
        for a in range(m):
            bit = 1 << a
            group_values[bit:2 * bit] = group_values[:bit] + matrix[a]
        group_values += fee_vector
        group_facility = np.argmin(group_values, axis=1).tolist()
        group_cost = np.min(group_values, axis=1).tolist()

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            rest = mask ^ root
            subset = rest
            best_value = infinity
            best_group = 0
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_value:
                    best_value, best_group = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & rest
            values[mask], choices[mask] = best_value, best_group

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = facilities[group_facility[group]]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Exact used-facility-state DP also handles negative box fees.
    if nf <= 12 and m * nf * (1 << nf) <= 160000:
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # Bounded complete-order search for larger problems.
    base = tuple(0 if 0 in row else min(row, key=row.get) for row in rows)
    cheapest = tuple(min(row, key=row.get) for row in rows)
    seeds = {
        base,
        cheapest,
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else cheapest[a] for a, row in enumerate(rows))
        fallback_full = tuple(
            k if k in row else base[a] for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        seeds.update((full, fallback_full, selective))
        ranked.append((
            min(
                _oj_cost(rows, fees, full),
                _oj_cost(rows, fees, fallback_full),
                _oj_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_oj_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:2]:
        current, current_cost = start, start_cost
        for _ in range(6):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            # Single-item moves include opening and closing the order's boxes.
            move = None
            move_cost = current_cost
            for a, old in enumerate(current):
                old_variable = rows[a][old]
                closing = fees[old] if len(groups[old]) == 1 else 0.0
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    value = (
                        current_cost + variable - old_variable - closing
                        + (0.0 if k in groups else fees[k])
                    )
                    if value < move_cost - 1e-10:
                        move_cost, move = value, (a, k)
            if move is not None:
                proposal = list(current)
                proposal[move[0]] = move[1]
                proposal = tuple(proposal)
                value = _oj_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Consolidate multiple source groups into a target facility.
            for k in targets:
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    negative = [(a, delta) for a, delta in eligible if delta < 0.0]
                    chosen = [a for a, _ in negative]
                    shipping_change = sum(delta for _, delta in negative)
                    change = shipping_change
                    if len(chosen) == len(indices):
                        change -= fees[old]

                    # Preserve a subsidized box when that beats closing it.
                    if (
                        fees[old] < 0.0 and len(chosen) == len(indices)
                        and len(chosen) > 1
                    ):
                        leave, leave_delta = max(negative, key=lambda entry: entry[1])
                        partial_change = shipping_change - leave_delta
                        if partial_change < change:
                            chosen = [a for a in chosen if a != leave]
                            change = partial_change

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

            # Close a box and redistribute to already used facilities/fallback.
            closed_candidates = sorted(
                groups, key=lambda k: (-fees[k], k)
            )[:24]
            for closed in closed_candidates:
                allowed = (set(groups) | {0}) - {closed}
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
                    value = _oj_cost(rows, fees, proposal)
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

    # Only extraction failures trigger this explicit invalid-artifact path.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    models = {}
    decode_cache = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        candidate_B = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str) and schema == "online_joint_values_v2"
            and isinstance(candidate_B, int) and 1 <= candidate_B <= 256
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            B = candidate_B
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if not isinstance(item, int) or item not in wanted:
                    continue
                if item in models:
                    # Duplicate representations are malformed, not combined.
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    rows = []
    H = max(0, int(inst.T) - 1)
    for item in items:
        opportunity = {}
        record = models.get(item)
        if h > 0 and record is not None:
            if item not in decode_cache:
                decode_cache[item] = _oj_decode(record, K, H, B)
            decoded = decode_cache[item]
            if decoded is not None:
                opportunity = _oj_opportunity(decoded, item, S, h)

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )
        rows.append(row)

    active = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in active}
    plan = _oj_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}