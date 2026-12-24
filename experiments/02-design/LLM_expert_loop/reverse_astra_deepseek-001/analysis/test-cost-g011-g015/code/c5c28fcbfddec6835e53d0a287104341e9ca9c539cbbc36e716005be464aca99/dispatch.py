# DISPATCH_STRATEGY: Price inventory using the artifact's exact continuation-value
# finite differences at h=max(0,T-t-1), with no additional scarcity multipliers.
# Optimize the complete order, including one box fee per actually used facility.
# Dominance reduction expands exact routing; larger problems use batched box
# opening, closing, one/two-box exchanges, and coordinated consolidation moves.
# Artifact decoding is cached only within this call; no cross-order state exists.
# Invalid artifact records explicitly contribute zero continuation cost.

def _jd_decode(record, K, H, B):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, facilities, encoding, payload = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 0 < G < K:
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
            encoding,
            facilities,
            (tuple(shape), tuple(knots), unit, blob, tuple(strides), N),
        )

    if encoding != "envelope":
        return None
    if not isinstance(B, int) or not 1 <= B <= 256:
        return None
    if not all(isinstance(x, (int, float)) for x in payload[:3]):
        return None
    try:
        price_unit, mean_unit, noise_unit = map(float, payload[:3])
    except (ValueError, OverflowError):
        return None
    if not all(
        0.0 < x < float("inf")
        for x in (price_unit, mean_unit, noise_unit)
    ):
        return None

    width = G + 1 + B
    if len(blob) % (2 * width):
        return None
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64:
        return None

    # Deterministic artifact-only decoding, independent of stock and time.
    words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
    with np.errstate(all="ignore"):
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        noises = (words[:, G + 1:].astype(float) - 32768.0) * noise_unit
    if not (
        np.isfinite(prices).all()
        and np.isfinite(means).all()
        and np.isfinite(noises).all()
    ):
        return None
    return encoding, facilities, (prices, means, noises)


def _jd_opportunities(model, item, S, h):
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
        before_low = (
            blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
        )
        before_high = before_low
        if high != low:
            offset = 3 * (high * N + index)
            before_high = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )

        result = {}
        for g in available:
            # Deplete actual live stock before clamping to the table.
            coordinate_after = int(
                min(shape[g] - 1, max(0.0, stocks[g] - 1.0))
            )
            after_index = (
                index + (coordinate_after - coordinates[g]) * strides[g]
            )
            if after_index == index:
                result[facilities[g]] = 0.0
                continue
            offset = 3 * (low * N + after_index)
            after_low = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )
            difference = (1.0 - fraction) * (before_low - after_low)
            if high != low:
                offset = 3 * (high * N + after_index)
                after_high = (
                    blob[offset] + 256 * blob[offset + 1]
                    + 65536 * blob[offset + 2]
                )
                difference += fraction * (before_high - after_high)
            result[facilities[g]] = max(0.0, difference * unit)
        return result

    if not all(0.0 <= stock < float("inf") for stock in stocks):
        return {}

    prices, means, noises = payload
    with np.errstate(all="ignore"):
        time_means = float(h) * means
        deviations = float(h) ** 0.5 * noises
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

        # All listed facilities participate, including those with zero stock.
        inventory_terms = prices.dot(np.asarray(stocks, dtype=float))
        face_values = inventory_terms[:, None] + intercepts

    if not np.isfinite(face_values).all():
        return {}

    baseline = face_values.min(axis=0)
    slack = face_values - baseline[None, :]
    result = {}
    for start in range(0, len(available), 16):
        group = available[start:start + 16]
        with np.errstate(all="ignore"):
            # For each scenario:
            # min_f L_f(s) - min_f (L_f(s)-pi_fg)
            #   = max_f (pi_fg - (L_f(s)-min_l L_l(s))).
            # This reoptimizes over ALL faces, not just an active-face slope.
            differences = (
                prices[:, group, None] - slack[:, None, :]
            ).max(axis=0).mean(axis=1)
        if not np.isfinite(differences).all():
            return {}
        for g, value in zip(group, differences):
            result[facilities[g]] = max(0.0, float(value))
    return result


def _jd_scores(matrix, fees, plans):
    """Score complete candidate orders; each column is one assignment."""
    m, nf = matrix.shape
    count = plans.shape[1]
    values = matrix[np.arange(m)[:, None], plans].sum(axis=0)
    if nf <= m * m:
        used = np.zeros((nf, count), dtype=bool)
        used[plans, np.arange(count)[None, :]] = True
        values += (fees[:, None] * used).sum(axis=0)
    else:
        # Avoid a large facility-by-candidate array for very wide instances.
        for a in range(m):
            if a == 0:
                values += fees[plans[a]]
            else:
                first_use = np.all(plans[:a] != plans[a], axis=0)
                values += fees[plans[a]] * first_use
    return values


def _jd_large(matrix, fees):
    m, nf = matrix.shape
    item_index = np.arange(m)
    columns = np.arange(nf)
    cheapest = np.argmin(matrix, axis=1)
    per_item = np.argmin(matrix + fees[None, :], axis=1)

    # A complete single-facility alternative always exists because fallback
    # is available (or was replaced by a dominating complete facility).
    base_k = int(np.argmin(matrix.sum(axis=0) + fees))
    base = np.full(m, base_k, dtype=int)
    feasible = np.isfinite(matrix)
    forced = np.where(feasible, columns[None, :], cheapest[:, None])
    forced_base = np.where(feasible, columns[None, :], base[:, None])
    selective = np.where(
        matrix < matrix[item_index, base][:, None],
        columns[None, :],
        base[:, None],
    )
    seeds = np.column_stack(
        (base, cheapest, per_item, forced, forced_base, selective)
    )
    seed_scores = _jd_scores(matrix, fees, seeds)
    order = np.argsort(seed_scores)
    best_plan = seeds[:, int(order[0])].copy()
    best_cost = float(seed_scores[int(order[0])])

    rank = np.minimum(
        np.minimum(
            seed_scores[3:3 + nf],
            seed_scores[3 + nf:3 + 2 * nf],
        ),
        seed_scores[3 + 2 * nf:3 + 3 * nf],
    )
    if nf <= 48:
        targets = columns
    else:
        candidates = (
            [base_k]
            + np.argsort(rank)[:28].tolist()
            + np.unique(cheapest).tolist()
            + np.argsort(fees)[:8].tolist()
        )
        chosen = []
        seen_targets = set()
        for k in candidates:
            k = int(k)
            if k not in seen_targets:
                seen_targets.add(k)
                chosen.append(k)
            if len(chosen) == 48:
                break
        targets = np.asarray(chosen, dtype=int)
    target_variables = matrix[:, targets]
    nt = len(targets)

    starts = []
    seen_plans = set()
    for index in order:
        plan = tuple(int(k) for k in seeds[:, int(index)])
        if plan not in seen_plans:
            seen_plans.add(plan)
            starts.append((float(seed_scores[int(index)]), plan))
        if len(starts) == 3:
            break

    for start_cost, start in starts:
        current = np.asarray(start, dtype=int)
        current_cost = start_cost
        for _ in range(5):
            active = np.unique(current)
            counts = np.bincount(current, minlength=nf)
            current_variables = matrix[item_index, current]
            proposals = [current[:, None]]

            # Exact best single-item move, including opening/closing fees.
            opening = np.where(counts > 0, 0.0, fees)
            closing = np.where(
                counts[current] == 1, fees[current], 0.0
            )
            changes = (
                matrix - current_variables[:, None]
                + opening[None, :] - closing[:, None]
            )
            changes[item_index, current] = 0.0
            flat = int(np.argmin(changes))
            a, k = divmod(flat, nf)
            if changes[a, k] < -1e-10:
                moved = current.copy()
                moved[a] = k
                proposals.append(moved[:, None])

            # Coordinated consolidation can pay a new box fee through savings
            # from closing several existing boxes at once.
            consolidated = np.repeat(current[:, None], nt, axis=1)
            for old in active:
                indices = np.flatnonzero(current == old)
                differences = (
                    target_variables[indices]
                    - matrix[indices, old][:, None]
                )
                negative = differences < 0.0
                shipping = np.where(negative, differences, 0.0).sum(axis=0)
                all_negative = negative.all(axis=0)
                partial = shipping - np.where(
                    all_negative, fees[old], 0.0
                )

                # A negative fee is collected only if the box remains used.
                if fees[old] < 0.0 and len(indices) > 1:
                    least_loss_index = np.argmax(differences, axis=0)
                    least_loss = differences[
                        least_loss_index, np.arange(nt)
                    ]
                    retained_cost = shipping - least_loss
                    retain = all_negative & (retained_cost < partial)
                    retained_columns = np.flatnonzero(retain)
                    negative[
                        least_loss_index[retained_columns],
                        retained_columns,
                    ] = False
                    partial = np.where(retain, retained_cost, partial)

                full = differences.sum(axis=0) - fees[old]
                use_full = (full < partial) & (full < 0.0)
                use_partial = (partial < 0.0) & ~use_full
                switch = (
                    negative & use_partial[None, :]
                ) | use_full[None, :]
                consolidated[indices] = np.where(
                    switch, targets[None, :], old
                )
            proposals.append(consolidated)

            # Reassign the WHOLE order after closing zero, one, or two boxes
            # and optionally opening a new one. Unlike itemwise moves, these
            # exchanges can redistribute a closed box across several others.
            expensive = active[np.argsort(-fees[active])]
            closed_sets = [()]
            closed_sets.extend((int(k),) for k in expensive[:16])
            if len(active) >= 3:
                pair_candidates = expensive[:4].tolist()
                for a in range(len(pair_candidates)):
                    for b in range(a + 1, len(pair_candidates)):
                        closed_sets.append(
                            (int(pair_candidates[a]), int(pair_candidates[b]))
                        )

            for closed in closed_sets:
                remaining = [int(k) for k in active if int(k) not in closed]
                if not remaining:
                    proposals.append(
                        np.broadcast_to(targets[None, :], (m, nt))
                    )
                    continue
                remaining = np.asarray(remaining, dtype=int)
                positions = np.argmin(matrix[:, remaining], axis=1)
                without_plan = remaining[positions]
                without_variables = matrix[item_index, without_plan]
                proposals.append(without_plan[:, None])
                proposals.append(
                    np.where(
                        target_variables < without_variables[:, None],
                        targets[None, :],
                        without_plan[:, None],
                    )
                )

            candidates = np.concatenate(proposals, axis=1)
            values = _jd_scores(matrix, fees, candidates)
            winner = int(np.argmin(values))
            value = float(values[winner])
            if value >= current_cost - 1e-10:
                break
            current = candidates[:, winner].copy()
            current_cost = value

        if current_cost < best_cost:
            best_cost = current_cost
            best_plan = current.copy()
    return best_plan


def _jd_route(matrix, fees):
    m = matrix.shape[0]
    if m == 0:
        return ()
    if m == 1:
        return (int(np.argmin(matrix[0] + fees)),)

    facilities = np.flatnonzero(np.isfinite(matrix).any(axis=0))
    matrix = matrix[:, facilities]
    fees = fees[facilities]
    nf = len(facilities)
    nonnegative = bool(np.all(fees >= 0.0))

    # Safe order-specific dominance: replacing every use of a dominated box
    # cannot increase either augmented shipping costs or total box charges.
    if nonnegative and 12 <= nf <= 160:
        alive = np.ones(nf, dtype=bool)
        indices = np.arange(nf)
        for k in range(nf):
            if not alive[k]:
                continue
            no_worse = np.all(matrix[:, k, None] <= matrix, axis=0)
            strict = (
                np.any(matrix[:, k, None] < matrix, axis=0)
                | (fees[k] < fees)
                | (indices > k)
            )
            dominated = (
                alive & no_worse & (fees[k] <= fees) & strict
            )
            dominated[k] = False
            alive[dominated] = False
        matrix = matrix[:, alive]
        fees = fees[alive]
        facilities = facilities[alive]
        nf = len(facilities)

    if nf == 1:
        return (int(facilities[0]),) * m

    infinity = float("inf")
    mask_work = m * (1 << nf) if nf <= 18 else infinity
    partition_work = (
        nf * (1 << m) + 8 * (3 ** m) if m <= 11 else infinity
    )
    mask_allowed = nonnegative and mask_work <= 400000
    partition_allowed = (
        nonnegative and m <= 11 and nf * (1 << m) <= 240000
    )

    if mask_allowed and (
        not partition_allowed or mask_work <= partition_work
    ):
        size = 1 << nf
        minima = np.full((size, m), infinity, dtype=float)
        box_sums = np.zeros(size, dtype=float)
        for d in range(nf):
            bit = 1 << d
            np.minimum(
                minima[:bit], matrix[:, d], out=minima[bit:2 * bit]
            )
            box_sums[bit:2 * bit] = box_sums[:bit] + fees[d]
        scores = minima.sum(axis=1) + box_sums
        chosen_mask = int(np.argmin(scores))
        chosen = [d for d in range(nf) if chosen_mask & (1 << d)]
        positions = np.argmin(matrix[:, chosen], axis=1)
        return tuple(
            int(facilities[chosen[int(position)]]) for position in positions
        )

    if partition_allowed:
        size = 1 << m
        group_values = np.zeros((size, nf), dtype=float)
        for a in range(m):
            bit = 1 << a
            group_values[bit:2 * bit] = group_values[:bit] + matrix[a]
        group_values += fees[None, :]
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
                    best_value = value
                    best_group = group
                if subset == 0:
                    break
                subset = (subset - 1) & rest
            values[mask] = best_value
            choices[mask] = best_group

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = int(facilities[group_facility[group]])
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Used-set DP remains exact even when box fees can be negative.
    if nf <= 12 and m * nf * (1 << nf) <= 160000:
        states = {0: (0.0, ())}
        for a in range(m):
            allowed = np.flatnonzero(np.isfinite(matrix[a])).tolist()
            following = {}
            for mask, (cost, plan) in states.items():
                for k in allowed:
                    bit = 1 << k
                    new_mask = mask | bit
                    value = (
                        cost + float(matrix[a, k])
                        + (0.0 if mask & bit else float(fees[k]))
                    )
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        plan = min(states.values(), key=lambda entry: entry[0])[1]
        return tuple(int(facilities[k]) for k in plan)

    plan = _jd_large(matrix, fees)
    return tuple(int(facilities[int(k)]) for k in plan)


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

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
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(candidate_B, int)
            and 1 <= candidate_B <= 256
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
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    matrix = np.full((len(items), K), float("inf"), dtype=float)
    H = max(0, int(inst.T) - 1)
    for a, item in enumerate(items):
        opportunity = {}
        record = models.get(item)
        if h > 0 and record is not None:
            if item not in decode_cache:
                decode_cache[item] = _jd_decode(record, K, H, B)
            decoded = decode_cache[item]
            if decoded is not None:
                opportunity = _jd_opportunities(decoded, item, S, h)

        matrix[a, 0] = float(inst.c[0, item, j])
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                matrix[a, k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )

    fees = np.asarray(
        [float(inst.b[k, j]) for k in range(K)], dtype=float
    )
    plan = _jd_route(matrix, fees)
    return {item: int(k) for item, k in zip(items, plan)}