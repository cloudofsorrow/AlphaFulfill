# DISPATCH_STRATEGY: Decode the artifact's joint continuation model and use
# exact finite-difference opportunity costs at h=min(T-t-1, inst.T-1).
# Minimize complete-order shipping-plus-opportunity costs and once-per-used-
# facility box fees using exact small-instance DP, otherwise bounded joint
# search. Decoded envelope arrays are cached only within this dispatch call.

def _oj_decode(record, B, K, H):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, facilities, encoding, payload = record
    if (
        not isinstance(facilities, (tuple, list))
        or not facilities
        or len(facilities) >= K
        or not isinstance(encoding, str)
        or not isinstance(payload, (tuple, list))
        or len(payload) != 4
    ):
        return None

    previous = 0
    checked = []
    for k in facilities:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            return None
        k = int(k)
        if not previous < k < K:
            return None
        checked.append(k)
        previous = k
    facilities = tuple(checked)
    G = len(facilities)

    blob = payload[3]
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > 1000000:
        return None

    if encoding == "bellman":
        shape, knots, raw_unit, _ = payload
        if (
            not isinstance(shape, (tuple, list))
            or len(shape) != G
            or not isinstance(knots, (tuple, list))
            or not knots
        ):
            return None
        try:
            unit = float(raw_unit)
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0.0 < unit < float("inf"):
            return None

        dimensions = []
        strides = []
        N = 1
        for width in shape:
            if (
                isinstance(width, bool)
                or not isinstance(width, (int, np.integer))
                or width <= 0
            ):
                return None
            strides.append(N)
            width = int(width)
            dimensions.append(width)
            N *= width
            if N > len(blob) // 3:
                return None
        if len(blob) != 3 * N * len(knots):
            return None

        times = []
        last = -1
        for value in knots:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or not last < value <= H
            ):
                return None
            last = int(value)
            times.append(last)
        if times[0] != 0 or times[-1] != H:
            return None

        return (
            encoding,
            facilities,
            (tuple(dimensions), tuple(times), tuple(strides), N, unit, blob),
        )

    if encoding == "envelope":
        try:
            price_unit = float(payload[0])
            mean_unit = float(payload[1])
            noise_unit = float(payload[2])
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(
            0.0 < value < float("inf")
            for value in (price_unit, mean_unit, noise_unit)
        ):
            return None

        words_per_face = G + 1 + B
        bytes_per_face = 2 * words_per_face
        if len(blob) % bytes_per_face:
            return None
        F = len(blob) // bytes_per_face
        if not 2 <= F <= 64:
            return None

        words = np.frombuffer(blob, dtype="<u2").reshape(
            F, words_per_face
        ).astype(float)
        with np.errstate(over="ignore", invalid="ignore"):
            prices = words[:, :G] * price_unit
            means = words[:, G] * mean_unit
            deviations = (words[:, G + 1:] - 32768.0) * noise_unit
        if not (
            np.isfinite(prices).all()
            and np.isfinite(means).all()
            and np.isfinite(deviations).all()
        ):
            return None
        return encoding, facilities, (prices, means, deviations)

    return None


def _oj_opportunity(i, S, h, record, B, K, H, decoded_cache):
    if h <= 0 or record is None:
        return {}

    # This cache belongs to one arrival only. Its entries contain decoded
    # artifact data, never stock, time-dependent values, or order history.
    if i not in decoded_cache:
        decoded_cache[i] = _oj_decode(record, B, K, H)
    model = decoded_cache[i]
    if model is None:
        return {}

    encoding, facilities, payload = model
    stocks = [float(S[k, i]) for k in facilities]
    if any(not 0.0 <= stock < float("inf") for stock in stocks):
        return {}
    eligible = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not eligible:
        return {}

    if encoding == "bellman":
        shape, knots, strides, N, unit, blob = payload
        clamped = [
            min(shape[g] - 1, max(0, int(stock)))
            for g, stock in enumerate(stocks)
        ]
        index = sum(value * stride for value, stride in zip(clamped, strides))

        left, right = 0, len(knots) - 1
        while right - left > 1:
            middle = (left + right) // 2
            if knots[middle] <= h:
                left = middle
            else:
                right = middle
        weight = (
            (h - knots[left]) / float(knots[right] - knots[left])
            if right != left else 0.0
        )

        indices = [index]
        for g in eligible:
            # Deplete actual live stock before applying the table's cap.
            after = min(shape[g] - 1, max(0, int(stocks[g] - 1.0)))
            indices.append(index + (after - clamped[g]) * strides[g])

        values = []
        for state in indices:
            offset = 3 * (left * N + state)
            low = (
                blob[offset]
                + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )
            offset = 3 * (right * N + state)
            high = (
                blob[offset]
                + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )
            value = unit * ((1.0 - weight) * low + weight * high)
            if not 0.0 <= value < float("inf"):
                return {}
            values.append(value)

        return {
            facilities[g]: max(0.0, values[0] - values[a + 1])
            for a, g in enumerate(eligible)
        }

    prices, means, deviations = payload
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        target = h * means
        noise = (h ** 0.5) * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, target[:, None] + noise),
                np.maximum(0.0, target[:, None] - noise),
            ),
            axis=1,
        )
        averages = intercepts.mean(axis=1)
        factors = np.divide(
            target,
            averages,
            out=np.zeros_like(target),
            where=averages > 0.0,
        )
        intercepts *= factors[:, None]

        # All listed facilities participate, including facilities at zero stock.
        levels = (prices @ np.asarray(stocks, dtype=float))[:, None] + intercepts
        if not np.isfinite(levels).all():
            return {}
        before = float(np.min(levels, axis=0).mean())
        if not 0.0 <= before < float("inf"):
            return {}

        result = {}
        for g in eligible:
            # Shared scenarios are unchanged; every face is reconsidered.
            after = float(
                np.min(levels - prices[:, g, None], axis=0).mean()
            )
            loss = before - after
            if not -float("inf") < loss < float("inf"):
                return {}
            result[facilities[g]] = max(0.0, loss)
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(row[k] for row, k in zip(rows, plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_improve(rows, fees, start, targets):
    current = tuple(start)
    current_cost = _oj_cost(rows, fees, current)

    for _ in range(5):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        candidate, candidate_cost = current, current_cost

        # Single-item moves account for opening and closing current-order boxes.
        for a, old in enumerate(current):
            for k, value in rows[a].items():
                if k == old:
                    continue
                delta = value - rows[a][old]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old]) == 1:
                    delta -= fees[old]
                if current_cost + delta < candidate_cost:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    score = _oj_cost(rows, fees, proposal)
                    if score < candidate_cost:
                        candidate, candidate_cost = proposal, score

        # Jointly move several items to a target facility, allowing existing
        # boxes to close even when some individual shipping deltas are positive.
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
                change = sum(delta for _, delta in negative)
                if len(chosen) == len(indices):
                    change -= fees[old]
                if change >= 0.0:
                    chosen, change = [], 0.0

                if len(eligible) == len(indices):
                    full_change = sum(delta for _, delta in eligible) - fees[old]
                    if full_change < change:
                        chosen, change = indices, full_change

                    # Retaining one item can matter if a box fee is negative.
                    if len(negative) == len(indices) and len(indices) > 1:
                        retained, retained_delta = max(
                            negative, key=lambda entry: entry[1]
                        )
                        partial_change = (
                            sum(delta for _, delta in negative) - retained_delta
                        )
                        if partial_change < change:
                            chosen = [a for a in indices if a != retained]

                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            score = _oj_cost(rows, fees, proposal)
            if score < candidate_cost:
                candidate, candidate_cost = proposal, score

        # Close a box and redistribute its complete group among other boxes.
        for closed, indices in groups.items():
            for include_fallback in (False, True):
                allowed = set(groups) - {closed}
                if include_fallback and closed != 0:
                    allowed.add(0)
                if not allowed:
                    continue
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
                    score = _oj_cost(rows, fees, proposal)
                    if score < candidate_cost:
                        candidate, candidate_cost = proposal, score

        if candidate_cost >= current_cost:
            break
        current, current_cost = candidate, candidate_cost

    return current_cost, current


def _oj_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (
            min(rows[0], key=lambda k: (rows[0][k] + fees[k], k == 0, k)),
        )

    facilities = sorted(
        {k for row in rows for k in row}, key=lambda k: (k == 0, k)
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
    exact_budget = 180000

    if mask_work <= min(exact_budget, partition_work):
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

    if partition_work <= exact_budget:
        # With nonnegative fees an optimal partition exists with each facility
        # appearing once: merging duplicate facility groups cannot cost more.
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
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    fallback = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    seeds = {
        fallback,
        independent,
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        hybrid = tuple(
            k if k in row else independent[a]
            for a, row in enumerate(rows)
        )
        seeds.update((full, selective, hybrid))
        ranked.append((
            min(
                _oj_cost(rows, fees, full),
                _oj_cost(rows, fees, selective),
                _oj_cost(rows, fees, hybrid),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:20])

    # Two-facility seeds expose complementary stock coverage before local search.
    pair_targets = targets[:10]
    for position, first in enumerate(pair_targets):
        for second in pair_targets[position + 1:]:
            with_fallback = []
            without_fallback = []
            covered = True
            for row in rows:
                choices = [k for k in (first, second) if k in row]
                with_fallback.append(min(choices + [0], key=row.get))
                if choices:
                    without_fallback.append(min(choices, key=row.get))
                else:
                    covered = False
            seeds.add(tuple(with_fallback))
            if covered:
                seeds.add(tuple(without_fallback))

    scored = sorted((_oj_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]
    for _, start in scored[:3]:
        cost, plan = _oj_improve(rows, fees, start, targets)
        if cost < best_cost:
            best_cost, best_plan = cost, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    H = max(0, int(inst.T) - 1)
    h = min(H, max(0, int(T) - int(t) - 1))

    # Missing or structurally invalid guidance explicitly contributes no
    # modeled continuation value. Valid models are always used.
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError, KeyError):
        data = None

    records = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        raw_B = data.get("noise_pairs")
        raw_records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(raw_B, (int, np.integer))
            and not isinstance(raw_B, bool)
            and 1 <= raw_B <= 256
            and isinstance(raw_records, (tuple, list))
            and len(raw_records) <= int(S.shape[1])
        ):
            B = int(raw_B)
            wanted = set(items)
            for record in raw_records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if (
                    isinstance(item, bool)
                    or not isinstance(item, (int, np.integer))
                ):
                    continue
                item = int(item)
                if item in wanted:
                    # Duplicate item records are ambiguous, so invalidate them.
                    if item in records:
                        records[item] = None
                    else:
                        records[item] = record

    decoded_cache = {}
    rows = []
    for i in items:
        opportunity = _oj_opportunity(
            i, S, h, records.get(i), B, K, H, decoded_cache
        )
        row = {}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + opportunity.get(k, 0.0)
        row[0] = float(inst.c[0, i, j])
        rows.append(row)

    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _oj_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}