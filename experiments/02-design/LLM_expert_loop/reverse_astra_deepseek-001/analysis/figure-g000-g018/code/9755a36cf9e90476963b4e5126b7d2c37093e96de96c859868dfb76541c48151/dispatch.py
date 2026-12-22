# DISPATCH_STRATEGY: Price inventory consumption by the artifact's exact joint-inventory depletion differences at h=T-t-1, then minimize complete-order shipping plus those opportunities and one actual box fee per used facility. Use exact bounded dynamic programming when tractable, otherwise bounded coordinated opening, consolidation, and closure search. Invalid artifact entries are explicitly discarded; intact entries remain authoritative.

def _dj_opportunities(record, i, S, K, h, B, knots):
    if h <= 0 or not isinstance(record, (tuple, list)):
        return {}
    if len(record) not in (6, 7):
        return {}

    facilities = record[1]
    kind = record[2]
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return {}
    if len(facilities) >= K or not isinstance(kind, str):
        return {}

    previous = 0
    for k in facilities:
        if not isinstance(k, (int, np.integer)):
            return {}
        if not previous < int(k) < K:
            return {}
        previous = int(k)
    facilities = tuple(int(k) for k in facilities)
    G = len(facilities)
    stocks = [float(S[k, i]) for k in facilities]
    if any(not np.isfinite(s) or s < 0.0 for s in stocks):
        return {}

    if kind == "bellman":
        if len(record) != 6 or not knots or h > knots[-1]:
            return {}
        caps, unit, blob = record[3:]
        if not isinstance(caps, (tuple, list)) or len(caps) != G:
            return {}
        if not isinstance(blob, (bytes, bytearray)) or len(blob) % 2:
            return {}
        if any(
            not isinstance(cap, (int, np.integer)) or cap < 0
            for cap in caps
        ):
            return {}
        try:
            unit = float(unit)
        except (TypeError, ValueError, OverflowError):
            return {}
        if not np.isfinite(unit) or unit <= 0.0:
            return {}

        caps = tuple(int(cap) for cap in caps)
        N = 1
        for cap in caps:
            N *= cap + 1
            if N > len(blob) // 2:
                return {}
        if len(blob) != 2 * len(knots) * N:
            return {}

        left, right = 0, len(knots) - 1
        while left < right:
            middle = (left + right + 1) // 2
            if knots[middle] <= h:
                left = middle
            else:
                right = middle - 1
        lo = left
        hi = min(lo + 1, len(knots) - 1)
        weight = (
            (h - knots[lo]) / float(knots[hi] - knots[lo])
            if hi != lo else 0.0
        )

        strides = [0] * G
        stride = 1
        for g in range(G - 1, -1, -1):
            strides[g] = stride
            stride *= caps[g] + 1
        coordinates = [
            min(caps[g], max(0, int(stocks[g]))) for g in range(G)
        ]
        index = sum(coordinates[g] * strides[g] for g in range(G))
        words = np.frombuffer(blob, dtype="<u2")
        base_lo = int(words[lo * N + index])
        base_hi = int(words[hi * N + index])

        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            # Deplete the original stock before applying the coordinate cap.
            after = min(caps[g], max(0, int(stocks[g] - 1.0)))
            predecessor = index - (coordinates[g] - after) * strides[g]
            if predecessor == index:
                result[k] = 0.0
                continue
            difference_lo = base_lo - int(words[lo * N + predecessor])
            difference_hi = base_hi - int(words[hi * N + predecessor])
            value = unit * (
                (1.0 - weight) * difference_lo + weight * difference_hi
            )
            if not np.isfinite(value):
                return {}
            result[k] = max(0.0, float(value))
        return result

    if kind != "envelope" or len(record) != 7 or B <= 0:
        return {}

    blob = record[6]
    if not isinstance(blob, (bytes, bytearray)):
        return {}
    width = G + 1 + B
    if len(blob) % (2 * width):
        return {}
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64:
        return {}
    try:
        price_unit, mean_unit, noise_unit = (
            float(record[3]), float(record[4]), float(record[5])
        )
    except (TypeError, ValueError, OverflowError):
        return {}
    if any(
        not np.isfinite(unit) or unit <= 0.0
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return {}

    words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prices = words[:, :G] * price_unit
        means = words[:, G] * mean_unit
        noise = (words[:, G + 1:] - 32768.0) * noise_unit
        centers = float(h) * means
        deviations = (float(h) ** 0.5) * noise

        # Columns retain identical scenario/sign identities across every face.
        raw = np.concatenate(
            (
                np.maximum(0.0, centers[:, None] + deviations),
                np.maximum(0.0, centers[:, None] - deviations),
            ),
            axis=1,
        )
        averages = raw.mean(axis=1)
        if (
            not np.isfinite(prices).all()
            or not np.isfinite(centers).all()
            or not np.isfinite(raw).all()
            or not np.isfinite(averages).all()
        ):
            return {}

        scale = np.divide(
            centers, averages,
            out=np.zeros(F, dtype=float),
            where=averages > 0.0,
        )
        intercepts = raw * scale[:, None]
        # Envelope stocks are deliberately not capped.
        face_values = (
            prices.dot(np.asarray(stocks, dtype=float))[:, None] + intercepts
        )
        if not np.isfinite(face_values).all():
            return {}
        slack = face_values - face_values.min(axis=0, keepdims=True)

        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue
            # Re-minimization after depletion, not an active-face derivative.
            value = float(np.max(prices[:, g, None] - slack, axis=0).mean())
            if not np.isfinite(value):
                return {}
            result[k] = max(0.0, value)
    return result


def _dj_plan_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _dj_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    budget = 400000
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 12 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # This DP tracks exactly which facilities have paid this order's fee.
    if facility_work <= min(budget, partition_work):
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

    # Exact partition DP. With nonnegative fees, merging two groups assigned
    # to the same facility never increases cost, so this formulation is exact.
    if partition_work <= budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = 0
            variables = []
            for a, row in enumerate(rows):
                variables.append(row.get(k, infinity))
                if k in row:
                    available |= 1 << a
            sums = [0.0] * size
            for mask in range(1, size):
                if mask & ~available:
                    continue
                bit = mask & -mask
                sums[mask] = sums[mask ^ bit] + variables[bit_index[bit]]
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

    # All seeds and all search proposals are scored as complete orders.
    fallback = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    leaders = {
        plan: _dj_plan_cost(rows, fees, plan)
        for plan in (fallback, independent, boxed)
    }
    ranked = []
    for k in facilities:
        proposals = (
            tuple(k if k in row else independent[a]
                  for a, row in enumerate(rows)),
            tuple(k if k in row else 0 for row in rows),
            tuple(k if k in row and row[k] < row[0] else 0
                  for row in rows),
        )
        rank = infinity
        for plan in proposals:
            value = _dj_plan_cost(rows, fees, plan)
            leaders[plan] = value
            rank = min(rank, value)
        ranked.append((rank, k))
        if len(leaders) > 4:
            leaders = dict(
                sorted(leaders.items(), key=lambda entry: entry[1])[:4]
            )

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    starts = sorted(
        ((value, plan) for plan, value in leaders.items()),
        key=lambda entry: entry[0],
    )
    best_cost, best_plan = starts[0]

    for start_cost, start_plan in starts[:3]:
        current, current_cost = start_plan, start_cost
        for _ in range(6):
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
                    value = current_cost + delta
                    if value < candidate_cost - 1e-10:
                        proposal = list(current)
                        proposal[a] = k
                        candidate, candidate_cost = tuple(proposal), value

            used_targets = sorted(
                groups, key=lambda k: (-fees[k], k)
            )[:24]
            for k in sorted(set(targets).union(used_targets)):
                proposal = list(current)
                for old, indices in groups.items():
                    if old == k:
                        continue
                    eligible = [
                        (a, rows[a][k] - rows[a][old])
                        for a in indices if k in rows[a]
                    ]
                    negative = [(a, d) for a, d in eligible if d < 0.0]
                    chosen, change = [], 0.0
                    if negative:
                        negative_change = sum(d for _, d in negative)
                        if len(negative) == len(indices):
                            negative_change -= fees[old]
                        if negative_change < change:
                            chosen = [a for a, _ in negative]
                            change = negative_change

                        # Preserve a negatively priced box when advantageous.
                        if (
                            fees[old] < 0.0
                            and len(negative) == len(indices)
                            and len(indices) > 1
                        ):
                            leave, leave_delta = max(
                                negative, key=lambda entry: entry[1]
                            )
                            partial_change = (
                                sum(d for _, d in negative) - leave_delta
                            )
                            if partial_change < change:
                                chosen = [a for a, _ in negative if a != leave]
                                change = partial_change

                    if len(eligible) == len(indices):
                        full_change = sum(d for _, d in eligible) - fees[old]
                        if full_change < change:
                            chosen = indices
                    for a in chosen:
                        proposal[a] = k

                proposal = tuple(proposal)
                value = _dj_plan_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Closing a facility can redistribute its items to several boxes.
            for closed in used_targets:
                for include_fallback in (False, True):
                    allowed = set(groups)
                    allowed.discard(closed)
                    if include_fallback and closed != 0:
                        allowed.add(0)
                    proposal = list(current)
                    feasible = True
                    for a in groups[closed]:
                        alternatives = [k for k in rows[a] if k in allowed]
                        if not alternatives:
                            feasible = False
                            break
                        proposal[a] = min(
                            alternatives, key=lambda k: rows[a][k]
                        )
                    if feasible:
                        proposal = tuple(proposal)
                        value = _dj_plan_cost(rows, fees, proposal)
                        if value < candidate_cost - 1e-10:
                            candidate, candidate_cost = proposal, value

            if candidate == current:
                break
            verified_cost = _dj_plan_cost(rows, fees, candidate)
            if verified_cost >= current_cost - 1e-10:
                break
            current, current_cost = candidate, verified_cost

        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed artifact access is caught; optimization errors are not
    # hidden behind an artifact-free policy.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    models = {}
    B = 0
    knots = ()

    if (
        h > 0
        and isinstance(data, dict)
        and isinstance(data.get("schema"), str)
        and data.get("schema") == "online_joint_values_v2"
    ):
        pairs = data.get("noise_pairs")
        if isinstance(pairs, (int, np.integer)) and 1 <= pairs <= 64:
            B = int(pairs)

        candidate_knots = data.get("time_knots")
        if (
            isinstance(candidate_knots, (tuple, list))
            and 0 < len(candidate_knots) <= 4096
            and all(
                isinstance(x, (int, np.integer)) for x in candidate_knots
            )
        ):
            candidate_knots = tuple(int(x) for x in candidate_knots)
            if (
                candidate_knots[0] == 0
                and candidate_knots[-1] == max(0, int(T) - 1)
                and all(
                    a < b
                    for a, b in zip(candidate_knots, candidate_knots[1:])
                )
            ):
                knots = candidate_knots

        records = data.get("items")
        if isinstance(records, (tuple, list)) and len(records) <= I:
            wanted = set(items)
            duplicates = set()
            for record in records:
                if (
                    not isinstance(record, (tuple, list))
                    or len(record) not in (6, 7)
                    or not isinstance(record[0], (int, np.integer))
                ):
                    continue
                i = int(record[0])
                if i not in wanted or i in duplicates:
                    continue
                if i in models:
                    models.pop(i)
                    duplicates.add(i)
                else:
                    models[i] = record

    rows = []
    for i in items:
        opportunity = {}
        if i in models:
            opportunity = _dj_opportunities(
                models[i], i, S, K, h, B, knots
            )

        # Unlisted or unusable records contribute no modeled opportunity.
        # At h=0 all continuation values are exactly zero.
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + opportunity.get(k, 0.0)
        rows.append(row)

    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _dj_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}