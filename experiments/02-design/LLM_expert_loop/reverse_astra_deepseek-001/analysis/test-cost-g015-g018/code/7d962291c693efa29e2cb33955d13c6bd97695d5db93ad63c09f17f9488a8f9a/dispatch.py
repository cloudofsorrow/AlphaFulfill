# DISPATCH_STRATEGY: Use artifact joint-inventory continuation finite differences
# as opportunity costs, then optimize the complete current order including every
# used facility's per-order box fee. Routing is exact within bounded small-case
# budgets and otherwise uses multi-start, box-aware local search. Unreadable or
# invalid artifact records contribute zero continuation, not substitute prices.

def _jc_tree_losses(shape, knots, unit, words, stocks, h):
    G = len(shape)
    strides = []
    N = 1
    for width in shape:
        strides.append(N)
        N *= width

    coordinates = [
        min(shape[g] - 1, max(0, int(stocks[g])))
        for g in range(G)
    ]
    state = sum(coordinates[g] * strides[g] for g in range(G))
    depleted = []
    for g in range(G):
        if stocks[g] < 1.0:
            depleted.append(state)
        else:
            after = min(shape[g] - 1, max(0, int(stocks[g] - 1.0)))
            depleted.append(state - (coordinates[g] - after) * strides[g])

    losses = [0.0] * G
    if state == 0 or all(n == state for n in depleted):
        return losses

    if h >= knots[-1]:
        lo = hi = len(knots) - 1
    else:
        lo, hi = 0, len(knots) - 1
        while hi - lo > 1:
            middle = (lo + hi) // 2
            if knots[middle] <= h:
                lo = middle
            else:
                hi = middle
        if knots[lo] == h:
            hi = lo
    weight = (
        0.0 if lo == hi
        else (h - knots[lo]) / float(knots[hi] - knots[lo])
    )

    if G == 1:
        if depleted[0] != state:
            losses[0] = unit * (
                (1.0 - weight) * int(words[lo, state])
                + weight * int(words[hi, state])
            )
        return losses

    # Summing interpolated tree edges equals interpolating decoded values.
    # This cache is local to this call and contains no dispatch history.
    values = {0: 0.0}
    for target in [state] + depleted:
        node = target
        chain = []
        while node not in values:
            chain.append(node)
            for g in range(G):
                if (node // strides[g]) % shape[g] > 0:
                    node -= strides[g]
                    break

        value = values[node]
        for node in reversed(chain):
            value += (
                (1.0 - weight) * int(words[lo, node])
                + weight * int(words[hi, node])
            )
            values[node] = value

    for g in range(G):
        if stocks[g] >= 1.0 and depleted[g] != state:
            losses[g] = max(
                0.0, unit * (values[state] - values[depleted[g]])
            )
    return losses


def _jc_opportunities(record, S, h, K, B, horizon_end):
    if h <= 0:
        return {}

    item, facilities, encoding, payload = record
    if (
        not isinstance(facilities, (tuple, list))
        or not facilities
        or len(facilities) >= K
        or not isinstance(encoding, str)
        or not isinstance(payload, (tuple, list))
        or len(payload) != 4
    ):
        return {}

    previous = 0
    for k in facilities:
        if (
            not isinstance(k, (int, np.integer))
            or not previous < int(k) < K
        ):
            return {}
        previous = int(k)

    facilities = tuple(int(k) for k in facilities)
    G = len(facilities)
    stocks = [max(0.0, float(S[k, int(item)])) for k in facilities]
    if not all(np.isfinite(s) for s in stocks):
        return {}
    if not any(s >= 1.0 for s in stocks):
        return {}

    blob = payload[3]
    if not isinstance(blob, bytes) or len(blob) > 262144:
        return {}

    numeric_types = (int, float, np.integer, np.floating)

    if encoding == "bellman_tree":
        shape, knots, unit, _ = payload
        if (
            not isinstance(shape, (tuple, list))
            or len(shape) != G
            or not isinstance(knots, (tuple, list))
            or not 1 <= len(knots) <= 1024
            or not isinstance(unit, numeric_types)
            or not 0.0 < float(unit) < float("inf")
        ):
            return {}

        N = 1
        for width in shape:
            if not isinstance(width, (int, np.integer)) or width < 1:
                return {}
            N *= int(width)
            if N > 4096:
                return {}

        previous = -1
        for knot in knots:
            if (
                not isinstance(knot, (int, np.integer))
                or int(knot) <= previous
            ):
                return {}
            previous = int(knot)

        if (
            int(knots[0]) != 0
            or int(knots[-1]) != horizon_end
            or len(blob) != 2 * N * len(knots)
        ):
            return {}

        words = np.frombuffer(blob, dtype="<u2").reshape(len(knots), N)
        if np.any(words[0]) or np.any(words[:, 0]):
            return {}

        losses = _jc_tree_losses(
            tuple(int(x) for x in shape),
            tuple(int(x) for x in knots),
            float(unit),
            words,
            stocks,
            h,
        )
        if not all(np.isfinite(value) for value in losses):
            return {}
        return {
            k: float(losses[g])
            for g, k in enumerate(facilities) if stocks[g] >= 1.0
        }

    if encoding != "envelope":
        return {}

    price_unit, mean_unit, noise_unit, _ = payload
    if not all(
        isinstance(unit, numeric_types)
        and 0.0 < float(unit) < float("inf")
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return {}

    width = G + 1 + B
    if len(blob) % (2 * width):
        return {}
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64:
        return {}

    words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
    price_codes = words[:, :G]

    # Check the structural boundary faces supplied by the fixed presolve.
    if not np.any(np.all(price_codes == 0, axis=1)):
        return {}
    upper_boundary = (
        (words[:, G] == 0)
        & np.all(words[:, G + 1:] == 32768, axis=1)
        & np.all(price_codes >= np.max(price_codes, axis=0), axis=1)
    )
    if not np.any(upper_boundary):
        return {}

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prices = price_codes.astype(float) * float(price_unit)
        means = words[:, G].astype(float) * float(mean_unit)
        noise = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * float(noise_unit)

        targets = float(h) * means
        deviations = float(h) ** 0.5 * noise
        intercepts = np.concatenate(
            (
                np.maximum(0.0, targets[:, None] + deviations),
                np.maximum(0.0, targets[:, None] - deviations),
            ),
            axis=1,
        )
        averages = np.mean(intercepts, axis=1)
        normalization = np.divide(
            targets,
            averages,
            out=np.zeros_like(targets),
            where=averages > 0.0,
        )
        intercepts *= normalization[:, None]

        loads = prices.dot(np.asarray(stocks, dtype=float))
        scenarios = loads[:, None] + intercepts
        if (
            not np.all(np.isfinite(prices))
            or not np.all(np.isfinite(intercepts))
            or not np.all(np.isfinite(scenarios))
        ):
            return {}

        before = np.min(scenarios, axis=0)
        nonzero = sum(s > 0.0 for s in stocks)
        result = {}
        for g, k in enumerate(facilities):
            if stocks[g] < 1.0:
                continue

            if nonzero == 1 and stocks[g] == 1.0:
                after = np.zeros(2 * B, dtype=float)
            else:
                depleted_loads = np.maximum(0.0, loads - prices[:, g])
                # Reuse every scenario and re-minimize over ALL faces.
                after = np.min(
                    depleted_loads[:, None] + intercepts, axis=0
                )

            loss = float(np.mean(before - after))
            if not np.isfinite(loss):
                return {}
            result[k] = max(0.0, loss)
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
    nonnegative_fees = all(fees[k] >= 0.0 for k in facilities)

    partition_work = infinity
    if nonnegative_fees and m <= 10:
        estimate = nf * (1 << m) + 3 ** m
        if estimate <= 120000:
            partition_work = estimate

    subset_work = infinity
    if nonnegative_fees and nf <= 16:
        subset_work = (m + 1) * (1 << nf)

    if subset_work <= min(600000, 16 * partition_work + 4096):
        # With nonnegative fees, minimizing over available facility subsets
        # is exact: any positively charged but unused facility can be removed.
        size = 1 << nf
        totals = np.zeros(size, dtype=float)
        for row in rows:
            minima = np.full(size, infinity, dtype=float)
            for position, k in enumerate(facilities):
                bit = 1 << position
                minima[bit:2 * bit] = np.minimum(
                    minima[:bit], row.get(k, infinity)
                )
            totals += minima

        boxes = np.zeros(size, dtype=float)
        for position, k in enumerate(facilities):
            bit = 1 << position
            boxes[bit:2 * bit] = boxes[:bit] + fees[k]

        mask = int(np.argmin(totals + boxes))
        allowed = {
            k for position, k in enumerate(facilities)
            if mask & (1 << position)
        }
        return tuple(
            min((k for k in row if k in allowed), key=row.get)
            for row in rows
        )

    if partition_work < infinity:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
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

        # An optimum can merge groups assigned to the same facility because
        # box fees are nonnegative. The returned plan pays each used box once.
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

    # This exact used-mask DP also permits negative box fees.
    if nf <= 12 and (1 << nf) * sum(map(len, rows)) <= 60000:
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

    base = (0,) * m
    seeds = {
        base,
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
                _jc_order_cost(rows, fees, full),
                _jc_order_cost(rows, fees, selective),
            ),
            k,
        ))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:32])
    scored = sorted(
        (_jc_order_cost(rows, fees, plan), plan) for plan in seeds
    )
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        current, current_cost = start, start_cost
        for _ in range(5):
            candidate, candidate_cost = current, current_cost
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            # Single-item moves account for opening and closing current boxes.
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
                        value = _jc_order_cost(rows, fees, proposal)
                        if value < candidate_cost:
                            candidate, candidate_cost = proposal, value

            # Coordinated consolidations can overcome a new box's fixed fee.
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
                value = _jc_order_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            # Close one current box, redistributing its items feasibly.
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
                    value = _jc_order_cost(rows, fees, proposal)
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
    horizon_end = max(0, int(T) - 1)

    # Only extraction failures are caught. Model computation is protected by
    # explicit schema checks rather than an artifact-free exception fallback.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    records = ()
    B = 0
    if (
        isinstance(data, dict)
        and isinstance(data.get("schema"), str)
        and data.get("schema") == "joint_continuations_v3"
        and set(data) == {"schema", "noise_pairs", "items"}
    ):
        candidate_B = data["noise_pairs"]
        candidate_records = data["items"]
        if (
            isinstance(candidate_B, (int, np.integer))
            and 1 <= int(candidate_B) <= 64
            and isinstance(candidate_records, (tuple, list))
            and len(candidate_records) <= 4096
        ):
            B = int(candidate_B)
            records = candidate_records

    wanted = set(items)
    models = {}
    duplicates = set()
    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 4:
            continue
        item = record[0]
        if not isinstance(item, (int, np.integer)):
            continue
        item = int(item)
        if item not in wanted:
            continue
        if item in models or item in duplicates:
            models.pop(item, None)
            duplicates.add(item)
        else:
            models[item] = record

    rows = []
    used_candidates = {0}
    for item in items:
        opportunity = {}
        if h > 0 and item in models:
            opportunity = _jc_opportunities(
                models[item], S, h, K, B, horizon_end
            )

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _jc_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}