# DISPATCH_STRATEGY: Decode the artifact's shared-scenario joint-inventory envelopes, use exact one-unit continuation-value differences with h=T-t-1, and minimize complete-order shipping plus opportunity costs and per-used-facility box fees. Use exact dynamic programming for small orders and bounded multistart group search otherwise; missing or invalid models have zero continuation value.

def _jie_opportunities(record, item, S, K, h, B):
    if h <= 0:
        return {}
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None

    facilities = record[1]
    blob = record[5]
    if not isinstance(facilities, (tuple, list)):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None

    G = len(facilities)
    if G == 0 or G >= K:
        return None

    previous = 0
    stocks = []
    eligible = []
    infinity = float("inf")
    for g, k in enumerate(facilities):
        if not isinstance(k, int) or isinstance(k, bool):
            return None
        if not previous < k < K:
            return None
        previous = k
        stock = float(S[k, item])
        if not 0.0 <= stock < infinity:
            return None
        stocks.append(stock)
        if stock >= 1.0:
            eligible.append(g)

    units = []
    for value in record[2:5]:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0.0 < value < infinity:
            return None
        units.append(value)

    stride = 2 * (G + 1 + B)
    if not blob or len(blob) % stride:
        return None
    F = len(blob) // stride

    # These bounds exceed the fixed presolve's representation limits.
    if F > 64 or len(blob) > 262144:
        return None
    if not eligible:
        return {}

    price_unit, mean_unit, noise_unit = units
    M = 2 * B
    root_h = h ** 0.5
    noise_scale = root_h * noise_unit
    if not noise_scale < infinity:
        return None

    all_prices = []
    all_scores = []
    baseline = [infinity] * M

    for f in range(F):
        offset = f * stride
        prices = []
        inventory_term = 0.0
        for g in range(G):
            word = blob[offset] + 256 * blob[offset + 1]
            offset += 2
            price = word * price_unit
            if not price < infinity:
                return None
            prices.append(price)
            inventory_term += price * stocks[g]

        word = blob[offset] + 256 * blob[offset + 1]
        offset += 2
        mean = h * (word * mean_unit)
        if not inventory_term < infinity or not mean < infinity:
            return None

        raw = []
        for a in range(B):
            word = blob[offset] + 256 * blob[offset + 1]
            offset += 2
            deviation = (word - 32768) * noise_scale
            if not -infinity < deviation < infinity:
                return None
            raw.append(max(0.0, mean + deviation))
            raw.append(max(0.0, mean - deviation))

        raw_mean = sum(value / M for value in raw)
        if not raw_mean < infinity:
            return None
        scale = mean / raw_mean if raw_mean > 0.0 else 0.0

        # The same (a, sign) occupies the same column in every face.
        scores = [inventory_term + value * scale for value in raw]
        if not all(0.0 <= value < infinity for value in scores):
            return None
        for m, value in enumerate(scores):
            if value < baseline[m]:
                baseline[m] = value

        all_prices.append(prices)
        all_scores.append(scores)

    result = {}
    for g in eligible:
        depleted = [infinity] * M
        for prices, scores in zip(all_prices, all_scores):
            decrement = prices[g]
            for m in range(M):
                value = scores[m] - decrement
                if value < depleted[m]:
                    depleted[m] = value

        # Re-minimize over ALL faces after consuming a whole unit.
        # Averaging scenario differences equals V(s) - V(s-e_g).
        difference = sum(
            (baseline[m] - depleted[m]) / M for m in range(M)
        )
        if not -infinity < difference < infinity:
            return None
        result[facilities[g]] = max(0.0, difference)

    return result


def _jie_score(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_polish(rows, fees, start, targets, rounds):
    plan = tuple(start)
    value = _jie_score(rows, fees, plan)
    n = len(rows)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(plan):
            groups.setdefault(k, []).append(a)

        candidate = plan
        candidate_value = value

        # Exact single-item changes, including opening and closing boxes.
        for a, old in enumerate(plan):
            removal = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - rows[a][old] - removal
                if k not in groups:
                    delta += fees[k]
                trial_value = value + delta
                if trial_value < candidate_value - 1e-10:
                    trial = list(plan)
                    trial[a] = k
                    candidate = tuple(trial)
                    candidate_value = trial_value

        active_targets = sorted(
            groups, key=lambda k: (-len(groups[k]), -fees[k], k)
        )[:16]
        collection_targets = tuple(
            dict.fromkeys(tuple(targets) + tuple(active_targets))
        )

        # Move coordinated subsets to a common facility. A source box is
        # removed only when every item currently using it is moved.
        for k in collection_targets:
            trial = list(plan)
            changed = False
            for old, indices in groups.items():
                if old == k:
                    continue

                deltas = [
                    (a, rows[a][k] - rows[a][old])
                    for a in indices if k in rows[a]
                ]
                negative = [(a, d) for a, d in deltas if d < 0.0]
                chosen = ()
                best_change = 0.0

                # Best negative-cost proper subset, retaining the source box.
                partial = list(negative)
                if partial and len(partial) == len(indices):
                    partial.remove(max(partial, key=lambda entry: entry[1]))
                partial_change = sum(d for _, d in partial)
                if partial_change < best_change:
                    best_change = partial_change
                    chosen = tuple(a for a, _ in partial)

                # Moving the entire source group saves its actual box fee.
                if len(deltas) == len(indices):
                    full_change = sum(d for _, d in deltas) - fees[old]
                    if full_change < best_change:
                        best_change = full_change
                        chosen = indices

                for a in chosen:
                    trial[a] = k
                    changed = True

            if changed:
                trial = tuple(trial)
                trial_value = _jie_score(rows, fees, trial)
                if trial_value < candidate_value - 1e-10:
                    candidate, candidate_value = trial, trial_value

        # Close a box and redistribute its items, allowing other boxes to
        # open within this order. Every proposal is scored as a complete order.
        closing_targets = sorted(
            groups, key=lambda k: (-fees[k], -len(groups[k]), k)
        )[:16]
        for closed in closing_targets:
            trial = list(plan)
            opened = set(groups)
            opened.remove(closed)
            feasible = True
            for a in sorted(groups[closed], key=lambda a: len(rows[a])):
                alternatives = [k for k in rows[a] if k != closed]
                if not alternatives:
                    feasible = False
                    break
                k = min(
                    alternatives,
                    key=lambda k: (
                        rows[a][k] + (0.0 if k in opened else fees[k]), k
                    ),
                )
                trial[a] = k
                opened.add(k)

            if feasible:
                trial = tuple(trial)
                trial_value = _jie_score(rows, fees, trial)
                if trial_value < candidate_value - 1e-10:
                    candidate, candidate_value = trial, trial_value

        # Swapping two assignments preserves the used-facility set exactly.
        if n <= 32:
            for a in range(n):
                ka = plan[a]
                for b in range(a):
                    kb = plan[b]
                    if ka == kb or kb not in rows[a] or ka not in rows[b]:
                        continue
                    delta = (
                        rows[a][kb] - rows[a][ka]
                        + rows[b][ka] - rows[b][kb]
                    )
                    if value + delta < candidate_value - 1e-10:
                        trial = list(plan)
                        trial[a], trial[b] = kb, ka
                        candidate = tuple(trial)
                        candidate_value = value + delta

        if candidate == plan:
            break
        exact_value = _jie_score(rows, fees, candidate)
        if exact_value >= value - 1e-10:
            break
        plan, value = candidate, exact_value

    return plan


def _jie_route(rows, fees):
    n = len(rows)
    if n == 0:
        return ()
    if n == 1:
        return (
            min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),
        )

    facilities = sorted(fees)
    nf = len(facilities)
    infinity = float("inf")
    row_work = sum(len(row) for row in rows)

    mask_work = (
        (1 << nf) * row_work if nf <= 16 else infinity
    )
    partition_work = (
        nf * (1 << n) + 3 ** n
        if n <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # Facility-use masks are local to THIS order, never retained afterward.
    if mask_work <= min(300000, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, prefix) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    new_cost = cost + variable
                    if not mask & bit:
                        new_cost += fees[k]
                    old = following.get(new_mask)
                    if old is None or new_cost < old[0]:
                        following[new_mask] = (new_cost, prefix + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # With nonnegative fees, an optimal partition never needs to pay a
    # facility twice: any repeated groups can be merged at no greater cost.
    if partition_work <= 300000:
        size = 1 << n
        bit_index = {1 << a: a for a in range(n)}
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
                cost = sums[mask] + fees[k]
                if cost < group_cost[mask]:
                    group_cost[mask] = cost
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
                cost = group_cost[group] + values[mask ^ group]
                if cost < values[mask]:
                    values[mask] = cost
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder

        plan = [0] * n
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

    # Larger cases: retain a bounded pool of complete-order seeds.
    fallback = (0,) * n
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    seeds = sorted(
        (_jie_score(rows, fees, plan), plan)
        for plan in {fallback, independent, boxed}
    )
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        best_facility_cost = infinity
        for plan in (full, selective):
            cost = _jie_score(rows, fees, plan)
            best_facility_cost = min(best_facility_cost, cost)
            if len(seeds) < 8 or cost < seeds[-1][0]:
                if all(plan != stored for _, stored in seeds):
                    seeds.append((cost, plan))
                    seeds.sort(key=lambda entry: entry[0])
                    del seeds[8:]
        ranked.append((best_facility_cost, k))

    ranked.sort()
    targets = tuple(dict.fromkeys(
        (0,) + tuple(k for _, k in ranked[:24])
    ))
    starts = [plan for _, plan in seeds[:2]]
    if independent not in starts:
        starts.append(independent)
    elif len(seeds) > 2:
        starts.append(seeds[2][1])

    work = row_work + 40 * n + min(n, 32) ** 2
    rounds = max(2, min(7, 120000 // max(1, work)))
    best_cost, best_plan = seeds[0]

    for start in starts:
        plan = _jie_polish(rows, fees, start, targets, rounds)
        cost = _jie_score(rows, fees, plan)
        if cost < best_cost:
            best_cost, best_plan = cost, plan

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

    # Explicitly consume and validate the fixed presolve's artifact.
    data = artifact_data(artifact, default=None)
    models = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "joint_inventory_envelopes_v1"
            and isinstance(pairs, int)
            and not isinstance(pairs, bool)
            and 1 <= pairs <= 32
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            B = pairs
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                item = record[0]
                if (
                    not isinstance(item, int)
                    or isinstance(item, bool)
                    or item not in wanted
                ):
                    continue
                # Duplicate records are ambiguous rather than competing models.
                if item in models:
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    rows = []
    used_candidates = {0}
    for item in items:
        opportunity = {}
        record = models.get(item)
        if h > 0 and B > 0 and record is not None:
            decoded = _jie_opportunities(record, item, S, K, h, B)
            if decoded is not None:
                opportunity = decoded
            # An explicitly invalid model supplies no continuation value.
            # Valid models are used without additional scarcity multipliers.

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _jie_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}