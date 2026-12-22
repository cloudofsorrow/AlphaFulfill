# DISPATCH_STRATEGY: Decode the artifact once per requested item, then use its
# shared-scenario joint-inventory envelope to compute exact one-unit continuation
# costs at h=T-t-1. Optimize the complete order using c plus continuation costs
# and one b fee per used facility, including fallback. Use bounded exact dynamic
# programs when practical and joint consolidation search otherwise. Invalid
# models explicitly receive zero continuation costs. All caches are call-local.

def _jie_decode(record, K, B):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    facilities = record[1]
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 1 <= G < K:
        return None

    previous = 0
    for k in facilities:
        if not isinstance(k, int) or not previous < k < K:
            return None
        previous = k

    try:
        price_unit = float(record[2])
        mean_unit = float(record[3])
        noise_unit = float(record[4])
    except (TypeError, ValueError, OverflowError):
        return None

    infinity = float("inf")
    if not all(
        0.0 < unit < infinity / 65536.0
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return None

    blob = record[5]
    if not isinstance(blob, (bytes, bytearray)):
        return None
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return None
    F = len(blob) // stride
    if not 2 <= F <= 52:
        return None

    words = [
        blob[o] + 256 * blob[o + 1]
        for o in range(0, len(blob), 2)
    ]
    faces = []
    for f in range(F):
        offset = f * width
        prices = tuple(
            words[offset + g] * price_unit for g in range(G)
        )
        mean = words[offset + G] * mean_unit
        deviations = tuple(
            (words[offset + G + 1 + a] - 32768) * noise_unit
            for a in range(B)
        )
        faces.append((prices, mean, deviations))
    return tuple(facilities), tuple(faces)


def _jie_opportunities(model, item, S, h):
    if model is None or h <= 0:
        return {}

    facilities, faces = model
    stocks = tuple(float(S[k, item]) for k in facilities)
    infinity = float("inf")
    if not all(0.0 <= stock < infinity for stock in stocks):
        return {}

    active = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not active:
        return {}

    root_h = h ** 0.5
    scenarios = 2 * len(faces[0][2])
    baseline = [infinity] * scenarios
    evaluated = []

    for prices, mean, deviations in faces:
        inventory_term = sum(
            price * stock for price, stock in zip(prices, stocks)
        )
        expected = h * mean
        if not inventory_term < infinity or not expected < infinity:
            return {}

        # Scenario a and its sign have the same position in every face.
        raw = []
        for deviation in deviations:
            noise = root_h * deviation
            raw.append(max(0.0, expected + noise))
            raw.append(max(0.0, expected - noise))

        total = sum(raw)
        if not total < infinity:
            return {}
        rbar = total / scenarios
        correction = expected / rbar if rbar > 0.0 else 0.0
        values = [
            inventory_term + correction * intercept for intercept in raw
        ]
        if not all(value < infinity for value in values):
            return {}

        for a, value in enumerate(values):
            if value < baseline[a]:
                baseline[a] = value
        evaluated.append((prices, values))

    useful_faces = []
    for prices, values in evaluated:
        gaps = tuple(
            value - baseline[a] for a, value in enumerate(values)
        )
        smallest_gap = min(gaps)
        if any(prices[g] > smallest_gap for g in active):
            useful_faces.append((prices, gaps, smallest_gap))

    opportunities = {}
    for g in active:
        differences = [0.0] * scenarios
        for prices, gaps, smallest_gap in useful_faces:
            price = prices[g]
            if price <= smallest_gap:
                continue
            for a, gap in enumerate(gaps):
                difference = price - gap
                if difference > differences[a]:
                    differences[a] = difference

        # For each scenario:
        # min_f U_f - min_f(U_f-pi_fg) = max_f(pi_fg-(U_f-min_l U_l)).
        # Thus every face is reconsidered after decrementing a whole unit.
        opportunities[facilities[g]] = max(
            0.0, sum(value / scenarios for value in differences)
        )
    return opportunities


def _jie_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_improve(rows, fees, start, targets, rounds):
    current = start
    current_cost = _jie_cost(rows, fees, current)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        best_plan = current
        best_cost = current_cost

        # Single-item moves charge an opening fee and credit a closing fee
        # only when the current order's used-facility set actually changes.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - rows[a][old]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old]) == 1:
                    delta -= fees[old]
                if current_cost + delta < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _jie_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_plan, best_cost = proposal, value

        # Joint expansion into one facility can pay its box fee with savings
        # from several items, and can simultaneously close several boxes.
        for k in sorted(set(targets) | set(groups)):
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
                    full_change = sum(d for _, d in eligible) - fees[old]
                    if full_change < change:
                        chosen = indices
                        change = full_change

                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _jie_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_plan, best_cost = proposal, value

        # Close a box and redistribute its items among the remaining boxes.
        # Test fallback both excluded and included when it would be a new box.
        for closed, indices in groups.items():
            allowed = set(groups) - {closed}
            alternatives_sets = [allowed]
            if closed != 0 and 0 not in allowed:
                alternatives_sets.append(allowed | {0})

            for permitted in alternatives_sets:
                proposal = list(current)
                feasible = True
                for a in indices:
                    alternatives = [k for k in permitted if k in rows[a]]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(alternatives, key=rows[a].get)
                if feasible:
                    proposal = tuple(proposal)
                    value = _jie_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_plan, best_cost = proposal, value

        if best_plan == current:
            break
        current, current_cost = best_plan, best_cost

    return current_cost, current


def _jie_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    row_work = sum(len(row) for row in rows)
    facility_work = (
        (1 << nf) * row_work if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    exact_budget = 160000

    if facility_work <= min(exact_budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    next_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(next_mask)
                    if old is None or value < old[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= exact_budget:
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

        # With nonnegative fees, merging groups assigned to the same facility
        # never increases cost. This partition DP therefore has exactly the
        # same optimum as charging once per actually used facility.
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
    # This is only a seed; every plan is scored with one fee per used facility.
    boxed_seed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seed_scores = {}
    for plan in (fallback, independent, boxed_seed):
        seed_scores[plan] = _jie_cost(rows, fees, plan)

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        full_cost = _jie_cost(rows, fees, full)
        selective_cost = _jie_cost(rows, fees, selective)
        seed_scores[full] = full_cost
        seed_scores[selective] = selective_cost
        ranked.append((min(full_cost, selective_cost), k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((value, plan) for plan, value in seed_scores.items())
    best_cost, best_plan = scored[0]
    sweep_work = row_work + m * (4 * len(targets) + 3 * m)
    rounds = max(1, min(6, 90000 // max(1, sweep_work)))

    for _, start in scored[:3]:
        value, plan = _jie_improve(rows, fees, start, targets, rounds)
        if value < best_cost:
            best_cost, best_plan = value, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Exception handling is restricted to the untrusted artifact boundary.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    requested = set(items)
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
            and 1 <= pairs <= 64
            and isinstance(records, (tuple, list))
            and len(records) <= I
        ):
            B = pairs
            for record in records:
                if (
                    isinstance(record, (tuple, list))
                    and len(record) == 6
                    and isinstance(record[0], int)
                    and record[0] in requested
                    and record[0] not in models
                ):
                    models[record[0]] = record

    # Only deterministic artifact decoding goes into this cache. It is local
    # to this call and is reused for all facility alternatives of each item.
    # All stock-dependent envelope evaluations use the current, unmodified S.
    decode_cache = {}
    rows = []
    for item in items:
        opportunities = {}
        if h > 0 and item in models:
            if item not in decode_cache:
                decode_cache[item] = _jie_decode(models[item], K, B)
            opportunities = _jie_opportunities(
                decode_cache[item], item, S, h
            )

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j])
                    + opportunities.get(k, 0.0)
                )
        rows.append(row)

    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _jie_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}