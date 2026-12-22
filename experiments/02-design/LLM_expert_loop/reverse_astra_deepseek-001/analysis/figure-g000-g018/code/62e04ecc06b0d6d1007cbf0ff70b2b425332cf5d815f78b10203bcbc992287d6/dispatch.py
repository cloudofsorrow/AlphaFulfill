# DISPATCH_STRATEGY: Use the artifact's shared-scenario joint-inventory envelopes
# to compute exact one-unit continuation differences, then optimize the complete
# current order's shipping costs plus those differences and per-order box fees.
# Use exact bounded dynamic programs when small, otherwise bounded local search.

def _jie_decode(record, item, K, B):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    if record[0] != item:
        return None

    facilities = record[1]
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if G < 1 or G >= K:
        return None

    previous = 0
    normalized = []
    for k in facilities:
        if not isinstance(k, (int, np.integer)):
            return None
        k = int(k)
        if not previous < k < K:
            return None
        normalized.append(k)
        previous = k

    try:
        price_unit = float(record[2])
        mean_unit = float(record[3])
        noise_unit = float(record[4])
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(
        0.0 < unit < float("inf")
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return None

    blob = record[5]
    if not isinstance(blob, bytes):
        return None
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return None
    F = len(blob) // stride
    if not 2 <= F <= 64:
        return None

    with np.errstate(over="ignore", invalid="ignore"):
        words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        deviations = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * noise_unit

    if not (
        np.isfinite(prices).all()
        and np.isfinite(means).all()
        and np.isfinite(deviations).all()
    ):
        return None
    return tuple(normalized), prices, means, deviations


def _jie_opportunities(model, item, S, h):
    if model is None or h <= 0:
        return {}

    facilities, prices, means, deviations = model
    stocks = np.asarray(
        [float(S[k, item]) for k in facilities], dtype=float
    )
    if not np.isfinite(stocks).all() or np.any(stocks < 0.0):
        return {}

    eligible = np.flatnonzero(stocks >= 1.0)
    if eligible.size == 0:
        return {}

    # All quantities below depend on this call's horizon and live inventory.
    # Columns represent the same antithetic scenario across every face.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        expected = float(h) * means
        shock = float(h) ** 0.5 * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, expected[:, None] + shock),
                np.maximum(0.0, expected[:, None] - shock),
            ),
            axis=1,
        )
        raw_mean = intercepts.mean(axis=1)
        factors = np.divide(
            expected,
            raw_mean,
            out=np.zeros_like(expected),
            where=raw_mean > 0.0,
        )
        intercepts *= factors[:, None]
        face_values = (prices @ stocks)[:, None] + intercepts

    if not np.isfinite(face_values).all():
        return {}

    baseline = face_values.min(axis=0)
    result = {}
    # Chunk depletion evaluations to keep temporary memory bounded.
    chunk_size = max(
        1, min(16, 32768 // max(1, face_values.size))
    )
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(eligible), chunk_size):
            columns = eligible[start:start + chunk_size]
            # Re-minimize over ALL faces after each possible depletion.
            depleted = np.min(
                face_values[:, None, :] - prices[:, columns, None],
                axis=0,
            )
            differences = np.maximum(
                0.0, (baseline[None, :] - depleted).mean(axis=1)
            )
            if not np.isfinite(differences).all():
                return {}
            for g, difference in zip(columns, differences):
                result[facilities[int(g)]] = float(difference)
    return result


def _jie_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jie_improve(rows, fees, start, targets):
    current = tuple(start)
    current_cost = _jie_cost(rows, fees, current)

    for _ in range(4):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        candidate = current
        candidate_cost = current_cost

        # Individual reassignment includes opening and closing box fees.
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
                    value = _jie_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

        # Consolidation moves can pay one new box fee while removing several.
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
            value = _jie_cost(rows, fees, proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        # Close a currently used facility and redistribute its items.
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
                value = _jie_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

        if candidate == current:
            break
        current, current_cost = candidate, candidate_cost

    return current_cost, current


def _jie_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (
            min(rows[0], key=lambda k: rows[0][k] + fees[k]),
        )

    facilities = sorted(fees)
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    work_limit = 80000

    if facility_work <= min(work_limit, partition_work):
        # A mask records facilities used by THIS order, not previous orders.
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

    if partition_work <= work_limit:
        # Every group is a nonempty subset of this order shipped together.
        # Nonnegative fees make this partition formulation exact.
        size = 1 << m
        low_bit = [mask & -mask for mask in range(size)]
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = 0
            for a, row in enumerate(rows):
                if k in row:
                    available |= 1 << a
            unavailable = (size - 1) ^ available
            sums = [0.0] * size
            for mask in range(1, size):
                if mask & unavailable:
                    continue
                bit = low_bit[mask]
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
            root = low_bit[mask]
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
                bit = low_bit[remaining]
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger problems use several order-level seeds and bounded improvement.
    base = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    candidates = {
        plan: _jie_cost(rows, fees, plan)
        for plan in (base, independent, boxed)
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_cost = _jie_cost(rows, fees, full)
        selective_cost = _jie_cost(rows, fees, selective)
        candidates[full] = full_cost
        candidates[selective] = selective_cost
        ranked.append((min(full_cost, selective_cost), k))

    ranked.sort()
    targets = tuple(dict.fromkeys(
        [0] + [k for _, k in ranked[:24]]
    ))
    scored = sorted(
        (cost, plan) for plan, cost in candidates.items()
    )
    best_cost, best_plan = scored[0]
    for _, start in scored[:2]:
        cost, plan = _jie_improve(rows, fees, start, targets)
        if cost < best_cost:
            best_cost, best_plan = cost, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed/absent artifact data receives zero modeled continuation.
    # A valid artifact is used without any additional scarcity multiplier.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    needed = set(items)
    models = {}
    B = 0

    if isinstance(data, dict):
        schema = data.get("schema")
        pairs = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "joint_inventory_envelopes_v1"
            and isinstance(pairs, (int, np.integer))
            and 1 <= int(pairs) <= 256
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            B = int(pairs)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                item = record[0]
                if not isinstance(item, (int, np.integer)):
                    continue
                item = int(item)
                if item in needed and item not in models:
                    models[item] = record

    # Call-local deterministic decoding cache: never written into the artifact,
    # never retained across orders, and never contains live-stock evaluations.
    decode_cache = {}
    if h > 0:
        for item, record in models.items():
            decoded = _jie_decode(record, item, K, B)
            if decoded is not None:
                decode_cache[item] = decoded

    rows = []
    used_candidates = {0}
    for item in items:
        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = (
                    float(inst.c[k, item, j])
                    + opportunities.get(k, 0.0)
                )
                used_candidates.add(k)
        rows.append(row)

    fees = {
        k: float(inst.b[k, j]) for k in used_candidates
    }
    plan = _jie_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}