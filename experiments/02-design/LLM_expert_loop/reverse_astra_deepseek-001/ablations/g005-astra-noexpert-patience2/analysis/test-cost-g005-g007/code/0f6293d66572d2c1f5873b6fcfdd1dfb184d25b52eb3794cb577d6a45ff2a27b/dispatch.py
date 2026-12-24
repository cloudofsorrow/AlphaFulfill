# DISPATCH_STRATEGY: Use the artifact's exact shared-scenario, joint-inventory
# continuation differences as opportunity costs. Optimize the complete current
# order, charging each used facility's box fee anew. Safe dominance reductions
# and vectorized exact facility-subset optimization extend the exact-solve range;
# larger orders use bounded consolidation, closure, and facility-swap search.
# Artifact decoding is cached only within this call; live-stock values never are.

def _jie_decode(record, item, K, B):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    if not isinstance(record[0], (int, np.integer)):
        return None
    if int(record[0]) != item:
        return None

    facilities = record[1]
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 1 <= G < K:
        return None

    normalized = []
    previous = 0
    for k in facilities:
        if not isinstance(k, (int, np.integer)):
            return None
        k = int(k)
        if not previous < k < K:
            return None
        normalized.append(k)
        previous = k

    try:
        units = tuple(float(record[a]) for a in (2, 3, 4))
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(0.0 < unit < float("inf") for unit in units):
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

    price_unit, mean_unit, noise_unit = units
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
    stocks = np.asarray([float(S[k, item]) for k in facilities])
    if not np.isfinite(stocks).all() or np.any(stocks < 0.0):
        return {}

    eligible = np.flatnonzero(
        (stocks >= 1.0) & np.any(prices > 0.0, axis=0)
    )
    if eligible.size == 0:
        return {}

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        expected = float(h) * means
        shocks = float(h) ** 0.5 * deviations
        intercepts = np.concatenate(
            (
                np.maximum(0.0, expected[:, None] + shocks),
                np.maximum(0.0, expected[:, None] - shocks),
            ),
            axis=1,
        )
        raw_means = intercepts.mean(axis=1)
        factors = np.divide(
            expected,
            raw_means,
            out=np.zeros_like(expected),
            where=raw_means > 0.0,
        )
        intercepts *= factors[:, None]
        face_values = (prices @ stocks)[:, None] + intercepts

    if not np.isfinite(face_values).all():
        return {}

    baseline = face_values.min(axis=0)
    slack = face_values - baseline[None, :]
    result = {}
    chunk = max(1, min(16, 32768 // max(1, face_values.size)))

    # For every scenario:
    # min_f(value_f) - min_f(value_f - price_fg)
    # = max_f(price_fg - (value_f - min_f(value_f))).
    # Thus this evaluates the exact depletion difference over ALL faces,
    # including faces that become active only after consuming the unit.
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(eligible), chunk):
            columns = eligible[start:start + chunk]
            differences = np.max(
                prices[:, columns, None] - slack[:, None, :],
                axis=0,
            ).mean(axis=1)
            differences = np.maximum(0.0, differences)
            if not np.isfinite(differences).all():
                return {}
            for g, value in zip(columns, differences):
                result[facilities[int(g)]] = float(value)
    return result


def _jie_cost(costs, fees, plans):
    plans = np.asarray(plans, dtype=int)
    indices = np.arange(costs.shape[0])
    if plans.ndim == 1:
        return float(
            costs[indices, plans].sum()
            + fees[np.unique(plans)].sum()
        )

    values = costs[indices[:, None], plans].sum(axis=0)
    used = np.zeros((len(fees), plans.shape[1]), dtype=bool)
    used[plans, np.arange(plans.shape[1])[None, :]] = True
    return values + np.where(used, fees[:, None], 0.0).sum(axis=0)


def _jie_improve(costs, fees, start, base_targets):
    m, nf = costs.shape
    indices = np.arange(m)
    current = np.asarray(start, dtype=int).copy()
    current_cost = _jie_cost(costs, fees, current)

    for _ in range(8):
        used, counts = np.unique(current, return_counts=True)
        multiplicity = np.zeros(nf, dtype=int)
        multiplicity[used] = counts
        targets = np.unique(np.concatenate((base_targets, used)))
        nt = len(targets)
        current_variables = costs[indices, current]
        candidate = current
        candidate_cost = current_cost

        # Exact single-item moves, including opening and closing box fees.
        deltas = costs[:, targets] - current_variables[:, None]
        deltas += np.where(
            multiplicity[targets] == 0, fees[targets], 0.0
        )[None, :]
        deltas -= np.where(
            multiplicity[current] == 1, fees[current], 0.0
        )[:, None]
        deltas = np.where(
            current[:, None] == targets[None, :], 0.0, deltas
        )
        position = int(np.argmin(deltas))
        a, column = divmod(position, nt)
        if deltas[a, column] < -1e-10:
            proposal = current.copy()
            proposal[a] = targets[column]
            value = _jie_cost(costs, fees, proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        # Simultaneously test consolidation into each target facility.
        # For each old box, either transfer favorable items or transfer its
        # entire contents and recover that box fee.
        proposals = np.repeat(current[:, None], nt, axis=1)
        for old in used:
            members = np.flatnonzero(current == old)
            changes = (
                costs[members[:, None], targets[None, :]]
                - current_variables[members, None]
            )
            favorable = changes < 0.0
            partial = np.minimum(changes, 0.0).sum(axis=0)
            partial -= fees[old] * favorable.all(axis=0)
            complete = changes.sum(axis=0) - fees[old]
            take_complete = complete < np.minimum(0.0, partial) - 1e-12
            take_partial = (partial < -1e-12) & ~take_complete
            transfer = (
                (favorable & take_partial[None, :])
                | take_complete[None, :]
            )
            transfer[:, targets == old] = False
            proposals[members, :] = np.where(
                transfer, targets[None, :], current[members, None]
            )

        values = _jie_cost(costs, fees, proposals)
        column = int(np.argmin(values))
        if values[column] < candidate_cost - 1e-10:
            candidate = proposals[:, column].copy()
            candidate_cost = float(values[column])

        if candidate_cost < current_cost - 1e-10:
            current, current_cost = candidate, candidate_cost
            continue

        # At a consolidation local optimum, allow closing a box and opening
        # another while redistributing all items among the remaining boxes.
        active_costs = costs[:, used]
        first_position = np.argmin(active_costs, axis=1)
        first_plan = used[first_position]
        first_cost = active_costs[indices, first_position]

        second_matrix = active_costs.copy()
        second_matrix[indices, first_position] = float("inf")
        second_position = np.argmin(second_matrix, axis=1)
        second_plan = used[second_position]
        second_cost = second_matrix[indices, second_position]

        value = _jie_cost(costs, fees, first_plan)
        if value < candidate_cost - 1e-10:
            candidate, candidate_cost = first_plan.copy(), value

        # Bound exchange work for exceptionally large orders.
        closing_order = sorted(
            (int(k) for k in used),
            key=lambda k: (
                -float(fees[k]),
                -float(current_variables[current == k].sum()),
                k,
            ),
        )[:16]

        for closed in closing_order:
            affected = first_plan == closed
            closed_plan = np.where(affected, second_plan, first_plan)
            closed_cost = np.where(affected, second_cost, first_cost)

            if np.isfinite(closed_cost).all():
                value = _jie_cost(costs, fees, closed_plan)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = closed_plan.copy(), value

            target_costs = costs[:, targets]
            proposals = np.where(
                target_costs < closed_cost[:, None],
                targets[None, :],
                closed_plan[:, None],
            )
            feasible = np.isfinite(
                np.minimum(target_costs, closed_cost[:, None])
            ).all(axis=0)
            values = _jie_cost(costs, fees, proposals)
            values[~feasible] = float("inf")
            column = int(np.argmin(values))
            if values[column] < candidate_cost - 1e-10:
                candidate = proposals[:, column].copy()
                candidate_cost = float(values[column])

        if candidate_cost >= current_cost - 1e-10:
            break
        current, current_cost = candidate, candidate_cost

    return current_cost, tuple(int(k) for k in current)


def _jie_route(rows, fee_lookup):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fee_lookup[k]),)

    facilities = sorted({k for row in rows for k in row})
    fees = np.asarray([fee_lookup[k] for k in facilities], dtype=float)
    nf = len(facilities)
    costs = np.full((m, nf), float("inf"))
    location = {k: a for a, k in enumerate(facilities)}
    for a, row in enumerate(rows):
        for k, value in row.items():
            costs[a, location[k]] = value

    nonnegative = bool(np.all(fees >= 0.0))
    if nonnegative:
        # If even opening another box costs less than this variable cost,
        # this item/facility choice cannot be necessary in an optimum.
        individual_bound = np.min(costs + fees[None, :], axis=1)
        costs = np.where(
            costs <= individual_bound[:, None] + 1e-10,
            costs,
            float("inf"),
        )
        retained = np.flatnonzero(np.isfinite(costs).any(axis=0))
        costs = costs[:, retained]
        fees = fees[retained]
        facilities = [facilities[int(k)] for k in retained]
        nf = len(facilities)

        # A cheaper box with no larger item costs can replace a dominated
        # facility's entire shipment. All retained fees are nonnegative.
        if 10 < nf <= 48:
            ordering = sorted(
                range(nf), key=lambda k: (float(fees[k]), facilities[k])
            )
            survivors = []
            for k in ordering:
                dominated = (
                    bool(np.any(np.all(
                        costs[:, survivors] <= costs[:, k, None],
                        axis=0,
                    )))
                    if survivors else False
                )
                if not dominated:
                    survivors.append(k)
            survivors.sort()
            costs = costs[:, survivors]
            fees = fees[survivors]
            facilities = [facilities[k] for k in survivors]
            nf = len(facilities)

    indices = np.arange(m)
    if nf == 1:
        return (int(facilities[0]),) * m
    if np.all(np.isfinite(costs).sum(axis=1) == 1):
        plan = np.argmin(costs, axis=1)
        return tuple(int(facilities[int(k)]) for k in plan)

    infinity = float("inf")
    subset_work = m * (1 << nf) if nf <= 17 else infinity
    partition_work = (
        3 ** m + nf * (1 << m)
        if m <= 11 and nf * (1 << m) <= 524288
        else infinity
    )
    subset_allowed = nonnegative and subset_work <= 524288
    partition_allowed = nonnegative and partition_work < infinity

    if subset_allowed and (
        not partition_allowed
        or subset_work <= 8 * (3 ** m) + nf * (1 << m)
    ):
        # Enumerate allowed facilities, not item assignments. With
        # nonnegative fees, a global optimum has no paid-but-unused box.
        minima = np.full((m, 1), infinity)
        box_sums = np.zeros(1)
        for k in range(nf):
            minima = np.concatenate(
                (minima, np.minimum(minima, costs[:, k, None])),
                axis=1,
            )
            box_sums = np.concatenate((box_sums, box_sums + fees[k]))
        scores = minima.sum(axis=0) + box_sums
        mask = int(np.argmin(scores))
        allowed = np.asarray(
            [k for k in range(nf) if mask & (1 << k)], dtype=int
        )
        plan = allowed[np.argmin(costs[:, allowed], axis=1)]
        return tuple(int(facilities[int(k)]) for k in plan)

    if partition_allowed:
        # Exact nonempty item-group partition. Every group pays its box fee.
        # An optimum never needs two groups at the same nonnegative-fee box:
        # merging them is feasible and no more expensive.
        size = 1 << m
        sums = np.zeros((1, nf))
        for a in range(m):
            sums = np.concatenate((sums, sums + costs[a, :]), axis=0)
        sums += fees[None, :]
        group_facility = np.argmin(sums, axis=1)
        group_cost = sums[np.arange(size), group_facility].tolist()
        group_facility = group_facility.tolist()

        low_bit = [mask & -mask for mask in range(size)]
        bit_index = {1 << a: a for a in range(m)}
        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0

        for mask in range(1, size):
            root = low_bit[mask]
            remainder = mask ^ root
            subset = remainder
            best_value = infinity
            best_group = 0
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_value:
                    best_value, best_group = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best_value
            choices[mask] = best_group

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
        return tuple(int(facilities[k]) for k in plan)

    if (
        not nonnegative
        and nf <= 12
        and m * nf * (1 << nf) <= 100000
    ):
        # Unlike allowed-set enumeration, usage-mask assignment DP remains
        # exact for negative fees: a fee is earned only by an actual shipment.
        states = {0: (0.0, ())}
        for a in range(m):
            following = {}
            options = np.flatnonzero(np.isfinite(costs[a]))
            for mask, (value, plan) in states.items():
                for column in options:
                    k = int(column)
                    bit = 1 << k
                    new_mask = mask | bit
                    new_value = value + float(costs[a, k])
                    if not mask & bit:
                        new_value += float(fees[k])
                    old = following.get(new_mask)
                    if old is None or new_value < old[0]:
                        following[new_mask] = (new_value, plan + (k,))
            states = following
        plan = min(states.values(), key=lambda entry: entry[0])[1]
        return tuple(int(facilities[k]) for k in plan)

    # Bounded search for larger complete orders.
    boxed = np.argmin(costs + fees[None, :], axis=1)
    independent = np.argmin(costs, axis=1)
    base_variables = costs[indices, boxed]

    if nf <= 48:
        targets = np.arange(nf)
    else:
        full_estimate = np.where(
            np.isfinite(costs), costs, base_variables[:, None]
        ).sum(axis=0) + fees
        selective_estimate = np.minimum(
            costs, base_variables[:, None]
        ).sum(axis=0) + fees
        estimates = np.minimum(full_estimate, selective_estimate)
        targets = np.argsort(estimates, kind="stable")[:48]

    seeds = {tuple(int(k) for k in boxed),
             tuple(int(k) for k in independent)}
    for k in targets:
        full = np.where(np.isfinite(costs[:, k]), k, boxed)
        selective = np.where(costs[:, k] < base_variables, k, boxed)
        seeds.add(tuple(int(x) for x in full))
        seeds.add(tuple(int(x) for x in selective))

    scored = sorted(
        (_jie_cost(costs, fees, plan), plan) for plan in seeds
    )
    best_cost, best_plan = scored[0]
    for _, start in scored[:3]:
        value, plan = _jie_improve(costs, fees, start, targets)
        if value < best_cost - 1e-10:
            best_cost, best_plan = value, plan

    return tuple(int(facilities[k]) for k in best_plan)


def dispatch(q, j, S, rng, artifact, t, T):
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

    # Only deterministic artifact decoding enters this local cache.
    # Neither the artifact nor any state shared between calls is modified.
    decode_cache = {}
    if h > 0:
        for item, record in models.items():
            decoded = _jie_decode(record, item, K, B)
            if decoded is not None:
                decode_cache[item] = decoded

    rows = []
    candidates = {0}
    for item in items:
        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                value = (
                    float(inst.c[k, item, j])
                    + opportunities.get(k, 0.0)
                )
                if -float("inf") < value < float("inf"):
                    row[k] = value
                    candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _jie_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}