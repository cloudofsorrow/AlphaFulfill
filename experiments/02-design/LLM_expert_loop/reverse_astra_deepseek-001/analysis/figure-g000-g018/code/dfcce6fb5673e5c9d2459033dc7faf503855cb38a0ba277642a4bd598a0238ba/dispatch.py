# DISPATCH_STRATEGY: Use the artifact's joint-inventory envelopes to compute
# exact, shared-scenario one-unit continuation differences at the live stock.
# Minimize current shipping costs plus those differences and per-order box fees.
# Dominance reduction and vectorized subset enumeration extend exact routing;
# larger orders use bounded add/drop/swap/two-opening order-level search.
# Artifact decoding is call-local; no inventory or state survives an order.

def _jie_decode(record, item, K, B):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    if record[0] != item:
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
    if not all(0.0 < u < float("inf") for u in units):
        return None

    blob = record[5]
    width = G + 1 + B
    if not isinstance(blob, bytes) or len(blob) % (2 * width):
        return None
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64:
        return None

    with np.errstate(over="ignore", invalid="ignore"):
        words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
        prices = words[:, :G].astype(float) * units[0]
        means = words[:, G].astype(float) * units[1]
        deviations = (
            words[:, G + 1:].astype(float) - 32768.0
        ) * units[2]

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

    # Algebraically:
    # min_f L[f,m] - min_f (L[f,m] - pi[f,g])
    # = max_f (pi[f,g] - (L[f,m] - min_f L[f,m])).
    # This re-minimizes over every face after depletion, including crossings.
    gaps = face_values - face_values.min(axis=0)[None, :]
    chunk_size = max(1, min(16, 32768 // max(1, gaps.size)))
    result = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(eligible), chunk_size):
            columns = eligible[start:start + chunk_size]
            scenario_differences = np.max(
                prices[:, columns, None] - gaps[:, None, :],
                axis=0,
            )
            differences = np.maximum(
                0.0, scenario_differences.mean(axis=1)
            )
            if not np.isfinite(differences).all():
                return {}
            for g, value in zip(columns, differences):
                result[facilities[int(g)]] = float(value)
    return result


def _jie_scores(costs, fees, plans):
    # Each column is a complete assignment for THIS order. Sorting its
    # facility indices allows charging each used facility exactly once.
    item_index = np.arange(costs.shape[0])[:, None]
    values = costs[item_index, plans].sum(axis=0)
    ordered = np.sort(plans, axis=0)
    values += fees[ordered[0]]
    if plans.shape[0] > 1:
        values += np.where(
            ordered[1:] != ordered[:-1],
            fees[ordered[1:]],
            0.0,
        ).sum(axis=0)
    return values


def _jie_improve(costs, fees, start, ranked_targets):
    m, nf = costs.shape
    item_index = np.arange(m)
    facility_index = np.arange(nf)
    current = np.asarray(start, dtype=int).copy()
    current_cost = float(
        _jie_scores(costs, fees, current[:, None])[0]
    )

    effort = m * (min(m, nf, 24) + 1) * min(nf, 32)
    rounds = max(1, min(6, 120000 // max(1, effort)))

    for _ in range(rounds):
        opened = np.unique(current)
        open_set = set(int(k) for k in opened)
        current_values = costs[item_index, current]
        counts = np.bincount(current, minlength=nf)

        # Evaluate every possible single opening, assigning all beneficial
        # items to it simultaneously rather than moving items independently.
        additions = np.where(
            costs < current_values[:, None],
            facility_index[None, :],
            current[:, None],
        )
        addition_scores = _jie_scores(costs, fees, additions)

        targets = []
        target_set = set()
        for k in np.argsort(addition_scores, kind="stable"):
            k = int(k)
            if k not in open_set:
                targets.append(k)
                target_set.add(k)
                if len(targets) >= 16:
                    break
        for k in ranked_targets[:16]:
            k = int(k)
            if k not in open_set and k not in target_set:
                targets.append(k)
                target_set.add(k)
        targets = np.asarray(targets, dtype=int)

        open_costs = costs[:, opened]
        first_positions = np.argmin(open_costs, axis=1)
        first = opened[first_positions]
        first_values = open_costs[item_index, first_positions]

        candidates = [
            current[:, None],
            additions,
            first[:, None],
        ]

        # Exact best one-item move, including both opening and closing fees.
        # This also handles negative fees without assuming monotonicity.
        deltas = (
            costs - current_values[:, None]
            + np.where(counts == 0, fees, 0.0)[None, :]
            - np.where(
                counts[current] == 1, fees[current], 0.0
            )[:, None]
        )
        deltas[item_index, current] = float("inf")
        move = int(np.argmin(deltas))
        a, k = divmod(move, nf)
        if float(deltas[a, k]) < -1e-10:
            proposal = current.copy()
            proposal[a] = k
            candidates.append(proposal[:, None])

        # Reassign all remaining items optimally among the retained facilities
        # while dropping one box, optionally opening a replacement box.
        if len(opened) > 1:
            second_costs = open_costs.copy()
            second_costs[item_index, first_positions] = float("inf")
            second_positions = np.argmin(second_costs, axis=1)
            second = opened[second_positions]
            second_values = second_costs[item_index, second_positions]
        else:
            second = first.copy()
            second_values = np.full(m, float("inf"))

        closure_order = opened
        if len(opened) > 24:
            closure_order = opened[
                np.argsort(-fees[opened], kind="stable")[:24]
            ]

        for closed in closure_order:
            removed = first == closed
            base = np.where(removed, second, first)
            base_values = np.where(
                removed, second_values, first_values
            )
            if np.isfinite(base_values).all():
                candidates.append(base[:, None])

            if targets.size:
                replacement_costs = costs[:, targets]
                feasible = np.isfinite(
                    np.minimum(replacement_costs, base_values[:, None])
                ).all(axis=0)
                if np.any(feasible):
                    replacements = targets[feasible]
                    proposals = np.where(
                        costs[:, replacements] < base_values[:, None],
                        replacements[None, :],
                        base[:, None],
                    )
                    candidates.append(proposals)

        # Two openings can jointly close expensive boxes even when neither
        # opening improves the incumbent by itself.
        pair_targets = targets[:10]
        if len(pair_targets) > 1:
            left = []
            right = []
            for x in range(len(pair_targets)):
                for y in range(x + 1, len(pair_targets)):
                    left.append(int(pair_targets[x]))
                    right.append(int(pair_targets[y]))
            left = np.asarray(left, dtype=int)
            right = np.asarray(right, dtype=int)
            left_costs = costs[:, left]
            right_costs = costs[:, right]
            pair_facilities = np.where(
                left_costs <= right_costs,
                left[None, :],
                right[None, :],
            )
            pair_values = np.minimum(left_costs, right_costs)
            candidates.append(np.where(
                pair_values < current_values[:, None],
                pair_facilities,
                current[:, None],
            ))

        proposals = np.concatenate(candidates, axis=1)
        scores = _jie_scores(costs, fees, proposals)
        best = int(np.argmin(scores))
        value = float(scores[best])
        if value >= current_cost - 1e-10:
            break
        current = proposals[:, best].copy()
        current_cost = value

    return current_cost, current


def _jie_route(costs, fees):
    m, K = costs.shape
    facilities = np.flatnonzero(np.isfinite(costs).any(axis=0))
    costs = costs[:, facilities].copy()
    fees = fees[facilities].copy()
    nf = len(facilities)

    if m == 1:
        k = int(np.argmin(costs[0] + fees))
        return (int(facilities[k]),)

    nonnegative_fees = bool(np.all(fees >= 0.0))

    # With nonnegative fees, a facility dominated in every item cost and
    # its box fee can be removed without changing the minimum objective.
    if nonnegative_fees and m * nf * nf <= 300000:
        keep = np.ones(nf, dtype=bool)
        indices = np.arange(nf)
        for old in range(nf):
            if not keep[old]:
                continue
            no_worse = np.all(
                costs <= costs[:, old, None], axis=0
            )
            strict_or_preferred = (
                (fees < fees[old])
                | np.any(costs < costs[:, old, None], axis=0)
                | (indices < old)
            )
            dominators = (
                keep
                & no_worse
                & (fees <= fees[old])
                & strict_or_preferred
            )
            dominators[old] = False
            if np.any(dominators):
                keep[old] = False

        facilities = facilities[keep]
        costs = costs[:, keep]
        fees = fees[keep]
        nf = len(facilities)

    if nf == 1:
        return (int(facilities[0]),) * m

    infinity = float("inf")
    partition_work = (
        3 ** m + nf * (1 << m) / 8.0
        if nonnegative_fees and m <= 11 else infinity
    )
    subset_work = (
        m * (1 << nf)
        if nonnegative_fees and nf <= 18 else infinity
    )

    if (
        subset_work <= 650000
        and subset_work <= 8.0 * partition_work
    ):
        # Exact enumeration of allowed facility sets. Nonnegative fees make
        # paying for an unused allowed facility harmless to optimality:
        # deleting it never increases cost, and its smaller set is enumerated.
        size = 1 << nf
        minima = np.full((m, size), infinity, dtype=float)
        box_sums = np.zeros(size, dtype=float)
        for k in range(nf):
            span = 1 << k
            np.minimum(
                minima[:, :span],
                costs[:, k, None],
                out=minima[:, span:2 * span],
            )
            box_sums[span:2 * span] = box_sums[:span] + fees[k]

        objectives = minima.sum(axis=0) + box_sums
        mask = int(np.argmin(objectives))
        selected = np.asarray(
            [k for k in range(nf) if mask & (1 << k)], dtype=int
        )
        plan = selected[np.argmin(costs[:, selected], axis=1)]
        return tuple(int(facilities[k]) for k in plan)

    if partition_work <= 220000:
        # Exact item-partition DP. Each nonempty group pays its own box;
        # with nonnegative fees an optimum can merge repeated facilities.
        size = 1 << m
        group_cost = np.full(size, infinity, dtype=float)
        group_facility = np.zeros(size, dtype=int)

        for k in range(nf):
            sums = np.empty(size, dtype=float)
            sums[0] = 0.0
            for a in range(m):
                span = 1 << a
                sums[span:2 * span] = sums[:span] + costs[a, k]
            sums += fees[k]
            better = sums < group_cost
            group_cost[better] = sums[better]
            group_facility[better] = k

        group_cost = group_cost.tolist()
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
                    best_value = value
                    best_group = group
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
                plan[bit_index[bit]] = int(facilities[k])
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    if (
        not nonnegative_fees
        and nf <= 12
        and (1 << nf) * int(np.isfinite(costs).sum()) <= 150000
    ):
        # Usage-mask DP remains exact even for negative box fees.
        states = {0: (0.0, ())}
        for a in range(m):
            choices = [
                (k, float(costs[a, k]))
                for k in range(nf) if np.isfinite(costs[a, k])
            ]
            following = {}
            for mask, (value, plan) in states.items():
                for k, variable in choices:
                    bit = 1 << k
                    new_mask = mask | bit
                    score = value + variable
                    if not mask & bit:
                        score += float(fees[k])
                    old = following.get(new_mask)
                    if old is None or score < old[0]:
                        following[new_mask] = (score, plan + (k,))
            states = following
        plan = min(states.values(), key=lambda entry: entry[0])[1]
        return tuple(int(facilities[k]) for k in plan)

    # Every order has a feasible universal facility: fallback, or a retained
    # facility that dominated it. Use it to construct feasible diverse seeds.
    anchor = int(np.argmin(costs.sum(axis=0) + fees))
    base = np.full(m, anchor, dtype=int)
    independent = np.argmin(costs, axis=1)
    boxed = np.argmin(costs + fees[None, :], axis=1)
    facility_index = np.arange(nf)[None, :]
    full = np.where(np.isfinite(costs), facility_index, base[:, None])
    selective = np.where(
        costs < costs[:, anchor, None],
        facility_index,
        base[:, None],
    )
    seeds = np.column_stack((base, independent, boxed, full, selective))
    scores = _jie_scores(costs, fees, seeds)
    ranked_targets = np.argsort(
        np.minimum(
            scores[3:3 + nf],
            scores[3 + nf:3 + 2 * nf],
        ),
        kind="stable",
    )

    ordered = np.argsort(scores, kind="stable")
    best_index = int(ordered[0])
    best_cost = float(scores[best_index])
    best_plan = seeds[:, best_index].copy()
    seen = set()
    starts = 0
    for index in ordered:
        start = seeds[:, int(index)]
        key = tuple(int(k) for k in start)
        if key in seen:
            continue
        seen.add(key)
        value, plan = _jie_improve(
            costs, fees, start, ranked_targets
        )
        if value < best_cost - 1e-10:
            best_cost, best_plan = value, plan
        starts += 1
        if starts >= 3:
            break

    return tuple(int(facilities[k]) for k in best_plan)


def dispatch(q, j, S, rng, artifact, t, T):
    # Invalid or absent artifact records have zero modeled continuation.
    # Valid records always supply the prescribed, unscaled opportunity costs.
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

    # Only deterministic decoding is cached, and only within this call.
    # Inventory-dependent values are always evaluated from the current S.
    decode_cache = {}
    if h > 0:
        for item, record in models.items():
            decoded = _jie_decode(record, item, K, B)
            if decoded is not None:
                decode_cache[item] = decoded

    costs = np.full((len(items), K), float("inf"), dtype=float)
    for a, item in enumerate(items):
        costs[a, 0] = float(inst.c[0, item, j])
        available = np.flatnonzero(
            np.asarray(S[1:, item]) >= 1.0
        ) + 1
        costs[a, available] = np.asarray(
            inst.c[available, item, j], dtype=float
        )
        opportunities = _jie_opportunities(
            decode_cache.get(item), item, S, h
        )
        with np.errstate(over="ignore", invalid="ignore"):
            for k, opportunity in opportunities.items():
                if float(S[k, item]) >= 1.0:
                    costs[a, k] += opportunity

    fees = np.asarray(inst.b[:, j], dtype=float)
    plan = _jie_route(costs, fees)
    return {item: int(k) for item, k in zip(items, plan)}