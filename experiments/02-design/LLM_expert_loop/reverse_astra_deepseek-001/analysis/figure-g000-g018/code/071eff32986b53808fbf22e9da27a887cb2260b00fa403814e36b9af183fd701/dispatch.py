# DISPATCH_STRATEGY: Decode context/default anchor rankings and turn them into
# stock- and remaining-horizon-aware virtual inventory penalties. Use bounded
# multistart order-level consolidation with exact per-order box charges, subject
# to an immediate-cost regret guard. Invalid artifacts explicitly trigger a
# live-cost-derived ranking; unlisted facilities remain eligible.

def _dispatch_decode_ranks(data, Q, J, K, q, j):
    if type(data) is not dict:
        return None

    shape = data.get("shape")
    widths = data.get("widths")
    packed = data.get("rankings")

    if (
        type(shape) is not tuple
        or len(shape) != 3
        or any(type(x) is not int for x in shape)
        or shape != (Q, J, K)
    ):
        return None

    if (
        type(widths) is not tuple
        or len(widths) != 2
        or any(type(x) is not int or x <= 0 for x in widths)
        or type(packed) is not bytes
        or not packed
        or len(packed) > 256000
    ):
        return None

    r, f = widths
    expected_r = max(1, ((Q * J).bit_length() + 7) // 8)
    expected_f = max(1, ((max(0, K - 1)).bit_length() + 7) // 8)
    if r != expected_r or f != expected_f:
        return None

    target = 1 + int(q) * J + int(j)
    default = None
    offset = 0
    size = len(packed)

    while offset < size:
        start = offset
        if offset + r + 1 > size:
            return None

        context = int.from_bytes(packed[offset:offset + r], "big")
        offset += r
        count = packed[offset]
        offset += 1

        if count > 16 or context > Q * J:
            return None
        if start == 0 and context != 0:
            return None
        if start != 0 and context == 0:
            return None

        end = offset + count * f
        if end > size:
            return None

        if context == 0 or context == target:
            ranking = [
                int.from_bytes(packed[p:p + f], "big")
                for p in range(offset, end, f)
            ]
            if (
                not ranking
                or any(k >= K for k in ranking)
                or len(set(ranking)) != len(ranking)
            ):
                return None

            if context == 0:
                default = ranking
            else:
                return ranking

        offset = end

    return default


def _dispatch_anchor_screen(row, fallback_row, box, fallback_value):
    """Cheapest raw-cost single or fallback-pair pattern using this anchor."""
    inf = float("inf")
    m = len(row)
    available = [h for h in range(m) if row[h] < inf]
    if not available:
        return inf

    best = sum(row) + box if len(available) == m else inf
    if m < 2:
        return best

    differences = [row[h] - fallback_row[h] for h in available]
    negative = [d for d in differences if d < 0.0]

    if not negative:
        change = min(differences)
    elif len(negative) == m:
        # Leave at least one item with fallback, so both charged boxes ship.
        change = sum(negative) - max(negative)
    else:
        change = sum(negative)

    return min(best, fallback_value + box + change)


def _dispatch_assignment_value(assignment, units, boxes):
    used = set()
    value = 0.0
    for h, a in enumerate(assignment):
        value += units[a][h]
        used.add(a)
    return value + sum(boxes[a] for a in used)


def _dispatch_consolidate(assignment, units, boxes, rounds):
    """Improve by moving an optimal subset of the basket to one facility."""
    assignment = list(assignment)
    n = len(units)
    inf = float("inf")
    value = _dispatch_assignment_value(assignment, units, boxes)

    for _ in range(rounds):
        groups = {}
        for h, source in enumerate(assignment):
            groups.setdefault(source, []).append(h)

        tolerance = 1e-10 * max(1.0, abs(value))
        best_change = -tolerance
        best_target = None
        best_items = None

        for target in range(n):
            moved = []
            change = 0.0
            forced_change = inf
            forced_items = None

            for source, positions in groups.items():
                if source == target:
                    continue

                feasible = []
                negatives = []
                negative_sum = 0.0
                total_change = 0.0
                smallest = inf
                smallest_item = None
                largest_negative = -inf
                largest_negative_item = None

                for h in positions:
                    if units[target][h] == inf:
                        continue
                    delta = units[target][h] - units[source][h]
                    feasible.append(h)
                    total_change += delta

                    if delta < smallest:
                        smallest = delta
                        smallest_item = h

                    if delta < 0.0:
                        negatives.append(h)
                        negative_sum += delta
                        if delta > largest_negative:
                            largest_negative = delta
                            largest_negative_item = h

                if not feasible:
                    continue

                # First consider a proper subset: the source box remains used.
                proper = negatives
                proper_change = negative_sum
                if len(negatives) == len(positions):
                    proper = [
                        h for h in negatives if h != largest_negative_item
                    ]
                    proper_change -= largest_negative

                group_change = inf
                group_items = None
                if proper:
                    group_change = proper_change
                    group_items = proper

                # Moving the entire source group removes its current-order box.
                if len(feasible) == len(positions):
                    full_change = total_change - boxes[source]
                    if full_change < group_change:
                        group_change = full_change
                        group_items = feasible

                # Needed when opening a negative-fee target is beneficial even
                # though every nonempty transfer has positive variable change.
                if len(positions) > 1 and smallest < group_change:
                    group_change = smallest
                    group_items = [smallest_item]

                if group_items is None:
                    continue

                if group_change < forced_change:
                    forced_change = group_change
                    forced_items = group_items

                if group_change < 0.0:
                    change += group_change
                    moved.extend(group_items)

            if not moved:
                if target in groups or forced_items is None:
                    continue
                moved = list(forced_items)
                change = forced_change

            # Only a newly used facility adds a box, and only for this order.
            if target not in groups:
                change += boxes[target]

            if change < best_change:
                best_change = change
                best_target = target
                best_items = moved

        if best_target is None:
            break

        for h in best_items:
            assignment[h] = best_target
        value += best_change

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    Q = len(inst.order_types)
    J = int(inst.lam.shape[1])
    K = int(inst.n_facilities)
    m = len(items)
    inf = float("inf")

    # Corruption handling is explicit; valid guidance is never silently ignored.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    ranking = _dispatch_decode_ranks(data, Q, J, K, q, j)
    learned_guidance = ranking is not None

    all_boxes = [float(inst.b[k, j]) for k in range(K)]
    all_units = []
    coverage = []

    for k in range(K):
        row = []
        count = 0
        for i in items:
            if k == 0 or float(S[k, i]) >= 1.0:
                row.append(float(inst.c[k, i, j]))
                count += 1
            else:
                row.append(inf)
        all_units.append(row)
        coverage.append(count)

    fallback_value = sum(all_units[0]) + all_boxes[0]
    anchor_values = [fallback_value]
    for k in range(1, K):
        anchor_values.append(
            _dispatch_anchor_screen(
                all_units[k], all_units[0], all_boxes[k], fallback_value
            )
        )

    economic_order = sorted(
        (k for k in range(K) if coverage[k] > 0),
        key=lambda k: (anchor_values[k], -coverage[k], k)
    )

    if ranking is None:
        # Explicit recovery policy for absent, malformed, or incompatible data.
        ranking = economic_order[:16]
        if 0 not in ranking:
            if len(ranking) == 16:
                ranking[-1] = 0
            else:
                ranking.append(0)

    rank_position = {k: p for p, k in enumerate(ranking)}

    # Rankings prioritize candidates, but never act as fixed exclusions.
    candidates = []
    seen = set()
    for k in ranking:
        if coverage[k] > 0 and k not in seen:
            candidates.append(k)
            seen.add(k)

    if K <= 40:
        for k in economic_order:
            if k not in seen:
                candidates.append(k)
                seen.add(k)
    else:
        for k in economic_order[:10]:
            if k not in seen:
                candidates.append(k)
                seen.add(k)

        # Include inexpensive live alternatives for every individual item,
        # including facilities omitted from the packed rankings.
        for h in range(m):
            first = None
            second = None
            first_value = inf
            second_value = inf
            for k in range(1, K):
                value = all_units[k][h]
                if value < first_value:
                    second, second_value = first, first_value
                    first, first_value = k, value
                elif value < second_value:
                    second, second_value = k, value
            for k in (first, second):
                if k is not None and k not in seen:
                    candidates.append(k)
                    seen.add(k)

    if 0 not in seen:
        candidates.append(0)

    local_index = {k: a for a, k in enumerate(candidates)}
    fallback = local_index[0]
    raw = [all_units[k] for k in candidates]
    boxes = [all_boxes[k] for k in candidates]
    n = len(candidates)

    remaining = max(1, int(T) - int(t))
    future = remaining - 1
    time_weight = future / (future + 3.0)
    horizon = max(1, int(T))
    horizon_fraction = min(1.0, remaining / float(horizon))
    rank_denominator = float(max(8, len(ranking) - 1))

    # These are decision regularizers, not simulator charges. The actual
    # shipping objective below always charges full boxes once per used facility.
    guided = [row[:] for row in raw]
    if learned_guidance and future > 0:
        fallback_box_scale = max(0.0, all_boxes[0]) / m
        for a, k in enumerate(candidates):
            if k == 0:
                continue

            position = rank_position.get(k, len(ranking) + 2)
            ordinal = min(
                1.15, (position / rank_denominator) ** 0.75
            )

            for h, i in enumerate(items):
                if raw[a][h] == inf:
                    continue

                initial = float(inst.S[k, i])
                live = float(S[k, i])
                if initial < inf and live < inf:
                    pace = min(
                        2.5,
                        max(0.0, initial) * horizon_fraction / max(1.0, live)
                    )
                else:
                    pace = 0.0

                ahead_of_schedule = max(0.0, pace - 1.0) / max(1.0, pace)
                replacement_gap = max(
                    0.0,
                    all_units[0][h] + fallback_box_scale - raw[a][h]
                )
                coefficient = min(
                    1.35,
                    0.60 * ordinal * pace + 0.25 * ahead_of_schedule
                )
                guided[a][h] += (
                    time_weight * replacement_gap * coefficient
                )

    work = max(1, n * m)
    rounds = max(2, min(7, 20000 // work))
    anchor_starts = max(
        1, min(4, 50000 // max(1, work * rounds))
    )

    raw_greedy = [
        min(range(n), key=lambda a: raw[a][h])
        for h in range(m)
    ]
    all_fallback = [fallback] * m

    raw_results = [
        _dispatch_consolidate(raw_greedy, raw, boxes, rounds),
        _dispatch_consolidate(all_fallback, raw, boxes, rounds),
    ]
    raw_best = min(
        raw_results,
        key=lambda assignment: _dispatch_assignment_value(
            assignment, raw, boxes
        )
    )

    guided_greedy = [
        min(range(n), key=lambda a: guided[a][h])
        for h in range(m)
    ]
    seeds = [guided_greedy, raw_best, all_fallback]

    starts_added = 0
    for k in ranking:
        if k not in local_index:
            continue
        a = local_index[k]
        seeds.append([
            a if guided[a][h] < inf else guided_greedy[h]
            for h in range(m)
        ])
        starts_added += 1
        if starts_added >= anchor_starts:
            break

    results = list(raw_results)
    distinct_seeds = set()
    for seed in seeds:
        signature = tuple(seed)
        if signature in distinct_seeds:
            continue
        distinct_seeds.add(signature)
        results.append(
            _dispatch_consolidate(seed, guided, boxes, rounds)
        )

    evaluated = []
    minimum_raw = inf
    for assignment in results:
        actual = _dispatch_assignment_value(assignment, raw, boxes)
        regularized = _dispatch_assignment_value(
            assignment, guided, boxes
        )
        evaluated.append((actual, regularized, assignment))
        if actual < minimum_raw:
            minimum_raw = actual

    # Limit damage from stale or randomized, but structurally valid, rankings.
    # At the final period this reduces to the best immediate-cost candidate.
    regret_budget = (
        0.35 * time_weight * max(0.0, fallback_value - minimum_raw)
        if learned_guidance else 0.0
    )
    tolerance = 1e-9 * max(1.0, abs(minimum_raw))
    admissible = [
        entry for entry in evaluated
        if entry[0] <= minimum_raw + regret_budget + tolerance
    ]
    chosen = min(admissible, key=lambda entry: (entry[1], entry[0]))[2]

    return {
        i: int(candidates[chosen[h]])
        for h, i in enumerate(items)
    }