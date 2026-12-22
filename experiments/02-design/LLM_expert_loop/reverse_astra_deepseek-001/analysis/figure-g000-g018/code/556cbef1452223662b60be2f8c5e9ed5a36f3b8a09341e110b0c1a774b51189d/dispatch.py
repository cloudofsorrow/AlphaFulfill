# DISPATCH_STRATEGY: Use artifact joint-inventory continuation-value differences
# at h=max(0,T-t-1) as the sole inventory opportunity costs. Optimize complete
# orders with actual shipping costs and one box fee per used facility, including
# fallback. Use exact small-order optimization and bounded multi-start search
# otherwise; missing or invalid records explicitly supply no continuation model.

def _jv_marginals(record, item, S, h, K, B):
    if h <= 0:
        return {}
    if not isinstance(record, (tuple, list)) or len(record) != 7:
        return None
    tag = record[0]
    if not isinstance(tag, str) or tag not in ("grid", "envelope"):
        return None
    if not isinstance(record[1], int) or record[1] != item:
        return None

    facilities = record[2]
    blob = record[6]
    if not isinstance(facilities, (tuple, list)):
        return None
    if not 1 <= len(facilities) < K:
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if not 0 < len(blob) <= 1000000:
        return None

    previous = 0
    for k in facilities:
        if not isinstance(k, int) or not previous < k < K:
            return None
        previous = k

    # These conversions are the only exception-based part of record decoding.
    # Failure identifies an unusable record, not an alternative normal policy.
    try:
        stocks = [max(0, int(S[k, item])) for k in facilities]
        if tag == "grid":
            units = (float(record[5]),)
        else:
            units = tuple(float(record[a]) for a in (3, 4, 5))
    except (TypeError, ValueError, OverflowError):
        return None

    infinity = float("inf")
    if any(not 0.0 < unit < infinity for unit in units):
        return None
    if not any(stocks):
        return {}

    G = len(facilities)
    result = {}

    if tag == "grid":
        limits, times = record[3], record[4]
        if not isinstance(limits, (tuple, list)) or len(limits) != G:
            return None
        if not isinstance(times, (tuple, list)) or not 1 <= len(times) <= 1024:
            return None
        if any(not isinstance(x, int) or x < 1 for x in limits):
            return None
        if any(not isinstance(x, int) for x in times):
            return None
        if times[0] != 0:
            return None
        if any(times[a] <= times[a - 1] for a in range(1, len(times))):
            return None

        strides = []
        size = 1
        maximum_size = len(blob) // (3 * len(times))
        for limit in limits:
            strides.append(size)
            size *= limit + 1
            if size > maximum_size:
                return None
        if len(blob) != 3 * size * len(times):
            return None

        unit = units[0]
        if not unit * 16777215.0 < infinity:
            return None

        if h >= times[-1]:
            left = right = len(times) - 1
            fraction = 0.0
        else:
            left, right = 0, len(times) - 1
            while right - left > 1:
                middle = (left + right) // 2
                if times[middle] <= h:
                    left = middle
                else:
                    right = middle
            fraction = (h - times[left]) / (times[right] - times[left])

        index = sum(
            min(limits[g], stocks[g]) * strides[g] for g in range(G)
        )
        left_offset = 3 * left * size
        right_offset = 3 * right * size

        offset = left_offset + 3 * index
        base_left = (
            blob[offset] + 256 * blob[offset + 1]
            + 65536 * blob[offset + 2]
        )
        offset = right_offset + 3 * index
        base_right = (
            blob[offset] + 256 * blob[offset + 1]
            + 65536 * blob[offset + 2]
        )

        for g, k in enumerate(facilities):
            if stocks[g] < 1:
                continue

            # Clamp s and s-e_g separately. Stock above a grid limit must
            # not acquire a marginal value merely by decrementing its clamp.
            before = min(limits[g], stocks[g])
            after = min(limits[g], max(0, stocks[g] - 1))
            reduced_index = index - (before - after) * strides[g]

            offset = left_offset + 3 * reduced_index
            reduced_left = (
                blob[offset] + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )
            offset = right_offset + 3 * reduced_index
            reduced_right = (
                blob[offset] + 256 * blob[offset + 1]
                + 65536 * blob[offset + 2]
            )

            # Difference of the two linearly interpolated VALUES.
            difference = unit * (
                (1.0 - fraction) * (base_left - reduced_left)
                + fraction * (base_right - reduced_right)
            )
            if not -infinity < difference < infinity:
                return None
            result[k] = max(0.0, difference)
        return result

    if not isinstance(B, int) or not 1 <= B <= 64:
        return None
    face_bytes = 2 * (G + 1 + B)
    if len(blob) % face_bytes:
        return None
    F = len(blob) // face_bytes
    if not 2 <= F <= 52:
        return None

    price_unit, mean_unit, noise_unit = units
    if any(not unit * 65535.0 < infinity for unit in units):
        return None

    scenarios = 2 * B
    root_h = h ** 0.5
    prices = []
    scores = []

    for f in range(F):
        start = f * face_bytes
        pi = []
        for g in range(G):
            offset = start + 2 * g
            word = blob[offset] + 256 * blob[offset + 1]
            pi.append(word * price_unit)

        offset = start + 2 * G
        mean_word = blob[offset] + 256 * blob[offset + 1]
        target_mean = h * (mean_word * mean_unit)
        stock_value = sum(pi[g] * stocks[g] for g in range(G))
        if not 0.0 <= target_mean < infinity:
            return None
        if not 0.0 <= stock_value < infinity:
            return None

        raw = []
        for a in range(B):
            offset = start + 2 * (G + 1 + a)
            word = blob[offset] + 256 * blob[offset + 1]
            deviation = root_h * ((word - 32768) * noise_unit)
            if not -infinity < deviation < infinity:
                return None

            # Preserve identical scenario indices and plus/minus signs
            # across all faces. No face-specific sorting or resampling.
            raw.append(max(0.0, target_mean + deviation))
            raw.append(max(0.0, target_mean - deviation))

        raw_mean = sum(raw) / scenarios
        if not 0.0 <= raw_mean < infinity:
            return None
        if raw_mean > 0.0:
            factor = target_mean / raw_mean
            face_scores = [stock_value + value * factor for value in raw]
        else:
            face_scores = [stock_value] * scenarios
        if any(not 0.0 <= value < infinity for value in face_scores):
            return None

        prices.append(pi)
        scores.append(face_scores)

    baseline = [
        min(scores[f][a] for f in range(F))
        for a in range(scenarios)
    ]

    for g, k in enumerate(facilities):
        if stocks[g] < 1:
            continue
        difference = 0.0
        for a in range(scenarios):
            # Every face was evaluated at the entire joint stock vector.
            # Subtracting pi[f,g] evaluates that face at s-e_g, and this
            # fresh minimum allows the active face to change.
            reduced = min(
                scores[f][a] - prices[f][g] for f in range(F)
            )
            difference += (baseline[a] - reduced) / scenarios
        if not -infinity < difference < infinity:
            return None
        result[k] = max(0.0, difference)

    return result


def _jv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jv_exact(rows, fees, facilities):
    m = len(rows)
    nf = len(facilities)
    infinity = float("inf")
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if m <= 12 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    if min(facility_work, partition_work) > 220000:
        return None

    if facility_work <= partition_work:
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

    # With nonnegative box fees, partitioning items into facility groups
    # is exact: repeated groups at one facility can always be merged.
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


def _jv_improve(rows, fees, start, targets, rounds):
    current = tuple(start)
    current_cost = _jv_cost(rows, fees, current)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        candidate = current
        candidate_cost = current_cost

        # Single-item relocations account for both opening and closing boxes.
        move = None
        move_cost = candidate_cost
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
                if value < move_cost - 1e-10:
                    move_cost = value
                    move = (a, k)
        if move is not None:
            proposal = list(current)
            proposal[move[0]] = move[1]
            proposal = tuple(proposal)
            value = _jv_cost(rows, fees, proposal)
            if value < candidate_cost:
                candidate, candidate_cost = proposal, value

        target_set = set(targets)
        local_targets = list(targets)
        local_targets.extend(k for k in groups if k not in target_set)

        # Coordinated consolidation can justify a new box even when no
        # individual item can justify opening it on its own.
        for k in local_targets[:40]:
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
                    full_change = sum(delta for _, delta in eligible) - fees[old]
                    if full_change < change:
                        chosen = indices

                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _jv_cost(rows, fees, proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        # Close a facility and redistribute its items, first among already
        # used boxes and then allowing new boxes with incremental fees.
        closures = sorted(
            groups,
            key=lambda k: (
                fees[k] + sum(rows[a][k] for a in groups[k])
            ),
            reverse=True,
        )[:24]

        for closed in closures:
            indices = groups[closed]
            for allow_new in (False, True):
                opened = set(groups)
                opened.remove(closed)
                proposal = list(current)
                feasible = True

                for a in indices:
                    best_k = None
                    best_value = float("inf")
                    for k, variable in rows[a].items():
                        if k == closed or (not allow_new and k not in opened):
                            continue
                        value = variable
                        if k not in opened:
                            value += fees[k]
                        if value < best_value:
                            best_value, best_k = value, k
                    if best_k is None:
                        feasible = False
                        break
                    proposal[a] = best_k
                    opened.add(best_k)

                if feasible:
                    proposal = tuple(proposal)
                    value = _jv_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

        if candidate == current:
            break
        current, current_cost = candidate, candidate_cost

    return current


def _jv_route(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    exact = _jv_exact(rows, fees, facilities)
    if exact is not None:
        return exact

    base = (0,) * m
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seeds = [base, independent, boxed]

    # These are only starting allocations. Candidate objectives always use
    # _jv_cost, never an itemwise approximation to the complete-order box fee.
    for ordering in (range(m), range(m - 1, -1, -1)):
        opened = set()
        plan = [0] * m
        for a in ordering:
            row = rows[a]
            k = min(
                row,
                key=lambda k: row[k] + (0.0 if k in opened else fees[k]),
            )
            plan[a] = k
            opened.add(k)
        seeds.append(tuple(plan))

    scored = [(_jv_cost(rows, fees, plan), plan) for plan in set(seeds)]
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        full_cost = _jv_cost(rows, fees, full)
        selective_cost = _jv_cost(rows, fees, selective)
        ranked.append((min(full_cost, selective_cost), k))
        scored.extend(((full_cost, full), (selective_cost, selective)))
        if len(scored) > 16:
            scored = sorted(set(scored))[:8]

    scored = sorted(set(scored))[:8]
    ranked.sort()
    targets = [k for _, k in ranked[:24]]
    if 0 not in targets:
        targets.append(0)

    best_cost, best_plan = scored[0]
    starts = scored[:3]
    entries = sum(len(row) for row in rows)
    rounds = max(
        1,
        min(6, 250000 // max(1, len(starts) * (entries + 120 * m))),
    )
    for _, start in starts:
        plan = _jv_improve(rows, fees, start, targets, rounds)
        value = _jv_cost(rows, fees, plan)
        if value < best_cost:
            best_cost, best_plan = value, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

    # Invalid wrappers and invalid records are handled explicitly. In normal
    # operation, all modeled opportunity costs come directly from the artifact.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    models = {}
    B = None
    if isinstance(data, dict):
        schema = data.get("schema")
        candidate_B = data.get("noise_pairs")
        records = data.get("items")
        valid_header = (
            isinstance(schema, str)
            and schema == "joint_continuation_v2"
            and isinstance(candidate_B, int)
            and 1 <= candidate_B <= 64
            and isinstance(records, (tuple, list))
        )
        if valid_header and len(records) <= int(inst.S.shape[1]):
            B = candidate_B
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 7:
                    continue
                item = record[1]
                if not isinstance(item, int) or item not in wanted:
                    continue
                if item in models:
                    # Duplicate records make this item's guidance ambiguous.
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
        if h > 0 and record is not None:
            decoded = _jv_marginals(record, item, S, h, K, B)
            if decoded is not None:
                opportunity = decoded

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _jv_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}