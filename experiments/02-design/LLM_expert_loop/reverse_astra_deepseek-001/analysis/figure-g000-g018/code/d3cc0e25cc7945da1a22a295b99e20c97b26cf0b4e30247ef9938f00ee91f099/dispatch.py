# DISPATCH_STRATEGY: Use the artifact's shared-scenario joint-inventory envelopes
# exactly as specified to price whole-unit inventory decrements at h=T-t-1.
# Optimize c plus those continuation costs and one actual box fee per used
# facility. Safe dominance pruning and order decomposition enlarge the range of
# exact subset/partition optimization; larger orders receive consolidation,
# open/close exchanges, and bounded primal-dual branch-and-bound. No additional
# scarcity multiplier is applied. Invalid artifact records explicitly contribute
# zero continuation cost. All calculations and search state are call-local.

def _je_opportunities(record, K, B, item, S, h):
    if h <= 0 or not isinstance(record, (tuple, list)) or len(record) != 6:
        return {}
    facilities = record[1]
    if not isinstance(facilities, (tuple, list)):
        return {}
    G = len(facilities)
    if not 1 <= G < K:
        return {}

    previous = 0
    for k in facilities:
        if (
            not isinstance(k, int)
            or isinstance(k, bool)
            or not previous < k < K
        ):
            return {}
        previous = k

    try:
        units = tuple(float(record[a]) for a in (2, 3, 4))
    except (TypeError, ValueError, OverflowError):
        return {}

    infinity = float("inf")
    if not all(0.0 < u < infinity / 65536.0 for u in units):
        return {}
    price_unit, mean_unit, noise_unit = units

    blob = record[5]
    if not isinstance(blob, (bytes, bytearray)):
        return {}
    width = G + 1 + B
    stride = 2 * width
    if len(blob) % stride:
        return {}
    F = len(blob) // stride
    if not 2 <= F <= 52:
        return {}

    stocks = tuple(float(S[k, item]) for k in facilities)
    if not all(0.0 <= s < infinity for s in stocks):
        return {}
    active = [g for g, s in enumerate(stocks) if s >= 1.0]
    if not active:
        return {}

    words = [
        blob[o] + 256 * blob[o + 1]
        for o in range(0, len(blob), 2)
    ]
    root_h = h ** 0.5
    scenarios = 2 * B
    baseline = [infinity] * scenarios
    evaluated = []

    for f in range(F):
        offset = f * width
        prices = tuple(
            words[offset + g] * price_unit for g in range(G)
        )
        expected = h * (words[offset + G] * mean_unit)
        inventory_term = sum(
            prices[g] * stocks[g] for g in range(G)
        )
        if not expected < infinity or not inventory_term < infinity:
            return {}

        # Preserve the same (scenario index, sign) ordering across every face.
        raw = []
        for a in range(B):
            deviation = (
                words[offset + G + 1 + a] - 32768
            ) * noise_unit
            noise = root_h * deviation
            raw.append(max(0.0, expected + noise))
            raw.append(max(0.0, expected - noise))

        if not all(x < infinity for x in raw):
            return {}
        rbar = sum(x / scenarios for x in raw)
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

    faces = []
    for prices, values in evaluated:
        gaps = tuple(
            value - baseline[a] for a, value in enumerate(values)
        )
        smallest = min(gaps)
        if any(prices[g] > smallest for g in active):
            faces.append((prices, gaps, smallest))

    result = {}
    for g in active:
        differences = [0.0] * scenarios
        for prices, gaps, smallest in faces:
            price = prices[g]
            if price <= smallest:
                continue
            for a, gap in enumerate(gaps):
                difference = price - gap
                if difference > differences[a]:
                    differences[a] = difference

        # This identity re-minimizes over all faces after the entire decrement:
        # min(U) - min(U - pi_g) = max_f(pi_fg - (U_f - min(U))).
        result[facilities[g]] = max(
            0.0, sum(value / scenarios for value in differences)
        )
    return result


def _je_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _je_polish(rows, fees, start, targets, rounds):
    current = tuple(start)
    current_cost = _je_cost(rows, fees, current)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        best_plan, best_cost = current, current_cost

        # Exact changes to the current order's used-facility set.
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
                    value = _je_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_cost, best_plan = value, proposal

        # Move several items jointly, including moves that close whole boxes.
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
                    full_change = (
                        sum(delta for _, delta in eligible) - fees[old]
                    )
                    if full_change < change:
                        chosen = indices
                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _je_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_cost, best_plan = value, proposal

        # Reassign the complete order after adding, dropping, or swapping a
        # facility. This can coordinate opening one box with closing another.
        open_choices = [
            sorted(
                (variable, k)
                for k, variable in row.items() if k in groups
            )[:2]
            for row in rows
        ]
        for closed in [None] + sorted(groups):
            baseline = []
            for choices in open_choices:
                if choices[0][1] != closed:
                    baseline.append(choices[0])
                elif len(choices) > 1:
                    baseline.append(choices[1])
                else:
                    baseline.append((float("inf"), None))

            for target in [None] + list(targets):
                if target is not None and target == closed:
                    continue
                proposal = []
                feasible = True
                for a, row in enumerate(rows):
                    value, k = baseline[a]
                    if target is not None and target in row:
                        if row[target] <= value:
                            value, k = row[target], target
                    if k is None:
                        feasible = False
                        break
                    proposal.append(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _je_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_cost, best_plan = value, proposal

        if best_plan == current:
            break
        current, current_cost = best_plan, best_cost

    return current_cost, current


def _je_search(rows, fees, incumbent, work_limit):
    # Nonnegative-fee facility-location branch-and-bound. Opened boxes are
    # paid within this order only. Dual bounds never alter routing costs.
    facilities = sorted({k for row in rows for k in row})
    index = {k: a for a, k in enumerate(facilities)}
    n = len(facilities)
    m = len(rows)
    box = [fees[k] for k in facilities]
    bits = [1 << k for k in range(n)]
    options = [
        sorted((variable, index[k]) for k, variable in row.items())
        for row in rows
    ]
    row_masks = [
        sum(bits[k] for _, k in row) for row in options
    ]
    edge_count = sum(len(row) for row in options)

    best_plan = tuple(incumbent)
    best_cost = _je_cost(rows, fees, best_plan)
    free = sum(bits[k] for k in range(n) if box[k] == 0.0)
    stack = [((1 << n) - 1, free, 0.0)]
    work = 0

    while stack and work < work_limit:
        allowed, opened, fixed_cost = stack.pop()
        work += edge_count + m + n

        forced = opened
        feasible = True
        for mask in row_masks:
            available = mask & allowed
            if not available:
                feasible = False
                break
            if available & (available - 1) == 0:
                forced |= available
        if not feasible:
            continue

        newly_opened = forced & ~opened
        if newly_opened:
            fixed_cost += sum(
                box[k] for k in range(n) if newly_opened & bits[k]
            )
            opened = forced

        available_rows = [
            [(value, k) for value, k in row if allowed & bits[k]]
            for row in options
        ]
        independent_bound = fixed_cost + sum(
            row[0][0] for row in available_rows
        )
        tolerance = 1e-10 * (1.0 + abs(best_cost))
        if independent_bound >= best_cost - tolerance:
            continue

        if allowed == opened:
            proposal = tuple(
                facilities[row[0][1]] for row in available_rows
            )
            value = _je_cost(rows, fees, proposal)
            if value < best_cost:
                best_cost, best_plan = value, proposal
            continue

        ordering = sorted(
            range(m),
            key=lambda a: (
                len(available_rows[a]),
                -(
                    available_rows[a][1][0] - available_rows[a][0][0]
                    if len(available_rows[a]) > 1 else 0.0
                ),
            ),
        )

        # Feasible UFL dual: sum_i max(0, alpha_i-c_ik) <= b_k.
        # Opened facilities have residual fee zero and hence cap alpha.
        lower_bound = float("-inf")
        best_slacks = None
        for order in (ordering, reversed(ordering)):
            slacks = [
                0.0 if opened & bits[k] else box[k] for k in range(n)
            ]
            bound = fixed_cost
            for a in order:
                row = available_rows[a]
                alpha = min(value + slacks[k] for value, k in row)
                bound += alpha
                for value, k in row:
                    if alpha > value:
                        slacks[k] = max(
                            0.0, slacks[k] - (alpha - value)
                        )
            work += 2 * edge_count + n
            if bound > lower_bound:
                lower_bound, best_slacks = bound, slacks
            if lower_bound >= best_cost - tolerance:
                break

        if lower_bound >= best_cost - tolerance:
            continue

        # A facility's unused dual fee is a valid reduced-cost bound on
        # any solution that opens it. Remove only provably unhelpful choices.
        gap = best_cost - lower_bound
        reduced = allowed
        for k in range(n):
            if (
                allowed & bits[k]
                and not opened & bits[k]
                and best_slacks[k] > gap + tolerance
            ):
                reduced &= ~bits[k]
        if reduced != allowed:
            stack.append((reduced, opened, fixed_cost))
            continue

        # Tight dual facilities provide a coordinated primal candidate.
        tight = opened
        for k in range(n):
            if allowed & bits[k] and best_slacks[k] <= tolerance:
                tight |= bits[k]

        proposed_indices = []
        for row in available_rows:
            chosen = None
            for _, k in row:
                if tight & bits[k]:
                    chosen = k
                    break
            if chosen is None:
                chosen = min(
                    row, key=lambda entry: (
                        entry[0] + best_slacks[entry[1]]
                    )
                )[1]
            proposed_indices.append(chosen)

        proposal = tuple(facilities[k] for k in proposed_indices)
        value = _je_cost(rows, fees, proposal)
        if value < best_cost:
            best_cost, best_plan = value, proposal
        tolerance = 1e-10 * (1.0 + abs(best_cost))
        if lower_bound >= best_cost - tolerance:
            continue

        counts = [0] * n
        for k in proposed_indices:
            counts[k] += 1
        undecided = [
            k for k in range(n)
            if allowed & bits[k] and not opened & bits[k]
        ]
        if not undecided:
            continue

        branch = max(
            undecided,
            key=lambda k: (
                counts[k] > 0,
                counts[k] * (1.0 + box[k]),
                box[k] - best_slacks[k],
                -k,
            ),
        )
        bit = bits[branch]
        include = (
            allowed, opened | bit, fixed_cost + box[branch]
        )
        exclude = (allowed & ~bit, opened, fixed_cost)
        if counts[branch]:
            stack.append(exclude)
            stack.append(include)
        else:
            stack.append(include)
            stack.append(exclude)

    return best_plan


def _je_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    nonnegative = all(fees[k] >= 0.0 for row in rows for k in row)

    if nonnegative:
        # Replacing an item by its anchor costs at most c_anchor+b_anchor,
        # even if that replacement opens a new box. These deletions therefore
        # preserve an optimum, including when the deleted option is fallback.
        pruned = []
        for row in rows:
            anchor = min(row, key=lambda k: (row[k] + fees[k], k))
            ceiling = row[anchor] + fees[anchor]
            pruned.append({
                k: value for k, value in row.items()
                if k == anchor or value < ceiling
            })
        rows = pruned

        memberships = {}
        masks = {}
        for a, row in enumerate(rows):
            for k in row:
                memberships.setdefault(k, []).append(a)
                masks[k] = masks.get(k, 0) | (1 << a)

        # A facility is dominated only if a no-more-expensive box can serve
        # every one of its eligible items at no higher augmented item cost.
        kept = []
        removed = set()
        work = 0
        for k in sorted(memberships, key=lambda k: (fees[k], k)):
            dominated = False
            for other in kept:
                work += 1
                if work > 40000:
                    break
                if masks[k] & ~masks[other]:
                    continue
                indices = memberships[k]
                work += len(indices)
                if all(rows[a][other] <= rows[a][k] for a in indices):
                    dominated = True
                    break
            if dominated:
                removed.add(k)
            else:
                kept.append(k)
        if removed:
            rows = [
                {k: value for k, value in row.items() if k not in removed}
                for row in rows
            ]

    memberships = {}
    for a, row in enumerate(rows):
        for k in row:
            memberships.setdefault(k, []).append(a)

    # Components share no facility, so their complete-order objectives add
    # exactly, with no duplicated box charge.
    remaining = set(range(m))
    unseen_facilities = set(memberships)
    components = []
    while remaining:
        pending = [min(remaining)]
        component = []
        while pending:
            a = pending.pop()
            if a not in remaining:
                continue
            remaining.remove(a)
            component.append(a)
            for k in rows[a]:
                if k in unseen_facilities:
                    unseen_facilities.remove(k)
                    pending.extend(memberships[k])
        components.append(sorted(component))

    if len(components) > 1:
        result = [0] * m
        for component in components:
            subrows = [rows[a] for a in component]
            subplan = _je_route(subrows, fees)
            for a, k in zip(component, subplan):
                result[a] = k
        return tuple(result)

    facilities = sorted(memberships)
    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * m

    infinity = float("inf")
    row_work = sum(len(row) for row in rows)
    if nonnegative:
        facility_work = (
            (m + 1) * (1 << nf) if nf <= 17 else infinity
        )
    else:
        facility_work = (
            row_work * (1 << nf) if nf <= 12 else infinity
        )
    partition_work = (
        nf * (1 << m) + (3 ** m - 1) // 2
        if nonnegative and m <= 11 else infinity
    )
    exact_budget = 220000

    if facility_work <= min(exact_budget, partition_work):
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        if not nonnegative:
            # This DP charges negative as well as positive fees only when
            # a facility actually receives its first item of this order.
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
                            following[next_mask] = (
                                value, plan + (k,)
                            )
                states = following
            return min(states.values(), key=lambda entry: entry[0])[1]

        # All-facility-subset optimization in O(m*2^nf), rather than an
        # assignment DP with an extra factor for each item's alternatives.
        size = 1 << nf
        bit_index = {1 << a: a for a in range(nf)}
        scores = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            scores[mask] = (
                scores[mask ^ bit] + fees[facilities[bit_index[bit]]]
            )

        for row in rows:
            costs = [row.get(k, infinity) for k in facilities]
            minimum = [infinity] * size
            scores[0] = infinity
            for mask in range(1, size):
                bit = mask & -mask
                value = costs[bit_index[bit]]
                previous = minimum[mask ^ bit]
                if previous < value:
                    value = previous
                minimum[mask] = value
                scores[mask] += value

        chosen = min(range(1, size), key=scores.__getitem__)
        return tuple(
            min(
                (k for k in row if chosen & bits[k]),
                key=lambda k: (row[k], k),
            )
            for row in rows
        )

    if partition_work <= exact_budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = 0
            for a in memberships[k]:
                available |= 1 << a
            sums = [0.0] * size
            mask = 0
            while True:
                mask = (mask - available) & available
                if not mask:
                    break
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
            remaining_group = group
            while remaining_group:
                bit = remaining_group & -remaining_group
                plan[bit_index[bit]] = k
                remaining_group ^= bit
            mask ^= group
        return tuple(plan)

    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k))
        for row in rows
    )
    base = tuple(
        0 if 0 in row else boxed[a] for a, row in enumerate(rows)
    )
    independent = tuple(
        min(row, key=lambda k: (row[k], k)) for row in rows
    )
    seed_scores = {
        plan: _je_cost(rows, fees, plan)
        for plan in (boxed, base, independent)
    }
    ranked = []
    for k in facilities:
        full = tuple(
            k if k in row else base[a] for a, row in enumerate(rows)
        )
        selective = tuple(
            k if k in row and row[k] < row[base[a]] else base[a]
            for a, row in enumerate(rows)
        )
        full_cost = _je_cost(rows, fees, full)
        selective_cost = _je_cost(rows, fees, selective)
        seed_scores[full] = full_cost
        seed_scores[selective] = selective_cost
        ranked.append((min(full_cost, selective_cost), k))
    ranked.sort()

    target_count = max(4, min(24, 40000 // max(1, m * m)))
    targets = tuple(k for _, k in ranked[:target_count])

    # Paired consolidation seeds can escape a single-box-opening barrier.
    pair_targets = targets[:8]
    for p, left in enumerate(pair_targets):
        for right in pair_targets[p + 1:]:
            full, selective = [], []
            for a, row in enumerate(rows):
                eligible = [k for k in (left, right) if k in row]
                if eligible:
                    k = min(eligible, key=lambda k: (row[k], k))
                else:
                    k = base[a]
                full.append(k)
                selective.append(
                    k if row[k] < row[base[a]] else base[a]
                )
            for proposal in (tuple(full), tuple(selective)):
                seed_scores[proposal] = _je_cost(rows, fees, proposal)

    scored = sorted((value, plan) for plan, value in seed_scores.items())
    best_cost, best_plan = scored[0]
    sweep_work = (
        row_work
        + 4 * m * (len(targets) + 1) * (min(m, nf) + 2)
    )
    rounds = max(1, min(5, 50000 // max(1, sweep_work)))
    for _, start in scored[:2]:
        value, plan = _je_polish(rows, fees, start, targets, rounds)
        if value < best_cost:
            best_cost, best_plan = value, plan

    if nonnegative:
        searched = _je_search(rows, fees, best_plan, 160000)
        value = _je_cost(rows, fees, searched)
        if value < best_cost:
            best_cost, best_plan = value, searched
            value, plan = _je_polish(
                rows, fees, best_plan, targets, min(3, rounds)
            )
            if value < best_cost:
                best_cost, best_plan = value, plan

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Only the untrusted artifact boundary uses exception handling.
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
                    and not isinstance(record[0], bool)
                    and record[0] in requested
                    and record[0] not in models
                ):
                    models[record[0]] = record

    rows = []
    for item in items:
        opportunities = {}
        if h > 0 and item in models:
            opportunities = _je_opportunities(
                models[item], K, B, item, S, h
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
    plan = _je_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}