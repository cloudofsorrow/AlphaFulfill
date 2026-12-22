# DISPATCH_STRATEGY: Use the artifact's bilinearly interpolated continuation
# bids at h=T-t-1 and live stock, without rescaling. Optimize complete orders
# using safe dominance reduction, exact small-instance DPs, and bounded
# facility-opening/closure/swap search followed by branch-and-bound. Every
# candidate pays shipping plus bids and one box fee per actually used facility.
# Missing or malformed artifact records contribute zero bids.

def _fv_bids(data, items, S, K, I, h):
    bids = {}
    if h <= 0 or not isinstance(data, dict):
        return bids
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "stochastic_inventory_values_v1":
        return bids

    horizons = data.get("horizon_knots")
    curves = data.get("curves")
    if not isinstance(horizons, (tuple, list)) or not 1 <= len(horizons) <= 128:
        return bids
    if not isinstance(curves, (tuple, list)) or len(curves) > 4096:
        return bids
    if any(type(x) is not int or x < 0 for x in horizons):
        return bids
    if horizons[0] != 0:
        return bids
    if any(a >= b for a, b in zip(horizons, horizons[1:])):
        return bids

    h = min(h, horizons[-1])
    if h <= 0:
        return bids
    H = len(horizons)
    hi = 0
    while hi + 1 < H and horizons[hi] < h:
        hi += 1
    lo = max(0, hi - 1)
    try:
        wh = (
            (h - horizons[lo]) / (horizons[hi] - horizons[lo])
            if hi != lo else 0.0
        )
    except OverflowError:
        return bids

    wanted = set(items)
    infinity = float("inf")
    for record in curves:
        if not isinstance(record, (tuple, list)) or len(record) != 4:
            continue
        resource, stocks, unit, packed = record
        if type(resource) is not int or not I <= resource < K * I:
            continue
        k, i = divmod(resource, I)
        if i not in wanted:
            continue
        if not isinstance(stocks, (tuple, list)) or not 1 <= len(stocks) <= 256:
            continue
        if type(unit) not in (int, float) or not 0 < unit < infinity:
            continue
        if not isinstance(packed, (bytes, bytearray)):
            continue
        L = len(stocks)
        if len(packed) != 2 * H * L:
            continue
        if any(type(x) is not int or x <= 0 for x in stocks):
            continue
        if any(a >= b for a, b in zip(stocks, stocks[1:])):
            continue

        s = float(S[k, i])
        if not s > 0.0 or s > stocks[-1]:
            continue
        s = max(1.0, s)
        sh = 0
        while sh + 1 < L and stocks[sh] < s:
            sh += 1
        sl = max(0, sh - 1)

        try:
            ws = (
                (s - stocks[sl]) / (stocks[sh] - stocks[sl])
                if sh != sl else 0.0
            )
            ws = max(0.0, min(1.0, ws))
            p00 = 2 * (lo * L + sl)
            p01 = 2 * (lo * L + sh)
            p10 = 2 * (hi * L + sl)
            p11 = 2 * (hi * L + sh)
            v00 = packed[p00] + 256 * packed[p00 + 1]
            v01 = packed[p01] + 256 * packed[p01 + 1]
            v10 = packed[p10] + 256 * packed[p10 + 1]
            v11 = packed[p11] + 256 * packed[p11 + 1]
            lower = (1.0 - ws) * v00 + ws * v01
            upper = (1.0 - ws) * v10 + ws * v11
            bid = float(unit) * ((1.0 - wh) * lower + wh * upper)
        except OverflowError:
            continue

        if 0.0 <= bid < infinity:
            bids[resource] = bid
    return bids


def _fv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _fv_polish(rows, fees, initial, targets, rounds):
    best = tuple(initial)
    best_cost = _fv_cost(rows, fees, best)
    m = len(rows)
    infinity = float("inf")

    for _ in range(rounds):
        # With nonnegative fees, reassigning within the currently used boxes
        # and dropping empty boxes cannot increase the objective.
        used = set(best)
        normalized = tuple(
            min(
                (k for k in used if k in row),
                key=lambda k: (row[k], fees[k], k),
            )
            for row in rows
        )
        value = _fv_cost(rows, fees, normalized)
        if value <= best_cost:
            best, best_cost = normalized, value

        current = best
        current_cost = best_cost
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        used = set(groups)

        # Retain inexpensive moves to facilities outside the main shortlist.
        for a, old in enumerate(current):
            credit = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                change = variable - rows[a][old] - credit
                if k not in used:
                    change += fees[k]
                if current_cost + change < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _fv_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = proposal, value

        second_k = []
        second_v = []
        for a, old in enumerate(current):
            alternatives = [k for k in used if k != old and k in rows[a]]
            if alternatives:
                k = min(alternatives, key=lambda k: (rows[a][k], fees[k], k))
                second_k.append(k)
                second_v.append(rows[a][k])
            else:
                second_k.append(None)
                second_v.append(infinity)

        closings = sorted(used, key=lambda k: (-fees[k], len(groups[k]), k))[:16]
        local_targets = tuple(dict.fromkeys(
            tuple(targets) + tuple(sorted(used)) + (0,)
        ))

        # Drop an entire box, reoptimizing its assignments over remaining boxes.
        for closed in closings:
            if any(second_k[a] is None for a in groups[closed]):
                continue
            proposal = tuple(
                second_k[a] if k == closed else k
                for a, k in enumerate(current)
            )
            value = _fv_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best, best_cost = proposal, value

        for opened in local_targets:
            # Opening one box can profitably close several old boxes at once,
            # even when individual item moves would increase shipping cost.
            proposal = list(current)
            for old, indices in groups.items():
                if old == opened:
                    continue
                eligible = [
                    (a, rows[a][opened] - rows[a][old])
                    for a in indices if opened in rows[a]
                ]
                chosen = [a for a, delta in eligible if delta < 0.0]
                change = sum(delta for _, delta in eligible if delta < 0.0)
                if len(chosen) == len(indices):
                    change -= fees[old]
                if change >= 0.0:
                    chosen, change = [], 0.0
                if len(eligible) == len(indices):
                    complete_change = sum(delta for _, delta in eligible) - fees[old]
                    if complete_change < change:
                        chosen = indices
                for a in chosen:
                    proposal[a] = opened

            proposal = tuple(proposal)
            value = _fv_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best, best_cost = proposal, value

            if opened in used:
                continue

            # True facility swaps: after closing/opening, all items may move,
            # not just the items originally assigned to the closed facility.
            for closed in closings:
                proposal = []
                feasible = True
                for a in range(m):
                    if current[a] == closed:
                        k, variable = second_k[a], second_v[a]
                    else:
                        k = current[a]
                        variable = rows[a][k]
                    if opened in rows[a]:
                        new_variable = rows[a][opened]
                        if k is None or new_variable < variable:
                            k = opened
                    if k is None:
                        feasible = False
                        break
                    proposal.append(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _fv_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = proposal, value

        if best == current:
            break
    return best


def _fv_search(rows, fees, initial, ordering, node_limit):
    # Bounded facility-subset branch-and-bound, for nonnegative box fees.
    # Open-box fees are charged in the bound even if temporarily unused.
    # Incumbents are always evaluated using only actually used boxes.
    m = len(rows)
    infinity = float("inf")
    best = tuple(initial)
    best_cost = _fv_cost(rows, fees, best)

    facilities = list(dict.fromkeys(
        tuple(sorted(set(best), key=lambda k: (-best.count(k), fees[k], k)))
        + tuple(ordering)
    ))
    columns = [
        tuple(row.get(k, infinity) for row in rows)
        for k in facilities
    ]
    n = len(facilities)

    # Each unopened facility's fee is fractionally distributed over all items
    # it could serve. This produces a valid additive lower bound, rather than
    # treating all future openings as free.
    suffix = [[infinity] * m for _ in range(n + 1)]
    for p in range(n - 1, -1, -1):
        col = columns[p]
        count = sum(value < infinity for value in col)
        share = fees[facilities[p]] / max(1, count)
        following = suffix[p + 1]
        suffix[p] = [
            min(following[a], col[a] + share)
            for a in range(m)
        ]

    root_bound = sum(suffix[0])
    stack = [(root_bound, 0, 0.0, (infinity,) * m, (-1,) * m)]
    visited = 0

    while stack and visited < node_limit:
        bound, p, charge, values, plan = stack.pop()
        if bound >= best_cost - 1e-10 or p == n:
            continue
        visited += 1
        k = facilities[p]
        col = columns[p]
        following = suffix[p + 1]
        children = []

        excluded_bound = charge + sum(
            min(values[a], following[a]) for a in range(m)
        )
        if excluded_bound < best_cost - 1e-10:
            children.append((excluded_bound, p + 1, charge, values, plan))

        changed = False
        new_values = list(values)
        new_plan = list(plan)
        for a in range(m):
            if col[a] < values[a]:
                changed = True
                new_values[a] = col[a]
                new_plan[a] = k

        if changed:
            old_sum = sum(values)
            new_sum = sum(new_values)
            # Diminishing returns: an opening already unable to repay its
            # fee cannot become worthwhile after additional boxes are opened.
            worthwhile = (
                old_sum == infinity
                or old_sum - new_sum > fees[k] + 1e-10
            )
            if worthwhile:
                new_values = tuple(new_values)
                new_plan = tuple(new_plan)
                new_charge = charge + fees[k]

                if new_sum < infinity:
                    candidate_cost = new_sum + sum(
                        fees[u] for u in set(new_plan)
                    )
                    if candidate_cost < best_cost - 1e-10:
                        best, best_cost = new_plan, candidate_cost

                included_bound = new_charge + sum(
                    min(new_values[a], following[a]) for a in range(m)
                )
                if included_bound < best_cost - 1e-10:
                    children.append((
                        included_bound, p + 1, new_charge,
                        new_values, new_plan,
                    ))

        children.sort(key=lambda entry: entry[0], reverse=True)
        stack.extend(children)

    return best


def _fv_route(rows, fees):
    m = len(rows)
    infinity = float("inf")
    facilities = sorted({k for row in rows for k in row})
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    if m == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    if nonnegative:
        # If shipping one item from k costs more than another facility's
        # shipping plus its entire box fee, k cannot be necessary for that
        # item in an optimum. Keep fallback available for all search seeds.
        reduced = []
        for row in rows:
            ceiling = min(variable + fees[k] for k, variable in row.items())
            reduced.append({
                k: variable for k, variable in row.items()
                if k == 0 or variable <= ceiling + 1e-10
            })
        rows = reduced
        facilities = sorted({k for row in rows for k in row})

        # Safe whole-facility dominance, with a bounded comparison shortlist.
        columns = {
            k: tuple(row.get(k, infinity) for row in rows)
            for k in facilities
        }
        survivors = []
        removed = set()
        for k in sorted(facilities, key=lambda k: (fees[k], k)):
            dominated = False
            if k != 0:
                for other in survivors[:24]:
                    if all(
                        left <= right
                        for left, right in zip(columns[other], columns[k])
                    ):
                        dominated = True
                        break
            if dominated:
                removed.add(k)
            else:
                survivors.append(k)
        if removed:
            rows = [
                {k: value for k, value in row.items() if k not in removed}
                for row in rows
            ]
            facilities = sorted(set(facilities) - removed)

    nf = len(facilities)
    total_options = sum(len(row) for row in rows)
    budget = 160000
    facility_work = (
        (1 << nf) * total_options if nf <= 14 else infinity
    )
    partition_work = infinity
    if nonnegative and m <= 11:
        partition_work = nf * (1 << m) + (3 ** m - 1) // 2
        partition_work += sum(
            (1 << sum(k in row for row in rows)) - 1
            for k in facilities
        )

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

    if partition_work <= budget:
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
            subset = 0
            while True:
                subset = (subset - available) & available
                if subset == 0:
                    break
                bit = subset & -subset
                sums[subset] = sums[subset ^ bit] + rows[bit_index[bit]][k]
                value = sums[subset] + fees[k]
                if value < group_cost[subset]:
                    group_cost[subset] = value
                    group_facility[subset] = k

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

    if not nonnegative:
        # A bounded assignment DP remains valid for negative box fees:
        # a fee is collected only when that facility actually receives an item.
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        negative = [(bits[k], fees[k]) for k in facilities if fees[k] < 0.0]
        width = max(8, min(256, budget // max(1, total_options)))
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            if len(following) > width:
                ranked_states = sorted(
                    following.items(),
                    key=lambda entry: (
                        entry[1][0]
                        + sum(fee for bit, fee in negative if not entry[0] & bit)
                    ),
                )[:width]
                states = dict(ranked_states)
            else:
                states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    independent = tuple(min(row, key=lambda k: (row[k], fees[k], k)) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k))
        for row in rows
    )
    fallback = (0,) * m
    seeds = [
        (_fv_cost(rows, fees, independent), independent),
        (_fv_cost(rows, fees, boxed), boxed),
        (_fv_cost(rows, fees, fallback), fallback),
    ]
    ranked = []
    for k in facilities:
        candidates = [
            tuple(k if k in row else 0 for row in rows),
            tuple(k if k in row else independent[a] for a, row in enumerate(rows)),
            tuple(
                k if k in row and row[k] < row[0] else 0
                for row in rows
            ),
        ]
        lowest = infinity
        for plan in candidates:
            value = _fv_cost(rows, fees, plan)
            seeds.append((value, plan))
            lowest = min(lowest, value)
        ranked.append((lowest, k))
    ranked.sort()
    seeds.sort(key=lambda entry: entry[0])
    best_cost, best = seeds[0]

    targets = tuple(dict.fromkeys(
        tuple(k for _, k in ranked[:20])
        + tuple(sorted(set(best)))
        + tuple(sorted(set(independent)))
    ))[:36]

    starts = []
    for _, plan in seeds:
        if plan not in starts:
            starts.append(plan)
        if len(starts) == 2:
            break
    if independent not in starts:
        starts.append(independent)

    local_work = max(
        1, total_options + m * len(targets) * (min(16, m) + 3)
    )
    rounds = max(1, min(4, 90000 // (len(starts) * local_work)))
    for start in starts:
        plan = _fv_polish(rows, fees, start, targets, rounds)
        value = _fv_cost(rows, fees, plan)
        if value < best_cost:
            best, best_cost = plan, value

    # Small and medium facility universes are searched in full. For very
    # large universes, preserve the incumbent's boxes and search a shortlist.
    ordering = [k for _, k in ranked]
    if len(ordering) > 56:
        ordering = list(dict.fromkeys(
            tuple(sorted(set(best)))
            + tuple(targets)
            + tuple(ordering[:40])
            + (0,)
        ))
    searched = _fv_search(
        rows, fees, best, ordering,
        min(5000, max(64, 80000 // max(1, m))),
    )
    value = _fv_cost(rows, fees, searched)
    if value < best_cost - 1e-10:
        best = _fv_polish(rows, fees, searched, targets, 1)
    return best


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    bids = _fv_bids(data, items, S, K, I, h)

    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if S[k, i] > 0:
                row[k] = float(inst.c[k, i, j]) + bids.get(k * I + i, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _fv_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}