# DISPATCH_STRATEGY: Use the artifact's shared-scenario joint-inventory envelopes exactly: h=T-t-1 and whole-unit continuation-value differences across all faces. Minimize complete-order variable costs plus these opportunity costs and per-used-facility box fees. Safe dominance reductions and cheaper exact subset DPs enlarge the exact-solve regime; larger orders use coordinated box moves and bounded, dual-pruned assignment search. Invalid or absent models have zero continuation value.

def _je_opportunities(record, item, S, K, h, B):
    if h <= 0:
        return {}
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    facilities, blob = record[1], record[5]
    if not isinstance(facilities, (tuple, list)):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None

    G = len(facilities)
    if not 0 < G < K:
        return None

    infinity = float("inf")
    stocks, eligible = [], []
    previous = 0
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
    for unit in record[2:5]:
        if not isinstance(unit, (int, float)) or isinstance(unit, bool):
            return None
        try:
            unit = float(unit)
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0.0 < unit < infinity:
            return None
        units.append(unit)

    stride = 2 * (G + 1 + B)
    if not blob or len(blob) % stride:
        return None
    F = len(blob) // stride
    if F > 64 or len(blob) > 262144:
        return None
    if not eligible:
        return {}

    price_unit, mean_unit, noise_unit = units
    M = 2 * B
    noise_scale = (h ** 0.5) * noise_unit
    if not noise_scale < infinity:
        return None

    prices_by_face, scores_by_face = [], []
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

        # Column 2*a and column 2*a+1 retain the same shared scenario
        # and antithetic sign across every face.
        scores = [inventory_term + value * scale for value in raw]
        if not all(0.0 <= value < infinity for value in scores):
            return None
        for m, value in enumerate(scores):
            if value < baseline[m]:
                baseline[m] = value
        prices_by_face.append(prices)
        scores_by_face.append(scores)

    result = {}
    for g in eligible:
        gains = [0.0] * M
        for prices, scores in zip(prices_by_face, scores_by_face):
            price = prices[g]
            if price == 0.0:
                continue
            for m in range(M):
                # Exactly baseline[m] - min_f(score[f,m] - pi[f,g]).
                # The slack formulation avoids subtracting nearly equal
                # large continuation values after averaging.
                gain = price - (scores[m] - baseline[m])
                if gain > gains[m]:
                    gains[m] = gain
        difference = sum(gain / M for gain in gains)
        if not 0.0 <= difference < infinity:
            return None
        result[facilities[g]] = difference
    return result


def _je_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _je_polish(rows, fees, start, targets, rounds):
    plan = tuple(start)
    value = _je_cost(rows, fees, plan)
    n = len(rows)
    infinity = float("inf")

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(plan):
            groups.setdefault(k, []).append(a)
        candidate, candidate_value = plan, value

        # Exact single-item changes, including both opening and closing fees.
        for a, old in enumerate(plan):
            removal = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - rows[a][old] - removal
                if k not in groups:
                    delta += fees[k]
                if value + delta < candidate_value - 1e-10:
                    proposal = list(plan)
                    proposal[a] = k
                    candidate = tuple(proposal)
                    candidate_value = value + delta

        active_targets = sorted(
            groups, key=lambda k: (-len(groups[k]), -fees[k], k)
        )[:16]
        collection_targets = tuple(dict.fromkeys(
            tuple(targets) + tuple(active_targets)
        ))

        # Coordinated consolidation can close several source boxes at once.
        for k in collection_targets:
            proposal = list(plan)
            changed = False
            for old, indices in groups.items():
                if old == k:
                    continue
                deltas = [
                    (a, rows[a][k] - rows[a][old])
                    for a in indices if k in rows[a]
                ]
                partial = [(a, d) for a, d in deltas if d < 0.0]
                if partial and len(partial) == len(indices):
                    partial.remove(max(partial, key=lambda entry: entry[1]))

                chosen = ()
                best_change = 0.0
                partial_change = sum(d for _, d in partial)
                if partial_change < best_change:
                    best_change = partial_change
                    chosen = tuple(a for a, _ in partial)
                if len(deltas) == len(indices):
                    full_change = sum(d for _, d in deltas) - fees[old]
                    if full_change < best_change:
                        chosen = indices

                for a in chosen:
                    proposal[a] = k
                    changed = True

            if changed:
                proposal = tuple(proposal)
                score = _je_cost(rows, fees, proposal)
                if score < candidate_value - 1e-10:
                    candidate, candidate_value = proposal, score

        # Open/drop/swap facility neighborhoods. Reassign the whole order,
        # not just the items previously belonging to the dropped facility.
        first, second = [], []
        for row in rows:
            options = sorted(
                (row[k], k) for k in groups if k in row
            )
            first.append(options[0])
            second.append(options[1] if len(options) > 1 else (infinity, None))

        closing = [None] + sorted(
            groups, key=lambda k: (-fees[k], -len(groups[k]), k)
        )[:12]
        limit = max(3, min(20, 12000 // max(1, n * len(closing))))
        opening = [None] + [
            k for k in targets if k not in groups
        ][:limit]

        for closed in closing:
            for opened in opening:
                proposal = []
                feasible = True
                for a, row in enumerate(rows):
                    variable, k = (
                        second[a] if first[a][1] == closed else first[a]
                    )
                    if opened is not None and opened in row:
                        other = row[opened]
                        if other < variable:
                            variable, k = other, opened
                    if k is None:
                        feasible = False
                        break
                    proposal.append(k)
                if feasible:
                    proposal = tuple(proposal)
                    score = _je_cost(rows, fees, proposal)
                    if score < candidate_value - 1e-10:
                        candidate, candidate_value = proposal, score

        if candidate == plan:
            break
        score = _je_cost(rows, fees, candidate)
        if score >= value - 1e-10:
            break
        plan, value = candidate, score

    return plan


def _je_bounded_search(rows, fees, incumbent, budget):
    # This search is used only with nonnegative box fees.
    n = len(rows)
    infinity = float("inf")
    facilities = sorted(fees)
    index = {k: a for a, k in enumerate(facilities)}
    fixed = [fees[k] for k in facilities]

    regrets = []
    for row in rows:
        values = sorted(variable + fees[k] for k, variable in row.items())
        regrets.append(values[1] - values[0] if len(values) > 1 else infinity)
    order = sorted(
        range(n), key=lambda a: (len(rows[a]), -regrets[a], a)
    )
    options = [
        tuple((index[k], variable) for k, variable in rows[a].items())
        for a in order
    ]
    columns = [
        tuple(rows[a].get(k, infinity) for a in order)
        for k in facilities
    ]
    suffix_min = [0.0] * (n + 1)
    for a in range(n - 1, -1, -1):
        suffix_min[a] = suffix_min[a + 1] + min(v for _, v in options[a])

    # Feasible facility-location duals for each remaining suffix.
    # sum_a max(0, alpha[a]-c[a,k]) <= b[k].
    # If k is already open, truncating alpha by its item costs makes
    # that facility's residual fee exactly zero without invalidating
    # any other facility's dual constraint.
    duals = [None] * (n + 1)
    duals[n] = ()
    for depth in range(n):
        variants = []
        for reverse in (False, True):
            slack = list(fixed)
            alpha = [0.0] * n
            sequence = (
                range(n - 1, depth - 1, -1)
                if reverse else range(depth, n)
            )
            for a in sequence:
                level = min(variable + slack[k] for k, variable in options[a])
                alpha[a] = level
                for k, variable in options[a]:
                    if level > variable:
                        slack[k] = max(0.0, slack[k] - (level - variable))
            variants.append(tuple(alpha))
        duals[depth] = tuple(variants)

    best_plan = tuple(incumbent)
    best_value = _je_cost(rows, fees, best_plan)
    root_bound = max(sum(alpha) for alpha in duals[0])
    if root_bound >= best_value - 1e-9:
        return best_plan

    # Node fields: bound, depth, opened mask, prefix cost, prefix, open minima.
    stack = [(root_bound, 0, 0, 0.0, (), (infinity,) * n)]
    memo = {(0, 0): 0.0}
    tested = 0

    while stack and tested < budget:
        bound, depth, mask, cost, prefix, open_min = stack.pop()
        if bound >= best_value - 1e-9:
            continue
        if cost > memo.get((depth, mask), infinity) + 1e-10:
            continue

        best_open = None
        for k, variable in options[depth]:
            if mask & (1 << k):
                if best_open is None or (variable, k) < best_open:
                    best_open = (variable, k)

        choices = []
        if best_open is not None:
            choices.append((best_open[1], best_open[0], False))

        for k, variable in options[depth]:
            if mask & (1 << k):
                continue
            # Opening an unused facility on an item that an already-open
            # facility serves no more expensively is unnecessary: postpone
            # that opening until a future assigned item actually needs it.
            if best_open is not None and variable >= best_open[0]:
                continue
            choices.append((k, variable, True))

        children = []
        following = depth + 1
        for k, variable, newly_opened in choices:
            if tested >= budget:
                break
            tested += 1
            new_cost = cost + variable + (fixed[k] if newly_opened else 0.0)
            if new_cost + suffix_min[following] >= best_value - 1e-9:
                continue

            new_prefix = prefix + (k,)
            if following == n:
                proposal = [0] * n
                for a, chosen in enumerate(new_prefix):
                    proposal[order[a]] = facilities[chosen]
                proposal = tuple(proposal)
                score = _je_cost(rows, fees, proposal)
                if score < best_value - 1e-10:
                    best_plan, best_value = proposal, score
                continue

            new_mask = mask | (1 << k)
            key = (following, new_mask)
            if new_cost >= memo.get(key, infinity) - 1e-10:
                continue

            if newly_opened:
                column = columns[k]
                new_min = tuple(
                    min(open_min[a], column[a]) for a in range(n)
                )
            else:
                new_min = open_min

            lower = new_cost + suffix_min[following]
            for alpha in duals[following]:
                dual_value = new_cost + sum(
                    min(alpha[a], new_min[a])
                    for a in range(following, n)
                )
                if dual_value > lower:
                    lower = dual_value

            if lower >= best_value - 1e-9:
                continue
            memo[key] = new_cost
            children.append((
                lower, following, new_mask, new_cost, new_prefix, new_min
            ))

        children.sort(key=lambda node: (node[0], node[3]), reverse=True)
        stack.extend(children)

    return best_plan


def _je_route(rows, fees):
    n = len(rows)
    if n == 0:
        return ()
    if n == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    infinity = float("inf")
    nonnegative = all(fee >= 0.0 for fee in fees.values())

    if nonnegative:
        # An alternative whose variable cost alone exceeds another
        # alternative's variable-plus-full-box cost is safely removable.
        reduced = []
        for row in rows:
            threshold = min(variable + fees[k] for k, variable in row.items())
            reduced.append({
                k: variable for k, variable in row.items()
                if variable <= threshold + 1e-10
            })
        rows = reduced

        independent = tuple(min(row, key=row.get) for row in rows)
        boxed = tuple(
            min(row, key=lambda k: row[k] + fees[k]) for row in rows
        )
        upper = min(
            _je_cost(rows, fees, independent),
            _je_cost(rows, fees, boxed),
        )
        minima = [min(row.values()) for row in rows]
        lower = sum(minima)

        # Any order using (a,k) must pay its variable cost, k's one box
        # fee, and at least the independent variable minima elsewhere.
        rows = [
            {
                k: variable for k, variable in row.items()
                if variable + fees[k] + lower - minima[a] <= upper + 1e-9
            }
            for a, row in enumerate(rows)
        ]

    facilities = sorted({k for row in rows for k in row})
    fees = {k: fees[k] for k in facilities}
    nf = len(facilities)

    # Whole-facility dominance is safe because an item occurs only once:
    # moving every item assigned to k to a dominating facility cannot
    # violate a different item's inventory constraint.
    if nonnegative and nf * nf * n <= 100000:
        positions = {
            k: tuple(a for a, row in enumerate(rows) if k in row)
            for k in facilities
        }
        coverage = {
            k: sum(1 << a for a in positions[k]) for k in facilities
        }
        alive = set(facilities)
        ranked = sorted(facilities, key=lambda k: (fees[k], k))
        for k in reversed(ranked):
            for other in ranked:
                if other == k or other not in alive:
                    continue
                if fees[other] > fees[k]:
                    break
                if coverage[k] & ~coverage[other]:
                    continue
                if all(rows[a][other] <= rows[a][k] for a in positions[k]):
                    alive.remove(k)
                    break
        if len(alive) != nf:
            rows = [
                {k: variable for k, variable in row.items() if k in alive}
                for row in rows
            ]
            facilities = sorted(alive)
            fees = {k: fees[k] for k in facilities}
            nf = len(facilities)

    if nf == 1:
        return (facilities[0],) * n

    row_work = sum(len(row) for row in rows)
    subset_work = (
        (n + 1) * (1 << nf)
        if nonnegative and nf <= 18 else infinity
    )
    partition_work = (
        nf * (1 << n) + (3 ** n) // 2
        if nonnegative and n <= 12 else infinity
    )
    mask_work = (
        row_work * (1 << nf) if nf <= 15 else infinity
    )
    exact_budget = 400000

    # Enumerating open subsets costs O(n*2^K), rather than the
    # O(n*K*2^K) transitions of assignment-mask DP.
    if subset_work <= min(exact_budget, partition_work, mask_work):
        size = 1 << nf
        bit_index = {1 << a: a for a in range(nf)}
        totals = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + fees[facilities[bit_index[bit]]]
        totals[0] = infinity

        for row in rows:
            values = [row.get(k, infinity) for k in facilities]
            best = [infinity] * size
            for mask in range(1, size):
                bit = mask & -mask
                previous = best[mask ^ bit]
                variable = values[bit_index[bit]]
                value = variable if variable < previous else previous
                best[mask] = value
                totals[mask] += value

        mask = min(range(1, size), key=totals.__getitem__)
        allowed = {
            facilities[a] for a in range(nf) if mask & (1 << a)
        }
        return tuple(
            min((k for k in row if k in allowed), key=row.get)
            for row in rows
        )

    if partition_work <= min(exact_budget, mask_work):
        size = 1 << n
        bit_index = {1 << a: a for a in range(n)}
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

    # This DP also handles negative fees correctly: a fee is charged
    # precisely when a facility first receives an item of this order.
    if mask_work <= exact_budget:
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, prefix) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable
                    if not mask & bit:
                        value += fees[k]
                    previous = following.get(new_mask)
                    if previous is None or value < previous[0]:
                        following[new_mask] = (value, prefix + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    seed_plans = {independent, boxed}
    if all(0 in row for row in rows):
        seed_plans.add((0,) * n)
    seeds = sorted(
        (_je_cost(rows, fees, plan), plan) for plan in seed_plans
    )

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else independent[a]
                     for a, row in enumerate(rows))
        boxed_full = tuple(k if k in row else boxed[a]
                           for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[boxed[a]] else boxed[a]
            for a, row in enumerate(rows)
        )
        best_anchor = infinity
        for plan in (full, boxed_full, selective):
            value = _je_cost(rows, fees, plan)
            best_anchor = min(best_anchor, value)
            if len(seeds) < 8 or value < seeds[-1][0]:
                if all(plan != previous for _, previous in seeds):
                    seeds.append((value, plan))
                    seeds.sort(key=lambda entry: entry[0])
                    del seeds[8:]
        ranked.append((best_anchor, k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:28])
    starts = [plan for _, plan in seeds[:2]]
    if independent not in starts:
        starts.append(independent)
    elif len(seeds) > 2:
        starts.append(seeds[2][1])

    rounds = max(2, min(5, 160000 // max(1, row_work + 300 * n)))
    best_value, best_plan = seeds[0]
    for start in starts:
        proposal = _je_polish(rows, fees, start, targets, rounds)
        value = _je_cost(rows, fees, proposal)
        if value < best_value:
            best_value, best_plan = value, proposal

    if nonnegative and n <= 40 and nf <= 80 and row_work <= 2400:
        budget = max(512, min(14000, 240000 // max(1, n)))
        best_plan = _je_bounded_search(rows, fees, best_plan, budget)

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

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
                if item in models:
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    rows = []
    candidates = {0}
    for item in items:
        opportunity = {}
        record = models.get(item)
        if h > 0 and B > 0 and record is not None:
            decoded = _je_opportunities(record, item, S, K, h, B)
            if decoded is not None:
                opportunity = decoded
            # Structurally invalid records explicitly supply zero value;
            # valid envelopes receive no extra scarcity or horizon factor.

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _je_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}