# DISPATCH_STRATEGY: Use the artifact's joint-inventory envelopes exactly, with shared antithetic scenarios and h=T-t-1, to compute whole-unit continuation differences. Minimize complete-order item-plus-opportunity costs and actual per-order box fees using safe dominance reductions, exact subset dynamic programming, coordinated facility exchanges, and bounded dual-pruned search. Invalid or missing models explicitly contribute zero continuation value.

def _jv_marginals(record, item, S, K, h, B):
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
    if not blob or len(blob) % stride or len(blob) > 262144:
        return None
    F = len(blob) // stride
    if F > 64:
        return None
    if not eligible:
        return {}

    price_unit, mean_unit, noise_unit = units
    noise_scale = h ** 0.5 * noise_unit
    if not noise_scale < infinity:
        return None
    M = 2 * B
    baseline = [infinity] * M
    faces = []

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
        scores = [inventory_term + value * scale for value in raw]
        if not all(0.0 <= value < infinity for value in scores):
            return None

        for m, value in enumerate(scores):
            if value < baseline[m]:
                baseline[m] = value
        faces.append((prices, scores))

    # Algebraically:
    # min_f score[f,m] - min_f(score[f,m] - pi[f,g])
    #   = max_f(pi[f,g] - (score[f,m] - baseline[m])).
    # This re-minimizes after a whole unit, rather than using an active slope.
    gaps = [
        (prices, [scores[m] - baseline[m] for m in range(M)])
        for prices, scores in faces
    ]
    result = {}
    for g in eligible:
        differences = [-infinity] * M
        for prices, face_gaps in gaps:
            price = prices[g]
            for m in range(M):
                value = price - face_gaps[m]
                if value > differences[m]:
                    differences[m] = value
        difference = sum(value / M for value in differences)
        if not -infinity < difference < infinity:
            return None
        result[facilities[g]] = max(0.0, difference)
    return result


def _jv_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jv_polish(rows, fees, start, targets, rounds):
    plan = tuple(start)
    value = _jv_cost(rows, fees, plan)
    n = len(rows)
    infinity = float("inf")
    signed_fees = any(fee < 0.0 for fee in fees.values())

    for _ in range(rounds):
        opened = set(plan)
        first, second = [], []
        for a, row in enumerate(rows):
            choices = sorted(
                (variable, k) for k, variable in row.items() if k in opened
            )
            first.append(choices[0])
            second.append(choices[1] if len(choices) > 1 else (infinity, -1))

        candidate, candidate_value = plan, value
        nearest = tuple(entry[1] for entry in first)
        nearest_value = _jv_cost(rows, fees, nearest)
        if nearest_value < candidate_value - 1e-10:
            candidate, candidate_value = nearest, nearest_value

        counts = {}
        for k in plan:
            counts[k] = counts.get(k, 0) + 1
        closing = sorted(
            opened, key=lambda k: (-fees[k], -counts[k], k)
        )[:14]
        newcomers = [k for k in targets if k not in opened]

        # Each move reassigns the entire order over the resulting facility
        # set. Unused facilities never incur a fee in the scored proposal.
        moves = [(k, ()) for k in closing]
        moves.extend((None, (k,)) for k in newcomers)
        moves.extend(
            (closed, (k,)) for closed in closing for k in newcomers
        )

        # Two complementary facilities can jointly replace an expensive box
        # even when neither single-facility opening is attractive.
        pair_targets = newcomers[:6]
        for a, k in enumerate(pair_targets):
            for other in pair_targets[:a]:
                pair = (k, other)
                moves.append((None, pair))
                for closed in closing[:4]:
                    moves.append((closed, pair))

        for closed, additions in moves:
            trial = []
            feasible = True
            for a, row in enumerate(rows):
                variable, k = (
                    second[a] if first[a][1] == closed else first[a]
                )
                for added in additions:
                    alternative = row.get(added, infinity)
                    if alternative < variable:
                        variable, k = alternative, added
                if k < 0:
                    feasible = False
                    break
                trial.append(k)
            if feasible:
                trial = tuple(trial)
                trial_value = _jv_cost(rows, fees, trial)
                if trial_value < candidate_value - 1e-10:
                    candidate, candidate_value = trial, trial_value

        # For signed fees, retaining a non-nearest assignment can be useful
        # because it keeps a genuinely used negative-fee box.
        if signed_fees:
            for a, old in enumerate(plan):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if counts[old] == 1:
                        delta -= fees[old]
                    if k not in opened:
                        delta += fees[k]
                    if value + delta < candidate_value - 1e-10:
                        trial = list(plan)
                        trial[a] = k
                        trial = tuple(trial)
                        trial_value = _jv_cost(rows, fees, trial)
                        if trial_value < candidate_value - 1e-10:
                            candidate, candidate_value = trial, trial_value

        if candidate_value >= value - 1e-10:
            break
        plan, value = candidate, candidate_value
    return plan


def _jv_search(rows, fees, incumbent, work_limit):
    # Bounded assignment search. All masks and paid fees belong exclusively
    # to the current order. Dual bounds account for each unopened box once.
    n = len(rows)
    if n > 64 or any(fee < 0.0 for fee in fees.values()):
        return incumbent

    facilities = sorted(fees)
    index = {k: g for g, k in enumerate(facilities)}
    charges = [fees[k] for k in facilities]
    bits = [1 << g for g in range(len(facilities))]
    ordering = sorted(
        range(n),
        key=lambda a: (
            len(rows[a]),
            -(
                min(v + fees[k] for k, v in rows[a].items())
                - min(rows[a].values())
            ),
            a,
        ),
    )
    choices = [
        tuple((index[k], v) for k, v in rows[a].items())
        for a in ordering
    ]
    suffix = [0.0] * (n + 1)
    for d in range(n - 1, -1, -1):
        suffix[d] = suffix[d + 1] + min(v for _, v in choices[d])

    best_plan = tuple(incumbent)
    best_cost = _jv_cost(rows, fees, best_plan)
    stack = [(0, 0, 0.0, ())]
    seen = {}
    work = 0
    nodes = 0

    while stack and work < work_limit and nodes < 8000:
        depth, mask, cost, prefix = stack.pop()
        nodes += 1
        if cost + suffix[depth] >= best_cost - 1e-10:
            continue
        if depth == n:
            trial = [0] * n
            for d, g in enumerate(prefix):
                trial[ordering[d]] = facilities[g]
            trial = tuple(trial)
            actual = _jv_cost(rows, fees, trial)
            if actual < best_cost:
                best_plan, best_cost = trial, actual
            continue

        key = (depth, mask)
        previous = seen.get(key)
        if previous is not None and cost >= previous - 1e-10:
            continue
        seen[key] = cost

        # Feasible facility-location dual:
        # sum_i max(0, alpha_i - variable[i,k]) <= unopened_fee[k].
        # Open facilities have zero residual opening cost.
        slack = [
            0.0 if mask & bits[g] else charges[g]
            for g in range(len(facilities))
        ]
        bound = cost
        pruned = False
        for d in range(depth, n):
            row = choices[d]
            alpha = min(variable + slack[g] for g, variable in row)
            bound += alpha
            work += 2 * len(row)
            if bound + suffix[d + 1] >= best_cost - 1e-9:
                pruned = True
                break
            for g, variable in row:
                if alpha > variable:
                    slack[g] = max(0.0, slack[g] - (alpha - variable))
        if pruned:
            continue

        preferred = index[best_plan[ordering[depth]]]
        children = []
        for g, variable in choices[depth]:
            new_cost = cost + variable
            if not mask & bits[g]:
                new_cost += charges[g]
            if new_cost + suffix[depth + 1] < best_cost - 1e-10:
                children.append((g != preferred, new_cost, g))
        children.sort()
        work += len(choices[depth])

        # Depth-first expansion keeps memory bounded and finds improved
        # complete allocations before spending the remaining search budget.
        room = max(0, 16000 - len(stack))
        for _, new_cost, g in reversed(children[:room]):
            stack.append((
                depth + 1, mask | bits[g], new_cost, prefix + (g,)
            ))

    return best_plan


def _jv_route(rows, fees):
    n = len(rows)
    if n == 0:
        return ()
    if n == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    infinity = float("inf")
    nonnegative = all(fee >= 0.0 for fee in fees.values())

    if nonnegative:
        # If another facility's item cost plus its entire box fee is below
        # this variable cost, changing just this item always improves cost.
        reduced = []
        for row in rows:
            ceiling = min(variable + fees[k] for k, variable in row.items())
            reduced.append({
                k: variable for k, variable in row.items()
                if variable <= ceiling + 1e-10
            })
        rows = reduced
        facilities = sorted({k for row in rows for k in row})

        # A cheaper box that can serve every relevant item at no greater
        # adjusted variable cost safely dominates a more expensive box.
        if len(facilities) <= 64:
            coverage = {
                k: tuple(a for a, row in enumerate(rows) if k in row)
                for k in facilities
            }
            kept, removed = [], set()
            for k in sorted(facilities, key=lambda k: (fees[k], k)):
                dominated = False
                for other in kept:
                    if all(
                        other in rows[a] and rows[a][other] <= rows[a][k]
                        for a in coverage[k]
                    ):
                        dominated = True
                        break
                if dominated:
                    removed.add(k)
                else:
                    kept.append(k)
            if removed:
                rows = [
                    {k: v for k, v in row.items() if k not in removed}
                    for row in rows
                ]

    facilities = sorted({k for row in rows for k in row})
    fees = {k: fees[k] for k in facilities}
    nf = len(facilities)
    row_work = sum(len(row) for row in rows)
    budget = 600000

    # Selecting a facility subset is much cheaper than tracking every
    # assignment prefix when the number of facilities is modest.
    subset_work = (
        (n + 1) * (1 << nf)
        if nonnegative and nf <= 18 else infinity
    )
    partition_work = (
        nf * (1 << n) + 3 ** n
        if nonnegative and n <= 12 else infinity
    )

    if subset_work <= min(budget, partition_work):
        size = 1 << nf
        bit_index = {1 << g: g for g in range(nf)}
        totals = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + fees[facilities[bit_index[bit]]]

        for row in rows:
            variables = [row.get(k, infinity) for k in facilities]
            minimum = [infinity] * size
            totals[0] = infinity
            for mask in range(1, size):
                bit = mask & -mask
                value = variables[bit_index[bit]]
                previous = minimum[mask ^ bit]
                if previous < value:
                    value = previous
                minimum[mask] = value
                totals[mask] += value

        mask = min(range(1, size), key=totals.__getitem__)
        allowed = {
            k for g, k in enumerate(facilities) if mask & (1 << g)
        }
        return tuple(
            min((k for k in row if k in allowed), key=lambda k: (row[k], k))
            for row in rows
        )

    if partition_work <= budget:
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
            subset = available
            # Ascending subsets allow each partial item sum to be reused.
            masks = []
            while subset:
                masks.append(subset)
                subset = (subset - 1) & available
            for mask in reversed(masks):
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
                    values[mask], choices[mask] = value, group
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

    # Assignment-mask DP also handles negative box fees without granting
    # rebates to facilities that do not actually ship an item.
    mask_work = (1 << nf) * row_work if nf <= 15 else infinity
    if not nonnegative and mask_work <= budget:
        bits = {k: 1 << g for g, k in enumerate(facilities)}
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
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, prefix + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    independent = tuple(
        min(row, key=lambda k: (row[k], k)) for row in rows
    )
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    greedy = [0] * n
    opened = set()
    for a in sorted(range(n), key=lambda a: (len(rows[a]), a)):
        row = rows[a]
        k = min(
            row,
            key=lambda k: (row[k] + (0.0 if k in opened else fees[k]), k),
        )
        greedy[a] = k
        opened.add(k)

    seeds = sorted(
        (_jv_cost(rows, fees, plan), plan)
        for plan in {independent, boxed, tuple(greedy)}
    )
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else boxed[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[boxed[a]] else boxed[a]
            for a, row in enumerate(rows)
        )
        rank = infinity
        for plan in (full, selective):
            cost = _jv_cost(rows, fees, plan)
            rank = min(rank, cost)
            if len(seeds) < 7 or cost < seeds[-1][0]:
                if all(plan != stored for _, stored in seeds):
                    seeds.append((cost, plan))
                    seeds.sort()
                    del seeds[7:]
        ranked.append((rank, k))
    ranked.sort()

    targets = tuple(k for _, k in ranked[:24])
    starts = [plan for _, plan in seeds[:2]]
    if independent not in starts:
        starts.append(independent)
    best_cost, best_plan = seeds[0]

    estimate = row_work + n * (
        (len(targets) + 1) * (min(n, 14) + 1) + 80
    )
    rounds = max(1, min(5, 150000 // max(1, estimate)))
    for start in starts:
        plan = _jv_polish(rows, fees, start, targets, rounds)
        cost = _jv_cost(rows, fees, plan)
        if cost < best_cost:
            best_cost, best_plan = cost, plan

    if nonnegative:
        best_plan = _jv_search(rows, fees, best_plan, 500000)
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
    infinity = float("inf")
    for item in items:
        opportunity = {}
        record = models.get(item)
        if h > 0 and B > 0 and record is not None:
            decoded = _jv_marginals(record, item, S, K, h, B)
            if decoded is not None:
                opportunity = decoded

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                variable = float(inst.c[k, item, j])
                adjusted = variable + opportunity.get(k, 0.0)
                # Explicit numeric-corruption handling, not an alternative
                # policy for valid continuation models.
                row[k] = (
                    adjusted if -infinity < adjusted < infinity else variable
                )
                candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _jv_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}