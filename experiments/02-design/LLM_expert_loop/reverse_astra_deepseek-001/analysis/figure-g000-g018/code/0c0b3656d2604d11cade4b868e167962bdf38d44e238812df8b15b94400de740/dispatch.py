# DISPATCH_STRATEGY: Interpolate the artifact's marginal inventory values at
# h=max(0,T-t-1) and current stock, then minimize shipping plus those bids and
# one box fee per used facility. Use bounded exact order-level optimization
# where practical, otherwise multi-start consolidation search. Invalid artifact
# data supplies zero bids; valid surfaces are used without rescaling.

def _svd_context(data, h, T, K, I):
    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "stochastic_inventory_surface_v1":
        return None

    horizons = data.get("horizons")
    width = data.get("node_bytes")
    resources = data.get("resources")
    packed = data.get("bid_u8")

    if not isinstance(horizons, (tuple, list)) or not 1 <= len(horizons) <= 64:
        return None
    previous = -1
    for horizon in horizons:
        if not isinstance(horizon, int) or not previous < horizon <= T:
            return None
        previous = horizon
    if horizons[0] != 0 or horizons[-1] != T:
        return None

    maximum_width = max(1, (max(1, T).bit_length() + 7) // 8)
    if not isinstance(width, int) or not 1 <= width <= maximum_width:
        return None
    if not isinstance(resources, (tuple, list)):
        return None
    if len(resources) > max(0, K - 1) * I:
        return None
    if not isinstance(packed, (bytes, bytearray)):
        return None
    if h <= 0 or not resources:
        return None

    H = len(horizons)
    upper = 0
    while upper < H - 1 and horizons[upper] < h:
        upper += 1
    lower = max(0, upper - 1)
    if h >= horizons[-1]:
        lower = upper = H - 1

    weight = 0.0
    if lower != upper:
        weight = (h - horizons[lower]) / (horizons[upper] - horizons[lower])
        weight = min(1.0, max(0.0, weight))

    return resources, width, packed, H, lower, upper, weight, T, I, K * I


def _svd_bid(context, flat_id, stock, h):
    if context is None or h <= 0 or stock > h or stock < 1.0:
        return 0.0

    resources, width, packed, H, g0, g1, wh, T, I, limit = context
    left, right = 0, len(resources)
    record = None

    # The genuine artifact has ascending resource IDs. Validate every record
    # touched by the search, without scanning the entire artifact per order.
    while left < right:
        middle = (left + right) // 2
        candidate = resources[middle]
        if not isinstance(candidate, (tuple, list)) or len(candidate) != 4:
            return 0.0
        resource_id = candidate[0]
        if not isinstance(resource_id, int) or not I <= resource_id < limit:
            return 0.0
        if resource_id < flat_id:
            left = middle + 1
        elif resource_id > flat_id:
            right = middle
        else:
            record = candidate
            break

    if record is None:
        return 0.0

    _, offset, unit, encoded_knots = record
    if not isinstance(offset, int) or offset < 0:
        return 0.0
    if not isinstance(unit, (int, float)):
        return 0.0
    if not 0.0 < unit <= 1.7976931348623157e308 / 255.0:
        return 0.0
    if not isinstance(encoded_knots, (bytes, bytearray)):
        return 0.0
    if not encoded_knots or len(encoded_knots) % width:
        return 0.0

    M = len(encoded_knots) // width
    # Fixed presolve stores at most 36 knots per resource.
    if M > 36 or offset + H * M > len(packed):
        return 0.0

    knots = []
    previous = 0
    for a in range(M):
        knot = int.from_bytes(
            encoded_knots[a * width:(a + 1) * width], "little"
        )
        if not previous < knot <= T:
            return 0.0
        knots.append(knot)
        previous = knot

    if stock <= knots[0]:
        a0 = a1 = 0
        ws = 0.0
    elif stock >= knots[-1]:
        a0 = a1 = M - 1
        ws = 0.0
    else:
        a0, a1 = 0, M - 1
        while a1 - a0 > 1:
            middle = (a0 + a1) // 2
            if knots[middle] <= stock:
                a0 = middle
            else:
                a1 = middle
        ws = (stock - knots[a0]) / (knots[a1] - knots[a0])

    base0 = offset + g0 * M
    base1 = offset + g1 * M
    value0 = (
        (1.0 - ws) * packed[base0 + a0]
        + ws * packed[base0 + a1]
    )
    value1 = (
        (1.0 - ws) * packed[base1 + a0]
        + ws * packed[base1 + a1]
    )
    encoded_value = (1.0 - wh) * value0 + wh * value1
    return float(unit) * min(255.0, max(0.0, encoded_value))


def _svd_cost(rows, fees, plan):
    # Rows contain variable shipping costs plus inventory opportunity costs.
    # Box charges are always for this order's actually used facilities.
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _svd_refine(rows, fees, initial, candidates, rounds):
    plan = tuple(initial)
    value = _svd_cost(rows, fees, plan)

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(plan):
            groups.setdefault(k, []).append(a)

        best_plan, best_value = plan, value

        # Best single-item reassignment, including opening and closing fees.
        best_delta = 0.0
        best_move = None
        for a, old in enumerate(plan):
            old_variable = rows[a][old]
            closing_credit = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - old_variable - closing_credit
                if k not in groups:
                    delta += fees[k]
                if delta < best_delta - 1e-10:
                    best_delta = delta
                    best_move = (a, k)

        if best_move is not None:
            proposal = list(plan)
            proposal[best_move[0]] = best_move[1]
            proposal = tuple(proposal)
            proposal_value = _svd_cost(rows, fees, proposal)
            if proposal_value < best_value - 1e-10:
                best_plan, best_value = proposal, proposal_value

        # Open or consolidate into a target facility. For each source group,
        # consider selective transfers and transferring the whole group to
        # eliminate its box fee. The target's fee is charged by _svd_cost.
        for target in candidates:
            proposal = list(plan)
            changed = False

            for old, indices in groups.items():
                if old == target:
                    continue
                eligible = [
                    (a, rows[a][target] - rows[a][old])
                    for a in indices if target in rows[a]
                ]
                if not eligible:
                    continue

                negative = [(a, delta) for a, delta in eligible if delta < 0.0]
                chosen = [a for a, _ in negative]
                chosen_delta = sum(delta for _, delta in negative)
                if len(chosen) == len(indices):
                    chosen_delta -= fees[old]
                if chosen_delta >= 0.0:
                    chosen = []
                    chosen_delta = 0.0

                # With a negative box fee, retaining one item at the old
                # facility can be preferable to closing it.
                if (
                    fees[old] < 0.0
                    and len(negative) == len(indices)
                    and len(indices) > 1
                ):
                    leave = max(negative, key=lambda entry: entry[1])[0]
                    partial_delta = sum(
                        delta for a, delta in negative if a != leave
                    )
                    if partial_delta < chosen_delta:
                        chosen = [a for a, _ in negative if a != leave]
                        chosen_delta = partial_delta

                if len(eligible) == len(indices):
                    full_delta = sum(delta for _, delta in eligible) - fees[old]
                    if full_delta < chosen_delta:
                        chosen = list(indices)

                for a in chosen:
                    proposal[a] = target
                    changed = True

            if changed:
                proposal = tuple(proposal)
                proposal_value = _svd_cost(rows, fees, proposal)
                if proposal_value < best_value - 1e-10:
                    best_plan, best_value = proposal, proposal_value

        # Close an expensive box and distribute its items among other open
        # facilities, optionally opening fallback with its full box charge.
        closures = sorted(groups, key=lambda k: (-fees[k], k))[:24]
        for closed in closures:
            allowed = set(groups)
            allowed.remove(closed)
            if closed != 0:
                allowed.add(0)

            proposal = list(plan)
            feasible = True
            for a in groups[closed]:
                alternatives = [k for k in allowed if k in rows[a]]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)

            if feasible:
                proposal = tuple(proposal)
                proposal_value = _svd_cost(rows, fees, proposal)
                if proposal_value < best_value - 1e-10:
                    best_plan, best_value = proposal, proposal_value

        if best_plan == plan:
            break
        plan, value = best_plan, best_value

    return plan, value


def _svd_solve(rows, fees):
    m = len(rows)
    if m == 0:
        return ()
    if m == 1:
        row = rows[0]
        return (min(row, key=lambda k: row[k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    edges = sum(len(row) for row in rows)
    infinity = float("inf")

    facility_work = (1 << nf) * edges if nf <= 12 else infinity
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )
    exact_budget = 120000

    # Exact DP over the facilities actually used by this order. This also
    # supports negative box fees without charging unused facilities.
    if facility_work <= exact_budget and facility_work <= partition_work:
        facility_bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (value, plan) in states.items():
                for k, variable in row.items():
                    bit = facility_bits[k]
                    next_mask = mask | bit
                    candidate = value + variable
                    if not mask & bit:
                        candidate += fees[k]
                    incumbent = following.get(next_mask)
                    if incumbent is None or candidate < incumbent[0]:
                        following[next_mask] = (candidate, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # Exact item-subset partition DP for nonnegative fees. A facility's groups
    # can always be merged, so an optimal partition exists with one group per
    # used facility and precisely one box charge for that facility.
    if partition_work <= exact_budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = 0
            column = [0.0] * m
            for a, row in enumerate(rows):
                if k in row:
                    available |= 1 << a
                    column[a] = row[k]

            sums = [0.0] * size
            for mask in range(1, size):
                if mask & ~available:
                    continue
                bit = mask & -mask
                sums[mask] = sums[mask ^ bit] + column[bit_index[bit]]
                candidate = sums[mask] + fees[k]
                if candidate < group_cost[mask]:
                    group_cost[mask] = candidate
                    group_facility[mask] = k

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            rest = mask ^ root
            subset = rest
            while True:
                group = subset | root
                candidate = group_cost[group] + values[mask ^ group]
                if candidate < values[mask]:
                    values[mask] = candidate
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

    # Bounded multi-start order-level search for larger configurations.
    fallback = (0,) * m
    variable = tuple(min(row, key=row.get) for row in rows)
    fee_seed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    seed_costs = {}
    for plan in (fallback, variable, fee_seed):
        seed_costs[plan] = _svd_cost(rows, fees, plan)

    ranking = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        full_value = _svd_cost(rows, fees, full)
        selective_value = _svd_cost(rows, fees, selective)
        ranking.append((min(full_value, selective_value), k))
        seed_costs[full] = full_value
        seed_costs[selective] = selective_value
        if len(seed_costs) > 6:
            seed_costs = dict(
                sorted(seed_costs.items(), key=lambda entry: entry[1])[:6]
            )

    ranked_seeds = sorted(
        ((value, plan) for plan, value in seed_costs.items())
    )
    best_value, best_plan = ranked_seeds[0]
    ranking.sort()

    pool = {0}
    for _, k in ranking[:24]:
        pool.add(k)
    for plan in (best_plan, variable):
        for k in plan:
            if len(pool) < 40:
                pool.add(k)
    candidates = tuple(sorted(pool))

    starts = [best_plan]
    if variable not in starts:
        starts.append(variable)
    for _, plan in ranked_seeds[1:]:
        if plan not in starts:
            starts.append(plan)
        if len(starts) >= 3:
            break

    estimated_work = edges + m * (
        2 * len(candidates) + min(nf, m) + 24
    )
    rounds = max(
        1, min(6, 240000 // max(1, len(starts) * estimated_work))
    )
    for start in starts:
        plan, value = _svd_refine(rows, fees, start, candidates, rounds)
        if value < best_value:
            best_plan, best_value = plan, value

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    T = int(T)
    h = max(0, T - int(t) - 1)

    # Recovery is restricted to malformed artifact access. Valid artifacts
    # always feed their decoded opportunity costs into the same optimizer.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None
    context = _svd_context(data, h, T, K, I)

    if not items:
        return {}

    fees = [float(inst.b[k, j]) for k in range(K)]
    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            stock = float(S[k, i])
            if stock >= 1.0:
                bid = _svd_bid(context, k * I + i, stock, h)
                row[k] = float(inst.c[k, i, j]) + bid
        rows.append(row)

    plan = _svd_solve(rows, fees)
    return {i: int(plan[a]) for a, i in enumerate(items)}