# DISPATCH_STRATEGY: Use the artifact's inventory-value curves as the primary
# opportunity-cost signal. Stochastically smooth them using finite-horizon,
# discrete-stock order-statistic queries, with a small entropy-bias haircut.
# Optimize complete orders using shipping costs plus these bids and exactly
# one box fee per used facility, including fallback. Missing or structurally
# invalid artifacts explicitly use zero bids in the same order-level optimizer.

def _sb_log(x):
    exponent = 0
    while x > 1.5:
        x *= 0.5
        exponent += 1
    while x < 0.75:
        x *= 2.0
        exponent -= 1
    z = (x - 1.0) / (x + 1.0)
    z2 = z * z
    term = z
    result = z
    for denominator in range(3, 26, 2):
        term *= z2
        result += term / denominator
    return 2.0 * result + exponent * 0.6931471805599453


def _sb_unpack(data, K, I):
    if not isinstance(data, dict):
        return None
    if data.get("schema") != "stock_bid_curve_v1":
        return None

    grid = data.get("capacity_multipliers")
    ids = data.get("resource_ids")
    unit = data.get("price_unit")
    packed = data.get("bid_u16le")

    if not isinstance(grid, (tuple, list)):
        return None
    if not isinstance(ids, (tuple, list)):
        return None
    if not isinstance(packed, (bytes, bytearray)):
        return None
    if not isinstance(unit, (int, float)):
        return None
    if not (0.0 < unit <= 1e300):
        return None

    G, N = len(grid), len(ids)
    if not (1 <= G <= 64) or N > 10000:
        return None
    if len(packed) != 2 * G * N:
        return None

    logs = []
    previous = 0.0
    for value in grid:
        if not isinstance(value, (int, float)):
            return None
        if not (previous < value <= 1e300):
            return None
        previous = float(value)
        logs.append(_sb_log(previous))

    columns = {}
    previous = -1
    for n, resource in enumerate(ids):
        if type(resource) is not int:
            return None
        if not (previous < resource and I <= resource < K * I):
            return None
        previous = resource
        columns[resource] = n

    return tuple(logs), columns, float(unit), packed, N


def _sb_bid(guidance, column, log_scale, stock, h, rank_cache):
    # At most h future orders can consume this resource. Inventory exceeding
    # that count has no opportunity cost, regardless of the fitted curve.
    if h <= 0 or stock > h:
        return 0.0

    s = max(1, int(stock))
    samples = rank_cache.get(s)
    if samples is None:
        # If a fluid marginal-value layer has implied per-period demand r,
        # its stochastic marginal value is weighted by P(Binomial(h,r)>=s).
        # This equals P(Beta(s,h-s+1)<=r). Thus averaging the original curve
        # at x = inst.T * Beta(s,h-s+1) / initial_stock performs the lift.
        #
        # Seven-point probability quadrature; boundary beta quantiles are
        # exact, and interior quantiles use a Wilson-Hilferty approximation.
        quadrature = (
            (0.0254460438286208, 0.0647424830844349, -1.9524),
            (0.1292344072003028, 0.1398526957446383, -1.1300),
            (0.2970774243113014, 0.1909150252525595, -0.5328),
            (0.5,                0.2089795918367347,  0.0),
            (0.7029225756886986, 0.1909150252525595,  0.5328),
            (0.8707655927996972, 0.1398526957446383,  1.1300),
            (0.9745539561713792, 0.0647424830844349,  1.9524),
        )
        a = float(s)
        b = float(h - s + 1)
        samples = []

        for probability, weight, normal in quadrature:
            if s == 1:
                beta = 1.0 - (1.0 - probability) ** (1.0 / b)
                if beta <= 0.0:
                    beta = -_sb_log(1.0 - probability) / b
            elif h - s + 1 == 1:
                beta = probability ** (1.0 / a)
            else:
                reflected = a > b
                aa, bb = (b, a) if reflected else (a, b)
                z = -normal if reflected else normal
                va = 1.0 / (9.0 * aa)
                vb = 1.0 / (9.0 * bb)
                ma = 1.0 - va
                mb = 1.0 - vb
                radicand = (
                    mb * mb * va + ma * ma * vb - z * z * va * vb
                )
                ratio = (
                    ma * mb + z * max(0.0, radicand) ** 0.5
                ) / (mb * mb - z * z * vb)
                ratio = max(1e-100, ratio)
                numerator = aa * ratio * ratio * ratio
                beta = numerator / (bb + numerator)
                if reflected:
                    beta = 1.0 - beta

            beta = min(1.0, max(1e-300, beta))
            samples.append((_sb_log(beta), weight))

        samples = tuple(samples)
        rank_cache[s] = samples

    log_grid, columns, unit, packed, N = guidance
    G = len(log_grid)
    prices = []
    for g in range(G):
        offset = 2 * (g * N + column)
        code = packed[offset] + 256 * packed[offset + 1]
        prices.append(min(1e300, unit * code))

    if not any(prices):
        return 0.0

    result = 0.0
    for log_beta, probability_weight in samples:
        x = log_scale + log_beta
        if x <= log_grid[0]:
            price = prices[0]
        elif x >= log_grid[-1]:
            price = prices[-1]
        else:
            upper = 1
            while log_grid[upper] < x:
                upper += 1
            lower = upper - 1
            width = log_grid[upper] - log_grid[lower]
            fraction = (
                (x - log_grid[lower]) / width if width > 1e-15 else 0.5
            )
            fraction = min(1.0, max(0.0, fraction))
            price = (
                (1.0 - fraction) * prices[lower]
                + fraction * prices[upper]
            )
        result += probability_weight * price

    return max(0.0, result)


def _sb_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _sb_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    limit = 240000

    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 13 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= limit and facility_work <= partition_work:
        # These masks are local to the current order, never usage history.
        bits = {k: 1 << n for n, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (old_value, old_plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = old_value + variable
                    if not (mask & bit):
                        value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        next_states[new_mask] = (
                            value, old_plan + (k,)
                        )
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= limit:
        # Exact for nonnegative fees: groups assigned to the same facility
        # can be merged, so an optimal partition pays each used box once.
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
            subset = mask ^ root
            remainder = subset
            best = infinity
            chosen = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best
            choices[mask] = chosen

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

    # Bounded multi-seed search for larger orders.
    variable_plan = tuple(min(row, key=row.get) for row in rows)
    best_plan = variable_plan
    best_value = _sb_cost(rows, fees, best_plan)
    fallback_plan = (0,) * m
    value = _sb_cost(rows, fees, fallback_plan)
    if value < best_value:
        best_plan, best_value = fallback_plan, value

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        full_value = _sb_cost(rows, fees, full)
        selective_value = _sb_cost(rows, fees, selective)
        ranked.append((min(full_value, selective_value), k))
        if full_value < best_value:
            best_plan, best_value = full, full_value
        if selective_value < best_value:
            best_plan, best_value = selective, selective_value

    ranked.sort()
    rank = {k: a for a, (_, k) in enumerate(ranked)}
    if nf <= 64:
        candidates = facilities
    else:
        proposed = {k for _, k in ranked[:32]}
        proposed.update(variable_plan)
        proposed.update(best_plan)
        used = set(best_plan)
        candidates = [0] + sorted(
            proposed - {0},
            key=lambda k: (k not in used, rank[k], k),
        )[:63]

    rounds = max(
        1, min(6, 180000 // max(1, m * len(candidates) * (m + 4)))
    )
    for iteration in range(rounds):
        current = best_plan
        current_value = best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Exact single-item deltas include introduction and removal of boxes.
        for a, old_k in enumerate(current):
            for k in candidates:
                if k == old_k or k not in rows[a]:
                    continue
                delta = rows[a][k] - rows[a][old_k]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old_k]) == 1:
                    delta -= fees[old_k]
                if current_value + delta < best_value - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _sb_cost(rows, fees, proposal)
                    if value < best_value - 1e-10:
                        best_plan, best_value = proposal, value

        # Selective consolidation can close several source boxes together.
        for k in candidates:
            proposal = list(current)
            for old_k, indices in groups.items():
                if old_k == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old_k])
                    for a in indices if k in rows[a]
                ]
                if not eligible:
                    continue

                moved = [a for a, delta in eligible if delta < 0.0]
                partial_delta = sum(
                    delta for _, delta in eligible if delta < 0.0
                )
                if len(moved) == len(indices):
                    partial_delta -= fees[old_k]

                selected = moved
                selected_delta = partial_delta
                if selected_delta >= 0.0:
                    selected, selected_delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = (
                        sum(delta for _, delta in eligible) - fees[old_k]
                    )
                    if full_delta < selected_delta:
                        selected = indices
                        selected_delta = full_delta

                    if fees[old_k] < 0.0 and len(moved) == len(indices):
                        leave_a, leave_delta = max(
                            eligible, key=lambda entry: entry[1]
                        )
                        retained_delta = (
                            sum(delta for _, delta in eligible) - leave_delta
                        )
                        if retained_delta < selected_delta:
                            selected = [a for a in indices if a != leave_a]

                for a in selected:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _sb_cost(rows, fees, proposal)
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

        # Facility exchanges allow a closed box's items to split among
        # existing boxes and one new box, with complete-order reassignment.
        # All proposals are evaluated using actual used facilities only.
        opening_candidates = sorted(
            candidates, key=lambda k: (k not in groups, rank[k])
        )[:20]
        base = set(sorted(groups, key=lambda k: rank[k])[:32])
        base.add(0)

        for opened in opening_candidates:
            allowed = base | {opened}
            first = []
            second = []
            for row in rows:
                first_k = second_k = -1
                first_value = second_value = infinity
                for k in allowed:
                    if k not in row:
                        continue
                    variable = row[k]
                    if variable < first_value:
                        second_k, second_value = first_k, first_value
                        first_k, first_value = k, variable
                    elif variable < second_value:
                        second_k, second_value = k, variable
                first.append(first_k)
                second.append(second_k)

            proposal = tuple(first)
            value = _sb_cost(rows, fees, proposal)
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

            closing_candidates = sorted(
                set(first), key=lambda k: (-fees[k], rank[k])
            )[:24]
            for closed in closing_candidates:
                proposal = tuple(
                    second[a] if k == closed else k
                    for a, k in enumerate(first)
                )
                if -1 in proposal:
                    continue
                value = _sb_cost(rows, fees, proposal)
                if value < best_value - 1e-10:
                    best_plan, best_value = proposal, value

        if best_plan == current:
            break

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    guidance = _sb_unpack(data, K, I)

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    h = max(0, int(T) - int(t) - 1)
    fees = [float(inst.b[k, j]) for k in range(K)]
    use_bids = guidance is not None and h > 0 and float(inst.T) > 0.0

    # These caches exist only during this call, never across orders.
    rank_cache = {}
    scale_cache = {}
    if use_bids:
        columns = guidance[1]
        log_horizon = _sb_log(float(inst.T))

    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            stock = float(S[k, i])
            if not (stock > 0.0):
                continue

            bid = 0.0
            if use_bids and stock <= h:
                column = columns.get(k * I + i)
                initial = float(inst.S[k, i])
                if column is not None and 0.0 < initial <= 1e300:
                    log_scale = scale_cache.get(initial)
                    if log_scale is None:
                        log_scale = log_horizon - _sb_log(initial)
                        scale_cache[initial] = log_scale
                    bid = _sb_bid(
                        guidance, column, log_scale, stock, h, rank_cache
                    )

            # Correct a little of the entropy/relaxation optimism without
            # changing any shipping or per-order box charge.
            row[k] = float(inst.c[k, i, j]) + 0.98 * bid
        rows.append(row)

    plan = _sb_route(rows, fees)
    return {i: int(plan[a]) for a, i in enumerate(items)}