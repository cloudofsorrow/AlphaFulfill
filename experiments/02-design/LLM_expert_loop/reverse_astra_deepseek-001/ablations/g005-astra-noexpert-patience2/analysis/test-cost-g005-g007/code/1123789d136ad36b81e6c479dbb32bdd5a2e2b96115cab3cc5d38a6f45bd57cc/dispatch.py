# DISPATCH_STRATEGY: Add artifact-derived, remaining-horizon inventory bids to
# item shipping costs, then optimize the complete order with one box fee per
# actually used facility (including fallback). Use exact dynamic programming
# on small orders and bounded order-level local search otherwise. Real stock
# below one unit is never eligible. Invalid artifacts explicitly disable
# opportunity bids, not feasibility checks or per-order box accounting.

def _wc_log_positive(value):
    """Natural logarithm using only built-ins; value must be positive/finite."""
    numerator, denominator = float(value).as_integer_ratio()
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        mantissa = numerator / (denominator << exponent)
    else:
        mantissa = (numerator << (-exponent)) / denominator
    z = (mantissa - 1.0) / (mantissa + 1.0)
    z_squared = z * z
    term = z
    total = z
    for divisor in range(3, 30, 2):
        term *= z_squared
        total += term / divisor
    return exponent * 0.6931471805599453 + 2.0 * total


def _wc_read_artifact(artifact, K, I):
    # Missing or structurally corrupt guidance is explicitly distinguished
    # from a valid curve table, including a valid table with no retained IDs.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        return None

    if not isinstance(data, dict) or len(data) != 5:
        return None

    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "whole_unit_bid_curve_v2":
        return None

    grid = data.get("capacity_multipliers")
    resource_ids = data.get("resource_ids")
    unit = data.get("price_unit")
    packed = data.get("bid_u16le")

    if not isinstance(grid, tuple) or not (1 <= len(grid) <= 64):
        return None
    if not isinstance(resource_ids, tuple) or len(resource_ids) > 9000:
        return None
    if not isinstance(packed, bytes):
        return None

    infinity = float("inf")
    if type(unit) is not float or not (0.0 < unit < infinity):
        return None
    if not (unit * 65535.0 < infinity):
        return None

    previous = 0.0
    for multiplier in grid:
        if type(multiplier) is not float:
            return None
        if not (previous < multiplier < infinity):
            return None
        previous = multiplier

    N = len(resource_ids)
    if len(packed) != 2 * len(grid) * N:
        return None

    index = {}
    previous = -1
    for n, resource_id in enumerate(resource_ids):
        if type(resource_id) is not int:
            return None
        if not (I <= resource_id < K * I and resource_id > previous):
            return None
        index[resource_id] = n
        previous = resource_id

    log_grid = tuple(_wc_log_positive(x) for x in grid)
    return log_grid, index, unit, packed, N


def _wc_order_value(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _wc_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = tuple(sorted(fees))
    nf = len(facilities)
    edges = sum(len(row) for row in rows)
    infinity = float("inf")
    work_limit = 100000

    mask_work = (1 << nf) * edges if nf <= 14 else infinity
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= work_limit and mask_work <= partition_work:
        # This mask exists only while optimizing the current order.
        bits = {k: 1 << p for p, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (old_value, old_plan) in states.items():
                for k, item_value in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = old_value + item_value
                    if not (mask & bit):
                        value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        next_states[new_mask] = (value, old_plan + (k,))
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= work_limit:
        # With nonnegative fees, splitting a facility into repeated groups
        # cannot improve on merging those groups. Thus this partition DP
        # has the same optimum as complete-order facility assignment.
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_value = [infinity] * size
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
                if value < group_value[mask]:
                    group_value[mask] = value
                    group_facility[mask] = k

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            best = infinity
            chosen = mask
            while True:
                group = subset | root
                value = group_value[group] + values[mask ^ group]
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

    # Larger problems: score every proposal with exactly one fee per used
    # facility. Independent choices are seeds, not the final decision rule.
    best_plan = (0,) * m
    best_value = _wc_order_value(rows, fees, best_plan)
    variable_plan = tuple(min(row, key=row.get) for row in rows)
    fee_seed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    for plan in (variable_plan, fee_seed):
        value = _wc_order_value(rows, fees, plan)
        if value < best_value:
            best_plan, best_value = plan, value

    ranked = []
    for k in facilities:
        rank_value = infinity
        for base in ((0,) * m, variable_plan):
            plan = tuple(k if k in row else base[a]
                         for a, row in enumerate(rows))
            value = _wc_order_value(rows, fees, plan)
            rank_value = min(rank_value, value)
            if value < best_value:
                best_plan, best_value = plan, value
        ranked.append((rank_value, k))
    ranked.sort()

    targets = {k for _, k in ranked[:24]}
    targets.update(best_plan)
    targets.add(0)
    targets = tuple(sorted(targets))
    per_sweep_work = edges + 3 * len(targets) * m + 2 * m * m
    sweeps = max(1, min(6, 150000 // max(1, per_sweep_work)))

    for _ in range(sweeps):
        current = best_plan
        current_value = best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        # Best single reassignment, including both opening and closing fees.
        best_delta = 0.0
        best_move = None
        for a, old_k in enumerate(current):
            for new_k, new_item_value in rows[a].items():
                if new_k == old_k:
                    continue
                delta = new_item_value - rows[a][old_k]
                if new_k not in groups:
                    delta += fees[new_k]
                if len(groups[old_k]) == 1:
                    delta -= fees[old_k]
                if delta < best_delta:
                    best_delta = delta
                    best_move = (a, new_k)

        if best_move is not None:
            proposal = list(current)
            proposal[best_move[0]] = best_move[1]
            proposal = tuple(proposal)
            value = _wc_order_value(rows, fees, proposal)
            if value < best_value - 1e-10:
                best_plan, best_value = proposal, value

        for k in targets:
            consolidated = tuple(
                k if k in row else current[a]
                for a, row in enumerate(rows)
            )
            selective = [
                k if k in row and row[k] < row[current[a]] else current[a]
                for a, row in enumerate(rows)
            ]

            # A group can be worth moving even if some of its item costs
            # increase, because its old facility's box fee disappears.
            for old_k, positions in groups.items():
                if old_k == k:
                    continue
                remaining = [a for a in positions if selective[a] != k]
                if remaining and all(k in rows[a] for a in remaining):
                    extra = sum(
                        rows[a][k] - rows[a][old_k] for a in remaining
                    )
                    if extra < fees[old_k]:
                        for a in remaining:
                            selective[a] = k

            for proposal in (consolidated, tuple(selective)):
                value = _wc_order_value(rows, fees, proposal)
                if value < best_value - 1e-10:
                    best_plan, best_value = proposal, value

        # Close a used facility and redistribute its items among the
        # remaining used facilities and fallback.
        for closed, positions in groups.items():
            allowed = (set(groups) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a in positions:
                alternatives = [k for k in allowed if k in rows[a]]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _wc_order_value(rows, fees, proposal)
                if value < best_value - 1e-10:
                    best_plan, best_value = proposal, value

        if best_plan == current:
            break

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    curves = _wc_read_artifact(artifact, K, I)
    if not items:
        return {}

    h = max(0, int(T) - int(t) - 1)
    infinity = float("inf")
    use_curves = curves is not None and h > 0

    if use_curves:
        log_grid, resource_index, unit, packed, N = curves
        horizon = float(inst.T)
        if horizon > 0.0:
            log_horizon_ratio = (
                _wc_log_positive(horizon) - _wc_log_positive(h)
            )
        else:
            log_horizon_ratio = -infinity

    rows = []
    used_options = {0}
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            live_stock = S[k, i]
            # Fractional remainders cannot fulfill an indivisible item.
            if not (live_stock >= 1):
                continue

            bid = 0.0
            if use_curves and float(live_stock) != infinity:
                column = resource_index.get(k * I + i)
                initial_stock = inst.S[k, i]
                if (
                    column is not None
                    and initial_stock >= 1
                    and float(initial_stock) < infinity
                ):
                    U = int(live_stock)
                    U0 = int(initial_stock)
                    # Equivalent to log(U * inst.T / (U0 * h)), without
                    # multiplying large quantities. Both stocks are floored.
                    log_query = (
                        _wc_log_positive(U)
                        - _wc_log_positive(U0)
                        + log_horizon_ratio
                    )

                    if log_query <= log_grid[0]:
                        low = high = 0
                        weight = 0.0
                    elif log_query >= log_grid[-1]:
                        low = high = len(log_grid) - 1
                        weight = 0.0
                    else:
                        low, high = 0, len(log_grid) - 1
                        while high - low > 1:
                            middle = (low + high) // 2
                            if log_grid[middle] <= log_query:
                                low = middle
                            else:
                                high = middle
                        weight = (
                            (log_query - log_grid[low])
                            / (log_grid[high] - log_grid[low])
                        )

                    offset = 2 * (low * N + column)
                    low_code = packed[offset] + 256 * packed[offset + 1]
                    if high == low:
                        bid = unit * low_code
                    else:
                        offset = 2 * (high * N + column)
                        high_code = packed[offset] + 256 * packed[offset + 1]
                        bid = unit * (
                            (1.0 - weight) * low_code + weight * high_code
                        )

            # Unlisted and infinite-stock resources have zero bids. Their
            # routing eligibility is determined by live stock, not by IDs.
            row[k] = float(inst.c[k, i, j]) + bid
            used_options.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_options}
    plan = _wc_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}