# DISPATCH_STRATEGY: Use the artifact's remaining-horizon, log-interpolated
# inventory bids as opportunity costs in a stock-feasible order-level optimizer.
# Charge shipping plus one box fee per facility actually used by this order.
# Solve small routing problems exactly; use bounded local search for larger ones.
# Missing or structurally invalid artifacts explicitly degrade to zero future bids.
# Real facilities are eligible only when live inventory is at least one whole unit.

def _od_log_positive(x):
    """Natural logarithm of a finite positive float, without external imports."""
    mantissa, exponent = float(x).hex().split("p")
    m = float.fromhex(mantissa)
    e = int(exponent)
    while m < 1.0:
        m *= 2.0
        e -= 1
    z = (m - 1.0) / (m + 1.0)
    z2 = z * z
    power = z
    total = 0.0
    for denominator in range(1, 34, 2):
        total += power / denominator
        power *= z2
    return e * 0.6931471805599453 + 2.0 * total


def _od_read_artifact(data, K, I):
    if not isinstance(data, dict) or len(data) != 5:
        return None
    schema = data.get("schema")
    if type(schema) is not str or schema != "whole_unit_bid_curve_v2":
        return None

    grid = data.get("capacity_multipliers")
    resource_ids = data.get("resource_ids")
    unit = data.get("price_unit")
    packed = data.get("bid_u16le")
    infinity = float("inf")

    if type(grid) is not tuple or not (1 <= len(grid) <= 64):
        return None
    if type(resource_ids) is not tuple or len(resource_ids) > 9000:
        return None
    if type(unit) is not float or not (0.0 < unit < infinity):
        return None
    if not (unit * 65535.0 < infinity):
        return None
    if type(packed) is not bytes:
        return None

    G, N = len(grid), len(resource_ids)
    if len(packed) != 2 * G * N:
        return None

    previous = 0.0
    logs = []
    for multiplier in grid:
        if type(multiplier) is not float:
            return None
        if not (previous < multiplier < infinity):
            return None
        logarithm = _od_log_positive(multiplier)
        if logs and not (logs[-1] < logarithm):
            return None
        logs.append(logarithm)
        previous = multiplier

    positions = {}
    previous = I - 1
    for n, resource in enumerate(resource_ids):
        if type(resource) is not int:
            return None
        if not (previous < resource < K * I):
            return None
        positions[resource] = n
        previous = resource

    return grid, logs, positions, unit, packed, N


def _od_plan_value(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _od_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = tuple(sorted(fees))
    nf = len(facilities)
    infinity = float("inf")
    work_limit = 60000

    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= work_limit and mask_work <= partition_work:
        # This mask is local to the current order; no activation persists.
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (cost, plan) in states.items():
                for k, variable_cost in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable_cost
                    if not (mask & bit):
                        value += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or value < incumbent[0]:
                        next_states[new_mask] = (value, plan + (k,))
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= work_limit:
        # With nonnegative fees, groups using the same facility can be
        # merged without increasing cost, so item-partition DP is exact.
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
            best_value = infinity
            best_group = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_value:
                    best_value, best_group = value, group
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
                bit = remaining & -remaining
                plan[bit_index[bit]] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Polynomial-size candidate generation and a fixed number of search rounds.
    best_plan = (0,) * m
    best_cost = _od_plan_value(rows, fees, best_plan)
    variable_plan = tuple(min(row, key=row.get) for row in rows)
    value = _od_plan_value(rows, fees, variable_plan)
    if value < best_cost:
        best_plan, best_cost = variable_plan, value

    ranked = []
    for k in facilities:
        consolidated = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        facility_value = infinity
        for proposal in (consolidated, selective):
            value = _od_plan_value(rows, fees, proposal)
            facility_value = min(facility_value, value)
            if value < best_cost:
                best_plan, best_cost = proposal, value
        ranked.append((facility_value, k))
    ranked.sort()
    preferred = {k for _, k in ranked[:24]}
    preferred.add(0)

    for _ in range(8):
        current = best_plan
        current_cost = best_cost
        counts = {}
        for k in current:
            counts[k] = counts.get(k, 0) + 1

        # Single-item moves include both opening and closing box-fee changes.
        move = None
        move_value = best_cost
        for a, old_k in enumerate(current):
            for new_k, variable_cost in rows[a].items():
                if new_k == old_k:
                    continue
                delta = variable_cost - rows[a][old_k]
                if new_k not in counts:
                    delta += fees[new_k]
                if counts[old_k] == 1:
                    delta -= fees[old_k]
                value = current_cost + delta
                if value < move_value - 1e-10:
                    move_value = value
                    move = (a, new_k)

        if move is not None:
            proposal = list(current)
            proposal[move[0]] = move[1]
            proposal = tuple(proposal)
            value = _od_plan_value(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_plan, best_cost = proposal, value

        used_ranked = sorted(counts, key=lambda k: (-fees[k], k))
        proposed_facilities = preferred | set(used_ranked[:16])

        # Whole-order consolidation can justify a box fee that no isolated
        # item move would justify.
        for k in sorted(proposed_facilities):
            consolidated = tuple(
                k if k in row else current[a]
                for a, row in enumerate(rows)
            )
            selective = tuple(
                k if k in row and row[k] < row[current[a]] else current[a]
                for a, row in enumerate(rows)
            )
            for proposal in (consolidated, selective):
                value = _od_plan_value(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        for closed in used_ranked[:24]:
            allowed = (set(counts) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a, old_k in enumerate(current):
                if old_k != closed:
                    continue
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _od_plan_value(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        if best_plan == current:
            break

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    items = tuple(int(i) for i in inst.order_types[q])

    # Expected interface/data failures have an explicit immediate-cost mode.
    # A valid artifact is always used, rather than replaced by that mode.
    try:
        data = artifact_data(artifact, default=None)
    except (TypeError, ValueError, AttributeError, KeyError, IndexError):
        data = None
    guidance = _od_read_artifact(data, K, I)

    if not items:
        return {}

    h = max(0, int(T) - int(t) - 1)
    horizon = max(0.0, float(inst.T))
    infinity = float("inf")
    if guidance is not None:
        grid, grid_logs, positions, unit, packed, N = guidance

    rows = []
    facilities = {0}
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            live_stock = float(S[k, i])
            # Positive fractional leftovers cannot ship a complete item.
            if not (live_stock >= 1.0):
                continue

            bid = 0.0
            if guidance is not None and h > 0:
                column = positions.get(k * I + i)
                initial_stock = float(inst.S[k, i])
                if (
                    column is not None
                    and 1.0 <= initial_stock < infinity
                    and live_stock < infinity
                ):
                    u = max(0, int(live_stock))
                    U = int(initial_stock)
                    x = (u / U) * (horizon / h)

                    if x <= grid[0]:
                        lo = hi = 0
                        weight = 0.0
                    elif x >= grid[-1]:
                        lo = hi = len(grid) - 1
                        weight = 0.0
                    else:
                        lo, hi = 0, len(grid) - 1
                        while hi - lo > 1:
                            middle = (lo + hi) // 2
                            if grid[middle] <= x:
                                lo = middle
                            else:
                                hi = middle
                        weight = (
                            (_od_log_positive(x) - grid_logs[lo])
                            / (grid_logs[hi] - grid_logs[lo])
                        )
                        weight = min(1.0, max(0.0, weight))

                    offset = 2 * (lo * N + column)
                    lower = packed[offset] + 256 * packed[offset + 1]
                    if hi == lo:
                        bid = unit * lower
                    else:
                        offset = 2 * (hi * N + column)
                        upper = packed[offset] + 256 * packed[offset + 1]
                        bid = unit * (
                            (1.0 - weight) * lower + weight * upper
                        )

            # Unlisted resources and infinite stocks have zero inventory bid.
            # At h == 0 every bid is zero, including listed resources.
            row[k] = float(inst.c[k, i, j]) + bid
            facilities.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _od_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}