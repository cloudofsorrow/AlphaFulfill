# DISPATCH_STRATEGY: Use exact one-unit differences of the artifact's joint
# live-inventory continuation envelopes at h=max(0,T-t-1), without rescaling.
# Minimize shipping plus these opportunity costs and fresh per-order box fees.
# Prune dominated facilities, solve small orders exactly by facility-subset or
# item-partition DP, and use incumbent-pruned, continuation-aware beam search
# with order-wide opening/closing/swapping moves for larger orders.
# Missing or invalid artifact records explicitly supply zero continuation value.

def _dispatch_opportunities(items, S, data, future, K):
    result = {}
    if future <= 0 or not isinstance(data, dict):
        return result
    schema = data.get("schema")
    if not isinstance(schema, str) or schema != "pooled_stochastic_values_v1":
        return result

    knots = data.get("horizon_knots")
    M = data.get("scenario_count")
    records = data.get("items")
    if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 32:
        return result
    if type(M) is not int or not 1 <= M <= 64:
        return result
    if not isinstance(records, (tuple, list)) or len(records) > 512:
        return result

    previous = 0
    for horizon in knots:
        if type(horizon) is not int or not previous < horizon <= int(inst.T):
            return result
        previous = horizon
    if knots[-1] != int(inst.T):
        return result

    h = min(future, knots[-1])
    upper = 0
    while knots[upper] < h:
        upper += 1
    lower = upper - 1
    low_h = knots[lower] if lower >= 0 else 0
    high_h = knots[upper]
    fraction = (h - low_h) / (high_h - low_h)
    low_weight = (1.0 - fraction) * low_h
    high_weight = fraction * high_h

    wanted = set(items)
    infinity = float("inf")
    H = len(knots)

    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 5:
            continue
        item, facilities, unit, B, packed = record
        if type(item) is not int or item not in wanted or item in result:
            continue
        if not isinstance(facilities, (tuple, list)):
            continue
        F = len(facilities)
        if not 1 <= F < K:
            continue
        if any(type(k) is not int or not 1 <= k < K for k in facilities):
            continue
        if len(set(facilities)) != F:
            continue
        if type(unit) is not float or not 0.0 < unit < infinity:
            continue
        if not unit * 65535.0 < infinity:
            continue
        if type(B) is not int or not 1 <= B <= 48:
            continue
        if not isinstance(packed, (bytes, bytearray)):
            continue

        stride = F + H * M
        if len(packed) != 2 * B * stride or len(packed) > 220000:
            continue

        stocks = [float(S[k, item]) for k in facilities]
        if any(not 0.0 <= stock < infinity for stock in stocks):
            continue

        slopes = []
        values = []
        valid = True
        for cut in range(B):
            start = 2 * cut * stride
            codes = [
                packed[start + 2 * a] | (packed[start + 2 * a + 1] << 8)
                for a in range(F)
            ]
            inventory_term = sum(codes[a] * stocks[a] for a in range(F))
            if not inventory_term < infinity:
                valid = False
                break

            high_offset = start + 2 * (F + upper * M)
            low_offset = start + 2 * (F + lower * M)
            workloads = []
            for m in range(M):
                offset = high_offset + 2 * m
                code = packed[offset] | (packed[offset + 1] << 8)
                intercept = high_weight * code
                if lower >= 0 and low_weight:
                    offset = low_offset + 2 * m
                    code = packed[offset] | (packed[offset + 1] << 8)
                    intercept += low_weight * code
                value = inventory_term + intercept
                if not value < infinity:
                    valid = False
                    break
                workloads.append(value)
            if not valid:
                break
            slopes.append(codes)
            values.append(workloads)

        if not valid:
            continue

        base = [min(values[l][m] for l in range(B)) for m in range(M)]
        gaps = [[values[l][m] - base[m] for m in range(M)] for l in range(B)]

        prices = {}
        for a, k in enumerate(facilities):
            if stocks[a] < 1.0:
                continue
            # This recomputes the minimum after decrementing inventory:
            # min(v) - min(v-p) = max_l(p_l - (v_l-min(v))).
            # Inactive cuts therefore participate in every finite difference.
            decrement = sum(
                max(slopes[l][a] - gaps[l][m] for l in range(B))
                for m in range(M)
            ) / M
            price = unit * max(0.0, decrement)
            if not 0.0 <= price < infinity:
                valid = False
                break
            prices[k] = price
        if valid:
            result[item] = prices

    return result


def _dispatch_value(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _dispatch_polish(rows, fees, start, targets, rounds):
    current = tuple(start)
    current_cost = _dispatch_value(rows, fees, current)
    n = len(rows)
    infinity = float("inf")

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        next_plan, next_cost = current, current_cost

        # Individual moves also handle unusual negative box fees correctly.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                change = variable - rows[a][old]
                if len(groups[old]) == 1:
                    change -= fees[old]
                if k not in groups:
                    change += fees[k]
                if current_cost + change < next_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _dispatch_value(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

        candidates = tuple(dict.fromkeys(tuple(targets) + tuple(groups)))

        # An opening may be worthwhile only when several existing shipments
        # consolidate at once. Closing fees belong to this order alone.
        for target in candidates:
            proposal = list(current)
            for old, indices in groups.items():
                if old == target:
                    continue
                eligible = [
                    (a, rows[a][target] - rows[a][old])
                    for a in indices if target in rows[a]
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
                    proposal[a] = target
            proposal = tuple(proposal)
            value = _dispatch_value(rows, fees, proposal)
            if value < next_cost - 1e-10:
                next_plan, next_cost = proposal, value

        # Reoptimize ALL item assignments after opening, closing, or swapping
        # a facility. This permits a closed facility's items to split among
        # multiple survivors, including a newly opened replacement.
        first = []
        second = []
        for row in rows:
            choices = sorted((row[k], k) for k in groups if k in row)
            first.append(choices[0])
            second.append(choices[1] if len(choices) > 1 else (infinity, -1))

        closures = sorted(groups, key=lambda k: (-fees[k], k))[:32]
        new_targets = [k for k in targets if k not in groups]
        target_limit = max(1, min(24, 24000 // max(1, n * len(closures))))
        new_targets = new_targets[:target_limit]

        for closed in [None] + closures:
            for opened in [None] + new_targets:
                proposal = []
                feasible = True
                for a, row in enumerate(rows):
                    variable, k = first[a]
                    if k == closed:
                        variable, k = second[a]
                    if opened is not None and opened in row:
                        alternative = row[opened]
                        if alternative < variable:
                            variable, k = alternative, opened
                    if k < 0:
                        feasible = False
                        break
                    proposal.append(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _dispatch_value(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

        if next_cost >= current_cost - 1e-10:
            break
        current, current_cost = next_plan, next_cost

    return current_cost, current


def _dispatch_route(rows, fees):
    n = len(rows)
    if n == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    infinity = float("inf")
    facilities = sorted({k for row in rows for k in row})
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    # Safe order-specific dominance uses artifact-adjusted variable costs.
    # With nonnegative fees, replacing every use of a dominated facility
    # cannot increase either variable costs or the order's box charges.
    if nonnegative and n * len(facilities) ** 2 <= 100000:
        coverage = {
            k: tuple(a for a, row in enumerate(rows) if k in row)
            for k in facilities
        }
        ordered = sorted(
            facilities,
            key=lambda k: (
                fees[k],
                -len(coverage[k]),
                sum(rows[a][k] for a in coverage[k]),
                k,
            ),
        )
        retained = []
        for k in ordered:
            dominated = False
            for other in retained:
                if fees[other] > fees[k]:
                    continue
                if len(coverage[other]) < len(coverage[k]):
                    continue
                if all(
                    other in rows[a] and rows[a][other] <= rows[a][k]
                    for a in coverage[k]
                ):
                    dominated = True
                    break
            if not dominated:
                retained.append(k)
        if len(retained) != len(facilities):
            keep = set(retained)
            rows = [
                {k: value for k, value in row.items() if k in keep}
                for row in rows
            ]
            facilities = sorted(retained)

    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * n

    choices_count = sum(len(row) for row in rows)
    exact_budget = 480000
    facility_work = (
        (n + 1) * (1 << nf)
        if nonnegative and nf <= 18 else infinity
    )
    partition_work = (
        nf * (1 << n) + (3 ** n) // 2
        if nonnegative and n <= 12 else infinity
    )

    # Enumerating available facility sets costs O(n*2^nf), rather than
    # O(n*nf*2^nf) for assignment-mask DP. Nonnegative fees make this exact:
    # an optimal subset never needs to pay for an unused positive-fee box.
    if facility_work <= min(exact_budget, partition_work):
        size = 1 << nf
        bit_index = {1 << a: a for a in range(nf)}
        parent = [0] * size
        added = [0] * size
        totals = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            p = mask ^ bit
            a = bit_index[bit]
            parent[mask] = p
            added[mask] = a
            totals[mask] = totals[p] + fees[facilities[a]]

        for row in rows:
            column = [row.get(k, infinity) for k in facilities]
            minima = [infinity] * size
            for mask in range(1, size):
                old = minima[parent[mask]]
                new = column[added[mask]]
                value = old if old <= new else new
                minima[mask] = value
                totals[mask] += value

        best_mask = min(range(1, size), key=totals.__getitem__)
        available = [
            k for a, k in enumerate(facilities) if best_mask & (1 << a)
        ]
        return tuple(
            min((k for k in available if k in row), key=row.get)
            for row in rows
        )

    if partition_work <= exact_budget:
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
            best = group_cost[mask]
            chosen = mask
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            while subset:
                subset = (subset - 1) & remainder
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
            values[mask] = best
            choices[mask] = chosen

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

    bits = {k: 1 << a for a, k in enumerate(facilities)}

    # Unlike facility-set enumeration, this assignment DP remains exact
    # when box fees are negative: a fee is earned only by an actual shipment.
    if not nonnegative and nf <= 14 and (1 << nf) * choices_count <= 240000:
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
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(
        min(row, key=lambda k: row[k] + fees[k]) for row in rows
    )
    outside = tuple(0 if 0 in row else boxed[a] for a, row in enumerate(rows))
    seeds = []
    seen = set()
    for plan in (independent, boxed, outside):
        if plan not in seen:
            seen.add(plan)
            seeds.append((_dispatch_value(rows, fees, plan), plan))

    ranked = []
    for k in facilities:
        full = tuple(k if k in row else outside[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[outside[a]] else outside[a]
            for a, row in enumerate(rows)
        )
        anchored = tuple(
            k if k in row else independent[a] for a, row in enumerate(rows)
        )
        score = infinity
        for plan in (full, selective, anchored):
            value = _dispatch_value(rows, fees, plan)
            score = min(score, value)
            if plan not in seen:
                seen.add(plan)
                seeds.append((value, plan))
        ranked.append((score, k))
        seeds.sort()
        del seeds[8:]

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])

    # Two-facility seeds escape cases where neither opening is beneficial
    # by itself, but together they cover complementary portions of the order.
    pair_targets = targets[:10]
    if n * len(pair_targets) ** 2 <= 20000:
        for x, k in enumerate(pair_targets):
            for other in pair_targets[x + 1:]:
                forced = []
                selective = []
                for a, row in enumerate(rows):
                    available = [z for z in (k, other) if z in row]
                    chosen = min(available, key=row.get) if available else outside[a]
                    forced.append(chosen)
                    selective.append(
                        chosen if row[chosen] < row[outside[a]] else outside[a]
                    )
                for candidate in (forced, selective):
                    plan = tuple(candidate)
                    if plan not in seen:
                        seen.add(plan)
                        seeds.append((_dispatch_value(rows, fees, plan), plan))
                seeds.sort()
                del seeds[8:]

    seeds.sort()
    best_cost, best_plan = seeds[0]
    round_work = choices_count + n * max(1, len(targets)) * (min(n, nf) + 4)
    rounds = max(1, min(5, 120000 // max(1, 3 * round_work)))

    for _, start in seeds[:2]:
        value, plan = _dispatch_polish(rows, fees, start, targets, rounds)
        if value < best_cost:
            best_cost, best_plan = value, plan

    # Most-constrained/high-regret items are assigned first. All state masks
    # and paid fees below refer solely to this current order.
    priorities = []
    for a, row in enumerate(rows):
        costs = sorted(row.values())
        regret = costs[1] - costs[0] if len(costs) > 1 else infinity
        priorities.append((len(row), -regret, a))
    order = [entry[2] for entry in sorted(priorities)]
    ordered_rows = [rows[a] for a in order]
    suffix_min = [0.0] * (n + 1)
    for d in range(n - 1, -1, -1):
        suffix_min[d] = suffix_min[d + 1] + min(ordered_rows[d].values())

    width = max(1, min(96, 60000 // max(1, choices_count)))
    use_dual = nonnegative and n * choices_count <= 180000
    refine_budget = 1000000
    states = {0: (0.0, ())}

    for depth, row in enumerate(ordered_rows):
        following = {}
        for mask, (cost, plan) in states.items():
            for k, variable in row.items():
                bit = bits[k]
                new_mask = mask | bit
                value = cost + variable + (0.0 if mask & bit else fees[k])
                old = following.get(new_mask)
                if old is None or value < old[0]:
                    following[new_mask] = (value, plan + (k,))

        d = depth + 1
        if d == n:
            value, path = min(following.values(), key=lambda entry: entry[0])
            if value < best_cost:
                restored = [0] * n
                for a, k in zip(order, path):
                    restored[a] = k
                best_cost, best_plan = value, tuple(restored)
            break

        remaining_rows = ordered_rows[d:]
        dual_rows = None
        loads_by_bit = {}
        dual_total = suffix_min[d]
        negative_total = 0.0
        negative_by_bit = {}

        if use_dual:
            # Feasible dual of the remaining order's facility-location LP.
            # Initially distribute each unopened box fee across every
            # remaining item that could use it, then perform dual ascent.
            counts = {k: 0 for k in facilities}
            for remaining_row in remaining_rows:
                for k in remaining_row:
                    counts[k] += 1
            shares = {
                k: fees[k] / count for k, count in counts.items() if count
            }
            y = [
                min(variable + shares[k] for k, variable in remaining_row.items())
                for remaining_row in remaining_rows
            ]
            loads = {k: 0.0 for k in facilities}
            for value, remaining_row in zip(y, remaining_rows):
                for k, variable in remaining_row.items():
                    loads[k] += max(0.0, value - variable)
            residual = {k: max(0.0, fees[k] - loads[k]) for k in facilities}

            for a, remaining_row in enumerate(remaining_rows):
                old_y = y[a]
                new_y = min(
                    max(old_y, variable) + residual[k]
                    for k, variable in remaining_row.items()
                )
                if new_y > old_y:
                    y[a] = new_y
                    for k, variable in remaining_row.items():
                        increase = (
                            max(0.0, new_y - variable)
                            - max(0.0, old_y - variable)
                        )
                        loads[k] += increase
                        residual[k] = max(0.0, residual[k] - increase)

            dual_total = sum(y)
            loads_by_bit = {bits[k]: loads[k] for k in facilities}
            dual_rows = [
                (
                    value,
                    sorted(
                        (variable, bits[k])
                        for k, variable in remaining_row.items()
                        if variable < value
                    ),
                )
                for value, remaining_row in zip(y, remaining_rows)
            ]
        elif not nonnegative:
            available = {k for remaining_row in remaining_rows for k in remaining_row}
            negative_by_bit = {
                bits[k]: fees[k] for k in available if fees[k] < 0.0
            }
            negative_total = sum(negative_by_bit.values())

        candidates = []
        for mask, (cost, path) in following.items():
            bound = suffix_min[d]
            if dual_rows is not None:
                correction = 0.0
                remaining_mask = mask
                while remaining_mask:
                    bit = remaining_mask & -remaining_mask
                    correction += loads_by_bit.get(bit, 0.0)
                    remaining_mask ^= bit
                bound = max(bound, dual_total - correction)
            elif negative_by_bit:
                correction = 0.0
                remaining_mask = mask
                while remaining_mask:
                    bit = remaining_mask & -remaining_mask
                    correction += negative_by_bit.get(bit, 0.0)
                    remaining_mask ^= bit
                bound += negative_total - correction

            lower = cost + bound
            if lower < best_cost - 1e-9:
                candidates.append((lower, cost, mask, path))

        if not candidates:
            break
        candidates.sort()

        if dual_rows is not None:
            shortlist = candidates[:4 * width]
            estimate = len(shortlist) * sum(
                1 + len(options) for _, options in dual_rows
            )
            if estimate <= refine_budget:
                refine_budget -= estimate
                refined = []
                for lower, cost, mask, path in shortlist:
                    # Lower each dual item value to the cheapest already
                    # opened facility. The resulting dual is feasible for
                    # this mask and avoids double-counting opening credits.
                    bound = 0.0
                    for value, options in dual_rows:
                        contribution = value
                        for variable, bit in options:
                            if mask & bit:
                                contribution = variable
                                break
                        bound += contribution
                    lower = max(lower, cost + bound)
                    if lower < best_cost - 1e-9:
                        refined.append((lower, cost, mask, path))
                candidates = sorted(refined)
                if not candidates:
                    break

        selected = candidates[:width]
        states = {mask: (cost, path) for _, cost, mask, path in selected}

        # Feasible completions tighten the incumbent during the search,
        # rather than waiting until its final layer.
        if n <= 40 or d % max(1, n // 12) == 0:
            for _, cost, mask, path in selected[:2]:
                completion = list(path)
                value = cost
                used = mask
                for remaining_row in remaining_rows:
                    k = min(
                        remaining_row,
                        key=lambda k: (
                            remaining_row[k]
                            + (0.0 if used & bits[k] else fees[k])
                        ),
                    )
                    value += remaining_row[k]
                    if not used & bits[k]:
                        value += fees[k]
                        used |= bits[k]
                    completion.append(k)
                if value < best_cost - 1e-10:
                    restored = [0] * n
                    for a, k in zip(order, completion):
                        restored[a] = k
                    best_plan = tuple(restored)
                    best_cost = _dispatch_value(rows, fees, best_plan)

    value, plan = _dispatch_polish(rows, fees, best_plan, targets, rounds)
    return plan if value < best_cost else best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed artifact extraction is caught. Valid tables always
    # enter the routing objective through their exact continuation differences.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    future = max(0, int(T) - int(t) - 1)
    opportunities = _dispatch_opportunities(items, S, data, future, K)

    rows = []
    for item in items:
        guidance = opportunities.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + guidance.get(k, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _dispatch_route(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}