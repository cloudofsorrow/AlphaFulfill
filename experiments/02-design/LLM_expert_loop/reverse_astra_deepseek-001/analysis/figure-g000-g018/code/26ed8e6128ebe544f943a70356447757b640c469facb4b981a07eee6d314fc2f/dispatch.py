# DISPATCH_STRATEGY: Use exact one-unit differences of the artifact's pooled,
# live-stock continuation envelopes at h=T-t-1, without additional multipliers.
# Optimize shipping plus these opportunity costs and fresh per-order box fees.
# Safe dominance reduction enlarges the exact-DP regime; larger orders use
# dual-lookahead configuration search and joint box-opening/closing exchanges.
# Missing or invalid artifact records explicitly supply zero continuation value.

def _continuation_prices(items, S, data, future, K):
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
        workloads = []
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
            values = []
            for m in range(M):
                offset = high_offset + 2 * m
                high_code = packed[offset] | (packed[offset + 1] << 8)
                intercept = high_weight * high_code
                if lower >= 0 and low_weight:
                    offset = low_offset + 2 * m
                    low_code = packed[offset] | (packed[offset + 1] << 8)
                    intercept += low_weight * low_code
                value = inventory_term + intercept
                if not value < infinity:
                    valid = False
                    break
                values.append(value)
            if not valid:
                break
            slopes.append(codes)
            workloads.append(values)

        if not valid:
            continue

        base = [min(values[m] for values in workloads) for m in range(M)]
        gaps = [
            [values[m] - base[m] for m in range(M)]
            for values in workloads
        ]
        prices = {}
        for a, k in enumerate(facilities):
            if stocks[a] < 1.0:
                continue
            # This is the full finite difference, not an active-cut slope:
            # min_l(v_l) - min_l(v_l-p_l) = max_l(p_l-(v_l-min_r(v_r))).
            decrement = sum(
                max(slopes[cut][a] - gaps[cut][m] for cut in range(B))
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


def _configuration_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _configuration_descent(rows, fees, start, targets, rounds):
    current = tuple(start)
    current_cost = _configuration_cost(rows, fees, current)
    infinity = float("inf")

    for _ in range(rounds):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        next_plan, next_cost = current, current_cost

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
                    next_plan = tuple(proposal)
                    next_cost = current_cost + change

        candidates = tuple(dict.fromkeys(tuple(targets) + tuple(groups)))[:32]
        closing = sorted(groups, key=lambda k: (-fees[k], k))[:16]

        # The best two currently open facilities let an exchange reoptimize
        # every item when one box closes and another opens.
        first = []
        second = []
        for row in rows:
            available = sorted(
                (k for k in row if k in groups),
                key=lambda k: (row[k], fees[k], k),
            )
            first.append(available[0])
            second.append(available[1] if len(available) > 1 else -1)

        for target in (-1,) + candidates:
            for closed in (-1,) + tuple(closing):
                if target >= 0 and target == closed:
                    continue
                proposal = []
                feasible = True
                for a, row in enumerate(rows):
                    k = first[a]
                    if k == closed:
                        k = second[a]
                    value = row[k] if k >= 0 else infinity
                    if target >= 0 and target in row:
                        candidate_value = row[target]
                        if (
                            candidate_value < value
                            or (
                                candidate_value == value
                                and (k < 0 or (fees[target], target) < (fees[k], k))
                            )
                        ):
                            k = target
                    if k < 0:
                        feasible = False
                        break
                    proposal.append(k)
                if feasible:
                    proposal = tuple(proposal)
                    value = _configuration_cost(rows, fees, proposal)
                    if value < next_cost - 1e-10:
                        next_plan, next_cost = proposal, value

        # Also permit non-minimum-variable assignments when consolidation
        # eliminates enough current-order box fees to justify them.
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
            value = _configuration_cost(rows, fees, proposal)
            if value < next_cost - 1e-10:
                next_plan, next_cost = proposal, value

        if next_plan == current:
            break
        exact_cost = _configuration_cost(rows, fees, next_plan)
        if exact_cost >= current_cost - 1e-10:
            break
        current, current_cost = next_plan, exact_cost

    return current_cost, current


def _lookahead_beam(rows, fees, incumbent):
    n = len(rows)
    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    position = {k: a for a, k in enumerate(facilities)}
    bits = {k: 1 << a for a, k in enumerate(facilities)}
    bit_position = {1 << a: a for a in range(nf)}
    choice_count = sum(len(row) for row in rows)

    regrets = []
    for row in rows:
        values = sorted(row.values())
        regrets.append(values[1] - values[0] if len(values) > 1 else float("inf"))
    ordering = sorted(range(n), key=lambda a: (len(rows[a]), -regrets[a], a))
    ordered = [rows[a] for a in ordering]

    best_plan = tuple(incumbent)
    best_cost = _configuration_cost(rows, fees, best_plan)
    width = max(8, min(256, 120000 // max(1, choice_count)))

    raw_suffix = [0.0] * (n + 1)
    for a in range(n - 1, -1, -1):
        raw_suffix[a] = raw_suffix[a + 1] + min(ordered[a].values())
    negative_fees = [min(0.0, fees[k]) for k in facilities]
    negative_total = sum(negative_fees)

    tables = [None] * (n + 1)
    if n * nf <= 180000:
        counts = [0] * nf
        for row in ordered:
            for k in row:
                counts[position[k]] += 1

        # These fee shares construct SEARCH LOWER BOUNDS only. Every actual
        # configuration is evaluated with one full fee per used facility.
        alpha = [
            min(
                variable + max(0.0, fees[k]) / counts[position[k]]
                for k, variable in row.items()
            )
            for row in ordered
        ]
        loads = [0.0] * nf
        for a, row in enumerate(ordered):
            for k, variable in row.items():
                loads[position[k]] += max(0.0, alpha[a] - variable)
        slack = [
            max(0.0, max(0.0, fees[k]) - loads[z])
            for z, k in enumerate(facilities)
        ]

        # Raise dual coordinates in reverse processing order so remaining
        # suffixes retain useful box-cost information.
        for a in range(n - 1, -1, -1):
            old = alpha[a]
            new = max(old, min(
                variable + max(0.0, old - variable) + slack[position[k]]
                for k, variable in ordered[a].items()
            ))
            if new > old:
                for k, variable in ordered[a].items():
                    z = position[k]
                    increase = (
                        max(0.0, new - variable) - max(0.0, old - variable)
                    )
                    slack[z] = max(0.0, slack[z] - increase)
                alpha[a] = new

        loads = [0.0] * nf
        alpha_sum = 0.0
        for a in range(n - 1, -1, -1):
            alpha_sum += alpha[a]
            for k, variable in ordered[a].items():
                loads[position[k]] += max(0.0, alpha[a] - variable)
            base = alpha_sum - sum(
                max(0.0, loads[z] - fees[k])
                for z, k in enumerate(facilities)
            )
            weights = [
                min(loads[z], fees[k])
                for z, k in enumerate(facilities)
            ]
            tables[a] = (base, weights)

    states = {0: (0.0, ())}
    for a, row in enumerate(ordered):
        following = {}
        for mask, (cost, path) in states.items():
            for k, variable in row.items():
                bit = bits[k]
                new_mask = mask | bit
                value = cost + variable
                if not mask & bit:
                    value += fees[k]
                old = following.get(new_mask)
                if old is None or value < old[0]:
                    following[new_mask] = (value, path + (k,))

        if a + 1 == n:
            for _, path in following.values():
                plan = [0] * n
                for z, original in enumerate(ordering):
                    plan[original] = path[z]
                plan = tuple(plan)
                value = _configuration_cost(rows, fees, plan)
                if value < best_cost:
                    best_cost, best_plan = value, plan
            break

        table = tables[a + 1]
        ranked = []
        for mask, entry in following.items():
            used = mask
            negative_adjustment = 0.0
            dual_adjustment = 0.0
            while used:
                bit = used & -used
                z = bit_position[bit]
                negative_adjustment += negative_fees[z]
                if table is not None:
                    dual_adjustment += table[1][z]
                used ^= bit

            lower = raw_suffix[a + 1] + negative_total - negative_adjustment
            if table is not None:
                lower = max(lower, table[0] - dual_adjustment)
            score = entry[0] + lower
            if score <= best_cost + 1e-9:
                ranked.append((score, entry[0], mask, entry[1]))

        if not ranked:
            break
        ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
        states = {
            mask: (cost, path)
            for _, cost, mask, path in ranked[:width]
        }

    return best_plan


def _choose_configuration(rows, fees):
    n = len(rows)
    if n == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    facilities = sorted({k for row in rows for k in row})
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    if nonnegative:
        # If c_k exceeds some c_l+b_l, replacing this item's k shipment by
        # l strictly improves any complete configuration containing it.
        reduced = []
        for row in rows:
            ceiling = min(variable + fees[k] for k, variable in row.items())
            reduced.append({
                k: variable for k, variable in row.items()
                if variable <= ceiling + 1e-10
            })
        rows = reduced
        facilities = sorted({k for row in rows for k in row})

        # Whole-facility dominance preserves the complete-order objective.
        if len(facilities) * len(facilities) * n <= 60000:
            supports = {k: 0 for k in facilities}
            for a, row in enumerate(rows):
                for k in row:
                    supports[k] |= 1 << a
            removed = set()
            for k in facilities:
                for other in facilities:
                    if other == k or fees[other] > fees[k]:
                        continue
                    if supports[k] & ~supports[other]:
                        continue
                    strict = (
                        fees[other] < fees[k]
                        or supports[other] != supports[k]
                        or other < k
                    )
                    dominated = True
                    for row in rows:
                        if k not in row:
                            continue
                        if row[other] > row[k]:
                            dominated = False
                            break
                        if row[other] < row[k]:
                            strict = True
                    if dominated and strict:
                        removed.add(k)
                        break
            if removed:
                rows = [
                    {k: value for k, value in row.items() if k not in removed}
                    for row in rows
                ]
                facilities = sorted({k for row in rows for k in row})

    nf = len(facilities)
    choice_count = sum(len(row) for row in rows)
    infinity = float("inf")
    budget = 420000
    facility_work = (1 << nf) * choice_count if nf <= 16 else infinity
    partition_work = (
        nf * (1 << n) + (3 ** n - 1) // 2
        if n <= 12 and nonnegative else infinity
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
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= budget:
        size = 1 << n
        bit_index = {1 << a: a for a in range(n)}
        group_cost = [infinity] * size
        group_facility = [-1] * size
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

    independent = tuple(
        min(row, key=lambda k: (row[k], fees[k], k)) for row in rows
    )
    boxed = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    seeds = [
        (_configuration_cost(rows, fees, independent), independent),
        (_configuration_cost(rows, fees, boxed), boxed),
    ]
    ranked = []
    for k in facilities:
        anchored = tuple(k if k in row else independent[a] for a, row in enumerate(rows))
        full = tuple(k if k in row else boxed[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[boxed[a]] else boxed[a]
            for a, row in enumerate(rows)
        )
        rank = infinity
        for plan in (anchored, full, selective):
            value = _configuration_cost(rows, fees, plan)
            rank = min(rank, value)
            if not any(plan == old for _, old in seeds):
                seeds.append((value, plan))
        ranked.append((rank, k))
        seeds.sort(key=lambda entry: entry[0])
        del seeds[8:]

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])

    # Pair anchors find coherent two-box configurations before search.
    pair_targets = targets[:min(16, max(2, 16000 // max(1, n * 16)))]
    for left_index, left in enumerate(pair_targets):
        for right in pair_targets[left_index + 1:]:
            proposal = []
            for a, row in enumerate(rows):
                choices = [k for k in (left, right) if k in row]
                if choices:
                    proposal.append(min(choices, key=lambda k: (row[k], fees[k], k)))
                else:
                    proposal.append(boxed[a])
            plan = tuple(proposal)
            if not any(plan == old for _, old in seeds):
                seeds.append((_configuration_cost(rows, fees, plan), plan))
                seeds.sort(key=lambda entry: entry[0])
                del seeds[8:]

    seeds.sort(key=lambda entry: entry[0])
    best_cost, best_plan = seeds[0]
    round_work = choice_count + len(targets) * n * (min(n, 16) + 4)
    rounds = max(1, min(5, 110000 // max(1, 3 * round_work)))

    seen_starts = set()
    for _, start in seeds[:3]:
        if start in seen_starts:
            continue
        seen_starts.add(start)
        value, plan = _configuration_descent(rows, fees, start, targets, rounds)
        if value < best_cost:
            best_cost, best_plan = value, plan

    beam_plan = _lookahead_beam(rows, fees, best_plan)
    beam_cost = _configuration_cost(rows, fees, beam_plan)
    if beam_cost < best_cost:
        best_cost, best_plan = beam_cost, beam_plan
        value, plan = _configuration_descent(
            rows, fees, best_plan, targets, rounds + 1
        )
        if value < best_cost:
            best_cost, best_plan = value, plan

    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    future = max(0, int(T) - int(t) - 1)
    opportunities = _continuation_prices(items, S, data, future, K)

    rows = []
    for item in items:
        guidance = opportunities.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + guidance.get(k, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _choose_configuration(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}