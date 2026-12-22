# DISPATCH_STRATEGY: Use the artifact's bilinearly interpolated continuation
# bids at h=T-t-1 and live stock, without rescaling. Jointly minimize shipping,
# these bids, and one box fee per used facility. Prune dominated facilities,
# use efficient exact subset DPs when small, otherwise use complementary
# two-facility starts, consolidation, and bounded dual-guided facility search.
# Missing or invalid artifact records contribute zero bids.

def _av_bids(data, items, S, K, I, h):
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
    if h == 0:
        return bids
    H = len(horizons)
    hh = 0
    while hh + 1 < H and horizons[hh] < h:
        hh += 1
    hl = max(0, hh - 1)
    hw = (h - horizons[hl]) / (horizons[hh] - horizons[hl]) if hh != hl else 0.0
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
        if type(unit) not in (int, float) or not 0.0 < unit < infinity:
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
        lo, hi = 0, L - 1
        while lo < hi:
            middle = (lo + hi) // 2
            if stocks[middle] < s:
                lo = middle + 1
            else:
                hi = middle
        sh = lo
        sl = max(0, sh - 1)

        # Only a numerically malformed record is discarded.
        try:
            sw = (s - stocks[sl]) / (stocks[sh] - stocks[sl]) if sh != sl else 0.0
            sw = max(0.0, min(1.0, sw))
            o00 = 2 * (hl * L + sl)
            o01 = 2 * (hl * L + sh)
            o10 = 2 * (hh * L + sl)
            o11 = 2 * (hh * L + sh)
            v00 = packed[o00] + 256 * packed[o00 + 1]
            v01 = packed[o01] + 256 * packed[o01 + 1]
            v10 = packed[o10] + 256 * packed[o10 + 1]
            v11 = packed[o11] + 256 * packed[o11 + 1]
            low = v00 + sw * (v01 - v00)
            high = v10 + sw * (v11 - v10)
            bid = unit * ((1.0 - hw) * low + hw * high)
        except (OverflowError, ValueError):
            continue

        if 0.0 <= bid < infinity:
            bids[resource] = bid
    return bids


def _av_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _av_local(rows, fees, initial, targets, rounds):
    best = tuple(initial)
    best_value = _av_cost(rows, fees, best)
    infinity = float("inf")

    for _ in range(rounds):
        current = best
        current_value = best_value
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)

        for a, old in enumerate(current):
            credit = fees[old] if len(groups[old]) == 1 else 0.0
            for k, variable in rows[a].items():
                if k == old:
                    continue
                value = current_value + variable - rows[a][old] - credit
                if k not in groups:
                    value += fees[k]
                if value < best_value - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    proposal = tuple(proposal)
                    value = _av_cost(rows, fees, proposal)
                    if value < best_value:
                        best, best_value = proposal, value

        popular = sorted(groups, key=lambda k: (-len(groups[k]), k))[:12]
        destinations = tuple(dict.fromkeys(tuple(targets) + (0,) + tuple(popular)))
        for k in destinations:
            proposal = list(current)
            for old, indices in groups.items():
                if old == k:
                    continue
                eligible = [
                    (a, rows[a][k] - rows[a][old])
                    for a in indices if k in rows[a]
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
                    proposal[a] = k

            proposal = tuple(proposal)
            value = _av_cost(rows, fees, proposal)
            if value < best_value - 1e-10:
                best, best_value = proposal, value

        # Redistribute a closed box, optionally opening one replacement.
        replacements = tuple(dict.fromkeys((None, 0) + tuple(targets[:8])))
        for closed in sorted(groups, key=lambda k: (-fees[k], k))[:12]:
            indices = groups[closed]
            remaining = tuple(k for k in groups if k != closed)
            base = []
            for a in indices:
                alternatives = [k for k in remaining if k in rows[a]]
                if alternatives:
                    k = min(alternatives, key=rows[a].get)
                    base.append((k, rows[a][k]))
                else:
                    base.append((None, infinity))

            for opened in replacements:
                if opened == closed or (opened is not None and opened in groups):
                    continue
                proposal = list(current)
                feasible = True
                for a, (k, variable) in zip(indices, base):
                    if opened is not None and opened in rows[a]:
                        if k is None or rows[a][opened] < variable:
                            k = opened
                    if k is None:
                        feasible = False
                        break
                    proposal[a] = k
                if feasible:
                    proposal = tuple(proposal)
                    value = _av_cost(rows, fees, proposal)
                    if value < best_value - 1e-10:
                        best, best_value = proposal, value

        if best == current:
            break
    return best


def _av_search(rows, fees, initial, candidates):
    # Bounded facility-subset branch-and-bound. Every incumbent is evaluated
    # with actual per-order fees. Fee sharing below is ONLY a lower bound.
    m = len(rows)
    infinity = float("inf")
    best = tuple(initial)
    best_value = _av_cost(rows, fees, best)
    counts = {}
    for k in best:
        counts[k] = counts.get(k, 0) + 1
    ranking = {k: a for a, k in enumerate(candidates)}
    facilities = sorted(
        set(candidates) | set(best),
        key=lambda k: (k not in counts, -counts.get(k, 0), ranking.get(k, 10000), k),
    )
    n = len(facilities)
    if n > 40 or m * n * n > 120000:
        return best

    columns = [[row.get(k, infinity) for row in rows] for k in facilities]
    fixed_fees = [fees[k] for k in facilities]
    available = [[a for a in range(m) if col[a] < infinity] for col in columns]

    # Feasible facility-location duals:
    # sum_i max(0, u_i-c[k,i]) <= b[k].
    # Capping u_i by the cheapest already-open shipment makes the dual
    # feasible when those open boxes have no additional opening charge.
    shares = [[infinity] * m for _ in range(n + 1)]
    for d in range(n - 1, -1, -1):
        share = fixed_fees[d] / max(1, len(available[d]))
        following = shares[d + 1]
        shares[d] = [
            min(following[a], columns[d][a] + share)
            for a in range(m)
        ]

    order = sorted(range(m), key=lambda a: (len(rows[a]), a))
    duals = []
    for ordering in (order, list(reversed(order))):
        table = [[infinity] * m for _ in range(n + 1)]
        for d in range(n - 1, -1, -1):
            u = list(shares[d])
            residual = [0.0] * n
            for r in range(d, n):
                charge = sum(
                    max(0.0, u[a] - columns[r][a])
                    for a in available[r]
                )
                residual[r] = max(0.0, fixed_fees[r] - charge)

            for a in ordering:
                old = u[a]
                if old == infinity:
                    continue
                limit = infinity
                for r in range(d, n):
                    variable = columns[r][a]
                    if variable < infinity:
                        limit = min(limit, max(old, variable) + residual[r])
                if old < limit < infinity:
                    u[a] = limit
                    for r in range(d, n):
                        variable = columns[r][a]
                        if variable < infinity:
                            increment = (
                                max(0.0, limit - variable)
                                - max(0.0, old - variable)
                            )
                            residual[r] = max(0.0, residual[r] - increment)
            table[d] = u
        duals.append(table)

    stack = [(0, 0.0, [infinity] * m, [-1] * m)]
    node_limit = max(64, min(8000, 200000 // max(1, m)))
    visited = 0

    while stack and visited < node_limit:
        d, opening_cost, base, owners = stack.pop()
        visited += 1

        if all(k >= 0 for k in owners):
            value = sum(base) + sum(fees[k] for k in set(owners))
            if value < best_value - 1e-10:
                best, best_value = tuple(owners), value

        if d == n:
            continue
        lower0 = opening_cost
        lower1 = opening_cost
        u0, u1 = duals[0][d], duals[1][d]
        for a in range(m):
            lower0 += min(base[a], u0[a])
            lower1 += min(base[a], u1[a])
        tolerance = 1e-9 * max(1.0, abs(best_value))
        if max(lower0, lower1) >= best_value - tolerance:
            continue

        k = facilities[d]
        col = columns[d]
        next_base = list(base)
        next_owners = list(owners)
        gain = 0.0
        for a in available[d]:
            if col[a] < base[a]:
                gain += base[a] - col[a]
                next_base[a] = col[a]
                next_owners[a] = k

        excluded = (d + 1, opening_cost, base, owners)
        # Savings can only decrease as more facilities are opened.
        if gain <= fixed_fees[d]:
            stack.append(excluded)
            continue
        included = (
            d + 1,
            opening_cost + fixed_fees[d],
            next_base,
            next_owners,
        )
        if k in counts:
            stack.append(excluded)
            stack.append(included)
        else:
            stack.append(included)
            stack.append(excluded)

    return best


def _av_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    infinity = float("inf")
    facilities = sorted({k for row in rows for k in row})
    nonnegative = all(fees[k] >= 0.0 for k in facilities)

    # Dominance uses the artifact-adjusted shipping costs. Replacing every
    # use of a dominated facility cannot raise either variable or box costs.
    if nonnegative:
        ordered = sorted(
            (k for k in facilities if k != 0),
            key=lambda k: (fees[k], tuple(row.get(k, infinity) for row in rows), k),
        )
        kept = [0]
        comparison_limit = max(4, min(32, 100000 // max(1, m * len(facilities))))
        for k in ordered:
            dominated = False
            for other in kept[:comparison_limit]:
                if fees[other] <= fees[k] and all(
                    row.get(other, infinity) <= row.get(k, infinity)
                    for row in rows
                ):
                    dominated = True
                    break
            if not dominated:
                kept.append(k)
        if len(kept) < len(facilities):
            allowed = set(kept)
            rows = [{k: value for k, value in row.items() if k in allowed}
                    for row in rows]
            facilities = sorted(kept)

    nf = len(facilities)
    budget = 450000
    subset_work = (
        (m + 1) * (1 << nf)
        if nonnegative and nf <= 17 else infinity
    )
    partition_work = (
        nf * (1 << m) + (3 ** m) // 2
        if nonnegative and m <= 12 else infinity
    )

    if subset_work <= min(budget, partition_work):
        # O(m*2^nf), rather than an item/facility/mask transition DP.
        size = 1 << nf
        bit_index = {1 << a: a for a in range(nf)}
        totals = [0.0] * size
        for mask in range(1, size):
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + fees[facilities[bit_index[bit]]]

        for row in rows:
            variables = [row.get(k, infinity) for k in facilities]
            minimum = [infinity] * size
            for mask in range(1, size):
                bit = mask & -mask
                value = min(minimum[mask ^ bit], variables[bit_index[bit]])
                minimum[mask] = value
                totals[mask] += value

        chosen = min(range(1, size), key=totals.__getitem__)
        opened = [k for a, k in enumerate(facilities) if chosen & (1 << a)]
        return tuple(
            min((k for k in opened if k in row), key=row.get)
            for row in rows
        )

    if partition_work <= budget:
        size = 1 << m
        bit_index = {1 << a: a for a in range(m)}
        group_cost = [infinity] * size
        group_facility = [0] * size

        for k in facilities:
            available = sum(1 << a for a, row in enumerate(rows) if k in row)
            sums = [0.0] * size
            for mask in range(1, size):
                if mask & ~available:
                    continue
                bit = mask & -mask
                sums[mask] = sums[mask ^ bit] + rows[bit_index[bit]][k]
                value = sums[mask] + fees[k]
                if value < group_cost[mask]:
                    group_cost[mask], group_facility[mask] = value, k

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

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit_index[bit]] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    if not nonnegative and nf <= 13:
        work = (1 << nf) * sum(len(row) for row in rows)
        if work <= budget:
            bits = {k: 1 << a for a, k in enumerate(facilities)}
            states = {0: (0.0, ())}
            for row in rows:
                following = {}
                for mask, (cost, plan) in states.items():
                    for k, variable in row.items():
                        bit = bits[k]
                        new_mask = mask | bit
                        value = cost + variable + (0.0 if mask & bit else fees[k])
                        incumbent = following.get(new_mask)
                        if incumbent is None or value < incumbent[0]:
                            following[new_mask] = (value, plan + (k,))
                states = following
            return min(states.values(), key=lambda entry: entry[0])[1]

    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows)
    fallback = (0,) * m
    seeds = [
        (_av_cost(rows, fees, independent), independent),
        (_av_cost(rows, fees, boxed), boxed),
        (_av_cost(rows, fees, fallback), fallback),
    ]
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        full_value = _av_cost(rows, fees, full)
        selective_value = _av_cost(rows, fees, selective)
        seeds.append((full_value, full))
        if selective != full:
            seeds.append((selective_value, selective))
        ranked.append((min(full_value, selective_value), k))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    seeds.sort(key=lambda entry: entry[0])
    best_value, best = seeds[0]

    # Complementary facilities may each look poor against fallback alone.
    # Evaluate both their pair-only route and their route with fallback.
    pair_candidates = list(dict.fromkeys(
        tuple(k for _, k in ranked[:16]) + tuple(best) + (0,)
    ))[:24]
    pair_best, pair_value = best, best_value
    for x, k in enumerate(pair_candidates):
        for other in pair_candidates[x + 1:]:
            pair = []
            triple = []
            feasible = True
            for row in rows:
                vk = row.get(k, infinity)
                vo = row.get(other, infinity)
                chosen = k if vk <= vo else other
                variable = min(vk, vo)
                if variable == infinity:
                    feasible = False
                pair.append(chosen)
                triple.append(chosen if variable < row[0] else 0)
            triple = tuple(triple)
            value = _av_cost(rows, fees, triple)
            if value < pair_value:
                pair_best, pair_value = triple, value
            if feasible:
                pair = tuple(pair)
                value = _av_cost(rows, fees, pair)
                if value < pair_value:
                    pair_best, pair_value = pair, value
    seeds.append((pair_value, pair_best))
    seeds.sort(key=lambda entry: entry[0])
    best_value, best = seeds[0]

    starts = []
    for _, plan in seeds:
        if plan not in starts:
            starts.append(plan)
        if len(starts) == 2:
            break
    if independent not in starts:
        starts.append(independent)
    work = sum(len(row) for row in rows) + m * (4 * len(targets) + 120)
    rounds = max(2, min(5, 100000 // max(1, work)))
    for start in starts:
        plan = _av_local(rows, fees, start, targets, rounds)
        value = _av_cost(rows, fees, plan)
        if value < best_value:
            best, best_value = plan, value

    if nonnegative:
        popular = {}
        for k in independent:
            popular[k] = popular.get(k, 0) + 1
        candidates = list(dict.fromkeys(
            tuple(best) + targets + (0,)
            + tuple(sorted(popular, key=lambda k: (-popular[k], k)))
        ))[:40]
        searched = _av_search(rows, fees, best, candidates)
        value = _av_cost(rows, fees, searched)
        if value < best_value:
            best = searched
            best = _av_local(rows, fees, best, targets, 2)
    return best


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    h = max(0, int(T) - int(t) - 1)
    bids = _av_bids(data, items, S, K, I, h)

    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if S[k, i] > 0:
                row[k] = float(inst.c[k, i, j]) + bids.get(k * I + i, 0.0)
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _av_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}