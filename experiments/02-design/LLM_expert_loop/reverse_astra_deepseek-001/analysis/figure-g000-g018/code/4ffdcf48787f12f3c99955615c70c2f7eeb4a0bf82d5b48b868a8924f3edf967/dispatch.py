# DISPATCH_STRATEGY: Decode the artifact's prescribed continuation differences at
# h=max(0,T-t-1), and add them to item shipping costs. Optimize the complete order
# with a fresh box fee for every used facility, including fallback. Use exact
# bounded dynamic programs, otherwise multistart consolidation/local search.
# Missing or structurally invalid records contribute zero continuation.


def _oj_bracket(axis, x):
    if x <= axis[0]:
        return 0, 0, 0.0
    if x >= axis[-1]:
        p = len(axis) - 1
        return p, p, 0.0
    low, high = 0, len(axis) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if axis[middle] <= x:
            low = middle
        else:
            high = middle
    return low, high, float(x - axis[low]) / float(axis[high] - axis[low])


def _oj_opportunity(record, S, h, K, horizon, B):
    if not isinstance(record, (tuple, list)) or len(record) != 6:
        return None
    i, facilities, kind, axes, units, blob = record
    integer_types = (int, np.integer)
    number_types = (int, float, np.integer, np.floating)

    if not isinstance(i, integer_types) or not 0 <= int(i) < S.shape[1]:
        return None
    i = int(i)
    if not isinstance(facilities, (tuple, list)) or not facilities:
        return None
    if len(facilities) >= K:
        return None
    if any(
        not isinstance(k, integer_types) or not 1 <= int(k) < K
        for k in facilities
    ):
        return None
    facilities = tuple(int(k) for k in facilities)
    if any(a >= b for a, b in zip(facilities, facilities[1:])):
        return None
    G = len(facilities)

    if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
        return None
    if not isinstance(axes, (tuple, list)):
        return None
    if not isinstance(units, (tuple, list)):
        return None
    expected_units = 3 if kind == "envelope" else 1
    if len(units) != expected_units:
        return None
    if any(not isinstance(u, number_types) for u in units):
        return None
    units = tuple(float(u) for u in units)
    if any(not (0.0 < u < float("inf")) for u in units):
        return None
    if not isinstance(blob, (bytes, bytearray)):
        return None
    if len(blob) % 2 or len(blob) > 2000000:
        return None

    if h <= 0:
        return {}

    if kind in ("scalar", "joint"):
        if len(axes) != 2:
            return None
        times, second_axis = axes
        if not isinstance(times, (tuple, list)) or not times:
            return None
        if not isinstance(second_axis, (tuple, list)) or not second_axis:
            return None
        if any(not isinstance(x, integer_types) for x in times):
            return None
        if times[0] != 0 or times[-1] != horizon:
            return None
        if any(a >= b for a, b in zip(times, times[1:])):
            return None
        if any(not isinstance(x, integer_types) for x in second_axis):
            return None
        r0, r1, weight = _oj_bracket(times, h)

        if kind == "scalar":
            if G != 1 or second_axis[0] != 1:
                return None
            if any(a >= b for a, b in zip(second_axis, second_axis[1:])):
                return None
            width = len(second_axis)
            if len(blob) != 2 * len(times) * width:
                return None
            live = float(S[facilities[0], i])
            if not (1.0 <= live < h + 1):
                return {}
            stock = int(live)
            s0, s1, sw = _oj_bracket(second_axis, stock)
            words = np.frombuffer(blob, dtype="<u2")
            low = (
                (1.0 - sw) * int(words[r0 * width + s0])
                + sw * int(words[r0 * width + s1])
            )
            high = (
                (1.0 - sw) * int(words[r1 * width + s0])
                + sw * int(words[r1 * width + s1])
            )
            value = ((1.0 - weight) * low + weight * high) * units[0]
            if not (0.0 <= value < float("inf")):
                return None
            return {facilities[0]: value}

        if len(second_axis) != G or any(cap < 0 for cap in second_axis):
            return None
        caps = tuple(int(cap) for cap in second_axis)
        strides = []
        size = 1
        for cap in caps:
            strides.append(size)
            size *= cap + 1
            if size > len(blob) // 2:
                return None
        if len(blob) != 2 * len(times) * size:
            return None

        live = [float(S[k, i]) for k in facilities]
        stocks = []
        for value, cap in zip(live, caps):
            if value != value:
                return None
            if value <= 0:
                stocks.append(0)
            elif value >= cap:
                stocks.append(cap)
            else:
                stocks.append(int(value))
        index = sum(stride * stock for stride, stock in zip(strides, stocks))
        words = np.frombuffer(blob, dtype="<u2")
        base0 = r0 * size + index
        base1 = r1 * size + index
        result = {}
        for g, k in enumerate(facilities):
            if not (1.0 <= live[g] < h + 1) or stocks[g] == 0:
                continue
            d0 = int(words[base0]) - int(words[base0 - strides[g]])
            d1 = int(words[base1]) - int(words[base1 - strides[g]])
            value = max(0.0, ((1.0 - weight) * d0 + weight * d1) * units[0])
            if not value < float("inf"):
                return None
            result[k] = value
        return result

    if len(axes) != 0 or B < 1:
        return None
    width = G + 1 + B
    if len(blob) % (2 * width):
        return None
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64:
        return None

    stocks = np.asarray([float(S[k, i]) for k in facilities], dtype=float)
    if not np.all(np.isfinite(stocks)) or np.any(stocks < 0.0):
        return None
    available = [g for g in range(G) if stocks[g] >= 1.0]
    if not available:
        return {}

    # The buffer is read-only guidance; all subsequent arithmetic uses copies.
    words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prices = words[:, :G] * units[0]
        means = words[:, G] * units[1]
        deviations = (words[:, G + 1:] - 32768.0) * units[2]
        target = h * means
        spread = (h ** 0.5) * deviations

        # Scenario columns and their signs are identical across all faces.
        intercepts = np.concatenate(
            (
                np.maximum(0.0, target[:, None] + spread),
                np.maximum(0.0, target[:, None] - spread),
            ),
            axis=1,
        )
        average = np.mean(intercepts, axis=1)
        if (
            not np.all(np.isfinite(prices))
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(intercepts))
            or not np.all(np.isfinite(average))
        ):
            return None
        scale = np.divide(
            target, average, out=np.zeros_like(target), where=average > 0.0
        )
        intercepts *= scale[:, None]
        planes = (prices @ stocks)[:, None] + intercepts
        if not np.all(np.isfinite(planes)):
            return None
        original = np.min(planes, axis=0)

        result = {}
        chunk = max(1, min(16, 262144 // max(1, F * 2 * B)))
        for start in range(0, len(available), chunk):
            indices = available[start:start + chunk]
            # Re-minimize over every face after each individual depletion.
            depleted = np.min(
                planes[:, :, None] - prices[:, None, indices], axis=0
            )
            differences = np.mean(original[:, None] - depleted, axis=0)
            if not np.all(np.isfinite(differences)):
                return None
            for g, value in zip(indices, differences):
                result[facilities[g]] = max(0.0, float(value))
    return result


def _oj_objective(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_improve(rows, fees, start, targets, iterations):
    current = list(start)
    m = len(rows)

    for _ in range(iterations):
        changed = False
        counts = {}
        for k in current:
            counts[k] = counts.get(k, 0) + 1

        # These counts concern this order only, never previous orders.
        for a, row in enumerate(rows):
            old = current[a]
            chosen, best_delta = old, 0.0
            for k, variable in row.items():
                if k == old:
                    continue
                delta = variable - row[old]
                if k not in counts:
                    delta += fees[k]
                if counts[old] == 1:
                    delta -= fees[old]
                if delta < best_delta - 1e-10:
                    chosen, best_delta = k, delta
            if chosen != old:
                current[a] = chosen
                counts[old] -= 1
                if counts[old] == 0:
                    del counts[old]
                counts[chosen] = counts.get(chosen, 0) + 1
                changed = True

        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        current_cost = _oj_objective(rows, fees, current)
        best_cost, best_plan = current_cost, tuple(current)

        # Consolidate several items simultaneously, overcoming box-fee barriers.
        destinations = tuple(dict.fromkeys(tuple(targets) + tuple(groups)))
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
            value = _oj_objective(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best_cost, best_plan = value, tuple(proposal)

        # Close a box, redistributing its items over other boxes of this order.
        for closed, indices in groups.items():
            remaining = set(groups) - {closed}
            alternatives_sets = [remaining]
            if closed != 0 and 0 not in remaining:
                alternatives_sets.append(remaining | {0})
            for allowed in alternatives_sets:
                proposal = list(current)
                feasible = True
                for a in indices:
                    alternatives = [k for k in allowed if k in rows[a]]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(
                        alternatives, key=lambda k: (rows[a][k], k)
                    )
                if feasible:
                    value = _oj_objective(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_cost, best_plan = value, tuple(proposal)

        if best_cost < current_cost - 1e-10:
            current = list(best_plan)
            changed = True
        if not changed:
            break

    plan = tuple(current)
    return _oj_objective(rows, fees, plan), plan


def _oj_route(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: (rows[0][k] + fees[k], k)),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    if nf == 1:
        return (facilities[0],) * m

    infinity = float("inf")
    budget = 250000

    # Bound reachable-state work without constructing an exponential state set.
    mask_limit = (1 << nf) if nf <= 18 else budget + 1
    upper, mask_work = 1, 0
    for row in rows:
        mask_work += upper * len(row)
        if mask_work > budget:
            break
        upper = min(mask_limit, upper * len(row))

    partition_work = infinity
    if m <= 11 and all(fees[k] >= 0.0 for k in facilities):
        partition_work = nf * (1 << m) + 3 ** m

    if mask_work <= min(budget, partition_work):
        bits = {k: 1 << p for p, k in enumerate(facilities)}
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

        # With nonnegative fees, merging groups using the same facility never
        # increases cost, so this partition DP equals the order's true optimum.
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

    fallback = (0,) * m
    variable_best = tuple(min(row, key=lambda k: (row[k], k)) for row in rows)
    individual_best = tuple(
        min(row, key=lambda k: (row[k] + fees[k], k)) for row in rows
    )
    seeds = {fallback, variable_best, individual_best}
    ranked = []

    for k in facilities:
        rank = infinity
        for base in (fallback, variable_best):
            full = tuple(k if k in row else base[a] for a, row in enumerate(rows))
            selective = tuple(
                k if k in row and row[k] < row[base[a]] else base[a]
                for a, row in enumerate(rows)
            )
            seeds.add(full)
            seeds.add(selective)
            rank = min(
                rank,
                _oj_objective(rows, fees, full),
                _oj_objective(rows, fees, selective),
            )
        ranked.append((rank, k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted(
        ((_oj_objective(rows, fees, plan), plan) for plan in seeds),
        key=lambda entry: (entry[0], entry[1]),
    )
    best_cost, best_plan = scored[0]
    estimated_work = (
        sum(len(row) for row in rows)
        + (len(targets) + 2 * m) * m
    )
    iterations = max(2, min(7, 200000 // max(1, estimated_work)))
    for cost, start in scored[:3]:
        if not cost < infinity:
            continue
        value, plan = _oj_improve(rows, fees, start, targets, iterations)
        if value < best_cost - 1e-10:
            best_cost, best_plan = value, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    opportunity = {}

    # Explicit validation is the degraded-mode boundary. Valid records remain
    # the primary guidance; there is no alternative horizon/coverage policy.
    if h > 0 and isinstance(data, dict):
        schema = data.get("schema")
        B = data.get("noise_pairs")
        records = data.get("items")
        valid_header = (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(B, (int, np.integer))
            and int(B) > 0
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        )
        if valid_header:
            wanted = set(items)
            B = int(B)
            horizon = int(inst.T)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                i = record[0]
                if not isinstance(i, (int, np.integer)):
                    continue
                i = int(i)
                if i not in wanted or i in opportunity:
                    continue
                decoded = _oj_opportunity(record, S, h, K, horizon, B)
                if decoded is not None:
                    opportunity[i] = decoded

    rows = []
    used_candidates = {0}
    for i in items:
        prices = opportunity.get(i, {})
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = float(inst.c[k, i, j]) + prices.get(k, 0.0)
                used_candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in used_candidates}
    plan = _oj_route(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}