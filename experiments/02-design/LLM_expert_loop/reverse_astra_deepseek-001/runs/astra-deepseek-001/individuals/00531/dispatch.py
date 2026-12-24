# DISPATCH_STRATEGY: Decode the artifact's single continuation model at
# h=max(0,T-t-1), then optimize each complete order using actual item costs
# plus opportunity costs and one fresh box fee per used facility. Use exact
# subset optimization on compact orders and bounded multi-start improvement
# otherwise. Decoded static arrays are cached only within this dispatch call.

def _oj_interval(axis, value):
    if value <= axis[0]:
        return 0, 0, 0.0
    last = len(axis) - 1
    if value >= axis[last]:
        return last, last, 0.0
    lo, hi = 0, last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if axis[mid] <= value:
            lo = mid
        else:
            hi = mid
    return lo, hi, (value - axis[lo]) / (axis[hi] - axis[lo])


def _oj_opportunity(record, item, S, h, B, cache):
    if h == 0 or record is None:
        return {}

    if item not in cache:
        # Cache only artifact-derived data, never live stock or horizon values.
        cache[item] = None
        if not isinstance(record, (tuple, list)) or len(record) != 6:
            return {}
        index, facilities, kind, axes, units, blob = record
        if not isinstance(index, (int, np.integer)) or int(index) != item:
            return {}
        if not isinstance(facilities, (tuple, list)) or not facilities:
            return {}
        if not all(isinstance(k, (int, np.integer)) for k in facilities):
            return {}
        facilities = tuple(int(k) for k in facilities)
        K = int(inst.n_facilities)
        if any(k <= 0 or k >= K for k in facilities):
            return {}
        if any(a >= b for a, b in zip(facilities, facilities[1:])):
            return {}
        if not isinstance(kind, str) or kind not in ("scalar", "joint", "envelope"):
            return {}
        if not isinstance(axes, (tuple, list)):
            return {}
        if not isinstance(units, (tuple, list)):
            return {}
        if not isinstance(blob, (bytes, bytearray)) or len(blob) % 2:
            return {}
        if not blob or len(blob) > 2000000:
            return {}

        try:
            units = tuple(float(u) for u in units)
        except (TypeError, ValueError, OverflowError):
            return {}
        if not all(np.isfinite(u) and u > 0.0 for u in units):
            return {}

        G = len(facilities)
        words = np.frombuffer(blob, dtype="<u2")

        if kind in ("scalar", "joint"):
            if len(units) != 1 or len(axes) != 2:
                return {}
            times, second = axes
            if not isinstance(times, (tuple, list)) or len(times) < 2:
                return {}
            if not isinstance(second, (tuple, list)) or not second:
                return {}
            if not all(isinstance(x, (int, np.integer)) for x in times):
                return {}
            if not all(isinstance(x, (int, np.integer)) for x in second):
                return {}
            times = tuple(int(x) for x in times)
            second = tuple(int(x) for x in second)
            if times[0] != 0 or times[-1] != int(inst.T):
                return {}
            if any(a >= b for a, b in zip(times, times[1:])):
                return {}

            if kind == "scalar":
                if G != 1 or second[0] != 1:
                    return {}
                if any(a >= b for a, b in zip(second, second[1:])):
                    return {}
                width = len(second)
                strides = ()
            else:
                if len(second) != G or any(cap < 0 for cap in second):
                    return {}
                width = 1
                strides = []
                for cap in second:
                    strides.append(width)
                    width *= cap + 1
                    if width > len(words):
                        return {}
                strides = tuple(strides)

            if len(words) != len(times) * width:
                return {}
            with np.errstate(over="ignore", invalid="ignore"):
                table = words.astype(float).reshape(len(times), width) * units[0]
            if not np.all(np.isfinite(table)):
                return {}
            payload = (times, second, strides, table)

        else:
            if len(axes) != 0 or len(units) != 3:
                return {}
            width = G + 1 + B
            if len(words) % width:
                return {}
            F = len(words) // width
            if not 2 <= F <= 64:
                return {}
            decoded = words.reshape(F, width).astype(float)
            with np.errstate(over="ignore", invalid="ignore"):
                prices = decoded[:, :G] * units[0]
                means = decoded[:, G] * units[1]
                deviations = (decoded[:, G + 1:] - 32768.0) * units[2]
            if not (
                np.all(np.isfinite(prices))
                and np.all(np.isfinite(means))
                and np.all(np.isfinite(deviations))
            ):
                return {}
            payload = (prices, means, deviations)

        cache[item] = (facilities, kind, payload)

    decoded = cache[item]
    if decoded is None:
        return {}
    facilities, kind, payload = decoded

    if kind == "scalar":
        times, stocks, _, table = payload
        k = facilities[0]
        s = float(np.floor(S[k, item]))
        if not s >= 1.0 or s > h:
            return {}
        ta, tb, tw = _oj_interval(times, h)
        sa, sb, sw = _oj_interval(stocks, s)
        low = (1.0 - sw) * table[ta, sa] + sw * table[ta, sb]
        high = (1.0 - sw) * table[tb, sa] + sw * table[tb, sb]
        value = (1.0 - tw) * low + tw * high
        return {k: max(0.0, float(value))}

    if kind == "joint":
        times, caps, strides, table = payload
        live = [float(np.floor(S[k, item])) for k in facilities]
        stocks = [
            int(min(cap, max(0.0, stock)))
            for cap, stock in zip(caps, live)
        ]
        flat = sum(stride * stock for stride, stock in zip(strides, stocks))
        ta, tb, tw = _oj_interval(times, h)
        result = {}
        for g, k in enumerate(facilities):
            if not live[g] >= 1.0 or live[g] > h or stocks[g] == 0:
                continue
            predecessor = flat - strides[g]
            low = float(table[ta, flat] - table[ta, predecessor])
            high = float(table[tb, flat] - table[tb, predecessor])
            result[k] = max(0.0, (1.0 - tw) * low + tw * high)
        return result

    prices, means, deviations = payload
    live = np.asarray([float(S[k, item]) for k in facilities], dtype=float)
    if not np.all(np.isfinite(live)):
        return {}
    live = np.maximum(0.0, live)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        expected = h * means
        noise = (h ** 0.5) * deviations
        intercepts = np.maximum(
            0.0,
            np.concatenate(
                (expected[:, None] + noise, expected[:, None] - noise),
                axis=1,
            ),
        )
        average = np.mean(intercepts, axis=1)
        scale = np.divide(
            expected, average,
            out=np.zeros_like(expected),
            where=average > 0.0,
        )
        intercepts *= scale[:, None]
        scenarios = (prices @ live)[:, None] + intercepts

    if not np.all(np.isfinite(scenarios)):
        return {}

    current_value = float(np.mean(np.min(scenarios, axis=0)))
    result = {}
    for g, k in enumerate(facilities):
        if live[g] >= 1.0:
            # Re-minimize over every face after removing this unit.
            depleted_value = float(np.mean(
                np.min(scenarios - prices[:, g, None], axis=0)
            ))
            value = max(0.0, current_value - depleted_value)
            if np.isfinite(value):
                result[k] = value
    return result


def _oj_cost(rows, fees, plan):
    return (
        sum(row[k] for row, k in zip(rows, plan))
        + sum(fees[k] for k in set(plan))
    )


def _oj_polish(rows, fees, start, targets):
    current = tuple(start)
    current_cost = _oj_cost(rows, fees, current)

    for _ in range(6):
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        best, best_cost = current, current_cost

        # Single-item changes account for both opening and closing box fees.
        for a, old in enumerate(current):
            for k, variable in rows[a].items():
                if k == old:
                    continue
                delta = variable - rows[a][old]
                if k not in groups:
                    delta += fees[k]
                if len(groups[old]) == 1:
                    delta -= fees[old]
                if current_cost + delta < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = k
                    value = _oj_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = tuple(proposal), value

        destinations = tuple(dict.fromkeys(tuple(targets) + tuple(groups)))
        for k in destinations:
            proposal = list(current)
            for old, indices in groups.items():
                if old == k:
                    continue
                eligible = [
                    (rows[a][k] - rows[a][old], a)
                    for a in indices if k in rows[a]
                ]
                negative = [(delta, a) for delta, a in eligible if delta < 0.0]
                chosen = [a for _, a in negative]
                change = sum(delta for delta, _ in negative)

                # Evaluate a partial transfer while retaining the source.
                if len(chosen) == len(indices):
                    retained_delta, retained = max(negative)
                    chosen = [a for a in chosen if a != retained]
                    change -= retained_delta
                if change >= 0.0:
                    chosen, change = [], 0.0

                # A complete transfer removes this order's source box fee.
                if len(eligible) == len(indices):
                    full_change = sum(delta for delta, _ in eligible) - fees[old]
                    if full_change < change:
                        chosen = indices
                for a in chosen:
                    proposal[a] = k

            value = _oj_cost(rows, fees, proposal)
            if value < best_cost - 1e-10:
                best, best_cost = tuple(proposal), value

        # Close a facility, possibly replacing it with one new facility.
        for closed, indices in groups.items():
            allowed = (set(groups) | {0}) - {closed}
            alternatives = {}
            for a in indices:
                choices = [k for k in allowed if k in rows[a]]
                if choices:
                    alternatives[a] = min(choices, key=rows[a].get)

            for target in (None,) + tuple(targets[:8]):
                if target == closed:
                    continue
                proposal = list(current)
                feasible = True
                for a in indices:
                    replacement = alternatives.get(a)
                    if target is not None and target in rows[a]:
                        if replacement is None or rows[a][target] < rows[a][replacement]:
                            replacement = target
                    if replacement is None:
                        feasible = False
                        break
                    proposal[a] = replacement
                if feasible:
                    value = _oj_cost(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = tuple(proposal), value

        if best == current:
            break
        current, current_cost = best, best_cost

    return current_cost, current


def _oj_route(rows, fees):
    m = len(rows)
    if m == 1:
        k = min(rows[0], key=lambda k: (rows[0][k] + fees[k], k == 0, k))
        return (k,)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    nonnegative_fees = all(fees[k] >= 0.0 for k in facilities)
    infinity = float("inf")
    set_work = m * (1 << nf) if nf <= 17 else infinity
    partition_work = nf * (1 << m) + 3 ** m if m <= 11 else infinity

    if nonnegative_fees and min(set_work, partition_work) <= 300000:
        position = {k: g for g, k in enumerate(facilities)}
        dense = np.full((m, nf), infinity, dtype=float)
        fee_vector = np.asarray([fees[k] for k in facilities], dtype=float)
        for a, row in enumerate(rows):
            for k, value in row.items():
                dense[a, position[k]] = value

        if set_work <= partition_work:
            # Enumerating open sets is exact for nonnegative fees. Any
            # unused facility can be removed without increasing the score.
            size = 1 << nf
            minima = np.full((size, m), infinity, dtype=float)
            opening = np.zeros(size, dtype=float)
            for g in range(nf):
                bit = 1 << g
                minima[bit:2 * bit] = np.minimum(minima[:bit], dense[:, g])
                opening[bit:2 * bit] = opening[:bit] + fee_vector[g]
            scores = np.sum(minima, axis=1) + opening
            selected = int(np.argmin(scores[1:])) + 1
            allowed = [
                k for g, k in enumerate(facilities) if selected & (1 << g)
            ]
            return tuple(
                min((k for k in allowed if k in row), key=row.get)
                for row in rows
            )

        # Exact item partition DP: each group is fulfilled by one facility.
        size = 1 << m
        sums = np.zeros((size, nf), dtype=float)
        for a in range(m):
            bit = 1 << a
            sums[bit:2 * bit] = sums[:bit] + dense[a]
        totals = sums + fee_vector[None, :]
        group_facility = np.argmin(totals, axis=1)
        group_cost = totals[np.arange(size), group_facility].tolist()

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            best_cost, best_group = group_cost[mask], mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_cost:
                    best_cost, best_group = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask], choices[mask] = best_cost, best_group

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            k = facilities[int(group_facility[group])]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # This DP also handles negative fees: only actually used facilities pay.
    mask_work = m * nf * (1 << nf) if nf <= 13 else infinity
    if mask_work <= 180000:
        bits = {k: 1 << g for g, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    previous = following.get(new_mask)
                    if previous is None or value < previous[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    # Bounded order-level search for larger fixed-charge assignment problems.
    base = (0,) * m
    seeds = {
        base,
        tuple(min(row, key=row.get) for row in rows),
        tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows),
    }
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_oj_cost(rows, fees, full), _oj_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_oj_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]
    for _, start in scored[:3]:
        cost, plan = _oj_polish(rows, fees, start, targets)
        if cost < best_cost:
            best_cost, best_plan = cost, plan
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    h = max(0, int(T) - int(t) - 1)

    # Exception handling is restricted to the possibly malformed interface
    # object. Valid artifacts always enter the continuation decoder.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    records = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        candidate_B = data.get("noise_pairs")
        candidate_records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(candidate_B, (int, np.integer))
            and 1 <= int(candidate_B) <= 256
            and isinstance(candidate_records, (tuple, list))
        ):
            B = int(candidate_B)
            wanted = set(items)
            duplicates = set()
            for record in candidate_records:
                if not isinstance(record, (tuple, list)) or len(record) != 6:
                    continue
                index = record[0]
                if not isinstance(index, (int, np.integer)):
                    continue
                index = int(index)
                if index in wanted:
                    if index in records:
                        duplicates.add(index)
                    else:
                        records[index] = record
            for index in duplicates:
                records.pop(index, None)

    if not items:
        return {}

    # Per-arrival, per-item static decode cache; discarded on return.
    decode_cache = {}
    rows = []
    K = int(inst.n_facilities)
    for item in items:
        opportunity = _oj_opportunity(
            records.get(item), item, S, h, B, decode_cache
        )
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
        rows.append(row)

    # Missing or invalid records contribute zero continuation value, but the
    # same full-order cost optimization, including fallback's box fee, applies.
    facilities = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in facilities}
    plan = _oj_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}