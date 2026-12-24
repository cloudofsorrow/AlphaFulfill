# DISPATCH_STRATEGY: Decode the artifact's pooled continuation differences at
# h=max(0,T-t-1), then jointly minimize shipping plus continuation costs and
# once-per-used-facility box fees for this order. Use exact small-order DPs and
# bounded joint local search otherwise. Missing/corrupt models are explicitly
# treated as unrepresented; no additional scarcity or horizon multipliers apply.

def _pov_time_bracket(knots, h):
    if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 4096:
        raise ValueError("Invalid calendar knots")
    previous = -1
    for value in knots:
        if not isinstance(value, (int, np.integer)):
            raise ValueError("Noninteger calendar knot")
        if value < 0 or value <= previous:
            raise ValueError("Unordered calendar knots")
        previous = value

    if h <= knots[0]:
        return 0, 0, 0.0
    if h >= knots[-1]:
        last = len(knots) - 1
        return last, last, 0.0

    left, right = 0, len(knots) - 1
    while right - left > 1:
        middle = (left + right) // 2
        if knots[middle] <= h:
            left = middle
        else:
            right = middle
    weight = float(h - knots[left]) / float(knots[right] - knots[left])
    return left, right, weight


def _pov_group_prices(item, groups, encoding, payload, S, K, h, B):
    if not isinstance(groups, (tuple, list)) or not 1 <= len(groups) < K:
        raise ValueError("Invalid groups")
    if not isinstance(encoding, str):
        raise ValueError("Invalid encoding")
    if not isinstance(payload, (tuple, list)):
        raise ValueError("Invalid payload")

    normalized = []
    stocks = []
    seen = set()
    previous_first = 0
    for group in groups:
        if not isinstance(group, (tuple, list)) or not 1 <= len(group) < K:
            raise ValueError("Invalid pool")
        members = []
        stock = 0
        previous_member = 0
        for raw_k in group:
            if not isinstance(raw_k, (int, np.integer)):
                raise ValueError("Invalid facility index")
            k = int(raw_k)
            if k <= previous_member or k >= K or k in seen:
                raise ValueError("Invalid or overlapping facilities")
            amount = S[k, item]
            if not np.isfinite(amount):
                raise ValueError("Nonfinite represented inventory")
            stock += int(max(0, amount))
            members.append(k)
            seen.add(k)
            previous_member = k
        if members[0] <= previous_first:
            raise ValueError("Unordered pools")
        previous_first = members[0]
        normalized.append(tuple(members))
        stocks.append(stock)

    G = len(normalized)
    prices = [0.0] * G
    if h == 0 or not any(stocks):
        return {k: 0.0 for group in normalized for k in group}

    if encoding == "marginal":
        if G != 1 or len(payload) != 3:
            raise ValueError("Invalid marginal payload")
        knots, raw_unit, blob = payload
        unit = float(raw_unit)
        if not 0.0 <= unit < float("inf"):
            raise ValueError("Invalid marginal unit")
        if not isinstance(blob, (bytes, bytearray)):
            raise ValueError("Invalid marginal blob")
        if len(blob) % 2 or len(blob) > 2000000:
            raise ValueError("Invalid marginal blob length")
        left, right, weight = _pov_time_bracket(knots, h)
        words = np.frombuffer(blob, dtype="<u2")
        position = 0
        samples = {}
        for row in range(len(knots)):
            if position >= len(words):
                raise ValueError("Truncated marginal row")
            count = int(words[position])
            position += 1
            end = position + 2 * count
            if count < 2 or end > len(words):
                raise ValueError("Invalid marginal row size")
            if row == left or row == right:
                pairs = words[position:end].reshape(count, 2)
                nodes = pairs[:, 0]
                codes = pairs[:, 1]
                if (
                    int(nodes[0]) < 1
                    or np.any(nodes[1:] <= nodes[:-1])
                    or int(codes[-1]) != 0
                ):
                    raise ValueError("Invalid marginal stock curve")
                samples[row] = float(
                    np.interp(float(stocks[0]), nodes, codes, right=0.0)
                )
            position = end
        if position != len(words):
            raise ValueError("Trailing marginal data")
        prices[0] = unit * (
            (1.0 - weight) * samples[left] + weight * samples[right]
        )

    elif encoding == "bellman":
        if len(payload) != 4:
            raise ValueError("Invalid Bellman payload")
        shape, knots, raw_unit, blob = payload
        unit = float(raw_unit)
        if not 0.0 <= unit < float("inf"):
            raise ValueError("Invalid Bellman unit")
        if not isinstance(blob, (bytes, bytearray)) or len(blob) > 2000000:
            raise ValueError("Invalid Bellman blob")
        if not isinstance(shape, (tuple, list)) or len(shape) != G:
            raise ValueError("Invalid Bellman shape")
        left, right, weight = _pov_time_bracket(knots, h)

        strides = []
        widths = []
        N = 1
        for width in shape:
            if not isinstance(width, (int, np.integer)) or width <= 0:
                raise ValueError("Invalid Bellman dimension")
            strides.append(N)
            widths.append(int(width))
            N *= int(width)
            if N > len(blob) // 3:
                raise ValueError("Oversized Bellman state space")
        if len(blob) != 3 * N * len(knots):
            raise ValueError("Invalid Bellman table size")

        clamped = [min(widths[g] - 1, stocks[g]) for g in range(G)]
        index = sum(clamped[g] * strides[g] for g in range(G))
        offset_l = 3 * (left * N + index)
        offset_r = 3 * (right * N + index)
        base_l = (
            blob[offset_l]
            + 256 * blob[offset_l + 1]
            + 65536 * blob[offset_l + 2]
        )
        base_r = (
            blob[offset_r]
            + 256 * blob[offset_r + 1]
            + 65536 * blob[offset_r + 2]
        )

        for g in range(G):
            if stocks[g] <= 0:
                continue
            # Deplete actual pooled stock BEFORE clamping the predecessor.
            depleted = min(widths[g] - 1, stocks[g] - 1)
            predecessor = index + (depleted - clamped[g]) * strides[g]
            offset_l = 3 * (left * N + predecessor)
            offset_r = 3 * (right * N + predecessor)
            previous_l = (
                blob[offset_l]
                + 256 * blob[offset_l + 1]
                + 65536 * blob[offset_l + 2]
            )
            previous_r = (
                blob[offset_r]
                + 256 * blob[offset_r + 1]
                + 65536 * blob[offset_r + 2]
            )
            # Linear interpolation commutes with the total-value difference.
            difference = (
                (1.0 - weight) * (base_l - previous_l)
                + weight * (base_r - previous_r)
            )
            prices[g] = max(0.0, unit * difference)

    elif encoding == "envelope":
        if len(payload) != 4 or not 1 <= B <= 256:
            raise ValueError("Invalid envelope payload")
        raw_price_unit, raw_mean_unit, raw_noise_unit, blob = payload
        units = tuple(
            float(value)
            for value in (raw_price_unit, raw_mean_unit, raw_noise_unit)
        )
        if any(not 0.0 <= value < float("inf") for value in units):
            raise ValueError("Invalid envelope units")
        if not isinstance(blob, (bytes, bytearray)) or len(blob) > 2000000:
            raise ValueError("Invalid envelope blob")
        row_bytes = 2 * (G + 1 + B)
        if len(blob) % row_bytes:
            raise ValueError("Invalid envelope row size")
        F = len(blob) // row_bytes
        if not 2 <= F <= 64:
            raise ValueError("Invalid envelope face count")

        words = np.frombuffer(blob, dtype="<u2").reshape(F, G + 1 + B)
        decoded = words.astype(float)
        pi = decoded[:, :G] * units[0]
        mu = decoded[:, G] * units[1]
        z = (decoded[:, G + 1:] - 32768.0) * units[2]
        target = float(h) * mu
        noise = (float(h) ** 0.5) * z
        intercepts = np.maximum(
            0.0,
            np.concatenate(
                (target[:, None] + noise, target[:, None] - noise), axis=1
            ),
        )
        if not (
            np.all(np.isfinite(pi))
            and np.all(np.isfinite(target))
            and np.all(np.isfinite(intercepts))
        ):
            raise ValueError("Nonfinite envelope parameters")

        averages = intercepts.mean(axis=1)
        scales = np.zeros(F, dtype=float)
        np.divide(target, averages, out=scales, where=averages > 0.0)
        intercepts *= scales[:, None]

        # Scenario positions remain identical across all faces and states.
        face_values = (
            pi.dot(np.asarray(stocks, dtype=float))[:, None] + intercepts
        )
        if not np.all(np.isfinite(face_values)):
            raise ValueError("Nonfinite envelope values")
        base_value = float(np.min(face_values, axis=0).mean())
        for g in range(G):
            if stocks[g] > 0:
                depleted_value = float(
                    np.min(face_values - pi[:, g, None], axis=0).mean()
                )
                prices[g] = max(0.0, base_value - depleted_value)
    else:
        raise ValueError("Unknown continuation encoding")

    if any(not 0.0 <= price < float("inf") for price in prices):
        raise ValueError("Invalid continuation difference")
    return {
        k: float(prices[g])
        for g, group in enumerate(normalized)
        for k in group
    }


def _pov_order_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _pov_route(rows, fees):
    m = len(rows)
    if not m:
        return ()
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    infinity = float("inf")
    mask_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 14 and m <= 64 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 11 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    # Exact used-facility DP, including negative fees if present.
    if mask_work <= min(220000, partition_work):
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

    # Exact item-partition DP. Nonnegative fees ensure merging two groups
    # assigned to the same facility cannot increase the objective.
    if partition_work <= 220000:
        size = 1 << m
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
                a = bit.bit_length() - 1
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
            rest = mask ^ root
            subset = rest
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < values[mask]:
                    values[mask] = value
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & rest

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = group_facility[group]
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Larger orders: deterministic multistart search with order-level
    # consolidation, opening, and closing moves, always scored exactly.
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
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(
                _pov_order_cost(rows, fees, full),
                _pov_order_cost(rows, fees, selective),
            ),
            k,
        ))
    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((_pov_order_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    for start_cost, start in scored[:3]:
        current, current_cost = start, start_cost
        for _ in range(6):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)

            best_delta = 0.0
            best_move = None
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if delta < best_delta - 1e-10:
                        best_delta = delta
                        best_move = (a, k)

            candidate, candidate_cost = current, current_cost
            if best_move is not None:
                a, k = best_move
                proposal = current[:a] + (k,) + current[a + 1:]
                value = _pov_order_cost(rows, fees, proposal)
                if value < candidate_cost:
                    candidate, candidate_cost = proposal, value

            for k in targets:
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
                value = _pov_order_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            closures = sorted(groups, key=lambda k: (-fees[k], k))[:24]
            for closed in closures:
                allowed = (set(groups) | {0}) - {closed}
                proposal = list(current)
                feasible = True
                for a in groups[closed]:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(alternatives, key=rows[a].get)
                if feasible:
                    proposal = tuple(proposal)
                    value = _pov_order_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate_cost >= current_cost - 1e-10:
                break
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current
    return best_plan


def dispatch(q, j, S, rng, artifact, t, T):
    # Only malformed-interface errors trigger this explicit missing-data path.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)
    guidance = {}

    valid_header = (
        isinstance(data, dict)
        and isinstance(data.get("schema"), str)
        and data.get("schema") == "pooled_online_values_v3"
        and isinstance(data.get("noise_pairs"), (int, np.integer))
        and 1 <= int(data["noise_pairs"]) <= 256
        and isinstance(data.get("items"), (tuple, list))
        and len(data["items"]) <= int(S.shape[1])
    )

    if valid_header and h > 0:
        B = int(data["noise_pairs"])
        wanted = set(items)
        models = {}
        duplicates = set()
        for entry in data["items"]:
            if not isinstance(entry, (tuple, list)) or len(entry) != 4:
                continue
            raw_item = entry[0]
            if not isinstance(raw_item, (int, np.integer)):
                continue
            item = int(raw_item)
            if item not in wanted or item in duplicates:
                continue
            if item in models:
                models.pop(item)
                duplicates.add(item)
            else:
                models[item] = entry

        for item, entry in models.items():
            _, groups, encoding, payload = entry
            try:
                guidance[item] = _pov_group_prices(
                    item, groups, encoding, payload, S, K, h, B
                )
            except (
                ValueError, TypeError, IndexError, OverflowError, BufferError
            ):
                # Reject only this malformed model; retain all other guidance.
                continue

    rows = []
    for item in items:
        opportunity = guidance.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if S[k, item] >= 1:
                row[k] = (
                    float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
                )
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _pov_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}