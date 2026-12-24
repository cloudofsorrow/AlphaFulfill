# DISPATCH_STRATEGY: Use the artifact's prescribed joint-inventory continuation differences at h=max(0,T-t-1), without scarcity multipliers. Minimize complete-order shipping plus continuation costs and recurring per-used-facility box fees. Expand exact optimization through safe facility dominance, vectorized facility subsets, and item-partition DP; use restricted exact optimization and bounded consolidation/swap search for larger orders. Explicitly invalid artifact records supply no continuation estimate.

def _jvd_opportunities(record, item, S, h, B, K, T):
    if not isinstance(record, (tuple, list)) or len(record) != 7:
        return None
    tag = record[0]
    if not isinstance(tag, str) or tag not in ("bellman", "faces"):
        return None
    facilities = record[2]
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 1 <= G < K:
        return None

    checked = []
    previous = 0
    for k in facilities:
        if not isinstance(k, (int, np.integer)):
            return None
        k = int(k)
        if k <= previous or k >= K:
            return None
        checked.append(k)
        previous = k
    facilities = tuple(checked)

    blob = record[6]
    if (
        not isinstance(blob, (bytes, bytearray))
        or not blob
        or len(blob) > 1000000
        or len(blob) % 2
    ):
        return None

    stock = [float(S[k, item]) for k in facilities]
    if any(not np.isfinite(s) for s in stock):
        return None
    if h <= 0:
        return {}

    numeric = (int, float, np.integer, np.floating)
    if tag == "bellman":
        caps, times, unit = record[3:6]
        if not isinstance(caps, (tuple, list)) or len(caps) != G:
            return None
        if not isinstance(times, (tuple, list)) or not 2 <= len(times) <= 48:
            return None
        if not isinstance(unit, numeric):
            return None
        try:
            unit = float(unit)
        except (OverflowError, ValueError):
            return None
        if not 0.0 < unit < float("inf"):
            return None

        checked_times = []
        previous = -1
        for time in times:
            if not isinstance(time, (int, np.integer)):
                return None
            time = int(time)
            if time <= previous:
                return None
            checked_times.append(time)
            previous = time
        times = checked_times
        if times[0] != 0 or times[-1] != max(0, int(T) - 1):
            return None

        row_words = len(blob) // (2 * len(times))
        strides = []
        checked_caps = []
        R = 1
        for cap in caps:
            if not isinstance(cap, (int, np.integer)):
                return None
            cap = int(cap)
            if cap < 1 or cap > row_words:
                return None
            strides.append(R)
            checked_caps.append(cap)
            R *= cap + 1
            if R > row_words:
                return None
        caps = checked_caps
        if len(blob) != 2 * len(times) * R:
            return None

        floors = [int(max(0.0, s)) for s in stock]
        index = sum(min(caps[g], floors[g]) * strides[g] for g in range(G))
        right = 0
        while right < len(times) and times[right] < h:
            right += 1
        if right >= len(times):
            left = right = len(times) - 1
            fraction = 0.0
        elif right == 0:
            left = 0
            fraction = 0.0
        else:
            left = right - 1
            fraction = (h - times[left]) / float(times[right] - times[left])

        lo = 2 * (left * R + index)
        hi = 2 * (right * R + index)
        before_lo = 0 if times[left] == 0 else blob[lo] + 256 * blob[lo + 1]
        before_hi = 0 if times[right] == 0 else blob[hi] + 256 * blob[hi + 1]
        result = {}
        for g, k in enumerate(facilities):
            if stock[g] < 1.0:
                continue
            # Depletion precedes truncation, including when stock exceeds cap.
            if floors[g] > caps[g]:
                result[k] = 0.0
                continue
            shift = 2 * strides[g]
            after_lo = (
                0 if times[left] == 0
                else blob[lo - shift] + 256 * blob[lo - shift + 1]
            )
            after_hi = (
                0 if times[right] == 0
                else blob[hi - shift] + 256 * blob[hi - shift + 1]
            )
            # Difference of consistently interpolated values, arranged to
            # avoid cancellation between large absolute continuation values.
            difference = unit * (
                (1.0 - fraction) * (before_lo - after_lo)
                + fraction * (before_hi - after_hi)
            )
            if not np.isfinite(difference):
                return None
            result[k] = max(0.0, difference)
        return result

    if not 1 <= B <= 128:
        return None
    units = record[3:6]
    if any(not isinstance(unit, numeric) for unit in units):
        return None
    try:
        price_unit, mean_unit, noise_unit = (float(unit) for unit in units)
    except (OverflowError, ValueError):
        return None
    if any(
        not 0.0 < unit < float("inf")
        for unit in (price_unit, mean_unit, noise_unit)
    ):
        return None

    width = G + 1 + B
    if len(blob) % (2 * width):
        return None
    F = len(blob) // (2 * width)
    if not 2 <= F <= 64 or any(s < 0.0 for s in stock):
        return None

    words = np.frombuffer(blob, dtype="<u2").reshape(F, width).astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prices = words[:, :G] * price_unit
        means = float(h) * words[:, G] * mean_unit
        shocks = (
            float(h) ** 0.5
            * (words[:, G + 1:] - 32768.0)
            * noise_unit
        )
        intercepts = np.concatenate(
            (
                np.maximum(0.0, means[:, None] + shocks),
                np.maximum(0.0, means[:, None] - shocks),
            ),
            axis=1,
        )
        raw_means = np.mean(intercepts, axis=1)
        scales = np.divide(
            means, raw_means,
            out=np.zeros_like(means),
            where=raw_means > 0.0,
        )
        intercepts *= scales[:, None]
        scores = (prices @ np.asarray(stock, dtype=float))[:, None] + intercepts
        if (
            not np.all(np.isfinite(prices))
            or not np.all(np.isfinite(means))
            or not np.all(np.isfinite(shocks))
            or not np.all(np.isfinite(raw_means))
            or not np.all(np.isfinite(scores))
        ):
            return None

        # Keep scenario indices and signs shared across ALL faces. Centering
        # by each scenario's minimum preserves every face for re-minimization.
        gaps = scores - np.min(scores, axis=0)[None, :]
        result = {}
        for g, k in enumerate(facilities):
            if stock[g] < 1.0:
                continue
            difference = -float(np.mean(np.min(
                gaps - prices[:, g, None], axis=0
            )))
            if not np.isfinite(difference):
                return None
            result[k] = max(0.0, difference)
    return result


def _jvd_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _jvd_subset(rows, fees, facilities):
    # Used only for nonnegative fees. An optimum opened subset can discard
    # every unused facility, making this exactly the per-used-box objective.
    facilities = tuple(facilities)
    size = 1 << len(facilities)
    totals = np.empty(size, dtype=float)
    totals[0] = 0.0
    for f, k in enumerate(facilities):
        step = 1 << f
        totals[step:2 * step] = totals[:step] + fees[k]

    cheapest = np.empty(size, dtype=float)
    for row in rows:
        cheapest[0] = float("inf")
        for f, k in enumerate(facilities):
            step = 1 << f
            if k in row:
                np.minimum(
                    cheapest[:step], row[k],
                    out=cheapest[step:2 * step],
                )
            else:
                cheapest[step:2 * step] = cheapest[:step]
        totals += cheapest

    mask = int(np.argmin(totals))
    allowed = tuple(k for f, k in enumerate(facilities) if mask & (1 << f))
    return tuple(
        min((k for k in allowed if k in row), key=row.get)
        for row in rows
    )


def _jvd_search(rows, fees, facilities, nonnegative):
    m = len(rows)
    independent = tuple(min(row, key=row.get) for row in rows)
    boxed = tuple(min(row, key=lambda k: row[k] + fees[k]) for row in rows)
    seeds = {(0,) * m, independent, boxed}
    ranked = []
    for k in facilities:
        full = tuple(k if k in row else boxed[a] for a, row in enumerate(rows))
        selective = tuple(
            k if k in row and row[k] < row[0] else 0 for row in rows
        )
        seeds.add(full)
        seeds.add(selective)
        ranked.append((
            min(_jvd_cost(rows, fees, full),
                _jvd_cost(rows, fees, selective)),
            k,
        ))
    ranked.sort()
    scored = sorted((_jvd_cost(rows, fees, plan), plan) for plan in seeds)
    best_cost, best_plan = scored[0]

    # A restricted exact solve can open several complementary boxes at once,
    # crossing barriers that single-item and single-box descent cannot cross.
    if nonnegative:
        limit = min(18, len(facilities))
        while limit > 1 and (m + 1) * (1 << limit) > 1600000:
            limit -= 1
        pool = set(best_plan) | {0}
        if len(pool) > limit:
            pool = {0}
        marginal = sorted(
            (
                fees[k] - sum(
                    max(0.0, rows[a][best_plan[a]] - row[k])
                    for a, row in enumerate(rows) if k in row
                ),
                k,
            )
            for k in facilities
        )
        for position in range(len(facilities)):
            for k in (ranked[position][1], marginal[position][1]):
                if len(pool) < limit:
                    pool.add(k)
            if len(pool) >= limit:
                break
        restricted = _jvd_subset(rows, fees, sorted(pool))
        seeds.add(restricted)
        scored = sorted((_jvd_cost(rows, fees, plan), plan) for plan in seeds)
        best_cost, best_plan = scored[0]

    targets = tuple(k for _, k in ranked[:24])
    estimated_sweep = (
        sum(map(len, rows)) + 3 * len(targets) * m + min(m, 24) * m
    )
    sweeps = max(1, min(6, 150000 // max(1, 3 * estimated_sweep)))

    for _, start in scored[:3]:
        current = start
        current_cost = _jvd_cost(rows, fees, current)
        for _ in range(sweeps):
            groups = {}
            for a, k in enumerate(current):
                groups.setdefault(k, []).append(a)
            candidate, candidate_cost = current, current_cost

            best_move = None
            move_cost = current_cost
            for a, old in enumerate(current):
                for k, variable in rows[a].items():
                    if k == old:
                        continue
                    delta = variable - rows[a][old]
                    if k not in groups:
                        delta += fees[k]
                    if len(groups[old]) == 1:
                        delta -= fees[old]
                    if current_cost + delta < move_cost - 1e-10:
                        best_move = (a, k)
                        move_cost = current_cost + delta
            if best_move is not None:
                proposal = list(current)
                proposal[best_move[0]] = best_move[1]
                candidate = tuple(proposal)
                candidate_cost = _jvd_cost(rows, fees, candidate)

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
                value = _jvd_cost(rows, fees, proposal)
                if value < candidate_cost - 1e-10:
                    candidate, candidate_cost = proposal, value

            for closed in sorted(groups, key=lambda k: fees[k], reverse=True)[:24]:
                allowed = (set(groups) | {0}) - {closed}
                proposal = list(current)
                feasible = True
                for a in groups[closed]:
                    alternatives = [k for k in allowed if k in rows[a]]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(alternatives, key=rows[a].get)
                if feasible:
                    proposal = tuple(proposal)
                    value = _jvd_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value

            if candidate_cost >= current_cost - 1e-10:
                break
            current, current_cost = candidate, candidate_cost
        if current_cost < best_cost:
            best_cost, best_plan = current_cost, current

    # Exchange a whole box and globally reassign the order. These moves can
    # improve even when neither opening nor closing a box alone is beneficial.
    budget = 180000
    for _ in range(2):
        active = set(best_plan)
        marginal = sorted(
            (
                fees[k] - sum(
                    max(0.0, rows[a][best_plan[a]] - row[k])
                    for a, row in enumerate(rows) if k in row
                ),
                k,
            )
            for k in facilities if k not in active
        )
        exchange_targets = tuple(sorted(
            set(targets[:16]) | {k for _, k in marginal[:12]} | {0}
        ))
        candidate, candidate_cost = best_plan, best_cost
        closings = sorted(active, key=lambda k: fees[k], reverse=True)[:12]
        for closed in closings:
            remaining = active - {closed}
            for k in exchange_targets:
                if k == closed:
                    continue
                allowed = remaining | {k}
                variants = (False, True) if 0 not in allowed else (False,)
                for add_fallback in variants:
                    permitted = allowed | {0} if add_fallback else allowed
                    work = m * len(permitted)
                    if work > budget:
                        continue
                    budget -= work
                    permitted = tuple(sorted(permitted))
                    proposal = []
                    for row in rows:
                        alternatives = [f for f in permitted if f in row]
                        if not alternatives:
                            break
                        proposal.append(min(alternatives, key=row.get))
                    if len(proposal) != m:
                        continue
                    proposal = tuple(proposal)
                    value = _jvd_cost(rows, fees, proposal)
                    if value < candidate_cost - 1e-10:
                        candidate, candidate_cost = proposal, value
        if candidate_cost >= best_cost - 1e-10:
            break
        best_cost, best_plan = candidate_cost, candidate
        if budget <= 0:
            break
    return best_plan


def _jvd_plan(rows, fees):
    m = len(rows)
    if m == 1:
        return (min(rows[0], key=lambda k: rows[0][k] + fees[k]),)

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    nonnegative = all(fees[k] >= 0.0 for k in facilities)
    infinity = float("inf")

    # Safe order-specific dominance: transferring every item of a dominated
    # box to its dominator cannot increase variable costs or total box fees.
    # Retain fallback explicitly for the large-order search's feasible seeds.
    if nonnegative and nf <= 160 and nf * nf * m <= 250000:
        matrix = np.asarray([
            [row.get(k, infinity) for row in rows] for k in facilities
        ], dtype=float)
        fee_vector = np.asarray([fees[k] for k in facilities], dtype=float)
        identifiers = np.asarray(facilities, dtype=int)
        retained = []
        for f, k in enumerate(facilities):
            if k == 0:
                retained.append(k)
                continue
            weak = (
                (fee_vector <= fee_vector[f])
                & np.all(matrix <= matrix[f], axis=1)
            )
            strict = (
                (fee_vector < fee_vector[f])
                | np.any(matrix < matrix[f], axis=1)
                | (identifiers < k)
            )
            if not np.any(weak & strict):
                retained.append(k)
        if len(retained) < nf:
            allowed = set(retained)
            rows = [{k: v for k, v in row.items() if k in allowed} for row in rows]
            facilities = retained
            nf = len(facilities)

    subset_work = (
        (m + 1) * (1 << nf)
        if nonnegative and nf <= 19 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if nonnegative and m <= 14 and nf * (1 << m) <= 2100000
        else infinity
    )

    if (
        subset_work <= 4000000
        and (subset_work <= 6 * partition_work or partition_work > 7000000)
    ):
        return _jvd_subset(rows, fees, facilities)

    if partition_work <= 7000000:
        size = 1 << m
        group_cost = np.full(size, infinity, dtype=float)
        group_facility = np.zeros(size, dtype=int)
        sums = np.empty(size, dtype=float)

        for k in facilities:
            sums[0] = 0.0
            for a, row in enumerate(rows):
                step = 1 << a
                sums[step:2 * step] = sums[:step] + row.get(k, infinity)
            costs = sums + fees[k]
            better = costs < group_cost
            better[0] = False
            group_cost[better] = costs[better]
            group_facility[better] = k

        # Store submasks only for the lower m-1 bits. Anchoring each group
        # on the highest set bit halves the partition transitions.
        half = size >> 1
        submasks = [None] * half
        submasks[0] = np.asarray([0], dtype=np.int32)
        for mask in range(1, half):
            bit = mask & -mask
            previous = submasks[mask ^ bit]
            submasks[mask] = np.concatenate((previous, previous + bit))

        values = np.full(size, infinity, dtype=float)
        choices = np.zeros(size, dtype=np.int32)
        values[0] = 0.0
        for a in range(m):
            root = 1 << a
            for remainder in range(root):
                subsets = submasks[remainder]
                groups = root + subsets
                candidates = group_cost[groups] + values[remainder ^ subsets]
                position = int(np.argmin(candidates))
                mask = root + remainder
                values[mask] = candidates[position]
                choices[mask] = groups[position]

        plan = [0] * m
        mask = size - 1
        while mask:
            group = int(choices[mask])
            k = int(group_facility[group])
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    if nf <= 14 and (1 << nf) * sum(map(len, rows)) <= 300000:
        # Unlike opened-subset enumeration, this DP also handles negative
        # fees: a fee is collected only when its facility ships an item.
        bits = {k: 1 << f for f, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            following = {}
            for mask, (cost, plan) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    next_mask = mask | bit
                    value = cost + variable + (0.0 if mask & bit else fees[k])
                    old = following.get(next_mask)
                    if old is None or value < old[0]:
                        following[next_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]

    return _jvd_search(rows, fees, facilities, nonnegative)


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

    # Malformed envelopes are handled explicitly. Valid records always use
    # their tagged evaluator; no alternate continuation policy is substituted.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    opportunities = {}
    if isinstance(data, dict):
        schema = data.get("schema")
        records = data.get("items")
        if (
            isinstance(schema, str)
            and schema == "online_joint_values_v2"
            and isinstance(records, (tuple, list))
        ):
            raw_B = data.get("noise_pairs")
            B = (
                int(raw_B)
                if isinstance(raw_B, (int, np.integer))
                and 1 <= int(raw_B) <= 128
                else 0
            )
            wanted = set(items)
            if h > 0:
                limit = min(len(records), int(S.shape[1]))
                for position in range(limit):
                    record = records[position]
                    if not isinstance(record, (tuple, list)) or len(record) != 7:
                        continue
                    raw_item = record[1]
                    if not isinstance(raw_item, (int, np.integer)):
                        continue
                    item = int(raw_item)
                    if item not in wanted or item in opportunities:
                        continue
                    values = _jvd_opportunities(record, item, S, h, B, K, T)
                    if values is not None:
                        opportunities[item] = values

    if not items:
        return {}

    rows = []
    candidates = {0}
    for item in items:
        continuation = opportunities.get(item, {})
        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                variable = float(inst.c[k, item, j])
                adjusted = variable + continuation.get(k, 0.0)
                # Reject only a numerically corrupted adjustment, never scale
                # a valid continuation estimate or add an inventory heuristic.
                if not np.isfinite(adjusted) and np.isfinite(variable):
                    adjusted = variable
                row[k] = adjusted
                candidates.add(k)
        rows.append(row)

    fees = {k: float(inst.b[k, j]) for k in candidates}
    plan = _jvd_plan(rows, fees)
    return {item: int(plan[a]) for a, item in enumerate(items)}