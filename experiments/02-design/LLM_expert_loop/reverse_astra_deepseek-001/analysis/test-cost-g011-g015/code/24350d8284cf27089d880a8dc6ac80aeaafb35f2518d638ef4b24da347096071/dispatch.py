# DISPATCH_STRATEGY: Decode the artifact once per represented item in this call.
# Use exact continuation-value finite differences at h=max(0,T-t-1), with no
# additional scarcity multipliers. Optimize the complete current order, paying
# each used facility's box fee once, including fallback. For larger orders,
# strengthen bounded multistart search with valid facility-location dual bounds,
# reduced-cost fixing, and exact multi-facility neighborhoods. Keep no history.

def _oj_decode(record, K, H, B):
    if not isinstance(record, (tuple, list)) or len(record) != 4:
        return None
    _, facilities, encoding, payload = record
    if not isinstance(facilities, (tuple, list)):
        return None
    G = len(facilities)
    if not 0 < G < K:
        return None
    if not all(isinstance(k, int) and 0 < k < K for k in facilities):
        return None
    if any(facilities[g] >= facilities[g + 1] for g in range(G - 1)):
        return None
    if not isinstance(encoding, str):
        return None
    if not isinstance(payload, (tuple, list)) or len(payload) != 4:
        return None
    blob = payload[3]
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > 1048576:
        return None
    facilities = tuple(facilities)

    if encoding == "bellman":
        shape, knots, unit, _ = payload
        if not isinstance(shape, (tuple, list)) or len(shape) != G:
            return None
        if not all(isinstance(w, int) and w > 0 for w in shape):
            return None
        if not isinstance(knots, (tuple, list)) or not 1 <= len(knots) <= 4096:
            return None
        if not all(isinstance(x, int) and x >= 0 for x in knots):
            return None
        if knots[0] != 0 or knots[-1] != H:
            return None
        if any(knots[r] >= knots[r + 1] for r in range(len(knots) - 1)):
            return None
        if not isinstance(unit, (int, float)):
            return None
        try:
            unit = float(unit)
        except (ValueError, OverflowError):
            return None
        if not 0.0 < unit < float("inf"):
            return None
        if not unit * 16777215.0 < float("inf"):
            return None

        strides = []
        N = 1
        for width in shape:
            strides.append(N)
            N *= width
            if N > 100000:
                return None
        if len(blob) != 3 * N * len(knots):
            return None
        return (
            encoding, facilities,
            (tuple(shape), tuple(knots), unit, blob, tuple(strides), N),
        )

    if encoding != "envelope" or not isinstance(B, int) or not 1 <= B <= 256:
        return None
    if not all(isinstance(x, (int, float)) for x in payload[:3]):
        return None
    try:
        price_unit, mean_unit, noise_unit = (float(x) for x in payload[:3])
    except (ValueError, OverflowError):
        return None
    if not all(0.0 < x < float("inf")
               for x in (price_unit, mean_unit, noise_unit)):
        return None

    width = G + 1 + B
    face_bytes = 2 * width
    if len(blob) % face_bytes:
        return None
    F = len(blob) // face_bytes
    if not 2 <= F <= 64:
        return None

    words = np.frombuffer(blob, dtype="<u2").reshape(F, width)
    with np.errstate(all="ignore"):
        prices = words[:, :G].astype(float) * price_unit
        means = words[:, G].astype(float) * mean_unit
        noises = (words[:, G + 1:].astype(float) - 32768.0) * noise_unit
    if not (np.isfinite(prices).all()
            and np.isfinite(means).all()
            and np.isfinite(noises).all()):
        return None
    return encoding, facilities, (prices, means, noises)


def _oj_opportunity(model, item, S, h):
    if model is None or h <= 0:
        return {}
    encoding, facilities, payload = model
    stocks = [float(S[k, item]) for k in facilities]
    if not all(0.0 <= stock < float("inf") for stock in stocks):
        return {}
    available = [g for g, stock in enumerate(stocks) if stock >= 1.0]
    if not available:
        return {}

    if encoding == "bellman":
        shape, knots, unit, blob, strides, N = payload
        coordinates = [
            min(shape[g] - 1, max(0, int(stocks[g])))
            for g in range(len(facilities))
        ]
        index = sum(x * stride for x, stride in zip(coordinates, strides))
        if h >= knots[-1]:
            low = high = len(knots) - 1
            fraction = 0.0
        else:
            low, high = 0, len(knots) - 1
            while high - low > 1:
                middle = (low + high) // 2
                if knots[middle] <= h:
                    low = middle
                else:
                    high = middle
            fraction = (h - knots[low]) / (knots[high] - knots[low])

        offset = 3 * (low * N + index)
        base_low = blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
        base_high = base_low
        if high != low:
            offset = 3 * (high * N + index)
            base_high = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )

        result = {}
        for g in available:
            # Deplete the actual live inventory BEFORE clamping.
            depleted_coordinate = min(
                shape[g] - 1, max(0, int(stocks[g] - 1.0))
            )
            depleted_index = (
                index + (depleted_coordinate - coordinates[g]) * strides[g]
            )
            if depleted_index == index:
                result[facilities[g]] = 0.0
                continue
            offset = 3 * (low * N + depleted_index)
            after_low = (
                blob[offset] + 256 * blob[offset + 1] + 65536 * blob[offset + 2]
            )
            difference = (1.0 - fraction) * (base_low - after_low)
            if high != low:
                offset = 3 * (high * N + depleted_index)
                after_high = (
                    blob[offset] + 256 * blob[offset + 1]
                    + 65536 * blob[offset + 2]
                )
                difference += fraction * (base_high - after_high)
            result[facilities[g]] = max(0.0, difference * unit)
        return result

    prices, means, noises = payload
    with np.errstate(all="ignore"):
        time_means = float(h) * means
        deviations = float(h) ** 0.5 * noises
        intercepts = np.concatenate((
            np.maximum(0.0, time_means[:, None] + deviations),
            np.maximum(0.0, time_means[:, None] - deviations),
        ), axis=1)
        averages = intercepts.mean(axis=1)
        correction = np.zeros_like(time_means)
        np.divide(time_means, averages, out=correction, where=averages > 0.0)
        intercepts *= correction[:, None]
        inventory_terms = prices.dot(np.asarray(stocks, dtype=float))
        face_values = inventory_terms[:, None] + intercepts

    if not np.isfinite(face_values).all():
        return {}

    # For each scenario:
    # V(s)-V(s-e_g) = max_f(pi[f,g] - (face_value[f]-min_f face_value[f])).
    # This is an exact re-minimization over ALL faces, not an active-face slope.
    gaps = face_values - face_values.min(axis=0)[None, :]
    result = {}
    for start in range(0, len(available), 16):
        group = available[start:start + 16]
        with np.errstate(all="ignore"):
            differences = (
                prices[:, group, None] - gaps[:, None, :]
            ).max(axis=0).mean(axis=1)
        if not np.isfinite(differences).all():
            return {}
        for g, difference in zip(group, differences):
            result[facilities[g]] = max(0.0, float(difference))
    return result


def _oj_exact(matrix, fees):
    m, nf = matrix.shape
    if m == 0:
        return ()
    if nf == 0 or not np.isfinite(matrix).any(axis=1).all():
        return None
    if m == 1:
        return (int(np.argmin(matrix[0] + fees)),)
    if nf == 1:
        return (0,) * m

    infinity = float("inf")
    nonnegative = bool((fees >= 0.0).all())
    mask_work = m * (1 << nf) if nf <= 18 else infinity
    partition_work = (
        nf * (1 << m) + 8 * 3 ** m if m <= 11 else infinity
    )
    mask_allowed = nonnegative and mask_work <= 300000
    partition_allowed = (
        nonnegative and m <= 11 and nf * (1 << m) <= 250000
    )

    if mask_allowed and (
        not partition_allowed or mask_work <= partition_work
    ):
        size = 1 << nf
        minima = np.full((size, m), infinity, dtype=float)
        box_sums = np.zeros(size, dtype=float)
        for k in range(nf):
            bit = 1 << k
            np.minimum(
                minima[:bit], matrix[:, k], out=minima[bit:2 * bit]
            )
            box_sums[bit:2 * bit] = box_sums[:bit] + fees[k]
        scores = minima.sum(axis=1) + box_sums
        mask = int(np.argmin(scores))
        if not np.isfinite(scores[mask]):
            return None
        selected = [k for k in range(nf) if mask & (1 << k)]
        choices = np.argmin(matrix[:, selected], axis=1)
        return tuple(selected[int(a)] for a in choices)

    if partition_allowed:
        size = 1 << m
        group_values = np.zeros((size, nf), dtype=float)
        for a in range(m):
            bit = 1 << a
            group_values[bit:2 * bit] = group_values[:bit] + matrix[a]
        group_values += fees
        group_facility = np.argmin(group_values, axis=1).tolist()
        group_cost = np.min(group_values, axis=1).tolist()

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0
        for mask in range(1, size):
            root = mask & -mask
            rest = mask ^ root
            subset = rest
            best_value, best_group = infinity, 0
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_value:
                    best_value, best_group = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & rest
            values[mask], choices[mask] = best_value, best_group

        plan = [0] * m
        mask = size - 1
        while mask:
            group = choices[mask]
            if group == 0:
                return None
            k = group_facility[group]
            remaining = group
            while remaining:
                bit = remaining & -remaining
                plan[bit.bit_length() - 1] = k
                remaining ^= bit
            mask ^= group
        return tuple(plan)

    # Used-set DP charges even negative fees only for facilities actually used.
    if nf <= 12 and m * nf * (1 << nf) <= 160000:
        states = {0: (0.0, ())}
        for a in range(m):
            available = np.flatnonzero(np.isfinite(matrix[a])).tolist()
            following = {}
            for mask, (cost, plan) in states.items():
                for k in available:
                    bit = 1 << k
                    new_mask = mask | bit
                    value = cost + matrix[a, k]
                    if not mask & bit:
                        value += fees[k]
                    old = following.get(new_mask)
                    if old is None or value < old[0]:
                        following[new_mask] = (value, plan + (k,))
            states = following
        return min(states.values(), key=lambda entry: entry[0])[1]
    return None


def _oj_improve(matrix, fees, start, targets):
    m, nf = matrix.shape
    rr = np.arange(m)
    score = lambda p: float(
        matrix[rr, np.asarray(p, dtype=int)].sum()
        + fees[np.unique(p)].sum()
    )
    current = tuple(int(k) for k in start)
    current_cost = score(current)

    for _ in range(6):
        indices = np.asarray(current, dtype=int)
        counts = np.bincount(indices, minlength=nf)
        groups = {}
        for a, k in enumerate(current):
            groups.setdefault(k, []).append(a)
        candidate, candidate_cost = current, current_cost

        opening = np.where(counts > 0, 0.0, fees)
        closing = np.where(counts[indices] == 1, fees[indices], 0.0)
        changes = (
            matrix - matrix[rr, indices][:, None]
            + opening[None, :] - closing[:, None]
        )
        changes[rr, indices] = 0.0
        location = int(np.argmin(changes))
        a, k = divmod(location, nf)
        if changes[a, k] < -1e-10:
            proposal = list(current)
            proposal[a] = k
            proposal = tuple(proposal)
            value = score(proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        for k in targets:
            proposal = list(current)
            for old, members in groups.items():
                if old == k:
                    continue
                eligible = [
                    (a, float(matrix[a, k] - matrix[a, old]))
                    for a in members if np.isfinite(matrix[a, k])
                ]
                negative = [(a, delta) for a, delta in eligible if delta < 0.0]
                chosen = [a for a, _ in negative]
                shipping_change = sum(delta for _, delta in negative)
                change = shipping_change
                if len(chosen) == len(members):
                    change -= fees[old]
                if (
                    fees[old] < 0.0 and len(chosen) == len(members)
                    and len(chosen) > 1
                ):
                    leave, leave_delta = max(negative, key=lambda entry: entry[1])
                    partial_change = shipping_change - leave_delta
                    if partial_change < change:
                        chosen = [a for a in chosen if a != leave]
                        change = partial_change
                if change >= 0.0:
                    chosen, change = [], 0.0
                if len(eligible) == len(members):
                    full_change = sum(delta for _, delta in eligible) - fees[old]
                    if full_change < change:
                        chosen = members
                for a in chosen:
                    proposal[a] = k

            proposal = tuple(proposal)
            value = score(proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        for closed in sorted(groups, key=lambda k: (-fees[k], k))[:24]:
            allowed = sorted((set(groups) | {0}) - {closed})
            if not allowed:
                continue
            members = groups[closed]
            submatrix = matrix[np.ix_(members, allowed)]
            if not np.isfinite(submatrix).any(axis=1).all():
                continue
            destinations = np.argmin(submatrix, axis=1)
            proposal = list(current)
            for a, destination in zip(members, destinations):
                proposal[a] = allowed[int(destination)]
            proposal = tuple(proposal)
            value = score(proposal)
            if value < candidate_cost - 1e-10:
                candidate, candidate_cost = proposal, value

        if candidate == current:
            break
        current, current_cost = candidate, candidate_cost
    return current


def _oj_route(rows, fee_map):
    m = len(rows)
    if not m:
        return ()
    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    matrix = np.asarray([
        [row.get(k, float("inf")) for k in facilities] for row in rows
    ], dtype=float)
    fees = np.asarray([fee_map[k] for k in facilities], dtype=float)

    exact = _oj_exact(matrix, fees)
    if exact is not None:
        return tuple(facilities[k] for k in exact)

    rr = np.arange(m)
    score = lambda p: float(
        matrix[rr, np.asarray(p, dtype=int)].sum()
        + fees[np.unique(p)].sum()
    )
    base = (0,) * m
    cheapest = tuple(int(k) for k in np.argmin(matrix, axis=1))
    standalone = tuple(int(k) for k in np.argmin(matrix + fees, axis=1))
    seeds = {base, cheapest, standalone}
    ranked = []
    seed_values = [0.0] * nf

    for k in range(nf):
        available = np.isfinite(matrix[:, k])
        full = tuple(k if available[a] else cheapest[a] for a in range(m))
        fallback_full = tuple(k if available[a] else 0 for a in range(m))
        selective = tuple(
            k if matrix[a, k] < matrix[a, 0] else 0 for a in range(m)
        )
        seeds.update((full, fallback_full, selective))
        value = min(score(full), score(fallback_full), score(selective))
        seed_values[k] = value
        ranked.append((value, k))

    ranked.sort()
    targets = tuple(k for _, k in ranked[:24])
    scored = sorted((score(plan), plan) for plan in seeds)
    best_cost, best = scored[0]
    for _, start in scored[:2]:
        proposal = _oj_improve(matrix, fees, start, targets)
        value = score(proposal)
        if value < best_cost:
            best_cost, best = value, proposal

    if not bool((fees >= 0.0).all()):
        return tuple(facilities[k] for k in best)

    # Facility-location dual: sum_i max(dual[i]-cost[i,k],0) <= fee[k].
    # Its objective is a lower bound on this COMPLETE order's cost.
    # For any used assignment (a,k), the reduced-cost lower bound additionally
    # contains slack[k] + max(cost[a,k]-dual[a],0). Thus the following fixing
    # cannot discard a strictly better allocation.
    working = matrix.copy()
    slack = fees.copy()
    for sweep in range(2):
        dual = working.min(axis=1)
        second = np.partition(working, 1, axis=1)[:, 1]
        regret = second - dual
        ordering = np.argsort(-regret if sweep == 0 else regret, kind="stable")
        slack = fees.copy()

        for a in ordering:
            old = float(dual[a])
            new = float(np.min(np.maximum(working[a], old) + slack))
            if new > old:
                change = (
                    np.maximum(0.0, new - working[a])
                    - np.maximum(0.0, old - working[a])
                )
                slack = np.maximum(0.0, slack - change)
                dual[a] = new

        lower_bound = float(dual.sum())
        tolerance = 1e-9 * (
            1.0 + abs(best_cost) + float(np.abs(dual).sum())
            + float(np.abs(fees).sum())
        )
        gap = best_cost - lower_bound
        if gap <= tolerance:
            return tuple(facilities[k] for k in best)

        reduced = slack[None, :] + np.maximum(
            0.0, working - dual[:, None]
        )
        discard = reduced > gap + tolerance
        # Retain the incumbent explicitly against floating-point roundoff.
        discard[rr, np.asarray(best, dtype=int)] = False
        working[discard] = float("inf")

    active = np.flatnonzero(np.isfinite(working).any(axis=0)).tolist()
    exact = _oj_exact(working[:, active], fees[active])
    if exact is not None:
        proposal = tuple(active[k] for k in exact)
        value = score(proposal)
        if value < best_cost:
            best_cost, best = value, proposal
        return tuple(facilities[k] for k in best)

    # Exact cores jointly open/close several facilities, escaping one-box
    # local minima. Every core contains all incumbent facilities.
    core_limit = 0
    while core_limit < 18 and m * (1 << (core_limit + 1)) <= 300000:
        core_limit += 1

    current_variables = matrix[rr, np.asarray(best, dtype=int)]
    savings = np.maximum(
        0.0, current_variables[:, None] - working
    ).sum(axis=0)
    used = set(best)
    pending = sorted(
        (k for k in active if k not in used),
        key=lambda k: (
            min(seed_values[k] - best_cost, float(fees[k] - savings[k])),
            float(slack[k]), k,
        ),
    )
    before_cores = best_cost
    for _ in range(4):
        used = set(best)
        room = core_limit - len(used)
        if room <= 0:
            break
        pending = [k for k in pending if k not in used]
        if not pending:
            break
        extras, pending = pending[:room], pending[room:]
        core = sorted(used | set(extras))
        solution = _oj_exact(working[:, core], fees[core])
        if solution is None:
            break
        proposal = tuple(core[k] for k in solution)
        value = score(proposal)
        if value < best_cost - 1e-10:
            best_cost, best = value, proposal

    if best_cost < before_cores - 1e-10:
        proposal = _oj_improve(matrix, fees, best, targets)
        value = score(proposal)
        if value < best_cost:
            best_cost, best = value, proposal

    # Exact small shipment-group neighborhoods can also open multiple new
    # boxes. Fees of facilities used by FIXED ITEMS OF THIS SAME ORDER are
    # zero only inside the residual subproblem; the final score charges each
    # actual current-order box once. There is no cross-order fee credit.
    groups = {}
    for a, k in enumerate(best):
        groups.setdefault(k, []).append(a)
    group_keys = sorted(groups, key=lambda k: (-fees[k], k))[:8]
    neighborhoods = []
    for position, k in enumerate(group_keys):
        if len(groups[k]) <= 9:
            neighborhoods.append((-float(fees[k]), tuple(groups[k])))
        for other in group_keys[position + 1:]:
            members = tuple(sorted(groups[k] + groups[other]))
            if len(members) <= 9:
                neighborhoods.append((
                    -float(fees[k] + fees[other]), members
                ))
    neighborhoods.sort()
    visited = set()
    attempts = 0
    for _, members in neighborhoods:
        if members in visited:
            continue
        visited.add(members)
        attempts += 1
        if attempts > 3:
            break
        free = set(members)
        fixed_facilities = {
            best[a] for a in range(m) if a not in free
        }
        local_fees = fees.copy()
        if fixed_facilities:
            local_fees[list(fixed_facilities)] = 0.0
        solution = _oj_exact(matrix[list(members), :], local_fees)
        if solution is None:
            continue
        proposal = list(best)
        for a, k in zip(members, solution):
            proposal[a] = k
        proposal = tuple(proposal)
        value = score(proposal)
        if value < best_cost - 1e-10:
            best_cost, best = value, proposal

    return tuple(facilities[k] for k in best)


def dispatch(q, j, S, rng, artifact, t, T):
    items = tuple(int(i) for i in inst.order_types[q])
    K = int(inst.n_facilities)
    h = max(0, int(T) - int(t) - 1)

    # Invalid artifacts have an explicit, zero-continuation recovery path.
    # Valid models are always consumed as the inventory decision signal.
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError, KeyError):
        data = None

    models = {}
    decode_cache = {}
    B = 0
    if isinstance(data, dict):
        schema = data.get("schema")
        candidate_B = data.get("noise_pairs")
        records = data.get("items")
        if (
            isinstance(schema, str) and schema == "online_joint_values_v2"
            and isinstance(candidate_B, int) and 1 <= candidate_B <= 256
            and isinstance(records, (tuple, list))
            and len(records) <= int(S.shape[1])
        ):
            B = candidate_B
            wanted = set(items)
            for record in records:
                if not isinstance(record, (tuple, list)) or len(record) != 4:
                    continue
                item = record[0]
                if not isinstance(item, int) or item not in wanted:
                    continue
                if item in models:
                    models[item] = None
                else:
                    models[item] = record

    if not items:
        return {}

    H = max(0, int(inst.T) - 1)
    rows = []
    for item in items:
        opportunity = {}
        record = models.get(item)
        if h > 0 and record is not None:
            if item not in decode_cache:
                decode_cache[item] = _oj_decode(record, K, H, B)
            decoded = decode_cache[item]
            if decoded is not None:
                opportunity = _oj_opportunity(decoded, item, S, h)

        row = {0: float(inst.c[0, item, j])}
        for k in range(1, K):
            if float(S[k, item]) >= 1.0:
                row[k] = float(inst.c[k, item, j]) + opportunity.get(k, 0.0)
        rows.append(row)

    active = {k for row in rows for k in row}
    fees = {k: float(inst.b[k, j]) for k in active}
    plan = _oj_route(rows, fees)
    return {item: int(k) for item, k in zip(items, plan)}