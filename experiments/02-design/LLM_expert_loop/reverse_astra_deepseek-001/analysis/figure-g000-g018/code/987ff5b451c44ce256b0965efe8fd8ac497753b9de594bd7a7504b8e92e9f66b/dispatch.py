# DISPATCH_STRATEGY: Interpolate the artifact's finite-horizon marginal values
# at h=T-t-1 and current pre-consumption stock, then optimize the entire order
# using shipping cost plus inventory bids and one box fee per used facility.
# Use bounded exact dynamic programs when small, otherwise multi-start
# consolidation search. Structurally invalid artifacts explicitly use zero
# bids as a degraded mode; valid artifacts supply the primary scarcity signal.

def _fh_interval(axis, value):
    if value <= axis[0]:
        return 0, 0, 0.0
    last = len(axis) - 1
    if value >= axis[last]:
        return last, last, 0.0
    low, high = 0, last
    while high - low > 1:
        middle = (low + high) // 2
        if axis[middle] <= value:
            low = middle
        else:
            high = middle
    weight = (value - axis[low]) / (axis[high] - axis[low])
    return low, high, weight


def _fh_read_bids(data, h, S, items, K, I):
    # None signals an explicitly invalid/missing artifact, not a learned
    # zero-valued surface.
    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    if not isinstance(schema, str):
        return None
    if schema != "stochastic_inventory_marginals_v1":
        return None
    if h <= 0:
        return {}

    periods = data.get("periods")
    axes = data.get("resource_axes")
    unit = data.get("price_unit")
    packed = data.get("bids_u16le")

    if not isinstance(periods, (tuple, list)):
        return None
    if not isinstance(axes, (tuple, list)):
        return None
    if not isinstance(packed, (bytes, bytearray)):
        return None
    if not isinstance(unit, (int, float)):
        return None
    if not (0.0 < unit < 1e300):
        return None

    # The fixed presolve emits at most 13 period knots, 15 stock knots,
    # and less than 220 KB. These generous limits bound corrupted inputs.
    H = len(periods)
    if H == 0 or H > 64 or len(packed) > 500000:
        return None
    if len(axes) > min(20000, max(0, (K - 1) * I)):
        return None

    previous = -1
    for value in periods:
        if not isinstance(value, int) or value <= previous:
            return None
        previous = value
    if periods[0] != 0:
        return None

    wanted = set(items)
    targets = []
    offset = 0
    previous_id = -1
    for entry in axes:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return None
        resource, knots = entry
        if not isinstance(resource, int):
            return None
        if resource <= previous_id or not (I <= resource < K * I):
            return None
        previous_id = resource
        if not isinstance(knots, (tuple, list)):
            return None
        width = len(knots)
        if width == 0 or width > 64:
            return None

        previous_stock = 0
        for stock in knots:
            if not isinstance(stock, int) or stock <= previous_stock:
                return None
            previous_stock = stock

        next_offset = offset + 2 * H * width
        if next_offset > len(packed):
            return None
        k, i = divmod(resource, I)
        if i in wanted:
            stock = float(S[k, i])
            if 0.0 < stock <= knots[-1]:
                targets.append((resource, knots, stock, offset))
        offset = next_offset

    if offset != len(packed):
        return None

    a0, a1, time_weight = _fh_interval(periods, h)
    bids = {}
    for resource, knots, stock, start in targets:
        z0, z1, stock_weight = _fh_interval(knots, stock)
        width = len(knots)

        p00 = start + 2 * (a0 * width + z0)
        p01 = start + 2 * (a0 * width + z1)
        p10 = start + 2 * (a1 * width + z0)
        p11 = start + 2 * (a1 * width + z1)

        v00 = packed[p00] | (packed[p00 + 1] << 8)
        v01 = packed[p01] | (packed[p01 + 1] << 8)
        v10 = packed[p10] | (packed[p10 + 1] << 8)
        v11 = packed[p11] | (packed[p11 + 1] << 8)

        early = v00 + stock_weight * (v01 - v00)
        late = v10 + stock_weight * (v11 - v10)
        bids[resource] = float(unit) * (
            early + time_weight * (late - early)
        )
    return bids


def _fh_cost(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _fh_refine(rows, fees, initial, candidates, rounds):
    plan = tuple(initial)
    value = _fh_cost(rows, fees, plan)

    for _ in range(rounds):
        original = plan

        # Sequential exact single-item moves include opening and closing boxes.
        working = list(plan)
        counts = {}
        for k in working:
            counts[k] = counts.get(k, 0) + 1
        for a, row in enumerate(rows):
            old = working[a]
            closing_credit = fees[old] if counts[old] == 1 else 0.0
            chosen = old
            best_delta = 0.0
            for k, variable in row.items():
                if k == old:
                    continue
                delta = variable - row[old] - closing_credit
                if counts.get(k, 0) == 0:
                    delta += fees[k]
                if delta < best_delta - 1e-10:
                    best_delta, chosen = delta, k
            if chosen != old:
                counts[old] -= 1
                counts[chosen] = counts.get(chosen, 0) + 1
                working[a] = chosen

        plan = tuple(working)
        value = _fh_cost(rows, fees, plan)
        groups = {}
        for a, k in enumerate(plan):
            groups.setdefault(k, []).append(a)

        best_plan, best_value = plan, value

        # A star move opens one target box and can close several source boxes.
        targets = list(candidates)
        present = set(targets)
        for k in sorted(groups, key=lambda k: (-len(groups[k]), k)):
            if k not in present and len(targets) < 64:
                targets.append(k)
                present.add(k)

        for target in targets:
            proposal = list(plan)
            for old, indices in groups.items():
                if old == target:
                    continue
                eligible = [
                    (a, rows[a][target] - rows[a][old])
                    for a in indices if target in rows[a]
                ]
                if not eligible:
                    continue

                selected = [a for a, delta in eligible if delta < 0.0]
                selected_delta = sum(
                    delta for _, delta in eligible if delta < 0.0
                )
                if len(selected) == len(indices):
                    selected_delta -= fees[old]
                if selected_delta >= 0.0:
                    selected, selected_delta = [], 0.0

                if len(eligible) == len(indices):
                    full_delta = sum(delta for _, delta in eligible) - fees[old]
                    if full_delta < selected_delta:
                        selected = indices

                for a in selected:
                    proposal[a] = target

            proposal = tuple(proposal)
            candidate_value = _fh_cost(rows, fees, proposal)
            if candidate_value < best_value - 1e-10:
                best_plan, best_value = proposal, candidate_value

        # Close an entire box, redistributing its items among boxes already
        # used by this order. Test fallback separately because its box is
        # not free when it was previously unused.
        closing_order = sorted(
            groups, key=lambda k: (-fees[k], -len(groups[k]), k)
        )[:24]
        for closed in closing_order:
            active = set(groups) - {closed}
            alternatives_sets = [active]
            if closed != 0 and 0 not in active:
                alternatives_sets.append(active | {0})

            for allowed in alternatives_sets:
                proposal = list(plan)
                feasible = True
                for a in groups[closed]:
                    alternatives = [k for k in rows[a] if k in allowed]
                    if not alternatives:
                        feasible = False
                        break
                    proposal[a] = min(
                        alternatives,
                        key=lambda k: (rows[a][k], k == 0, k),
                    )
                if feasible:
                    proposal = tuple(proposal)
                    candidate_value = _fh_cost(rows, fees, proposal)
                    if candidate_value < best_value - 1e-10:
                        best_plan, best_value = proposal, candidate_value

        plan, value = best_plan, best_value
        if plan == original:
            break

    return plan


def _fh_assign(rows, fees):
    m = len(rows)
    if m == 1:
        row = rows[0]
        return (
            min(row, key=lambda k: (row[k] + fees[k], k == 0, k)),
        )

    facilities = sorted({k for row in rows for k in row})
    nf = len(facilities)
    edge_count = sum(len(row) for row in rows)
    infinity = float("inf")
    budget = 100000

    mask_work = (
        (1 << nf) * edge_count if nf <= 16 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if mask_work <= budget and mask_work <= partition_work:
        # The state records exactly which facilities have shipped in THIS
        # order. Linked predecessors avoid copying long partial assignments.
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, None)}
        for row in rows:
            following = {}
            for mask, (cost, node) in states.items():
                for k, variable in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    candidate = cost + variable
                    if not (mask & bit):
                        candidate += fees[k]
                    incumbent = following.get(new_mask)
                    if incumbent is None or candidate < incumbent[0]:
                        following[new_mask] = (candidate, (k, node))
            states = following

        _, node = min(states.values(), key=lambda entry: entry[0])
        plan = []
        while node is not None:
            k, node = node
            plan.append(k)
        plan.reverse()
        return tuple(plan)

    if partition_work <= budget:
        # Each nonempty item subset is one box. With nonnegative box fees,
        # repeated subsets assigned to the same facility can be merged, so
        # this partition DP has the exact complete-order optimum.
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
                candidate = sums[mask] + fees[k]
                if candidate < group_cost[mask]:
                    group_cost[mask] = candidate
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
                candidate = group_cost[group] + values[mask ^ group]
                if candidate < values[mask]:
                    values[mask] = candidate
                    choices[mask] = group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder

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

    # Large orders: generate genuinely order-level seeds, then perform
    # bounded exact-cost local improvements under the same adjusted objective.
    variable_plan = tuple(
        min(row, key=lambda k: (row[k], k == 0, k))
        for row in rows
    )
    fallback_plan = (0,) * m
    best_plan = variable_plan
    best_value = _fh_cost(rows, fees, best_plan)
    fallback_value = _fh_cost(rows, fees, fallback_plan)
    if fallback_value < best_value:
        best_plan, best_value = fallback_plan, fallback_value

    ranked = []
    for k in facilities:
        anchored = tuple(
            k if k in row else variable_plan[a]
            for a, row in enumerate(rows)
        )
        fallback_anchor = tuple(k if k in row else 0 for row in rows)
        selective = tuple(
            k if k in row and row[k] < row[0] else 0
            for row in rows
        )
        rank_value = infinity
        for proposal in (anchored, fallback_anchor, selective):
            value = _fh_cost(rows, fees, proposal)
            rank_value = min(rank_value, value)
            if value < best_value:
                best_plan, best_value = proposal, value
        ranked.append((rank_value, k))
    ranked.sort()

    # Greedy construction prices each newly used box once, never globally.
    order = sorted(
        range(m),
        key=lambda a: (
            len(rows[a]),
            -(max(rows[a].values()) - min(rows[a].values())),
            a,
        ),
    )
    for sequence in (order, list(reversed(order))):
        used = set()
        proposal = [0] * m
        for a in sequence:
            row = rows[a]
            k = min(
                row,
                key=lambda k: (
                    row[k] + (0.0 if k in used else fees[k]),
                    k == 0,
                    k,
                ),
            )
            proposal[a] = k
            used.add(k)
        proposal = tuple(proposal)
        value = _fh_cost(rows, fees, proposal)
        if value < best_value:
            best_plan, best_value = proposal, value

    candidates = [k for _, k in ranked[:32]]
    if 0 not in candidates:
        candidates.append(0)

    # Pair seeds can cross a barrier where opening either box alone loses,
    # but opening both permits closing several expensive incumbent boxes.
    if edge_count <= 30000:
        pair_candidates = [k for _, k in ranked[:10]]
        for position, k in enumerate(pair_candidates):
            for other in pair_candidates[position + 1:]:
                proposal = []
                for row in rows:
                    available = [v for v in (k, other) if v in row]
                    if available:
                        proposal.append(min(
                            available, key=lambda v: (row[v], v == 0, v)
                        ))
                    else:
                        proposal.append(0)
                proposal = tuple(proposal)
                value = _fh_cost(rows, fees, proposal)
                if value < best_value:
                    best_plan, best_value = proposal, value

    refined = _fh_refine(rows, fees, best_plan, candidates, 5)
    refined_value = _fh_cost(rows, fees, refined)

    if variable_plan != best_plan and edge_count <= 20000:
        alternative = _fh_refine(
            rows, fees, variable_plan, candidates, 4
        )
        alternative_value = _fh_cost(rows, fees, alternative)
        if alternative_value < refined_value:
            refined = alternative

    return refined


def dispatch(q, j, S, rng, artifact, t, T):
    data = artifact_data(artifact, default=None)
    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    I = int(S.shape[1])
    h = max(0, int(T) - int(t) - 1)

    bids = _fh_read_bids(data, h, S, items, K, I)
    if bids is None:
        # Explicit degraded mode for absent or malformed artifacts.
        # Normal operation uses the decoded surface without rescaling it.
        bids = {}

    rows = []
    for i in items:
        row = {}
        for k in range(1, K):
            if float(S[k, i]) >= 1.0:
                row[k] = (
                    float(inst.c[k, i, j])
                    + bids.get(k * I + i, 0.0)
                )
        # Fallback has unlimited stock, zero inventory bid, and its normal
        # per-item cost. Its per-order box fee is included by the optimizer.
        row[0] = float(inst.c[0, i, j])
        rows.append(row)

    fees = [float(inst.b[k, j]) for k in range(K)]
    plan = _fh_assign(rows, fees)
    return {i: int(k) for i, k in zip(items, plan)}