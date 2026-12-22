# PRESOLVE_PURPOSE: Learn scarcity-adjusted item-facility-region savings priorities using order-pattern costs with per-order box fees.
# ARTIFACT_DATA_SCHEMA: dict with shape=(K,I,J), index_bytes=int, score_scale=float, entries=bytes; sorted records contain a little-endian unsigned flat index and signed int32 score code; score=code*score_scale, missing score=c[0,i,j]-c[k,i,j], facility-0 score=0.

def _priority_add_pattern(record, plan, item_count, constrained):
    plan = tuple(plan)
    if plan in record["patterns"]:
        return
    costs = record["costs"]
    fees = record["fees"]
    # This is the complete cost of ONE order, including fallback's box.
    cost = sum(costs[r][k] for r, k in enumerate(plan))
    cost += sum(fees[k] for k in set(plan))
    resources = tuple(
        k * item_count + record["items"][r]
        for r, k in enumerate(plan)
        if k != 0 and k * item_count + record["items"][r] in constrained
    )
    record["patterns"][plan] = (cost, resources)


def _priority_improve(values, fees, seed):
    """Improve a complete assignment using exact one-target consolidation moves."""
    plan = list(seed)
    targets = sorted(set(k for row in values for k in row))
    passes = min(10, 2 * len(plan) + 2)

    for _ in range(passes):
        groups = {}
        for r, k in enumerate(plan):
            groups.setdefault(k, []).append(r)

        winning_gain = 1.0e-10
        winning_target = None
        winning_moves = None

        for target in targets:
            group_options = []
            for source, members in groups.items():
                if source == target:
                    continue

                changes = [
                    (values[r][source] - values[r][target], r)
                    for r in members if target in values[r]
                ]
                if not changes:
                    continue

                best_gain = None
                best_moves = None
                positive = [(gain, r) for gain, r in changes if gain > 0.0]

                # A proper subset leaves the source's box fee unchanged.
                if len(members) > 1:
                    partial = positive
                    if len(partial) == len(members):
                        smallest = min(partial, key=lambda x: x[0])
                        partial = [x for x in partial if x[1] != smallest[1]]
                    elif not partial:
                        partial = [max(changes, key=lambda x: x[0])]
                    if partial:
                        best_gain = sum(x[0] for x in partial)
                        best_moves = tuple(x[1] for x in partial)

                # Moving the entire group removes this order's source box.
                if len(changes) == len(members):
                    full_gain = sum(x[0] for x in changes) + fees[source]
                    if best_gain is None or full_gain > best_gain:
                        best_gain = full_gain
                        best_moves = tuple(members)

                if best_gain is not None:
                    group_options.append((best_gain, best_moves))

            if not group_options:
                continue

            selected = [x for x in group_options if x[0] > 0.0]
            if not selected:
                # Also handles negative box fees without charging unused boxes.
                selected = [max(group_options, key=lambda x: x[0])]

            gain = sum(x[0] for x in selected)
            if target not in groups:
                gain -= fees[target]

            if gain > winning_gain:
                winning_gain = gain
                winning_target = target
                winning_moves = tuple(
                    r for _, members in selected for r in members
                )

        if winning_target is None:
            break
        for r in winning_moves:
            plan[r] = winning_target

    return tuple(plan)


def _priority_refresh(record, prices, item_count, constrained):
    items = record["items"]
    values = [
        {
            k: cost + (prices[k * item_count + i] if k != 0 else 0.0)
            for k, cost in record["costs"][r].items()
        }
        for r, i in enumerate(items)
    ]

    def adjusted(plan):
        base, resources = record["patterns"][plan]
        return base + sum(prices[rid] for rid in resources)

    best_existing = min(record["patterns"], key=adjusted)
    independent = tuple(
        min(row, key=lambda k: (row[k], k)) for row in values
    )
    common = set(values[0])
    for row in values[1:]:
        common.intersection_update(row)
    single = min(
        common,
        key=lambda k: sum(row[k] for row in values) + record["fees"][k]
    )

    seeds = {best_existing, independent, (single,) * len(items)}
    for seed in seeds:
        _priority_add_pattern(record, seed, item_count, constrained)
        improved = _priority_improve(values, record["fees"], seed)
        _priority_add_pattern(record, improved, item_count, constrained)

    if len(record["patterns"]) > 28:
        ranked = sorted(record["patterns"], key=lambda p: (adjusted(p), p))
        keep = set(ranked[:27])
        keep.add((0,) * len(items))
        record["patterns"] = {
            plan: value for plan, value in record["patterns"].items()
            if plan in keep
        }


def presolve(inst):
    K = int(inst.n_facilities)
    I = len(inst.S[0])
    J = len(inst.b[0])
    horizon = float(max(0, int(inst.T)))

    stock = [0.0] * (K * I)
    for k in range(1, K):
        for i in range(I):
            stock[k * I + i] = float(inst.S[k, i])

    # Unconditional per-period rates: no-arrival periods remain in the horizon.
    rates = [[0.0] * J for _ in range(I)]
    scenarios = []
    for q, order in enumerate(inst.order_types):
        items = tuple(int(i) for i in order)
        if not items:
            continue
        for j in range(J):
            probability = float(inst.lam[q, j])
            if probability <= 0.0:
                continue
            scenarios.append((items, j, probability))
            for i in items:
                rates[i][j] += probability

    demand = [horizon * sum(row) for row in rates]
    prices = [0.0] * (K * I)
    caps = {}

    for k in range(1, K):
        for i in range(I):
            rid = k * I + i
            if stock[rid] <= 0.0 or stock[rid] >= demand[i]:
                continue

            # Replacing one real shipment by fallback bounds its useful debit.
            # The bound allows both opening fallback and closing a negative-fee
            # source, and does not assume that a box was paid on an earlier order.
            cap = 0.0
            for j in range(J):
                if rates[i][j] > 0.0:
                    bound = (
                        float(inst.c[0, i, j]) - float(inst.c[k, i, j])
                        + max(0.0, float(inst.b[0, j]))
                        + max(0.0, -float(inst.b[k, j]))
                    )
                    cap = max(cap, bound)
            if cap > 0.0:
                caps[rid] = cap

    constrained = set(caps)
    scarce_items = {rid % I for rid in constrained}
    records = []

    for items, j, probability in scenarios:
        if not any(i in scarce_items for i in items):
            continue

        costs = []
        for i in items:
            row = {0: float(inst.c[0, i, j])}
            for k in range(1, K):
                if stock[k * I + i] > 0.0:
                    row[k] = float(inst.c[k, i, j])
            costs.append(row)

        record = {
            "items": items,
            "costs": costs,
            "fees": tuple(float(inst.b[k, j]) for k in range(K)),
            "mass": horizon * probability,
            "patterns": {},
        }
        fallback = (0,) * len(items)
        _priority_add_pattern(record, fallback, I, constrained)

        common = set(costs[0])
        for row in costs[1:]:
            common.intersection_update(row)
        for k in sorted(common):
            _priority_add_pattern(
                record, (k,) * len(items), I, constrained
            )

        independent = tuple(
            min(row, key=lambda k: (row[k], k)) for row in costs
        )
        _priority_add_pattern(record, independent, I, constrained)
        _priority_refresh(record, prices, I, constrained)

        fallback_cost = record["patterns"][fallback][0]
        cheapest = min(x[0] for x in record["patterns"].values())
        record["temperature_scale"] = max(
            1.0e-8,
            (fallback_cost - cheapest) / max(1, len(items))
        )
        records.append(record)

    if constrained and records:
        # Approximate the capacity-constrained fluid allocation using a
        # smoothed, dynamically generated set of complete order patterns.
        # Each pattern retains the exact simulator cost; only the optimization
        # over patterns is approximate.
        work = sum(
            len(rec["items"]) * sum(len(row) for row in rec["costs"])
            for rec in records
        )
        iterations = max(32, min(100, 8000000 // max(1, work)))
        squared_gradient = {rid: 0.04 for rid in constrained}
        averaged = {rid: 0.0 for rid in constrained}
        average_weight = 0.0

        for iteration in range(iterations):
            if iteration > 0 and iteration % 4 == 0:
                for record in records:
                    _priority_refresh(record, prices, I, constrained)

            use = {rid: 0.0 for rid in constrained}
            fraction = iteration / max(1, iterations - 1)

            for record in records:
                columns = list(record["patterns"].values())
                adjusted_costs = [
                    base + sum(prices[rid] for rid in resources)
                    for base, resources in columns
                ]
                minimum = min(adjusted_costs)
                temperature = record["temperature_scale"] * (
                    0.07 * (1.0 - fraction) + 0.008
                )

                weights = []
                for cost in adjusted_costs:
                    exponent = (minimum - cost) / temperature
                    weights.append(
                        0.0 if exponent < -45.0
                        else 2.718281828459045 ** exponent
                    )

                multiplier = record["mass"] / sum(weights)
                for weight, (_, resources) in zip(weights, columns):
                    if weight == 0.0:
                        continue
                    mass = multiplier * weight
                    for rid in resources:
                        use[rid] += mass

            for rid, cap in caps.items():
                i = rid % I
                gradient = (use[rid] - stock[rid]) / demand[i]
                squared_gradient[rid] += gradient * gradient
                step = 0.4 * cap / (squared_gradient[rid] ** 0.5)
                prices[rid] = min(
                    cap, max(0.0, prices[rid] + step * gradient)
                )

            if iteration >= iterations // 2:
                weight = 1.0 + fraction
                average_weight += weight
                for rid in constrained:
                    averaged[rid] += weight * prices[rid]

        for rid in constrained:
            prices[rid] = averaged[rid] / average_weight

    # Store the resulting three-dimensional PRIORITY table, not static costs,
    # demand arrays, order patterns, or a second decision signal.
    total_cells = K * I * J
    index_bytes = max(1, (max(0, total_cells - 1).bit_length() + 7) // 8)
    record_bytes = index_bytes + 4
    max_records = max(1, 232000 // record_bytes)
    selected = []

    for k in range(1, K):
        for i in range(I):
            rid = k * I + i
            if stock[rid] <= 0.0:
                continue
            debit = prices[rid]
            for j in range(J):
                score = (
                    float(inst.c[0, i, j])
                    - float(inst.c[k, i, j])
                    - debit
                )
                flat_index = (k * I + i) * J + j
                # If sparsification is necessary, preserve the adjustments
                # with greatest demand-weighted scarcity impact first.
                importance = rates[i][j] * (
                    debit + 1.0e-9 * (1.0 + abs(score))
                )
                selected.append((importance, flat_index, score))
                if len(selected) >= 2 * max_records:
                    selected.sort(key=lambda x: (-x[0], x[1]))
                    del selected[max_records:]

    if len(selected) > max_records:
        selected.sort(key=lambda x: (-x[0], x[1]))
        del selected[max_records:]
    selected.sort(key=lambda x: x[1])

    magnitude = max((abs(x[2]) for x in selected), default=0.0)
    score_scale = magnitude / 2147483000.0 if magnitude > 0.0 else 1.0
    packed = bytearray()
    for _, flat_index, score in selected:
        code = int(round(score / score_scale))
        code = max(-2147483647, min(2147483647, code))
        packed.extend(flat_index.to_bytes(index_bytes, "little", signed=False))
        packed.extend(code.to_bytes(4, "little", signed=True))

    return Artifact(
        id="scarce_region_scores",
        description=(
            "Scarcity-adjusted item-facility-region savings priorities learned "
            "from initial inventory and unconditional horizon demand, using "
            "complete order patterns with exact per-order box costs. For an "
            "order, maximizing summed priorities minus the box fees of its "
            "used facilities balances immediate savings against future stock "
            "value. Include fallback's box fee whenever fallback is used. "
            "The implied scarcity debit is a planning penalty, not a charged "
            "cost, and can be adapted to live inventory and remaining time."
        ),
        form=(
            "data has exactly four keys: shape: tuple[int,int,int]=(K,I,J); "
            "index_bytes: positive int B; score_scale: positive float; "
            "entries: bytes consisting of sorted fixed-width (B+4)-byte records. "
            "Each record contains a B-byte unsigned little-endian flat index "
            "u=(k*I+i)*J+j followed by a signed int32 little-endian code. "
            "Its priority is code*score_scale, in cost units. Facility 0 has "
            "priority 0. A missing real-facility entry has priority "
            "inst.c[0,i,j]-inst.c[k,i,j], i.e. zero learned scarcity debit. "
            "Entries concern initially stocked real facilities; always enforce "
            "live availability separately. Stored priorities approximate "
            "c[0,i,j]-c[k,i,j]-learned_nonnegative_scarcity_debit[k,i]. "
            "Infer a debit as max(0,c[0,i,j]-c[k,i,j]-priority) if adapting "
            "to live stock and horizon; no future-stock penalty is needed in "
            "the last period. Box fees are never embedded as per-item charges: "
            "evaluate every used facility's box once for the current order. "
            "At most 232000 bytes of records are stored; oversized tables "
            "retain the largest demand-weighted scarcity adjustments."
        ),
        data={
            "shape": (K, I, J),
            "index_bytes": index_bytes,
            "score_scale": score_scale,
            "entries": bytes(packed),
        },
    )