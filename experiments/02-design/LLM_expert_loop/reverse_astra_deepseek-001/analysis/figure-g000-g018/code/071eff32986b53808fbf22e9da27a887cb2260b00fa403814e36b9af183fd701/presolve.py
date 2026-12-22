# PRESOLVE_PURPOSE: Rank consolidation anchors using exact per-order shipping costs and demand-calibrated inventory opportunity prices.
# ARTIFACT_DATA_SCHEMA: dict{shape:(Q,J,K), widths:(r,f), rankings:bytes}; big-endian records [context:uint(r), count:uint8, facilities:uint(f)[count]], context=0 default or 1+q*J+j; earlier facilities are preferred.

def _anchor_costs(row, prices=None, full_pairs=True):
    """Evaluate singles and two-facility assignments, requiring each used box."""
    raw = row["costs"]
    resources = row["resources"]
    boxes = row["boxes"]
    n = len(raw)
    m = len(raw[0])
    inf = float("inf")

    if prices is None:
        unit = raw
    else:
        unit = []
        for a in range(n):
            unit.append([
                raw[a][h] + (
                    prices[resources[a][h]]
                    if resources[a][h] >= 0 else 0.0
                )
                for h in range(m)
            ])

    scores = [inf] * n
    coverage = [0] * n
    best_value = inf
    best_assignment = None

    # Every single-facility assignment pays that facility's box fee.
    for a in range(n):
        value = sum(unit[a]) + boxes[a]
        if value < inf:
            scores[a] = value
            coverage[a] = m
            if value < best_value:
                best_value = value
                best_assignment = [a] * m

    if m >= 2:
        for a in range(n):
            # Facility 0 occupies local position zero. Initial screening
            # evaluates only its pairs; subsequent evaluations use all pairs.
            if not full_pairs and a != 0:
                continue

            ua = unit[a]
            for b in range(a + 1, n):
                ub = unit[b]
                variable = 0.0
                count_a = 0
                valid = True

                for h in range(m):
                    va, vb = ua[h], ub[h]
                    if va == inf and vb == inf:
                        valid = False
                        break
                    if va <= vb:
                        variable += va
                        count_a += 1
                    else:
                        variable += vb

                if not valid:
                    continue

                # Enforce that BOTH facilities actually ship an item.
                # This makes charging both box fees exactly correct.
                flip = -1
                flip_to = -1
                if count_a == 0:
                    delta = inf
                    for h in range(m):
                        change = ua[h] - ub[h]
                        if change < delta:
                            delta = change
                            flip = h
                    if flip < 0:
                        continue
                    variable += delta
                    flip_to = a
                    count_a = 1
                elif count_a == m:
                    delta = inf
                    for h in range(m):
                        change = ub[h] - ua[h]
                        if change < delta:
                            delta = change
                            flip = h
                    if flip < 0:
                        continue
                    variable += delta
                    flip_to = b
                    count_a = m - 1

                value = variable + boxes[a] + boxes[b]
                count_b = m - count_a

                if (value < scores[a] or
                        (value == scores[a] and count_a > coverage[a])):
                    scores[a] = value
                    coverage[a] = count_a
                if (value < scores[b] or
                        (value == scores[b] and count_b > coverage[b])):
                    scores[b] = value
                    coverage[b] = count_b

                if value < best_value:
                    best_value = value
                    best_assignment = [
                        a if ua[h] <= ub[h] else b for h in range(m)
                    ]
                    if flip >= 0:
                        best_assignment[flip] = flip_to

    return scores, coverage, best_value, best_assignment


def _append_ranking(buffer, context, facilities, row_width, facility_width):
    buffer.extend(int(context).to_bytes(row_width, "big"))
    buffer.append(len(facilities))
    for facility in facilities:
        buffer.extend(int(facility).to_bytes(facility_width, "big"))


def presolve(inst):
    Q = len(inst.order_types)
    J = int(inst.lam.shape[1])
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    horizon = max(0, int(inst.T))
    inf = float("inf")
    candidate_limit = 16

    # All working arrays remain local to presolve; none are exported.
    stock = [0.0] * (K * I)
    for k in range(1, K):
        for i in range(I):
            value = float(inst.S[k, i])
            if value >= 1.0:
                stock[k * I + i] = value

    demand = [0.0] * I
    contexts = []
    for q in range(Q):
        items = tuple(int(i) for i in inst.order_types[q])
        total_rate = 0.0
        for j in range(J):
            probability = float(inst.lam[q, j])
            total_rate += probability
            if probability > 0.0 and items:
                contexts.append((q, j, probability, items))
        for i in items:
            # Unconditional per-period probabilities: empty periods count.
            demand[i] += horizon * total_rate

    # With no positive-rate orders, still derive preferences from static costs.
    if not contexts:
        for q in range(Q):
            items = tuple(int(i) for i in inst.order_types[q])
            if items:
                for j in range(J):
                    contexts.append((q, j, 0.0, items))

    rows = []
    price_cap = [0.0] * (K * I)

    for q, j, probability, items in contexts:
        facilities = [0]
        for k in range(1, K):
            if any(stock[k * I + i] >= 1.0 for i in items):
                facilities.append(k)

        costs = []
        resources = []
        boxes = []
        for k in facilities:
            boxes.append(float(inst.b[k, j]))
            costs.append(tuple(
                float(inst.c[k, i, j])
                if k == 0 or stock[k * I + i] >= 1.0 else inf
                for i in items
            ))
            resources.append(tuple(
                -1 if k == 0 else k * I + i for i in items
            ))

        row = {
            "context": 1 + q * J + j,
            "probability": probability,
            "weight": horizon * probability,
            "items": items,
            "facilities": facilities,
            "costs": costs,
            "resources": resources,
            "boxes": boxes,
        }

        # Screen anchors by their best exact single/fallback-pair cost.
        # Keeping fallback explicitly guarantees a feasible pattern.
        if len(facilities) > candidate_limit:
            scores, coverage, _, _ = _anchor_costs(
                row, prices=None, full_pairs=False
            )
            real_positions = sorted(
                range(1, len(facilities)),
                key=lambda a: (scores[a], -coverage[a], facilities[a])
            )
            selected = [0] + real_positions[:candidate_limit - 1]
            for key in ("facilities", "costs", "resources", "boxes"):
                row[key] = [row[key][a] for a in selected]

        # Bound auxiliary scarcity penalties using replacement by fallback.
        # These penalties are NOT simulator charges or historical box fees.
        fallback_costs = row["costs"][0]
        fallback_box = max(0.0, row["boxes"][0])
        for a in range(1, len(row["facilities"])):
            lost_box_discount = max(0.0, -row["boxes"][a])
            for h, resource in enumerate(row["resources"][a]):
                shipping_cost = row["costs"][a][h]
                if shipping_cost == inf:
                    continue
                bound = max(
                    0.0,
                    fallback_costs[h] + fallback_box
                    - shipping_cost + lost_box_discount
                )
                if bound > price_cap[resource]:
                    price_cap[resource] = bound

        rows.append(row)

    active = [
        resource
        for resource in range(I, K * I)
        if (price_cap[resource] > 0.0
            and stock[resource] > 0.0
            and stock[resource] < demand[resource % I])
    ]
    prices = [0.0] * (K * I)

    if active and rows:
        # Approximate the inventory-constrained fluid allocation dual over
        # the retained single/two-facility patterns.
        work = sum(
            len(row["items"])
            * len(row["facilities"])
            * (len(row["facilities"]) + 1) // 2
            for row in rows
        )
        iterations = max(8, min(40, 8000000 // max(1, work)))
        best_dual = -inf
        best_prices = prices[:]
        accumulated_prices = [0.0] * len(prices)
        average_count = 0

        for iteration in range(iterations):
            flow = [0.0] * len(prices)
            dual = 0.0

            for row in rows:
                _, _, value, assignment = _anchor_costs(row, prices)
                weight = row["weight"]
                dual += weight * value
                for h, a in enumerate(assignment):
                    resource = row["resources"][a][h]
                    if resource >= 0:
                        flow[resource] += weight

            for resource in active:
                dual -= stock[resource] * prices[resource]

            if dual > best_dual:
                best_dual = dual
                best_prices = prices[:]

            if iteration >= iterations // 2:
                average_count += 1
                for resource in active:
                    accumulated_prices[resource] += prices[resource]

            step = 1.5 / ((iteration + 1) ** 0.6)
            for resource in active:
                normalizer = max(1.0, demand[resource % I])
                change = (
                    step * price_cap[resource]
                    * (flow[resource] - stock[resource]) / normalizer
                )
                prices[resource] = min(
                    price_cap[resource],
                    max(0.0, prices[resource] + change)
                )

        # Averaging helps when discrete assignment changes cause oscillation.
        # Keep it only if it improves the same fluid dual objective.
        averaged = [0.0] * len(prices)
        for resource in active:
            averaged[resource] = (
                accumulated_prices[resource] / average_count
            )

        average_dual = 0.0
        for row in rows:
            _, _, value, _ = _anchor_costs(row, averaged)
            average_dual += row["weight"] * value
        for resource in active:
            average_dual -= stock[resource] * averaged[resource]

        prices = averaged if average_dual > best_dual else best_prices

    final_rows = []
    global_preference = [0.0] * K

    for row in rows:
        scores, coverage, _, _ = _anchor_costs(row, prices)
        facilities = row["facilities"]

        # Equal-cost anchors that can carry more of the basket come first.
        positions = sorted(
            (a for a in range(len(facilities)) if scores[a] < inf),
            key=lambda a: (scores[a], -coverage[a], facilities[a])
        )
        ranking = [facilities[a] for a in positions]
        final_rows.append((
            row["probability"], row["context"], ranking
        ))

        weight = row["probability"] if row["probability"] > 0.0 else 1.0
        for position, facility in enumerate(ranking):
            global_preference[facility] += weight / (position + 1.0)

    # A learned aggregate ranking covers any contexts omitted for size.
    default_ranking = sorted(
        range(K), key=lambda k: (-global_preference[k], k)
    )[:candidate_limit]
    if 0 not in default_ranking:
        default_ranking[-1] = 0

    row_width = max(1, (Q * J).bit_length() + 7 >> 3)
    facility_width = max(1, (max(0, K - 1).bit_length() + 7) >> 3)
    buffer = bytearray()
    _append_ranking(
        buffer, 0, default_ranking, row_width, facility_width
    )

    # Primitive packed records leave ample space for pickle metadata and
    # the Artifact's descriptive fields below the 256000-byte hard limit.
    byte_budget = 220000
    header_size = row_width + 1
    if final_rows:
        remaining = byte_budget - len(buffer)
        affordable = (
            remaining - len(final_rows) * header_size
        ) // (len(final_rows) * facility_width)
        retained = min(candidate_limit, max(4, affordable))

        for probability, context, ranking in sorted(
            final_rows, key=lambda entry: (-entry[0], entry[1])
        ):
            selected = ranking[:retained]
            if 0 not in selected and 0 in ranking:
                selected[-1] = 0

            record_size = header_size + facility_width * len(selected)
            if len(buffer) + record_size <= byte_budget:
                _append_ranking(
                    buffer, context, selected, row_width, facility_width
                )

    return Artifact(
        id="scarcity_anchor_ranks",
        description=(
            "Instance-specific facility preferences for order-level "
            "consolidation. Each context ranks anchors by the cheapest "
            "initially feasible single/two-facility assignment containing "
            "that anchor, with exact per-order variable and used-facility "
            "box costs plus fluid inventory opportunity penalties calibrated "
            "using T*lam. Equal-cost anchors covering more items rank first. "
            "At most 16 candidate facilities are considered per context. "
            "The explicit default ranking aggregates these preferences by "
            "arrival-weighted reciprocal rank. Use rankings to prioritize "
            "live-stock-feasible order allocations, not as fixed assignments "
            "or exclusions; online allocations may use more than two facilities."
        ),
        form=(
            "data is a dict with exactly three keys. "
            "'shape': tuple of Python ints (Q,J,K). "
            "'widths': tuple of positive Python ints (r,f). "
            "'rankings': bytes containing consecutive records, with no padding. "
            "Each record is: context ID in r unsigned big-endian bytes; "
            "facility count n in one unsigned byte; then n facility IDs, "
            "each in f unsigned big-endian bytes. Counts are at most 16; "
            "facility IDs are distinct ints in [0,K). Earlier IDs are preferred. "
            "The first record has context ID 0 and is the learned global "
            "default. A specific (q,j) has context ID 1+q*J+j. Use its record "
            "when present, otherwise use record 0. Context records need not "
            "be sorted. Omitted facilities remain permissible. Specific rows "
            "are retained by descending arrival probability under a fixed "
            "byte budget; truncated rows retain fallback 0."
        ),
        data={
            "shape": (Q, J, K),
            "widths": (row_width, facility_width),
            "rankings": bytes(buffer),
        },
    )