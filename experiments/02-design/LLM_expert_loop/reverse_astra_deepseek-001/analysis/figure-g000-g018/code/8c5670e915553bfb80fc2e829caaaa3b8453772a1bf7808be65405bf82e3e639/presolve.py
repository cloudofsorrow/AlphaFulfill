# PRESOLVE_PURPOSE: Forecast substitution-aware facility/item demand rates so dispatch can reserve inventory against remaining periods.
# ARTIFACT_DATA_SCHEMA: dict with schema:str, shape:(K,I), rates:dict[int,float], omitted_max:float; rates[k*I+i] is unconditional units/period, including fallback row 0; omitted rates lie in [0,omitted_max].

def _demand_order_value(assignment, variable, boxes):
    """Exact per-order objective; variable may include explicit planning penalties."""
    value = 0.0
    used = set()
    for position, facility in enumerate(assignment):
        value += variable[position][facility]
        used.add(facility)
    return value + sum(boxes[facility] for facility in used)


def _demand_order_route(variable, boxes, exact_limit):
    """Exact for small choice spaces; cost-faithful local search otherwise."""
    size = len(variable)
    if size == 0:
        return ()

    options = [tuple(sorted(row)) for row in variable]
    combinations = 1
    for choices in options:
        combinations *= len(choices)
        if combinations > exact_limit:
            break

    assignment = [0] * size
    best_value = _demand_order_value(assignment, variable, boxes)

    if combinations <= exact_limit:
        for number in range(combinations):
            candidate = []
            remainder = number
            for choices in options:
                remainder, offset = divmod(remainder, len(choices))
                candidate.append(choices[offset])
            value = _demand_order_value(candidate, variable, boxes)
            if value < best_value:
                assignment = candidate
                best_value = value
        return tuple(assignment)

    facilities = sorted({facility for row in variable for facility in row})

    # These are candidate assignments, not approximations to box accounting.
    candidate = [
        min(choices, key=lambda facility: (variable[p][facility], facility))
        for p, choices in enumerate(options)
    ]
    value = _demand_order_value(candidate, variable, boxes)
    if value < best_value:
        assignment, best_value = candidate, value

    # Whole-facility seeds also permit a fallback remainder.
    for facility in facilities:
        candidate = [
            facility if facility in row else 0
            for row in variable
        ]
        value = _demand_order_value(candidate, variable, boxes)
        if value < best_value:
            assignment, best_value = candidate, value

    for unused_sweep in range(3):
        previous_value = best_value

        for facility in facilities:
            # Consolidation can save boxes even when some variable costs rise.
            candidate = [
                facility if facility in row else assignment[p]
                for p, row in enumerate(variable)
            ]
            value = _demand_order_value(candidate, variable, boxes)
            if value < best_value - 1e-12:
                assignment, best_value = candidate, value

            # Opening a facility for its variable-cost-improving subset.
            candidate = [
                facility
                if facility in row and row[facility] < row[assignment[p]]
                else assignment[p]
                for p, row in enumerate(variable)
            ]
            value = _demand_order_value(candidate, variable, boxes)
            if value < best_value - 1e-12:
                assignment, best_value = candidate, value

        counts = {}
        for facility in assignment:
            counts[facility] = counts.get(facility, 0) + 1

        # Exact incremental accounting for single-item relocation.
        for position, choices in enumerate(options):
            old = assignment[position]
            selected = old
            best_delta = 0.0
            for facility in choices:
                if facility == old:
                    continue
                delta = variable[position][facility] - variable[position][old]
                if counts.get(facility, 0) == 0:
                    delta += boxes[facility]
                if counts[old] == 1:
                    delta -= boxes[old]
                if delta < best_delta - 1e-12:
                    selected, best_delta = facility, delta

            if selected != old:
                counts[old] -= 1
                counts[selected] = counts.get(selected, 0) + 1
                assignment[position] = selected

        best_value = _demand_order_value(assignment, variable, boxes)
        if best_value >= previous_value - 1e-12:
            break

    return tuple(assignment)


def presolve(inst):
    """
    Construct one demand-rate table using fractional, cost-aware routing.

    The forecast approximately minimizes
        expected exact per-order shipping cost
        + (alpha*T/2) * sum_{real (k,i)} rate[k,i]**2 / initial_stock[k,i].

    The second term is only a planning regularizer. It spreads demand among
    economical substitutes in proportion to stock, without imposing hard
    capacity caps that would conceal demand pressure. No box fee is amortized
    across orders. Only the resulting demand rates enter the artifact.
    """
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0, int(inst.T))

    active_count = 0
    for q, items in enumerate(inst.order_types):
        if len(items):
            for j in range(J):
                if float(inst.lam[q, j]) > 0.0:
                    active_count += 1

    exact_limit = max(8, min(2048, 600000 // max(1, active_count)))
    boxes_by_region = [
        tuple(float(inst.b[k, j]) for k in range(K))
        for j in range(J)
    ]

    eligible_by_item = {}
    records = []
    rates = {}
    expected_items = 0.0
    expected_fallback_savings = 0.0
    routing_work = 0

    for q, original_items in enumerate(inst.order_types):
        items = tuple(int(i) for i in original_items)
        if not items:
            continue

        for i in items:
            if i not in eligible_by_item:
                eligible_by_item[i] = tuple(
                    [0] + [
                        k for k in range(1, K)
                        if float(inst.S[k, i]) >= 1.0
                    ]
                )

        for j in range(J):
            probability = float(inst.lam[q, j])
            if probability <= 0.0:
                continue

            variable = [
                {
                    k: float(inst.c[k, i, j])
                    for k in eligible_by_item[i]
                }
                for i in items
            ]
            boxes = boxes_by_region[j]
            route = _demand_order_route(variable, boxes, exact_limit)

            physical_cost = _demand_order_value(route, variable, boxes)
            fallback_cost = _demand_order_value(
                (0,) * len(items), variable, boxes
            )
            expected_fallback_savings += probability * max(
                0.0, fallback_cost - physical_cost
            )
            expected_items += probability * len(items)

            for i, k in zip(items, route):
                index = k * I + i
                rates[index] = rates.get(index, 0.0) + probability

            records.append((items, probability, variable, boxes))
            routing_work += len(items) * sum(len(row) for row in variable)

    # This normalizes a congestion regularizer, not physical shipping costs.
    alpha = (
        0.35 * expected_fallback_savings / expected_items
        if expected_items > 0.0 else 0.0
    )

    if alpha > 0.0 and horizon > 0:
        iterations = max(
            4, min(18, 3000000 // max(1, routing_work))
        )

        # Conditional-gradient averaging keeps each iterate a feasible
        # fractional attribution of the original unconditional arrival rates.
        for iteration in range(iterations):
            penalties = {}
            for index, rate in rates.items():
                k, i = divmod(index, I)
                if k != 0 and rate > 0.0:
                    stock = float(inst.S[k, i])
                    if stock >= 1.0:
                        penalties[index] = alpha * horizon * rate / stock

            proposed = {}
            for items, probability, physical_variable, boxes in records:
                adjusted_variable = [
                    {
                        k: cost + penalties.get(k * I + i, 0.0)
                        for k, cost in row.items()
                    }
                    for i, row in zip(items, physical_variable)
                ]
                route = _demand_order_route(
                    adjusted_variable, boxes, exact_limit
                )
                for i, k in zip(items, route):
                    index = k * I + i
                    proposed[index] = proposed.get(index, 0.0) + probability

            step = 2.0 / (iteration + 3.0)
            retained_weight = 1.0 - step
            updated = {
                index: retained_weight * rate
                for index, rate in rates.items()
            }
            for index, rate in proposed.items():
                updated[index] = updated.get(index, 0.0) + step * rate
            rates = updated

    rates = {
        int(index): float(rate)
        for index, rate in rates.items()
        if rate > 0.0
    }

    # A bounded native-Python sparse table stays comfortably below 256000
    # pickled bytes, including metadata. Pruning uncertainty is explicit.
    omitted_max = 0.0
    if len(rates) > 6000:
        ranked = sorted(rates.items(), key=lambda entry: (-entry[1], entry[0]))
        omitted_max = float(ranked[6000][1])
        rates = dict(ranked[:6000])

    return Artifact(
        id="balanced_demand_rates",
        description=(
            "Substitution-aware facility/item demand exposure rates for online "
            "stock reservation. A fractional routing forecast balances exact "
            "per-order shipping costs against initial-stock congestion, so "
            "economical substitute facilities share demand rather than leaving "
            "all pressure on one tie-breaking winner. Compare live S[k,i] with "
            "rate[k,i] times the remaining future periods; S/rate measures "
            "coverage in periods. Rates are planning forecasts, not hard quotas. "
            "They are unconditional per-period rates: no-arrival periods are "
            "already included. Current-order shipping must still charge every "
            "item and every used facility's box fee, including fallback."
        ),
        form=(
            "A dict with exactly four keys: "
            "'schema': the string 'balanced_demand_rates_v1'; "
            "'shape': a tuple of Python ints (K,I), including fallback row k=0; "
            "'rates': a sparse dict mapping Python int index=k*I+i to Python "
            "float forecast units per simulated period, with 0<=index<K*I "
            "and at most 6000 entries; "
            "'omitted_max': a nonnegative Python float. "
            "An absent rate is exactly zero when omitted_max==0; otherwise its "
            "unpruned value is unknown in [0,omitted_max]. Stored entries retain "
            "their unpruned values. Before pruning, summing rates over all "
            "facilities for an item gives its unconditional arrival probability. "
            "For future demand after the known current arrival, use "
            "max(T-t-1,0) periods. The table reflects initial-stock-aware "
            "forecast routing, not guaranteed future depletion."
        ),
        data={
            "schema": "balanced_demand_rates_v1",
            "shape": (K, I),
            "rates": rates,
            "omitted_max": omitted_max,
        },
    )