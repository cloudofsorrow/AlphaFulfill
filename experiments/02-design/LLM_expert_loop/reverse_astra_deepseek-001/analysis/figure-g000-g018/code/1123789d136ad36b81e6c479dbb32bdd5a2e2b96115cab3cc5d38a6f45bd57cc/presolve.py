# PRESOLVE_PURPOSE: Estimate inventory opportunity-price curves using feasible whole-unit order routings and an entropy-smoothed expected-demand configuration relaxation.
# ARTIFACT_DATA_SCHEMA: dict(schema:str, capacity_multipliers:tuple[float,G], resource_ids:tuple[int,N], price_unit:float, bid_u16le:bytes[2*G*N]); resource_ids encode k*I+i, and row-major little-endian uint16 values times price_unit give inventory bids. Capacity budgets use floor(initial stock); real routing requires stock >= 1.

def _bp_value(rows, fees, plan):
    return (
        sum(rows[a][k] for a, k in enumerate(plan))
        + sum(fees[k] for k in set(plan))
    )


def _bp_add(record, plan):
    plan = tuple(plan)
    if plan in record["seen"]:
        return False

    cost = 0.0
    resources = []
    for a, k in enumerate(plan):
        variable_cost, resource = record["rows"][a][k]
        cost += variable_cost
        if resource >= 0:
            resources.append(resource)
    cost += sum(record["fees"][k] for k in set(plan))

    record["seen"].add(plan)
    record["routes"].append(plan)
    record["patterns"].append((cost, tuple(resources)))
    return True


def _bp_oracle(record, prices):
    rows = [
        {
            k: variable_cost + (prices[r] if r >= 0 else 0.0)
            for k, (variable_cost, r) in row.items()
        }
        for row in record["rows"]
    ]
    fees = record["fees"]
    facilities = record["facilities"]
    m = len(rows)
    nf = len(facilities)
    if not m:
        return ()

    infinity = float("inf")
    work_limit = 20000
    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 9 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= work_limit and facility_work <= partition_work:
        # This mask records facilities used by this order only.
        # Facility 0 pays its per-order fee just like every other facility.
        bits = {k: 1 << a for a, k in enumerate(facilities)}
        states = {0: (0.0, ())}
        for row in rows:
            next_states = {}
            for mask, (old_cost, old_plan) in states.items():
                for k, variable_cost in row.items():
                    bit = bits[k]
                    new_mask = mask | bit
                    new_cost = old_cost + variable_cost
                    if not (mask & bit):
                        new_cost += fees[k]
                    incumbent = next_states.get(new_mask)
                    if incumbent is None or new_cost < incumbent[0]:
                        next_states[new_mask] = (
                            new_cost, old_plan + (k,)
                        )
            states = next_states
        return min(states.values(), key=lambda entry: entry[0])[1]

    if partition_work <= work_limit:
        # With nonnegative fees, an optimal partition into single-facility
        # groups has the same value as an optimal complete-order routing:
        # repeated groups using one facility can be merged without penalty.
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

        values = [infinity] * size
        choices = [0] * size
        values[0] = 0.0

        for mask in range(1, size):
            root = mask & -mask
            remainder = mask ^ root
            subset = remainder
            best = infinity
            chosen = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best:
                    best, chosen = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best
            choices[mask] = chosen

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

    # Larger problems use bounded local search. All proposals remain feasible,
    # and their item and per-order box charges are evaluated exactly.
    best_index = min(
        range(len(record["patterns"])),
        key=lambda a: (
            record["patterns"][a][0]
            + sum(prices[r] for r in record["patterns"][a][1])
        ),
    )
    best_plan = record["routes"][best_index]
    best_cost = _bp_value(rows, fees, best_plan)

    variable_plan = tuple(min(row, key=row.get) for row in rows)
    variable_cost = _bp_value(rows, fees, variable_plan)
    if variable_cost < best_cost:
        best_plan, best_cost = variable_plan, variable_cost

    ranked_facilities = []
    for k in facilities:
        plan = tuple(k if k in row else 0 for row in rows)
        value = _bp_value(rows, fees, plan)
        ranked_facilities.append((value, k))
        if value < best_cost:
            best_plan, best_cost = plan, value

    ranked_facilities.sort()
    proposed_facilities = {k for _, k in ranked_facilities[:24]}
    proposed_facilities.update(variable_plan)
    proposed_facilities.update(best_plan)
    proposed_facilities.add(0)
    proposed_facilities = tuple(sorted(proposed_facilities))

    for _ in range(min(8, m + 2)):
        current = best_plan
        current_cost = best_cost
        counts = {}
        for k in current:
            counts[k] = counts.get(k, 0) + 1

        for a, old_k in enumerate(current):
            for new_k, new_variable_cost in rows[a].items():
                if new_k == old_k:
                    continue
                delta = new_variable_cost - rows[a][old_k]
                if new_k not in counts:
                    delta += fees[new_k]
                if counts[old_k] == 1:
                    delta -= fees[old_k]
                if current_cost + delta < best_cost - 1e-10:
                    proposal = list(current)
                    proposal[a] = new_k
                    proposal = tuple(proposal)
                    value = _bp_value(rows, fees, proposal)
                    if value < best_cost - 1e-10:
                        best_plan, best_cost = proposal, value

        for k in proposed_facilities:
            consolidated = tuple(
                k if k in row else current[a]
                for a, row in enumerate(rows)
            )
            selective = tuple(
                k if k in row and row[k] < row[current[a]] else current[a]
                for a, row in enumerate(rows)
            )
            for proposal in (consolidated, selective):
                value = _bp_value(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        for closed in counts:
            allowed = (set(counts) | {0}) - {closed}
            proposal = list(current)
            feasible = True
            for a, old_k in enumerate(current):
                if old_k != closed:
                    continue
                alternatives = [k for k in rows[a] if k in allowed]
                if not alternatives:
                    feasible = False
                    break
                proposal[a] = min(alternatives, key=rows[a].get)
            if feasible:
                proposal = tuple(proposal)
                value = _bp_value(rows, fees, proposal)
                if value < best_cost - 1e-10:
                    best_plan, best_cost = proposal, value

        if best_plan == current:
            break

    return best_plan


def _bp_load(groups, price, temperature):
    total = 0.0
    scaled_price = price / temperature
    for mass, gap, on_weight, off_weight in groups:
        z = gap - scaled_price
        if z >= 0.0:
            attenuation = 2.718281828459045 ** (-min(z, 745.0))
            probability = on_weight / (
                on_weight + off_weight * attenuation
            )
        else:
            attenuation = 2.718281828459045 ** max(z, -745.0)
            numerator = on_weight * attenuation
            probability = numerator / (numerator + off_weight)
        total += mass * probability
    return total


def _bp_fit(records, stocks, multiplier, prices, temperature, sweeps):
    # Coordinate ascent on the entropy-smoothed configuration dual:
    # sum_d mass_d * softmin_a(cost_da + use_da*p)
    #     - sum_r multiplier * usable_initial_units_r * p_r.
    #
    # Fractional expected route counts and scaled budgets belong to this
    # continuous relaxation. They do not authorize fractional item shipments.
    links = [[] for _ in stocks]
    scores = []

    for d, record in enumerate(records):
        patterns = record["patterns"]
        scores.append([
            cost + sum(prices[r] for r in resources)
            for cost, resources in patterns
        ])
        membership = {}
        for a, (_, resources) in enumerate(patterns):
            for r in resources:
                membership.setdefault(r, []).append(a)

        for r, on_indices in membership.items():
            on_set = set(on_indices)
            off_indices = tuple(
                a for a in range(len(patterns)) if a not in on_set
            )
            # The all-fallback configuration is always an off alternative.
            links[r].append((d, tuple(on_indices), off_indices))

    active = [r for r, entries in enumerate(links) if entries]
    for r, entries in enumerate(links):
        if not entries:
            prices[r] = 0.0

    for sweep in range(sweeps):
        largest_change = 0.0
        resource_order = active if sweep % 2 == 0 else reversed(active)

        for r in resource_order:
            old_price = prices[r]
            capacity = multiplier * stocks[r]
            maximum_load = sum(
                records[d]["mass"] for d, _, _ in links[r]
            )

            if capacity >= maximum_load:
                new_price = 0.0
            else:
                groups = []
                for d, on_indices, off_indices in links[r]:
                    values = scores[d]
                    on_minimum = min(values[a] for a in on_indices)
                    off_minimum = min(values[a] for a in off_indices)

                    on_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                max(
                                    0.0,
                                    (values[a] - on_minimum) / temperature,
                                ),
                                745.0,
                            )
                        )
                        for a in on_indices
                    )
                    off_weight = sum(
                        2.718281828459045 ** (
                            -min(
                                max(
                                    0.0,
                                    (values[a] - off_minimum) / temperature,
                                ),
                                745.0,
                            )
                        )
                        for a in off_indices
                    )
                    gap = (
                        off_minimum - on_minimum + old_price
                    ) / temperature
                    groups.append((
                        records[d]["mass"], gap, on_weight, off_weight
                    ))

                if _bp_load(groups, 0.0, temperature) <= capacity:
                    new_price = 0.0
                else:
                    low = 0.0
                    high = max(
                        temperature,
                        old_price,
                        temperature * (
                            max(group[1] for group in groups) + 40.0
                        ),
                    )
                    while _bp_load(groups, high, temperature) > capacity:
                        high *= 2.0

                    for _ in range(22):
                        middle = 0.5 * (low + high)
                        if _bp_load(groups, middle, temperature) > capacity:
                            low = middle
                        else:
                            high = middle
                    new_price = 0.5 * (low + high)

            delta = new_price - old_price
            if delta:
                prices[r] = new_price
                largest_change = max(largest_change, abs(delta))
                for d, on_indices, _ in links[r]:
                    for a in on_indices:
                        scores[d][a] += delta

        if largest_change <= max(1e-9, 0.01 * temperature):
            break

    return prices


def presolve(inst):
    K = int(inst.n_facilities)
    I = int(inst.S.shape[1])
    J = int(inst.lam.shape[1])
    horizon = max(0.0, float(inst.T))
    infinity = float("inf")

    # These probabilities are unconditional per-period probabilities.
    # No-arrival periods remain part of the demand horizon.
    demand_classes = {}
    for q, order in enumerate(inst.order_types):
        items = tuple(sorted(int(i) for i in order))
        if not items:
            continue
        for j in range(J):
            mass = horizon * float(inst.lam[q, j])
            if mass > 0.0:
                key = (items, j)
                demand_classes[key] = demand_classes.get(key, 0.0) + mass

    item_demand = {}
    for (items, _), mass in demand_classes.items():
        for i in items:
            item_demand[i] = item_demand.get(i, 0.0) + mass

    resource_index = {}
    resource_ids = []
    stocks = []
    total_item_stock = {}
    high_multiplier = 4.0

    for k in range(1, K):
        for i in sorted(item_demand):
            raw_stock = inst.S[k, i]
            if not (raw_stock >= 1):
                continue

            stock = float(raw_stock)
            if stock == infinity:
                # Unlimited real stock is a routing option without a
                # capacity constraint or an inventory opportunity price.
                continue

            # Only complete units can ever be shipped. For example, 1.8
            # units permit one shipment, not 1.8 expected usable units.
            usable_units = int(raw_stock)
            flat_id = k * I + i
            resource_index[flat_id] = len(stocks)
            resource_ids.append(flat_id)
            stocks.append(usable_units)
            total_item_stock[i] = (
                total_item_stock.get(i, 0.0) + usable_units
            )
            high_multiplier = max(
                high_multiplier, item_demand[i] / usable_units
            )

    low_multiplier = 0.0625
    for i, stock in total_item_stock.items():
        low_multiplier = min(
            low_multiplier, 0.25 * item_demand[i] / stock
        )
    low_multiplier = max(low_multiplier, 1e-12)

    # Geometric tails cover severe depletion and abundance. Extra central
    # points improve interpolation near the usual stock-to-demand ratios.
    multipliers = tuple(sorted(set((
        low_multiplier,
        low_multiplier ** 0.75,
        low_multiplier ** 0.5,
        low_multiplier ** 0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        high_multiplier ** 0.25,
        high_multiplier ** 0.5,
        high_multiplier ** 0.75,
        high_multiplier,
    ))))

    records = []
    weighted_savings = 0.0
    expected_items = 0.0
    zero_prices = [0.0] * len(stocks)

    for (items, j), mass in sorted(demand_classes.items()):
        rows = []
        facilities = {0}
        for i in items:
            row = {0: (float(inst.c[0, i, j]), -1)}
            for k in range(1, K):
                raw_stock = inst.S[k, i]
                if not (raw_stock >= 1):
                    continue

                r = resource_index.get(k * I + i)
                if r is not None:
                    row[k] = (float(inst.c[k, i, j]), r)
                elif float(raw_stock) == infinity:
                    row[k] = (float(inst.c[k, i, j]), -1)
                else:
                    continue
                facilities.add(k)
            rows.append(row)

        # Every admitted real shipment is feasible against the initial
        # inventory. Subunit stock never contributes a real-facility route.
        facilities = tuple(sorted(facilities))
        fees = {k: float(inst.b[k, j]) for k in facilities}
        record = {
            "rows": rows,
            "fees": fees,
            "facilities": facilities,
            "mass": mass,
            "seen": set(),
            "routes": [],
            "patterns": [],
        }

        _bp_add(record, (0,) * len(items))
        variable_rows = [
            {k: entry[0] for k, entry in row.items()} for row in rows
        ]
        _bp_add(
            record,
            tuple(min(row, key=row.get) for row in variable_rows),
        )

        ranked = []
        for k in facilities:
            if k == 0:
                continue
            plan = tuple(k if k in row else 0 for row in rows)
            ranked.append((
                _bp_value(variable_rows, fees, plan), k, plan
            ))
        ranked.sort()

        for _, k, plan in ranked[:16]:
            _bp_add(record, plan)
            _bp_add(record, tuple(
                k if k in row and row[k][0] < row[0][0] else 0
                for row in rows
            ))

        _bp_add(record, _bp_oracle(record, zero_prices))

        fallback_cost = record["patterns"][0][0]
        cost_lower_bound = (
            sum(min(entry[0] for entry in row.values()) for row in rows)
            + sum(min(0.0, fee) for fee in fees.values())
        )
        weighted_savings += mass * max(
            0.0, fallback_cost - cost_lower_bound
        )
        expected_items += mass * len(items)
        records.append(record)

    temperature = max(
        1e-7,
        0.01 * weighted_savings / max(expected_items, 1e-12),
    )

    prices = [0.0] * len(stocks)
    table = [None] * len(multipliers)

    if stocks and records:
        # Warm-start from abundant inventory and enrich the restricted
        # configuration pool with scarcity-adjusted complete-order routings.
        for g in range(len(multipliers) - 1, -1, -1):
            multiplier = multipliers[g]

            for _ in range(3):
                work = 0
                for record in records:
                    participating = set()
                    for _, resources in record["patterns"]:
                        participating.update(resources)
                    work += len(participating) * (
                        len(record["patterns"]) + 22
                    )
                sweeps = max(2, min(6, 450000 // max(work, 1)))
                prices = _bp_fit(
                    records, stocks, multiplier, prices,
                    temperature, sweeps,
                )

                added = False
                for record in records:
                    if _bp_add(record, _bp_oracle(record, prices)):
                        added = True
                if not added:
                    break

            prices = _bp_fit(
                records, stocks, multiplier, prices, temperature, 3
            )
            table[g] = list(prices)

        # Refit every grid point against the same enriched column pool.
        for g, multiplier in enumerate(multipliers):
            table[g] = _bp_fit(
                records, stocks, multiplier, table[g],
                temperature, 3,
            )
    else:
        table = [[0.0] * len(stocks) for _ in multipliers]

    maximum_by_resource = [
        max(table[g][r] for g in range(len(multipliers)))
        for r in range(len(stocks))
    ]
    threshold = max(1e-10, temperature * 0.002)
    retained = [
        r for r, value in enumerate(maximum_by_resource)
        if value > threshold
    ]

    # Leave space for integer IDs, pickle framing, and schema metadata.
    maximum_retained = min(
        9000, 230000 // (2 * len(multipliers) + 10)
    )
    if len(retained) > maximum_retained:
        retained.sort(
            key=lambda r: (
                maximum_by_resource[r]
                * min(stocks[r], item_demand[resource_ids[r] % I])
            ),
            reverse=True,
        )
        retained = retained[:maximum_retained]
    retained.sort(key=lambda r: resource_ids[r])

    largest_bid = max(
        (maximum_by_resource[r] for r in retained), default=0.0
    )
    price_unit = largest_bid / 65535.0 if largest_bid > 0.0 else 1.0

    packed = bytearray()
    for row in table:
        for r in retained:
            encoded = min(
                65535, max(0, int(row[r] / price_unit + 0.5))
            )
            packed.append(encoded & 255)
            packed.append(encoded >> 8)

    data = {
        "schema": "whole_unit_bid_curve_v2",
        "capacity_multipliers": multipliers,
        "resource_ids": tuple(resource_ids[r] for r in retained),
        "price_unit": float(price_unit),
        "bid_u16le": bytes(packed),
    }

    return Artifact(
        id="whole_unit_bid_curves",
        description=(
            "Instance-specific inventory opportunity-price curves estimated "
            "by coordinate ascent on an entropy-smoothed expected-demand "
            "configuration relaxation with an enriched routing pool. Finite "
            "inventory budgets count only complete initial units. Every "
            "configuration uses initially feasible item assignments and "
            "charges shipping plus one box fee for each facility used by "
            "that order, including fallback. The curves guide conservation "
            "of scarce inventory; they do not replace actual fulfillment "
            "costs or authorize shipments from subunit live stock."
        ),
        form=(
            "dict with exactly five keys: "
            "'schema': str equal to 'whole_unit_bid_curve_v2'; "
            "'capacity_multipliers': ascending tuple of G positive floats; "
            "'resource_ids': ascending tuple of N Python ints encoding "
            "k*I+i, I=inst.S.shape[1], k>0; "
            "'price_unit': positive Python float; "
            "'bid_u16le': bytes of length 2*G*N. "
            "At offset=2*(g*N+n), decode bid[g,n] as "
            "price_unit*(bid_u16le[offset]+256*bid_u16le[offset+1]). "
            "The decoded nonnegative bid is an approximate marginal capacity "
            "price in a fluid model with expected demand inst.T*inst.lam "
            "and budgets capacity_multipliers[g]*U0[k,i], where "
            "U0=max(0,int(inst.S[k,i])) for finite nonnegative initial stock. "
            "Multipliers scale continuous expected-use budgets, not routing "
            "eligibility; infinite stock remains unconstrained. "
            "Unlisted resources and facility 0 have bid zero; tiny bids are "
            "omitted and size-limited storage retains the largest estimated "
            "value impacts. IDs index prices, not allowed routing options. "
            "For online routing, admit a real facility for an item ONLY when "
            "live S[k,i]>=1; positive stock below one is unusable. Facility 0 "
            "is always available. For h=max(0,T-t-1)>0 and a listed resource, "
            "let U=max(0,int(S[k,i])) and use the heuristic query "
            "x=U*inst.T/(U0*h). Interpolate that resource's bids linearly "
            "in log(x), clamping to grid endpoints; x<=0 uses the lowest "
            "endpoint. Discard fractional stock remainders in both U and U0. "
            "Infinite real stock has zero opportunity bid. When h=0, use "
            "zero future-inventory bids. Do not condition demand rates on "
            "an arrival. Optimize the complete current order using item "
            "shipping costs plus these bids, and charge inst.b[k,j] exactly "
            "once for every facility actually used by this order, including "
            "facility 0. Every subsequent order pays its own box fees again."
        ),
        data=data,
    )