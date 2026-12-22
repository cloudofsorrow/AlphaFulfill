# PRESOLVE_PURPOSE: Estimate whole-unit inventory bid-price curves using an entropy-smoothed expected-demand configuration LP, with exact per-order shipping and box costs.
# ARTIFACT_DATA_SCHEMA: dict(schema:str, capacity_multipliers:tuple[float,G], resource_ids:tuple[int,N], price_unit:float, bid_u16le:bytes[2*G*N]); resource_ids encode k*I+i; row-major little-endian uint16 values times price_unit give inventory bids.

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
    limit = 20000
    infinity = float("inf")

    facility_work = (
        (1 << nf) * sum(len(row) for row in rows)
        if nf <= 12 else infinity
    )
    partition_work = (
        nf * (1 << m) + 3 ** m
        if m <= 10 and all(fees[k] >= 0.0 for k in facilities)
        else infinity
    )

    if facility_work <= limit and facility_work <= partition_work:
        # The mask records facilities used by THIS order only.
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

    if partition_work <= limit:
        # For nonnegative fees, an optimal item partition can merge groups
        # using the same facility without increasing cost.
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
            best_value = infinity
            best_group = mask
            while True:
                group = subset | root
                value = group_cost[group] + values[mask ^ group]
                if value < best_value:
                    best_value, best_group = value, group
                if subset == 0:
                    break
                subset = (subset - 1) & remainder
            values[mask] = best_value
            choices[mask] = best_group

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

    # Large routing problems use feasible, exactly costed local-search columns.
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

        # Closing fallback also removes its box fee only if no item remains.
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
    # Entropy-smoothed configuration-LP dual over generated complete orders.
    # stocks contains usable whole-unit initial capacities. Multipliers scale
    # fluid expected-use budgets, not physical single-order eligibility.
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
            # All-fallback always supplies an off-resource configuration.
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

    # These are unconditional per-period probabilities. No-arrival periods
    # remain in the horizon; arrival probabilities are never renormalized.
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
            stock = float(inst.S[k, i])
            if not (stock >= 1.0):
                continue
            if stock == infinity:
                # Unlimited real stock remains a routing option but has no
                # finite-capacity constraint or inventory opportunity cost.
                continue

            # Items are indivisible. For example, 1.8 units can fulfill one
            # item, and the remaining 0.8 units cannot fulfill another.
            whole_stock = int(stock)
            flat_id = k * I + i
            resource_index[flat_id] = len(stocks)
            resource_ids.append(flat_id)
            stocks.append(whole_stock)
            total_item_stock[i] = (
                total_item_stock.get(i, 0) + whole_stock
            )
            high_multiplier = max(
                high_multiplier, item_demand[i] / whole_stock
            )

    low_multiplier = 0.0625
    for i, stock in total_item_stock.items():
        low_multiplier = min(
            low_multiplier, 0.25 * item_demand[i] / stock
        )
    low_multiplier = max(low_multiplier, 1e-12)

    multipliers = tuple(sorted(set((
        low_multiplier,
        low_multiplier ** 0.75,
        low_multiplier ** 0.5,
        low_multiplier ** 0.25,
        1.0,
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
                # A real-facility alternative must ship a complete unit.
                # Subunit stock never receives real shipping or box pricing.
                if not (float(inst.S[k, i]) >= 1.0):
                    continue
                resource = resource_index.get(k * I + i, -1)
                row[k] = (float(inst.c[k, i, j]), resource)
                facilities.add(k)
            rows.append(row)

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
        # Warm-start from abundant capacity and enrich the route pool as
        # resource prices change. Every column prices one complete order.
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

        # All grid points receive the same final collection of alternatives.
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

    # Reserve ample space for metadata and pickle framing. Include a
    # conservative per-ID allowance rather than assuming 32-bit indices.
    G = len(multipliers)
    estimated_bytes = sum(
        2 * G + 10 + (resource_ids[r].bit_length() + 8) // 8
        for r in retained
    )
    if len(retained) > 9000 or estimated_bytes > 220000:
        retained.sort(
            key=lambda r: (
                maximum_by_resource[r]
                * min(stocks[r], item_demand[resource_ids[r] % I])
            ),
            reverse=True,
        )
        selected = []
        used_bytes = 0
        for r in retained:
            entry_bytes = (
                2 * G + 10 + (resource_ids[r].bit_length() + 8) // 8
            )
            if len(selected) >= 9000:
                break
            if used_bytes + entry_bytes <= 220000:
                selected.append(r)
                used_bytes += entry_bytes
        retained = selected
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

    return Artifact(
        id="whole_unit_bid_curves",
        description=(
            "Instance-specific marginal inventory-value curves estimated "
            "from an entropy-smoothed configuration-LP dual over generated "
            "complete-order routes. Finite inventory budgets count only "
            "usable whole units; real routing alternatives require at least "
            "one initial unit. Each route charges every item's shipping cost "
            "and one box fee for each facility used by that order, including "
            "fallback. The curves supply inventory opportunity costs for "
            "remaining-horizon, stock-feasible order-level decisions."
        ),
        form=(
            "dict with exactly five keys: "
            "'schema': str equal to 'whole_unit_bid_curve_v2'; "
            "'capacity_multipliers': ascending tuple of G positive floats; "
            "'resource_ids': ascending tuple of N Python ints encoding "
            "k*I+i, where I=inst.S.shape[1] and k>0; "
            "'price_unit': positive Python float; "
            "'bid_u16le': bytes of length 2*G*N. "
            "At row g and column n, offset=2*(g*N+n), and "
            "bid=price_unit*(bid_u16le[offset]+256*bid_u16le[offset+1]). "
            "The bid estimates a nonnegative resource dual value with "
            "unconditional expected demand inst.T*inst.lam and fluid "
            "capacity budget capacity_multipliers[g]*U[k,i], where finite "
            "U[k,i]=max(0,int(inst.S[k,i])). Grid scaling concerns expected "
            "use budgets, not permission to ship fractional inventory. "
            "Only initial stocks >=1 admit real-facility route alternatives. "
            "Infinite real stocks have no capacity bid. Unlisted resources "
            "and facility 0 have bid zero; sparse storage drops negligible "
            "bids and, when necessary, retains greatest estimated impacts. "
            "Dispatch must independently restrict each real assignment to "
            "live S[k,i]>=1; positive subunit stock is ineligible regardless "
            "of its bid. For h=max(0,T-t-1)>0 and a listed resource, let "
            "u=max(0,int(S[k,i])) and U=int(inst.S[k,i]); query "
            "x=u*inst.T/(U*h). Interpolate bids linearly in log(x) between "
            "adjacent multiplier rows, clamping outside the grid and using "
            "its lowest row for x<=0. Use zero future-inventory bids when "
            "h=0. Add bids to real item shipping costs when comparing "
            "complete feasible order assignments. Always also charge "
            "inst.b[k,j] once per actually used facility for this order, "
            "including facility 0; no box payment carries to another order."
        ),
        data={
            "schema": "whole_unit_bid_curve_v2",
            "capacity_multipliers": multipliers,
            "resource_ids": tuple(resource_ids[r] for r in retained),
            "price_unit": float(price_unit),
            "bid_u16le": bytes(packed),
        },
    )