def score(k, i, q, j, S, inst):
    '''
    Hybrid cost/opportunity heuristic for online fulfillment.

    Higher score is better.
    '''
    if k != 0 and S[k, i] <= 0:
        return -1e9

    order = inst.order_types[q]
    order_size = len(order)
    var_cost = inst.c[k, i, j]
    fixed_cost = inst.b[k, j]

    # Proxy for horizon progress from total remaining real inventory.
    total_initial_all = 0.0
    total_current_all = 0.0
    for kk in range(1, inst.n_facilities):
        for ii in range(inst.n_items):
            total_initial_all += inst.S[kk, ii]
            total_current_all += S[kk, ii]

    if total_initial_all > 0.0:
        remaining_fraction = total_current_all / float(total_initial_all)
    else:
        remaining_fraction = 0.0
    if remaining_fraction < 0.0:
        remaining_fraction = 0.0
    if remaining_fraction > 1.0:
        remaining_fraction = 1.0

    # Order-level consolidation attractiveness for assigning this line to k.
    cover = 0
    joinable = 0
    consolidation_gain = 0.0
    anchor_margin = 0.0
    positive_join_value = 0.0

    for it in order:
        if k == 0 or S[k, it] > 0:
            cover += 1

        if it == i:
            continue
        if k != 0 and S[k, it] <= 0:
            continue

        best_alt = inst.c[0, it, j]
        for kk in range(1, inst.n_facilities):
            if kk == k:
                continue
            if S[kk, it] > 0 and inst.c[kk, it, j] < best_alt:
                best_alt = inst.c[kk, it, j]

        extra_var = inst.c[k, it, j] - best_alt
        competitiveness = best_alt - inst.c[k, it, j]
        if competitiveness > 0.0:
            anchor_margin += competitiveness
        if extra_var < 0.0:
            positive_join_value += -extra_var
            extra_var = 0.0

        join_value = (0.89 + 0.02 * remaining_fraction) * fixed_cost - extra_var
        if join_value > 0.0:
            consolidation_gain += (0.63 + 0.08 * remaining_fraction) * join_value
            joinable += 1

    if order_size > 1:
        consolidation_gain += 0.18 * fixed_cost * (cover - 1)
        if cover == order_size:
            consolidation_gain += (0.38 + 0.08 * remaining_fraction) * fixed_cost
        elif cover >= order_size - 1:
            consolidation_gain += 0.10 * fixed_cost
        if joinable > 0:
            consolidation_gain += 0.08 * fixed_cost * joinable
        if anchor_margin > 0.0:
            consolidation_gain += 0.065 * anchor_margin
        if positive_join_value > 0.0:
            consolidation_gain += 0.045 * positive_join_value

    # Overflow is always feasible but should lose to sensible real assignments.
    if k == 0:
        overflow_penalty = 33.0 + 0.84 * fixed_cost + 0.10 * inst.d[k, j]
        return float(-var_cost - overflow_penalty + 0.18 * consolidation_gain)

    current_stock = S[k, i]
    init_stock = inst.S[k, i]

    # Item-level network state and backup structure.
    total_current_i = 0.0
    total_initial_i = 0.0
    best_other = inst.c[0, i, j]
    backup_count = 0

    for kk in range(1, inst.n_facilities):
        total_current_i += S[kk, i]
        total_initial_i += inst.S[kk, i]
        if kk != k and S[kk, i] > 0:
            backup_count += 1
            if inst.c[kk, i, j] < best_other:
                best_other = inst.c[kk, i, j]

    # Expected future demand for this item, with extra emphasis on this region.
    item_rate_all = 0.0
    item_rate_region = 0.0
    for qq in range(inst.n_order_types):
        multiplicity = 0
        for it in inst.order_types[qq]:
            if it == i:
                multiplicity += 1
        if multiplicity <= 0:
            continue
        for jj in range(inst.n_regions):
            lam_val = inst.lam[qq, jj]
            item_rate_all += multiplicity * lam_val
            if jj == j:
                item_rate_region += multiplicity * lam_val

    remaining_horizon = inst.T * remaining_fraction
    future_demand = remaining_horizon * (0.57 * item_rate_all + 0.43 * item_rate_region)

    if total_current_i > 0.0:
        network_pressure = future_demand / float(total_current_i + 1.0)
        stock_share = current_stock / float(total_current_i)
    else:
        network_pressure = future_demand
        stock_share = 0.0

    if init_stock > 0.0:
        facility_remaining_ratio = current_stock / float(init_stock)
        abundance_bonus = 1.35 * facility_remaining_ratio
    else:
        facility_remaining_ratio = 0.0
        abundance_bonus = 0.0

    if total_initial_i > 0.0:
        network_remaining_ratio = total_current_i / float(total_initial_i)
    else:
        network_remaining_ratio = 0.0

    relative_depletion = network_remaining_ratio - facility_remaining_ratio
    if relative_depletion < 0.0:
        relative_depletion = 0.0

    comparative_advantage = best_other - var_cost
    if comparative_advantage < 0.0:
        comparative_advantage = 0.0
    advantage_ratio = comparative_advantage / float(best_other + 1.0)

    backup_tightness = 1.0 / float(backup_count + 1.0)

    cover_ratio = 0.0
    if order_size > 0:
        cover_ratio = cover / float(order_size)
    consolidation_relief = 0.0
    if order_size > 1:
        consolidation_relief = 0.11 * cover_ratio + 0.05 * joinable
        if cover == order_size:
            consolidation_relief += 0.04

    future_weight = 0.24 + 0.76 * remaining_fraction
    opportunity_penalty = future_weight * network_pressure * (
        1.24 / float(current_stock + 0.5) +
        1.66 * relative_depletion +
        2.28 * advantage_ratio +
        1.04 * backup_tightness +
        0.46 * (1.0 - stock_share)
    )

    relief_cap = 0.24
    if consolidation_relief > relief_cap:
        consolidation_relief = relief_cap
    opportunity_penalty *= (1.0 - consolidation_relief)

    depth_bonus = 0.86 * stock_share
    distance_bonus = 0.065 / float(inst.d[k, j] + 1.0)

    score_value = (
        -var_cost
        + consolidation_gain
        + abundance_bonus
        + depth_bonus
        + distance_bonus
        - opportunity_penalty
    )

    return float(score_value)
