def score(k, i, q, j, S, inst):
    """Cost-first with a soft consolidation bonus."""
    if k == 0:
        return -inst.c[k, i, j] - 150.0
    if S[k, i] <= 0:
        return -1e9

    base = -inst.c[k, i, j]
    # Small bonus if this facility already stocks other items in the order
    order_items = inst.order_types[q]
    same_fc_items = sum(1 for other in order_items if other != i and S[k, other] > 0)
    consolidation_bonus = 5.0 * same_fc_items

    # Slight penalty for inventory that is running low
    stock_ratio = S[k, i] / max(inst.S[k, i], 1e-6)
    stock_penalty = 0.0 if stock_ratio > 0.2 else 10.0 * (0.2 - stock_ratio)

    return base + consolidation_bonus - stock_penalty
