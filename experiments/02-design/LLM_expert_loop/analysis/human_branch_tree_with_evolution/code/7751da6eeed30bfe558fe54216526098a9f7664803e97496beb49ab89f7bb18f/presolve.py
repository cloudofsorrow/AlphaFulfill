def presolve(inst):
    """Return a cheap cost-based score table."""
    score = np.zeros((inst.n_facilities, inst.n_items, inst.n_regions), dtype=float)
    for k in range(inst.n_facilities):
        for i in range(inst.n_items):
            for j in range(inst.n_regions):
                fixed_share = inst.b[k, j] / max(1, inst.n_items)
                stock_bonus = 0.0 if k == 0 else 0.05 * np.log1p(max(inst.S[k, i], 0))
                score[k, i, j] = -(inst.c[k, i, j] + fixed_share) + stock_bonus
    return Artifact(
        id="cost_stock_score",
        description="Cost and initial-stock based facility/item/region score table",
        form="numpy array score[K,I,J], larger is better",
        data=score,
    )
