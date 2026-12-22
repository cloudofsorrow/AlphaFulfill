# DISPATCH_STRATEGY: Score-table guided per-item cheapest stocked facility selection.
def dispatch(q, j, S, rng, artifact, t, T):
    """Use a score table if available, otherwise choose cheapest stocked facility."""
    score = artifact_data(artifact, default=None)
    allocation = {}
    for i in inst.order_types[q]:
        best_k = 0
        best_score = float("-inf")
        for k in range(1, inst.n_facilities):
            if S[k, i] <= 0:
                continue
            if score is not None and hasattr(score, "shape") and len(score.shape) == 3:
                val = float(score[k, i, j])
            else:
                val = -float(inst.c[k, i, j] + 0.2 * inst.b[k, j])
            if val > best_score:
                best_score = val
                best_k = k
        allocation[i] = best_k
    return allocation
