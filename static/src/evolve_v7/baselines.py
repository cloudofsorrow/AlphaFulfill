"""Hand-written v4 baseline presolve/dispatch code blocks."""

from __future__ import annotations


DLP_PRESOLVE = '''\
def presolve(inst):
    """Return DLP fractional targets as the single bounded-channel artifact."""
    sol = solve_dlp(inst, output_flag=0)
    data = {
        "pi": sol.pi,
        "rho": sol.rho,
        "optimal_cost": sol.optimal_cost,
    }
    return Artifact(
        id="dlp_targets",
        description="DLP fractional item probabilities and box targets",
        form="dict with pi[Q,K,I,J], rho[Q,K,J], optimal_cost",
        data=data,
    )
'''


DLP_ROUNDING_DISPATCH = '''\
def dispatch(q, j, S, rng, artifact, t, T):
    """Greedily round DLP pi targets, falling back safely without artifact."""
    data = artifact_data(artifact, default={})
    pi = data.get("pi") if isinstance(data, dict) else None
    allocation = {}

    expected_shape = (
        inst.n_order_types,
        inst.n_facilities,
        inst.n_items,
        inst.n_regions,
    )
    if not hasattr(pi, "shape") or tuple(pi.shape) != expected_shape:
        pi = None

    for i in inst.order_types[q]:
        chosen = 0
        if pi is not None:
            ranked = np.argsort(pi[q, :, i, j])[::-1]
            for k in ranked:
                k = int(k)
                if k != 0 and S[k, i] > 0:
                    chosen = k
                    break
                if k == 0:
                    chosen = 0
                    break
        else:
            best_score = float("inf")
            for k in range(1, inst.n_facilities):
                if S[k, i] <= 0:
                    continue
                score = inst.c[k, i, j] + 0.25 * inst.b[k, j]
                if score < best_score:
                    best_score = score
                    chosen = k
        allocation[i] = chosen

    used = {k for k in allocation.values() if k != 0}
    for i in list(allocation):
        current = allocation[i]
        for k in used:
            if S[k, i] > 0 and k != current:
                if pi is None or pi[q, k, i, j] >= 0.03:
                    allocation[i] = int(k)
                    break
    return allocation
'''


SIMPLE_PRESOLVE = '''\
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
'''


SCORE_DISPATCH = '''\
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
'''
