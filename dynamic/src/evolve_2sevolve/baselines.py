"""Hand-written 2sEvolve baseline presolve/dispatch code blocks."""

from __future__ import annotations


DLP_PRESOLVE = '''\
def presolve(inst):
    """Return DLP fractional targets for the remaining-horizon sub-problem.

    inst.remaining_view() exposes the sub-problem remaining after
    inst.period_index as a static problem (T = periods_remaining), which is
    the correct object to re-solve at deployment time.
    """
    sol = solve_dlp(inst.remaining_view(), output_flag=0)
    data = {
        "pi": sol.pi,
        "rho": sol.rho,
        "optimal_cost": sol.optimal_cost,
    }
    return Artifact(
        id="dlp_targets",
        description="DLP fractional item probabilities and box targets (remaining-horizon)",
        form="dict with pi[Q,K,I,J], rho[Q,K,J], optimal_cost",
        data=data,
    )
'''


HISTORICAL_AVG_PRESOLVE = '''\
def presolve(inst):
    """Return DLP fractional targets using demand averaged over observed arrivals."""
    arrivals = inst.observed_arrivals()
    total_demand = np.zeros_like(inst.lam)
    for _t, q, j in arrivals:
        total_demand[q, j] += 1.0

    # Presolve runs at an epoch boundary: arrivals cover periods
    # [0, period_index), i.e. exactly period_index sampled periods.
    # With no observations yet, fall back to the view's (prior) estimate
    # instead of a degenerate all-zero demand.
    n_periods = int(inst.period_index)
    if n_periods > 0:
        avg_lam = total_demand / n_periods
    else:
        avg_lam = np.array(inst.lam, copy=True)

    # Keep the estimate inside the valid probability simplex.
    mass = avg_lam.sum()
    if mass > 0.99:
        avg_lam = avg_lam / mass * 0.99

    # Build a synthetic instance-like view by replacing lam on the fly.
    # solve_dlp only reads inst.T, inst.lam, inst.S, inst.c, inst.b, inst.order_types.
    original_lam = inst.lam
    inst.lam = avg_lam
    try:
        sol = solve_dlp(inst, output_flag=0)
    finally:
        inst.lam = original_lam

    data = {
        "pi": sol.pi,
        "rho": sol.rho,
        "optimal_cost": sol.optimal_cost,
        "avg_lam": avg_lam,
    }
    return Artifact(
        id="historical_avg_dlp_targets",
        description="DLP targets computed from historical average demand",
        form="dict with pi, rho, optimal_cost, avg_lam",
        data=data,
    )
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
        description="Cost and current-stock based facility/item/region score table",
        form="numpy array score[K,I,J], larger is better",
        data=score,
    )
'''


DLP_ROUNDING_DISPATCH = '''\
def dispatch(q, j, S, rng, artifact):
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


SCORE_DISPATCH = '''\
def dispatch(q, j, S, rng, artifact):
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
