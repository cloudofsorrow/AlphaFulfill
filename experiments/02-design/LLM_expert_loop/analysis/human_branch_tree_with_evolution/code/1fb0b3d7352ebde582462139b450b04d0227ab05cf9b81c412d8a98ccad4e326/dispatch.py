# DISPATCH_STRATEGY: Use the fixed presence artifact's base_rate/value arrays as a
# binomial-tail scarcity penalty for real facility-item pairs. The order-level
# assignment then minimizes current per-item variable cost + current box fees +
# expected future scarcity penalty. Artifact is validated and used as primary signal;
# corrupted/missing artifacts degrade to a cost-only greedy/local-search assignment.

import numpy as np
from scipy.stats import binom as _binom


def _load_artifact(inst, artifact):
    """Validate and load the fixed presolve artifact into canonical arrays."""
    K, I = inst.S.shape
    rh_default = max(1, int(inst.T) - 1)
    zeros = np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, None)
    if not isinstance(data, dict):
        return zeros, zeros, rh_default, False

    try:
        base_rate = np.asarray(data.get("base_rate"), dtype=np.float64)
        value = np.asarray(data.get("value"), dtype=np.float64)
        item_ids = np.asarray(data.get("item_ids"), dtype=np.int64).reshape(-1)
        facility_ids = np.asarray(data.get("facility_ids"), dtype=np.int64).reshape(-1)
        rate_horizon = int(data.get("rate_horizon", rh_default))
    except Exception:
        return zeros, zeros, rh_default, False

    if base_rate.ndim != 2 or value.ndim != 2:
        return zeros, zeros, rh_default, False
    if base_rate.shape != (K, I) or value.shape != (K, I):
        return zeros, zeros, rh_default, False
    if item_ids.shape != (I,) or facility_ids.shape != (K,):
        return zeros, zeros, rh_default, False
    if not np.array_equal(item_ids, np.arange(I)) or not np.array_equal(facility_ids, np.arange(K)):
        return zeros, zeros, rh_default, False

    base_rate = np.nan_to_num(base_rate, nan=0.0, posinf=1.0, neginf=0.0)
    base_rate = np.clip(base_rate, 0.0, 1.0)
    value = np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    value = np.maximum(value, 0.0)

    base_rate[0, :] = 0.0
    value[0, :] = 0.0

    return base_rate, value, max(1, rate_horizon), True


def _binomial_penalty(future, p, value, stock):
    """P(Bin(future, p) >= stock) * value."""
    if future <= 0 or p <= 0.0 or stock <= 0 or value <= 0.0:
        return 0.0

    stock = int(stock)
    if stock > future:
        return 0.0
    if p >= 1.0:
        return float(value)

    return float(value) * float(_binom.sf(stock - 1, future, p))


def _build_eff(inst, j, items, S, base_rate, value, future, ok):
    """Build item-by-facility effective costs, including binomial scarcity penalty."""
    K = S.shape[0]
    m = len(items)
    eff = np.zeros((m, K), dtype=np.float64)

    for p, item in enumerate(items):
        eff[p, 0] = float(inst.c[0, item, j])
        for k in range(1, K):
            stock = int(S[k, item])
            if stock <= 0:
                eff[p, k] = np.inf
                continue

            if ok:
                penalty = _binomial_penalty(future, base_rate[k, item], value[k, item], stock)
            else:
                penalty = 0.0

            eff[p, k] = float(inst.c[k, item, j]) + penalty

    return eff


def _assignment_cost(assign, eff, b, j):
    """Order-level cost = item effective costs + per-used-facility box fees."""
    m = len(assign)
    total = 0.0
    used = set()

    for p, k in enumerate(assign):
        total += eff[p, k]
        used.add(k)

    for k in used:
        total += float(b[k, j])

    return total


def _local_search(assign, eff, b, j):
    """Facility-level local search that respects per-order box fees."""
    assign = list(assign)
    m = len(assign)
    K = eff.shape[1]

    counts = {}
    for k in assign:
        counts[k] = counts.get(k, 0) + 1

    while True:
        improved = False
        for p in range(m):
            old = assign[p]
            for new in range(K):
                if new == old:
                    continue
                if not np.isfinite(eff[p, new]):
                    continue

                delta = eff[p, new] - eff[p, old]

                if counts.get(old, 0) == 1:
                    delta -= float(b[old, j])
                if counts.get(new, 0) == 0:
                    delta += float(b[new, j])

                if delta < -1e-12:
                    counts[old] -= 1
                    if counts[old] == 0:
                        del counts[old]
                    counts[new] = counts.get(new, 0) + 1
                    assign[p] = new
                    improved = True
                    break

            if improved:
                break

        if not improved:
            break

    return assign


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for order type q and region j."""
    items = list(inst.order_types[q])
    if not items:
        return {}

    base_rate, value, rate_horizon, ok = _load_artifact(inst, artifact)

    future = max(0, int(T) - int(t) - 1)
    if ok:
        future = min(future, rate_horizon)

    eff = _build_eff(inst, j, items, S, base_rate, value, future, ok)
    m, K = eff.shape

    starts = []

    # Start 1: all fallback.
    starts.append([0] * m)

    # Start 2: each item's individually cheapest real facility or fallback.
    per_item = []
    for p in range(m):
        vals = np.where(np.isfinite(eff[p]), eff[p], np.inf)
        per_item.append(int(np.argmin(vals)))
    starts.append(per_item)

    # Starts 3-7: assign feasible items to one promising real facility, fallback elsewhere.
    candidate_starts = []
    for k in range(1, K):
        assign = [k if np.isfinite(eff[p, k]) else 0 for p in range(m)]
        candidate_starts.append((_assignment_cost(assign, eff, inst.b, j), assign))

    candidate_starts.sort(key=lambda x: x[0])
    for _, assign in candidate_starts[:5]:
        starts.append(assign)

    best_assign = None
    best_cost = np.inf

    for start in starts:
        sol = _local_search(start, eff, inst.b, j)
        cost = _assignment_cost(sol, eff, inst.b, j)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = sol

    if best_assign is None:
        best_assign = [0] * m

    return {items[p]: int(best_assign[p]) for p in range(m)}