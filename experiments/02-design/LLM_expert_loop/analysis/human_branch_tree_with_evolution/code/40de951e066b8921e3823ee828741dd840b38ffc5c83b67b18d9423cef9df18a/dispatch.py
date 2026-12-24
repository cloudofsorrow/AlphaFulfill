# DISPATCH_STRATEGY:
# Order-level decision using the pair-specific Poisson bid-price artifact.
# For the current order, real facility-item usage is penalized by
#   unit_value[k,i] * P(Poisson(demand_rate[k,i] * future_periods) >= S[k,i])
# with future_periods = max(0, T - t - 1).  With this penalty, the dispatch
# solves an order-level facility-subset problem exactly when the number of
# useful real facilities is <= 13.  For larger instances it restricts to a
# small candidate set and then uses multi-start local search.  Fallback box
# fees are included per order, exactly as in the simulator.

import numpy as np
import math

try:
    from scipy.stats import poisson as _poisson
    HAS_POISSON = True
except Exception:
    HAS_POISSON = False


def _poisson_tail(lam, S):
    """Return P(Poisson(lam) >= S)."""
    if S <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    if HAS_POISSON:
        try:
            return float(_poisson.sf(int(S) - 1, lam))
        except Exception:
            pass

    # Manual fallback.
    if S > 60:
        return max(0.0, min(1.0, 0.5 * math.erfc((S - 0.5 - lam) / math.sqrt(2.0 * lam))))

    term = math.exp(-lam)
    cdf = term
    for m in range(1, int(S)):
        term *= lam / m
        cdf += term
    return max(0.0, 1.0 - cdf)


def _load_penalties(artifact, items, Sarr, K, I, future_periods):
    """Load artifact arrays and return the real-item penalty matrix."""
    demand_rate = np.zeros((K, I), dtype=np.float64)
    unit_value = np.zeros((K, I), dtype=np.float64)

    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    if isinstance(data, dict):
        dr_raw = data.get("demand_rate")
        uv_raw = data.get("unit_value")
        if dr_raw is not None:
            dr = np.asarray(dr_raw, dtype=np.float64)
            if dr.shape == (K, I):
                demand_rate = np.clip(dr, 0.0, None)
        if uv_raw is not None:
            uv = np.asarray(uv_raw, dtype=np.float64)
            if uv.shape == (K, I):
                unit_value = np.clip(uv, 0.0, None)

    pen = np.zeros((K, I), dtype=np.float64)
    for i in items:
        for k in range(1, K):
            if Sarr[k, i] > 0 and unit_value[k, i] > 0 and demand_rate[k, i] > 0:
                lam = float(demand_rate[k, i]) * float(future_periods)
                tail = _poisson_tail(lam, float(Sarr[k, i]))
                pen[k, i] = float(unit_value[k, i]) * tail
    return pen


def _enumerate_candidates(candidates, items, j, Sarr, c, b, pen):
    """Exact order-level subset enumeration over the given real candidate facilities."""
    best_cost = np.inf
    best_assign = None
    n = len(candidates)

    for mask in range(1 << n):
        allowed = [candidates[r] for r in range(n) if mask & (1 << r)]

        real_val = {}
        real_k = {}
        for i in items:
            best_val = np.inf
            best_k = 0
            for k in allowed:
                if Sarr[k, i] > 0:
                    val = float(c[k, i, j]) + float(pen[k, i])
                    if val < best_val:
                        best_val = val
                        best_k = k
            real_val[i] = best_val
            real_k[i] = best_k

        box_allowed = sum(float(b[k, j]) for k in allowed)

        # Option 1: no fallback at all.
        cost_no_fb = np.inf
        assign_no_fb = None
        if all(real_k[i] != 0 for i in items):
            cost_no_fb = sum(real_val[i] for i in items) + box_allowed
            assign_no_fb = {i: int(real_k[i]) for i in items}

        # Option 2: fallback may be used.  b0 is paid once if any item uses it.
        cost_fb = 0.0
        assign_fb = {}
        used_fb = False
        for i in items:
            if float(c[0, i, j]) < real_val[i]:
                assign_fb[i] = 0
                cost_fb += float(c[0, i, j])
                used_fb = True
            elif real_k[i] == 0:
                assign_fb[i] = 0
                cost_fb += float(c[0, i, j])
                used_fb = True
            else:
                assign_fb[i] = int(real_k[i])
                cost_fb += float(real_val[i])
        if used_fb:
            cost_fb += float(b[0, j])
        cost_fb += box_allowed

        if cost_no_fb <= cost_fb:
            cost = cost_no_fb
            assign = assign_no_fb
        else:
            cost = cost_fb
            assign = assign_fb

        if cost < best_cost:
            best_cost = cost
            best_assign = assign

    return best_assign


def _order_cost(assign, items, j, Sarr, c, b, pen):
    """Actual simulator cost for an assignment, used only by the heuristic."""
    used = set()
    cost = 0.0
    for i in items:
        k = int(assign.get(i, 0))
        if k != 0 and Sarr[k, i] <= 0:
            k = 0
        cost += float(c[k, i, j])
        if k != 0:
            cost += float(pen[k, i])
        used.add(k)
    for k in used:
        cost += float(b[k, j])
    return cost


def _heuristic_order(real_available, items, j, Sarr, c, b, pen):
    """Candidate-based multi-start local search for large facility counts."""
    EXACT_LIMIT = 13
    if len(real_available) <= EXACT_LIMIT:
        return _enumerate_candidates(real_available, items, j, Sarr, c, b, pen)

    m = max(1, len(items))
    cand_set = set()

    for i in items:
        scored = []
        for k in real_available:
            if Sarr[k, i] > 0:
                s1 = float(c[k, i, j]) + float(pen[k, i])
                s2 = s1 + float(b[k, j]) / m
                scored.append((s1, s2, k))
        scored.sort(key=lambda x: (x[0], x[1]))
        for _, _, k in scored[:6]:
            cand_set.add(k)
        scored2 = sorted(scored, key=lambda x: x[1])
        for _, _, k in scored2[:6]:
            cand_set.add(k)

    for k in sorted(real_available, key=lambda k: float(b[k, j]))[:5]:
        cand_set.add(k)

    if len(cand_set) <= EXACT_LIMIT:
        return _enumerate_candidates(sorted(cand_set), items, j, Sarr, c, b, pen)

    ranked = []
    for k in cand_set:
        max_saving = 0.0
        for i in items:
            if Sarr[k, i] > 0:
                saving = float(c[0, i, j]) - (float(c[k, i, j]) + float(pen[k, i]))
                if saving > max_saving:
                    max_saving = saving
        ranked.append((max_saving - float(b[k, j]), float(b[k, j]), k))
    ranked.sort()
    candidates = [k for _, _, k in ranked[:20]]

    # Multi-start initial assignments.
    starts = []
    starts.append({i: 0 for i in items})

    for k in candidates:
        assign_all = {}
        assign_improve = {}
        for i in items:
            if Sarr[k, i] > 0:
                assign_all[i] = k
                if float(c[k, i, j]) + float(pen[k, i]) < float(c[0, i, j]):
                    assign_improve[i] = k
                else:
                    assign_improve[i] = 0
            else:
                assign_all[i] = 0
                assign_improve[i] = 0
        starts.append(assign_all)
        starts.append(assign_improve)

    assign_ind = {}
    for i in items:
        best_val = float(c[0, i, j])
        best_k = 0
        for k in candidates:
            if Sarr[k, i] > 0:
                val = float(c[k, i, j]) + float(pen[k, i]) + float(b[k, j]) / m
                if val < best_val:
                    best_val = val
                    best_k = k
        assign_ind[i] = best_k
    starts.append(assign_ind)

    best_assign = None
    best_cost = np.inf

    for assign in starts:
        assign = dict(assign)
        cost = _order_cost(assign, items, j, Sarr, c, b, pen)

        improved = True
        while improved:
            improved = False
            best_move = None
            best_move_cost = cost

            for i in items:
                options = [0] + [k for k in candidates if Sarr[k, i] > 0]
                old = assign[i]
                for k in options:
                    if k == old:
                        continue
                    new_assign = dict(assign)
                    new_assign[i] = k
                    new_cost = _order_cost(new_assign, items, j, Sarr, c, b, pen)
                    if new_cost < best_move_cost - 1e-12:
                        best_move_cost = new_cost
                        best_move = (i, k)

            if best_move is not None:
                assign[best_move[0]] = best_move[1]
                cost = best_move_cost
                improved = True

        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = assign

    return best_assign


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(i) for i in inst.order_types[q]]
    if not items:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    Sarr = np.asarray(S, dtype=np.float64)
    K, I = Sarr.shape

    future_periods = max(0, int(T) - int(t) - 1)
    pen = _load_penalties(artifact, items, Sarr, K, I, future_periods)

    real_available = [k for k in range(1, K) if any(Sarr[k, i] > 0 for i in items)]

    if len(real_available) <= 13:
        best_assign = _enumerate_candidates(real_available, items, j, Sarr, c, b, pen)
    else:
        best_assign = _heuristic_order(real_available, items, j, Sarr, c, b, pen)

    if best_assign is None:
        best_assign = {i: 0 for i in items}

    return {int(i): int(k) for i, k in best_assign.items()}