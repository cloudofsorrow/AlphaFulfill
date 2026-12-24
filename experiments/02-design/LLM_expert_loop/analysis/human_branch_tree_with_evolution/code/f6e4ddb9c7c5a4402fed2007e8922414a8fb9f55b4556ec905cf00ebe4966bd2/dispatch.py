# DISPATCH_STRATEGY:
# The artifact stores preferred_rate, shadow_cap, and rate_horizon.  We decode a
# deterministic scarcity penalty exactly as intended by the presolve, then add a
# variance-aware Poisson safety-stock penalty only where the LP shadow value is
# positive.  The order-level assignment optimizes variable cost + penalty +
# exact per-order box fees.  Exact DP now uses only the candidates relevant to
# this order, so it is used whenever the candidate enumeration is bounded; for
# very large candidate enumerations we use a greedy + local-search heuristic.

import math

import numpy as np

try:
    from scipy.special import gammainc
except Exception:
    gammainc = None


def _load_artifact(artifact, K, I, T):
    """Return (preferred_rate, shadow_cap, rate_horizon) or safe defaults."""
    zero = np.zeros((K, I), dtype=np.float64)
    default_h = max(1, int(T) - 1)

    try:
        data = artifact_data(artifact, default=None)
    except Exception:
        return zero, 0.0, default_h

    if not isinstance(data, dict):
        return zero, 0.0, default_h

    try:
        pref = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if pref.shape != (K, I):
            return zero, 0.0, default_h

        pref = np.nan_to_num(pref, nan=0.0, posinf=0.0, neginf=0.0)
        pref = np.clip(pref, 0.0, None)
        pref[0, :] = 0.0

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap < 0.0:
            shadow_cap = 0.0

        h = data.get("rate_horizon")
        if h is None:
            h = default_h
        h = int(h)
        if h <= 0:
            h = default_h

        return pref, shadow_cap, h
    except Exception:
        return zero, 0.0, default_h


def _poisson_tail_fallback(s, mu):
    """P(X >= s) for X ~ Poisson(mu), used only if scipy is unavailable."""
    if s <= 0:
        return 1.0
    if mu <= 0.0:
        return 0.0

    k = s - 1
    if k > 200 or (mu > 50.0 and s > mu + 12.0 * math.sqrt(mu)):
        z = (s - 0.5 - mu) / math.sqrt(mu)
        return max(0.0, min(1.0, 0.5 * math.erfc(z / math.sqrt(2.0))))

    pmf = math.exp(-mu)
    cdf = pmf
    for x in range(1, k + 1):
        pmf *= mu / x
        cdf += pmf
        if cdf > 1.0 - 1e-15:
            break

    return max(0.0, 1.0 - cdf)


def _compute_penalties(S, S0, pref, shadow_cap, rate_horizon, t, T):
    """Decode artifact into per-unit real-facility scarcity penalties."""
    K, I = S.shape
    penalties = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0, int(T) - int(t) - 1)
    if future_periods <= 0 or shadow_cap <= 0.0:
        return penalties

    # Deterministic decoder: the primary signal from the fixed artifact.
    target = pref * float(future_periods)
    denom = np.maximum(target, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        shortage = np.maximum(0.0, 1.0 - S / denom)
    det_pen = shadow_cap * shortage

    # Recover the LP dual estimate encoded in preferred_rate/shadow_cap.
    denom0 = pref * float(rate_horizon)
    mask_dual = (pref > 1e-12) & (S0 > 1e-9) & (denom0 > S0 + 1e-9)
    frac = np.zeros((K, I), dtype=np.float64)
    denom0_safe = np.where(mask_dual, denom0, 1.0)
    frac[mask_dual] = 1.0 - S0[mask_dual] / denom0_safe[mask_dual]
    frac = np.clip(frac, 0.0, 0.999999)
    dual_est = np.where(mask_dual, shadow_cap * frac, 0.0)

    # Variance-aware safety penalty.  For dual-positive pairs, expected usage
    # rate is bounded by S0 / T, so we use that as the Poisson mean instead of
    # the inflated preferred_rate target.
    base_rate = np.minimum(pref, S0 / max(1.0, float(T)))
    mu = base_rate * float(future_periods)
    safety = np.zeros((K, I), dtype=np.float64)

    valid = (S > 0.5) & (mu > 1e-12) & (dual_est > 1e-12)
    if np.any(valid):
        if gammainc is not None:
            tail = np.zeros((K, I), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                tail[valid] = gammainc(
                    np.maximum(S[valid], 1e-12),
                    np.maximum(mu[valid], 1e-12),
                )
            tail = np.nan_to_num(tail, nan=0.0, posinf=1.0, neginf=0.0)
        else:
            tail = np.zeros((K, I), dtype=np.float64)
            for idx in zip(*np.where(valid)):
                s = int(np.floor(S[idx] + 1e-9))
                m = float(mu[idx])
                tail[idx] = _poisson_tail_fallback(s, m)

        safety = dual_est * tail

    penalties = np.maximum(det_pen, safety)
    penalties[0, :] = 0.0
    penalties = np.clip(penalties, 0.0, shadow_cap)
    return penalties


def _exact_assign(items, j, S, c, b, penalties, candidates):
    """Exact DP over used-facility masks, using only candidate facilities."""
    unique_facs = sorted({0} | {k for cand in candidates.values() for k in cand})
    bit = {fac: i for i, fac in enumerate(unique_facs)}

    INF = 1e100
    costs = {0: 0.0}
    paths = {0: ()}

    for item in items:
        new_costs = {}
        new_paths = {}

        for mask, cur_cost in costs.items():
            for k in candidates[item]:
                if k > 0 and S[k, item] < 0.5:
                    continue

                bmask = mask | (1 << bit[k])
                inc = float(c[k, item, j])
                if k > 0:
                    inc += float(penalties[k, item])
                if not (mask & (1 << bit[k])):
                    inc += float(b[k, j])

                nc = cur_cost + inc
                old = new_costs.get(bmask)
                if old is None or nc < old - 1e-12:
                    new_costs[bmask] = nc
                    new_paths[bmask] = paths[mask] + (k,)

        costs = new_costs
        paths = new_paths

    best_mask = min(costs, key=costs.get)
    return dict(zip(items, paths[best_mask]))


def _heuristic_assign(items, j, S, c, b, penalties, candidates, K):
    """Greedy + first-improvement local search for very large candidate sets."""
    def total_cost(assign):
        used = set(assign.values())
        total = sum(float(b[k, j]) for k in used)
        for item, k in assign.items():
            total += float(c[k, item, j])
            if k > 0:
                total += float(penalties[k, item])
        return total

    ordered_items = sorted(items, key=lambda it: (len(candidates[it]), it))

    assign = {}
    used = set()
    for item in ordered_items:
        best_k = 0
        best_inc = float("inf")
        for k in candidates[item]:
            inc = float(c[k, item, j])
            if k > 0:
                inc += float(penalties[k, item])
            if k not in used:
                inc += float(b[k, j])

            if inc < best_inc - 1e-12 or (
                inc <= best_inc + 1e-12 and k > 0 and best_k == 0
            ):
                best_inc = inc
                best_k = k

        assign[item] = best_k
        used.add(best_k)

    current = assign
    cur_cost = total_cost(current)

    for _ in range(7):
        improved = False

        # Single-item moves.
        for item in items:
            old_k = current[item]
            for k in candidates[item]:
                if k == old_k:
                    continue

                new_assign = current.copy()
                new_assign[item] = k
                nc = total_cost(new_assign)

                if nc < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = nc
                    improved = True

        if improved:
            continue

        # Move all items currently assigned to one facility to another.
        used_facs = set(current.values())
        for old_k in used_facs:
            old_items = [it for it, k in current.items() if k == old_k]
            if not old_items:
                continue

            for new_k in range(K):
                if new_k == old_k:
                    continue

                feasible = True
                for it in old_items:
                    if new_k > 0 and S[new_k, it] < 0.5:
                        feasible = False
                        break
                if not feasible:
                    continue

                new_assign = current.copy()
                for it in old_items:
                    new_assign[it] = new_k

                nc = total_cost(new_assign)
                if nc < cur_cost - 1e-12:
                    current = new_assign
                    cur_cost = nc
                    improved = True

        if not improved:
            break

    return current


def dispatch(q, j, S, rng, artifact, t, T):
    items = [int(x) for x in inst.order_types[q]]
    if not items:
        return {}

    S_arr = np.asarray(S, dtype=np.float64)
    K, I = S_arr.shape

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)

    pref, shadow_cap, rate_horizon = _load_artifact(artifact, K, I, T)
    penalties = _compute_penalties(S_arr, S0, pref, shadow_cap, rate_horizon, t, T)

    candidates = {}
    for item in items:
        cand = [0]
        for k in range(1, K):
            if S_arr[k, item] > 0.5:
                cand.append(k)
        candidates[item] = cand

    enum_size = 1
    for item in items:
        enum_size *= len(candidates[item])
        if enum_size > 2_000_000:
            break

    unique_candidates = {0}
    for cand in candidates.values():
        unique_candidates.update(cand)
    U = len(unique_candidates)
    mask_bound_ok = U <= 20 and (1 << U) * len(items) <= 5_000_000

    if enum_size <= 2_000_000 or mask_bound_ok:
        return _exact_assign(items, j, S_arr, c, b, penalties, candidates)

    return _heuristic_assign(items, j, S_arr, c, b, penalties, candidates, K)