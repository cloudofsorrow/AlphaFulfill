# DISPATCH_STRATEGY:
# The artifact provides preferred per-period consumption rates for each real
# facility-item pair. For the current order we compute a remaining future target
# for each pair as preferred_rate * max(0, min(T-t-1, rate_horizon)). If using
# one unit would leave post-use stock below that target, a scarcity penalty is
# added, scaled by shadow_cap. The final allocation is order-level: it minimizes
# variable cost + box fee + penalty. For K<=13 we enumerate facility subsets
# exactly; for larger K we use deterministic/randomized local search from
# several initial assignments. Facility 0 is always available and pays no
# scarcity penalty.

import numpy as np
from itertools import combinations

_INF = 1e30


def _fallback_shadow_cap(inst):
    """Conservative cap on the value of one unit of real inventory."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    K = c.shape[0]

    if K <= 1:
        return 1e-6

    var_gap = np.maximum(0.0, c[0:1, :, :] - c[1:, :, :])
    box_avoid = np.maximum(0.0, b[0, :])
    saving = var_gap + box_avoid[None, None, :]
    return max(float(np.max(saving)), 1e-6)


def _parse_rate_artifact(inst, artifact):
    """Validate and unpack the fixed presolve Artifact."""
    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return None

    preferred = data.get("preferred_rate")
    if preferred is None:
        return None

    try:
        preferred = np.asarray(preferred, dtype=np.float64)
        S = np.asarray(inst.S, dtype=np.float64)
        K, I = S.shape

        if preferred.shape != (K, I):
            return None

        shadow_cap = float(data.get("shadow_cap", 0.0))
        if not np.isfinite(shadow_cap) or shadow_cap <= 0.0:
            shadow_cap = _fallback_shadow_cap(inst)

        rate_horizon = int(data.get("rate_horizon", max(1, int(inst.T) - 1)))
        if rate_horizon < 1:
            rate_horizon = 1

        return preferred, shadow_cap, rate_horizon
    except (TypeError, ValueError, OverflowError):
        return None


def _compute_penalty_matrix(preferred, shadow_cap, S, t, T, rate_horizon):
    """Convert target rates into a penalty for using one unit now."""
    K, I = S.shape
    penalty = np.zeros((K, I), dtype=np.float64)

    future_periods = max(0, min(int(T) - int(t) - 1, int(rate_horizon)))
    if future_periods <= 0 or shadow_cap <= 0.0:
        return penalty

    target = np.maximum(preferred[1:, :] * float(future_periods), 0.0)
    safe_target = np.maximum(target, 1e-12)
    avail_after = S[1:, :] - 1.0

    ratio = avail_after / safe_target
    scarcity = np.clip(1.0 - ratio, 0.0, 1.0)
    penalty[1:, :] = shadow_cap * scarcity
    penalty[1:, :] = np.where(S[1:, :] <= 1e-12, shadow_cap, penalty[1:, :])
    return penalty


def _solve_assignment(items, j, S, c, b, penalty, rng):
    """Order-level assignment minimizing variable cost + box fee + penalty."""
    K = c.shape[0]
    m = len(items)

    bvec = np.asarray(b, dtype=np.float64)[:, j]
    w = np.full((m, K), _INF, dtype=np.float64)

    for p, item in enumerate(items):
        w[p, 0] = float(c[0, item, j]) + float(penalty[0, item])
        for k in range(1, K):
            if float(S[k, item]) > 1e-12:
                w[p, k] = float(c[k, item, j]) + float(penalty[k, item])

    def objective(assign):
        cost = 0.0
        used = set()
        for p, k in enumerate(assign):
            cost += float(w[p, k])
            used.add(k)
        for k in used:
            cost += float(bvec[k])
        return cost

    def exact_subset():
        best_assign = [0] * m
        best_cost = _INF

        for r in range(1, K + 1):
            for subset in combinations(range(K), r):
                cost = sum(float(bvec[k]) for k in subset)
                if cost >= best_cost:
                    continue

                assign = []
                feasible = True
                for p in range(m):
                    best_k = -1
                    best_w = _INF
                    for k in subset:
                        wk = w[p, k]
                        if wk < best_w:
                            best_w = wk
                            best_k = k
                    if best_k < 0:
                        feasible = False
                        break

                    cost += best_w
                    if cost >= best_cost:
                        feasible = False
                        break
                    assign.append(best_k)

                if feasible and cost < best_cost:
                    best_cost = cost
                    best_assign = assign

        return best_assign, best_cost

    def heuristic():
        def improve(assign):
            cost = objective(assign)
            improved = True
            passes = 0

            while improved and passes < 5:
                improved = False
                passes += 1

                # Single-item moves
                for p in range(m):
                    old = assign[p]
                    for k in range(K):
                        if k == old or w[p, k] >= _INF / 2:
                            continue
                        new = assign.copy()
                        new[p] = k
                        nc = objective(new)
                        if nc < cost - 1e-12:
                            assign = new
                            cost = nc
                            improved = True
                            break
                    if improved:
                        break

                if improved:
                    continue

                # Merge all items from one used facility into another
                used = set(assign)
                for old_k in used:
                    if old_k == 0:
                        continue
                    old_pos = [p for p, k in enumerate(assign) if k == old_k]
                    if not old_pos:
                        continue
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        if any(w[p, new_k] >= _INF / 2 for p in old_pos):
                            continue

                        new = assign.copy()
                        for p in old_pos:
                            new[p] = new_k
                        nc = objective(new)
                        if nc < cost - 1e-12:
                            assign = new
                            cost = nc
                            improved = True
                            break
                    if improved:
                        break

            return assign, cost

        candidates = []

        # Fallback-only
        candidates.append([0] * m)

        # Per-item best facility ignoring the box fee
        per_item = []
        for p in range(m):
            best_k = 0
            best_w = w[p, 0]
            for k in range(1, K):
                if w[p, k] < best_w:
                    best_w = w[p, k]
                    best_k = k
            per_item.append(best_k)
        candidates.append(per_item)

        # All items from one real facility, if feasible
        for k in range(1, K):
            if all(w[p, k] < _INF / 2 for p in range(m)):
                candidates.append([k] * m)

        # Randomized restarts
        if rng is not None:
            for _ in range(3):
                assign = []
                for p in range(m):
                    choices = [0]
                    for k in range(1, K):
                        if w[p, k] < _INF / 2:
                            choices.append(k)
                    idx = int(rng.integers(0, len(choices)))
                    assign.append(choices[idx])
                candidates.append(assign)

        best_assign = candidates[0]
        best_cost = _INF
        for cand in candidates:
            assign, cost = improve(cand)
            if cost < best_cost:
                best_assign = assign
                best_cost = cost

        return best_assign, best_cost

    if K <= 13:
        assign, cost = exact_subset()
    else:
        assign, cost = heuristic()

    return {int(items[p]): int(assign[p]) for p in range(m)}, cost


def dispatch(q, j, S, rng, artifact, t, T):
    """Return an order-level allocation for order type q and region j."""
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    items = list(inst.order_types[q])
    if not items:
        return {}

    parsed = _parse_rate_artifact(inst, artifact)
    if parsed is not None:
        preferred, shadow_cap, rate_horizon = parsed
        penalty = _compute_penalty_matrix(
            preferred, shadow_cap, S_arr, t, T, rate_horizon
        )
    else:
        penalty = np.zeros_like(S_arr, dtype=np.float64)

    allocation, _cost = _solve_assignment(items, j, S_arr, c, b, penalty, rng)

    if len(allocation) != len(items) or any(i not in allocation for i in items):
        allocation = {int(i): 0 for i in items}
    else:
        allocation = {int(i): int(k) for i, k in allocation.items()}

    return allocation