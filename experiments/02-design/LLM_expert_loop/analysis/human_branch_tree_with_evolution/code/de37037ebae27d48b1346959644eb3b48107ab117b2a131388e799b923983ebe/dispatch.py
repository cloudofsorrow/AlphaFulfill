# DISPATCH_STRATEGY:
# Use the fixed lp_shadow_rate artifact as the primary guidance signal.
# For each arriving order, decode per-unit scarcity penalties from preferred_rate:
#   future = max(1, rate_horizon - t)
#   penalty[k,i] = shadow_cap * max(0, 1 - S[k,i] / (preferred_rate[k,i] * future))
# Then solve the ORDER-LEVEL facility-selection problem exactly when the
# assignment search space is small enough:
#   minimize sum_i (c[k,i,j] + penalty[k,i]) + sum_{k used} b[k,j]
# Facility 0 is always available with no penalty. For larger search spaces,
# fall back to a greedy + local-search assignment that respects per-order
# box fees. The artifact is the primary signal for stock scarcity.
import itertools
import numpy as np

_MAX_PRODUCT = 200000


def _parse_artifact(data, K, I):
    """Validate the fixed artifact contract and return its arrays."""
    if not isinstance(data, dict):
        return None
    try:
        for key in ("preferred_rate", "shadow_cap", "rate_horizon"):
            if key not in data:
                return None

        preferred = np.asarray(data["preferred_rate"], dtype=np.float64)
        shadow = float(data["shadow_cap"])
        horizon = int(data["rate_horizon"])

        if "item_ids" not in data or "facility_ids" not in data:
            return None
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        facility_ids = np.asarray(data["facility_ids"], dtype=np.int64)
    except Exception:
        return None

    if preferred.shape != (K, I):
        return None
    if not np.all(np.isfinite(preferred)):
        return None
    if not np.isfinite(shadow) or shadow < 0.0:
        return None
    if horizon <= 0:
        return None
    if item_ids.shape != (I,) or not np.array_equal(item_ids, np.arange(I)):
        return None
    if facility_ids.shape != (K,) or not np.array_equal(facility_ids, np.arange(K)):
        return None

    return preferred, shadow, horizon


def _heuristic_assignment(items, candidate_options, box):
    """Greedy + local-search order-level assignment for large candidate spaces."""
    if not items:
        return {}, 0.0

    idx_map = {item: idx for idx, item in enumerate(items)}
    cost_lookup = {
        item: {k: c for k, c in candidate_options[idx]}
        for idx, item in enumerate(items)
    }

    def total_cost(assign):
        used = set()
        total = 0.0
        for item, k in assign.items():
            total += cost_lookup[item][k]
            used.add(k)
        total += sum(box[k] for k in used)
        return total

    def greedy(order):
        assign = {}
        used = set()
        total = 0.0
        for item in order:
            idx = idx_map[item]
            best_k = 0
            best_inc = float("inf")
            for k, c in candidate_options[idx]:
                inc = c + (box[k] if k not in used else 0.0)
                if inc < best_inc - 1e-12:
                    best_inc = inc
                    best_k = k
            assign[item] = best_k
            used.add(best_k)
            total += best_inc
        return assign, total

    def local_search(assign, cost):
        while True:
            improved = False

            # Single-item moves.
            for item in items:
                old_k = assign[item]
                idx = idx_map[item]
                for k, _ in candidate_options[idx]:
                    if k == old_k:
                        continue
                    new_assign = dict(assign)
                    new_assign[item] = k
                    new_cost = total_cost(new_assign)
                    if new_cost < cost - 1e-12:
                        assign = new_assign
                        cost = new_cost
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Bulk facility move: move all items currently assigned to one facility
            # to a common alternative facility. This helps pass activation-cost
            # thresholds where a single item move alone would not be profitable.
            used = set(assign.values())
            for src in list(used):
                src_items = [item for item, k in assign.items() if k == src]
                if not src_items:
                    continue

                common = None
                for item in src_items:
                    fac_set = set(k for k, _ in candidate_options[idx_map[item]])
                    common = fac_set if common is None else (common & fac_set)
                    if not common:
                        break
                if not common:
                    continue

                for target in common:
                    if target == src:
                        continue
                    new_assign = dict(assign)
                    for item in src_items:
                        new_assign[item] = target
                    new_cost = total_cost(new_assign)
                    if new_cost < cost - 1e-12:
                        assign = new_assign
                        cost = new_cost
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        return assign, cost

    initial_orders = []
    initial_orders.append(list(items))
    initial_orders.append(sorted(items, key=lambda i: len(candidate_options[idx_map[i]])))
    initial_orders.append(
        sorted(items, key=lambda i: min(c for _, c in candidate_options[idx_map[i]]), reverse=True)
    )

    best_assign = None
    best_cost = float("inf")
    for order in initial_orders:
        assign, cost = greedy(order)
        assign, cost = local_search(assign, cost)
        if cost < best_cost - 1e-12:
            best_assign = assign
            best_cost = cost

    return best_assign, best_cost


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    K, I = S.shape
    data = artifact_data(artifact, default=None)
    parsed = _parse_artifact(data, K, I)

    penalty = np.zeros((K, I), dtype=np.float64)

    if parsed is not None:
        preferred_rate, shadow_cap, rate_horizon = parsed
        future = max(1, int(rate_horizon) - int(t))

        for k in range(1, K):
            for i in items:
                if S[k, i] <= 0:
                    continue
                pr = float(preferred_rate[k, i])
                if pr <= 1e-12:
                    pen = 0.0
                else:
                    target = pr * float(future)
                    if target <= 0:
                        pen = float(shadow_cap)
                    else:
                        ratio = float(S[k, i]) / target
                        pen = float(shadow_cap) * max(0.0, 1.0 - ratio)
                penalty[k, i] = pen

    # Build feasible candidate facilities for each item.
    candidate_options = []
    for i in items:
        opts = [(0, float(inst.c[0, i, j]))]
        for k in range(1, K):
            if S[k, i] > 0:
                cost = float(inst.c[k, i, j]) + penalty[k, i]
                opts.append((k, cost))
        opts.sort(key=lambda x: x[1])
        candidate_options.append(tuple(opts))

    box = [float(inst.b[k, j]) for k in range(K)]

    # Exact enumeration when the search space is bounded.
    prod = 1
    can_enumerate = True
    for opts in candidate_options:
        prod *= len(opts)
        if prod > _MAX_PRODUCT:
            can_enumerate = False
            break

    if can_enumerate:
        best_cost = float("inf")
        best_combo = None
        for combo in itertools.product(*candidate_options):
            used = {k for k, _ in combo}
            cost = sum(c for _, c in combo) + sum(box[k] for k in used)
            if cost < best_cost:
                best_cost = cost
                best_combo = combo
        return {item: k for item, (k, _) in zip(items, best_combo)}

    assignment, _ = _heuristic_assignment(items, candidate_options, box)
    return assignment