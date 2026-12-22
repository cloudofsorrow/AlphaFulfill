# DISPATCH_STRATEGY: The fixed presolve artifact gives unconstrained per-period
# item-level demand rates preferred_rate[k,i]. Dispatch uses these rates as the
# primary signal for future inventory scarcity. For the current order we add,
# to each real facility's variable cost, a scarcity penalty equal to the
# replacement cost (fallback variable cost plus fallback box fee) times the
# Poisson probability that future demand for that facility-item pair will reach
# the current stock level. The order-level assignment then minimizes immediate
# variable costs + scarcity penalties + per-used-facility box fees exactly for
# small K, and by greedy/local-search otherwise.

import math


def _preferred_rates(artifact, K, I):
    """Return a clean (K, I) float64 copy of preferred_rate, or zero rates."""
    if artifact is None:
        return np.zeros((K, I), dtype=np.float64)

    data = artifact_data(artifact, default=None)
    if not isinstance(data, dict):
        return np.zeros((K, I), dtype=np.float64)

    raw = data.get("preferred_rate")
    if raw is None:
        return np.zeros((K, I), dtype=np.float64)

    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (K, I):
        return np.zeros((K, I), dtype=np.float64)

    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.maximum(arr, 0.0)


def _poisson_tail(lam, s):
    """P(D >= s) for D ~ Poisson(lam)."""
    if s <= 0:
        return 1.0 if lam > 0 else 0.0
    if lam <= 0:
        return 0.0

    # Normal approximation for larger means to keep per-order work bounded.
    if lam > 30.0:
        z = (s - 0.5 - lam) / math.sqrt(lam)
        if z > 8.0:
            return 0.0
        if z < -8.0:
            return 1.0
        return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))

    # For small means, exact recursion is cheap. Early-zero if s is far beyond
    # the mean: tail probability is negligible.
    if s > lam + 20.0 * math.sqrt(lam) + 1.0:
        return 0.0

    pmf = math.exp(-lam)
    cdf = pmf
    for d in range(1, s):
        pmf *= lam / d
        cdf += pmf

    return max(0.0, 1.0 - cdf)


def _build_effective_costs(inst, items, j, S, pr, R):
    """Build item-to-facility effective costs and facility box fees."""
    K = inst.n_facilities
    n = len(items)

    W = np.full((n, K), np.inf, dtype=np.float64)
    box = np.zeros(K, dtype=np.float64)

    for k in range(K):
        box[k] = float(inst.b[k, j])

    b0 = max(0.0, box[0])

    for idx, item in enumerate(items):
        c0 = float(inst.c[0, item, j])
        W[idx, 0] = c0

        for k in range(1, K):
            stock = int(S[k, item])
            if stock <= 0:
                continue

            ck = float(inst.c[k, item, j])
            rate = pr[k, item]

            if rate <= 1e-15:
                penalty = 0.0
            else:
                lam = rate * R
                tail = _poisson_tail(lam, stock)
                replacement_delta = max(0.0, c0 - ck) + b0
                penalty = replacement_delta * tail

            W[idx, k] = ck + penalty

    return W, box


def _exact_order_assignment(items, W, box):
    """Exact min-cost order assignment by enumerating used-facility subsets."""
    n = len(items)
    K = W.shape[1]

    if n == 0:
        return {}

    limit = 1 << K
    pop = [0] * limit
    box_sum = [0.0] * limit

    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        pop[mask] = pop[prev] + 1
        box_sum[mask] = box_sum[prev] + box[k]

    # item_costs[idx][mask] = min effective cost of item idx using a facility in mask
    item_costs = []
    for idx in range(n):
        arr = np.full(limit, np.inf, dtype=np.float64)
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = W[idx, k]
            prev_val = arr[prev]
            arr[mask] = val if val < prev_val else prev_val
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if pop[mask] > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for idx in range(n):
            v = item_costs[idx][mask]
            if np.isinf(v):
                feasible = False
                break
            total += v
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assignment = {}
    for idx, item in enumerate(items):
        best_k = 0
        best_w = float("inf")
        m = best_mask
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = W[idx, k]
            if val < best_w:
                best_w = val
                best_k = k
            m -= lsb
        assignment[item] = best_k

    return assignment


def _greedy_order_assignment(items, W, box, rng):
    """Greedy + local search for larger facility counts."""
    K = W.shape[1]
    n = len(items)

    if n == 0:
        return {}

    assignment = {}
    used = set()

    for idx, item in enumerate(items):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = W[idx, k]
            if np.isinf(val):
                continue
            add_box = 0.0 if k in used else box[k]
            cost = val + add_box
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    def total_cost(a):
        used_facs = set(a.values())
        total = sum(box[k] for k in used_facs)
        for idx, item in enumerate(items):
            total += W[idx, a[item]]
        return total

    current = total_cost(assignment)

    for _ in range(6):
        improved = False

        # Single-item moves.
        for idx, item in enumerate(items):
            old = assignment[item]
            for k in range(K):
                if k == old or np.isinf(W[idx, k]):
                    continue
                new_assignment = assignment.copy()
                new_assignment[item] = k
                cost = total_cost(new_assignment)
                if cost < current - 1e-12:
                    assignment = new_assignment
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if not improved:
            # Move all items from one used facility to another.
            used_facs = set(assignment.values())
            for old_k in used_facs:
                for new_k in range(K):
                    if new_k == old_k:
                        continue
                    new_assignment = assignment.copy()
                    feasible = True
                    for idx, item in enumerate(items):
                        if assignment[item] == old_k:
                            if np.isinf(W[idx, new_k]):
                                feasible = False
                                break
                            new_assignment[item] = new_k
                    if not feasible:
                        continue
                    cost = total_cost(new_assignment)
                    if cost < current - 1e-12:
                        assignment = new_assignment
                        current = cost
                        improved = True
                        break
                if improved:
                    break

        if not improved:
            break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = inst.n_facilities
    I = inst.c.shape[1]

    items = list(inst.order_types[q])
    if not items:
        return {}

    pr = _preferred_rates(artifact, K, I)
    R = max(0.0, float(T - t))

    W, box = _build_effective_costs(inst, items, j, S, pr, R)

    if K <= 12:
        return _exact_order_assignment(items, W, box)
    else:
        return _greedy_order_assignment(items, W, box, rng)