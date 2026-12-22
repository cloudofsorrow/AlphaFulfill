# DISPATCH_STRATEGY: Use the artifact's preferred_rate as a per-period capacity target for each
# real facility/item. For the current order we compute one regional scale from the best available
# real-vs-fallback variable saving plus the maximum box fee. Each available real facility/item
# receives a penalty equal to 0.5 times a deterministic shortage against the remaining preferred
# target plus 0.5 times an initial-stock-anchored normal-tail hazard. The penalty augments real
# variable costs, facility 0 has zero penalty, and out-of-stock real options are infeasible.
# The order is then allocated by an order-level assignment that accounts for per-order box fees.
# Exact enumeration is used for K <= 12 and greedy local search for larger K. Ties are broken
# toward fewer fallback shipments and then toward more real facilities.

def _read_pref(artifact, K, I):
    try:
        data = artifact_data(artifact, None)
    except Exception:
        data = None

    if not isinstance(data, dict):
        return None

    pref = data.get("preferred_rate")
    if pref is None:
        return None

    try:
        pref = np.asarray(pref, dtype=np.float64)
    except Exception:
        return None

    if pref.shape != (K, I):
        return None
    if not np.all(np.isfinite(pref)):
        return None

    pref = np.clip(pref, 0.0, None)
    pref = pref.copy()
    if K > 0:
        pref[0, :] = 0.0
    return pref


def _compute_lam(pref, S, S0, c, b, items, j, t, T):
    K, I = S.shape
    lam = np.zeros((K, I), dtype=np.float64)

    if pref is None or K <= 1:
        return lam

    Tf = float(T)
    t = int(t)

    # Unified scale for the current order and region.
    # max_{i in current order, k>0 with S[k,i]>0} (c[0,i,j] - c[k,i,j]),
    # then max_k b[k,j], and at least 1e-6.
    scale = 1e-6
    for item in items:
        for k in range(1, K):
            if S[k, item] > 0:
                saving = float(c[0, item, j]) - float(c[k, item, j])
                if saving > scale:
                    scale = saving

    for k in range(K):
        box_val = float(b[k, j])
        if box_val > scale:
            scale = box_val

    R_old = max(0.0, Tf - float(t))
    R_haz = max(0.0, Tf - float(t) - 1.0)

    for item in items:
        for k in range(1, K):
            if S[k, item] <= 0:
                continue

            r = float(pref[k, item])
            s = float(S[k, item])
            s0 = float(S0[k, item])

            # Deterministic shortage component.
            old = 0.0
            if r > 1e-12 and R_old > 0:
                target = r * R_old
                ratio = s / max(target, 1e-12)
                shortage = min(max(1.0 - ratio, 0.0), 1.0)
                old = scale * shortage

            # Initial-price-anchored hazard component.
            u = min(r, s0 / max(Tf, 1.0))
            price0 = scale * max(0.0, 1.0 - s0 / max(r * Tf, 1e-12))

            penalty = old
            if price0 > 1e-9 and u > 1e-12:
                mu0 = u * Tf
                muc = u * R_haz

                if mu0 > 1e-12:
                    z0 = (s0 - 0.5 - mu0) / math.sqrt(max(2.0 * mu0, 1e-12))
                    p0 = 0.5 * math.erfc(z0)
                else:
                    p0 = 1.0

                pc = 0.0
                if muc > 0:
                    if muc > 1e-12:
                        zc = (s - 0.5 - muc) / math.sqrt(max(2.0 * muc, 1e-12))
                        pc = 0.5 * math.erfc(zc)
                    else:
                        pc = 0.0

                hazard = min(scale, price0 * pc / max(p0, 1e-6))
                penalty = 0.5 * old + 0.5 * hazard

            lam[k, item] = penalty

    return lam


def _build_adjusted_costs(c, S, K, items, j, lam):
    adj = []
    for k in range(K):
        row = []
        for item in items:
            if k == 0:
                row.append(float(c[k, item, j]))
            else:
                if S[k, item] > 0:
                    row.append(float(c[k, item, j] + lam[k, item]))
                else:
                    row.append(float("inf"))
        adj.append(row)
    return adj


def _exact_assignment(adj, box, n):
    K = len(adj)
    limit = 1 << K
    eps = 1e-12

    pop = [0] * limit
    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        pop[mask] = pop[mask ^ lsb] + 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        if pop[mask] > n:
            continue

        total = box_sum[mask]
        if total > best_cost + eps:
            continue

        feasible = True
        for idx in range(n):
            best_item = float("inf")
            mm = mask
            while mm:
                lsb = mm & -mm
                k = lsb.bit_length() - 1
                val = adj[k][idx]
                if val < best_item:
                    best_item = val
                mm ^= lsb

            if best_item >= float("inf"):
                feasible = False
                break

            total += best_item
            if total > best_cost + eps:
                feasible = False
                break

        if not feasible:
            continue

        better = False
        if total < best_cost - eps:
            better = True
        elif total <= best_cost + eps:
            # Prefer fewer fallback shipments, then more real facilities.
            old_has_fallback = (best_mask & 1) != 0
            new_has_fallback = (mask & 1) != 0

            if old_has_fallback and not new_has_fallback:
                better = True
            elif old_has_fallback == new_has_fallback:
                old_real_count = pop[best_mask] - (1 if old_has_fallback else 0)
                new_real_count = pop[mask] - (1 if new_has_fallback else 0)
                if new_real_count > old_real_count:
                    better = True

        if better:
            best_cost = total
            best_mask = mask

    assignment = [0] * n
    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        mm = best_mask
        while mm:
            lsb = mm & -mm
            k = lsb.bit_length() - 1
            val = adj[k][idx]
            if val < best_val - eps:
                best_val = val
                best_k = k
            elif abs(val - best_val) <= eps and k > 0 and best_k == 0:
                best_val = val
                best_k = k
            mm ^= lsb

        assignment[idx] = best_k

    return assignment


def _greedy_assignment(adj, box, n):
    K = len(adj)
    eps = 1e-12

    assignment = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_cost = float("inf")
        for k in range(K):
            val = adj[k][idx] + (box[k] if k not in used else 0.0)
            if val < best_cost - eps:
                best_cost = val
                best_k = k
            elif abs(val - best_cost) <= eps and k > 0 and best_k == 0:
                best_cost = val
                best_k = k

        assignment[idx] = best_k
        used.add(best_k)

    def total_cost(a):
        total = sum(box[k] for k in set(a))
        for idx, k in enumerate(a):
            total += adj[k][idx]
        return total

    def fallback_count(a):
        return sum(1 for k in a if k == 0)

    def is_better(new_a, new_cost, old_a, old_cost):
        if new_cost < old_cost - eps:
            return True
        if new_cost <= old_cost + eps:
            nf = fallback_count(new_a)
            of = fallback_count(old_a)
            if nf < of:
                return True
            if nf == of:
                nr = len(set(k for k in new_a if k > 0))
                or_ = len(set(k for k in old_a if k > 0))
                if nr > or_:
                    return True
        return False

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        for idx in range(n):
            old = assignment[idx]
            for k in range(K):
                if k == old:
                    continue
                new_a = assignment.copy()
                new_a[idx] = k
                cost = total_cost(new_a)
                if is_better(new_a, cost, assignment, current):
                    assignment = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assignment)
        for old_k in used_facs:
            idxs = [idx for idx, k in enumerate(assignment) if k == old_k]
            if not idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_a = assignment.copy()
                for idx in idxs:
                    new_a[idx] = new_k
                cost = total_cost(new_a)
                if is_better(new_a, cost, assignment, current):
                    assignment = new_a
                    current = cost
                    improved = True
                    break
            if improved:
                break

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    S = np.asarray(S, dtype=np.float64)
    K = int(S.shape[0])
    I = int(S.shape[1])

    items = [int(i) for i in inst.order_types[q]]
    n = len(items)
    if n == 0:
        return {}

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    S0 = np.asarray(inst.S, dtype=np.float64)

    pref = _read_pref(artifact, K, I)
    lam = _compute_lam(pref, S, S0, c, b, items, j, t, T)

    adj = _build_adjusted_costs(c, S, K, items, j, lam)
    box = [float(b[k, j]) for k in range(K)]

    if K <= 12:
        assignment = _exact_assignment(adj, box, n)
    else:
        assignment = _greedy_assignment(adj, box, n)

    return {items[idx]: int(assignment[idx]) for idx in range(n)}