# DISPATCH_STRATEGY:
# Use the artifact's preferred_rate as a stock-rationing signal. For each
# facility/item/region, compute a target remaining expected usage:
#     target = preferred_rate[k, i] * (T - t).
# If live stock is below this target, add a scarcity penalty to that
# facility/item's variable cost:
#     penalty = shadow_cap * min(1, 1 - S[k, i] / target).
# Then solve the current order's item-to-facility allocation with these
# adjusted costs and per-order box fees, exactly when K <= 12 and greedily
# with local search otherwise. Fallback reasonably if artifact is missing or
# malformed, but the true artifact is the main scarcity signal.


def _exact_assign(cost_mat, box):
    """Exact subset-DP assignment for small K (including box fees)."""
    K = cost_mat.shape[0]
    n = cost_mat.shape[1]
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    best_cost = float("inf")
    best_assign = [0] * n

    for mask in range(1, limit):
        if bin(mask).count("1") > n:
            continue

        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        tmp_assign = []

        for idx in range(n):
            best_k = -1
            best_c = float("inf")
            m = mask

            while m:
                lsb = m & -m
                k = lsb.bit_length() - 1
                val = float(cost_mat[k, idx])

                if np.isfinite(val):
                    if val < best_c - 1e-12 or (
                        val <= best_c + 1e-12 and best_k == 0 and k > 0
                    ):
                        best_c = val
                        best_k = k

                m ^= lsb

            if best_k < 0:
                feasible = False
                break

            total += best_c
            if total >= best_cost:
                feasible = False
                break

            tmp_assign.append(best_k)

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_assign = tmp_assign[:]

    return {idx: best_assign[idx] for idx in range(n)}


def _greedy_assign(cost_mat, box):
    """Greedy + local-search order-level assignment for larger K."""
    K = cost_mat.shape[0]
    n = cost_mat.shape[1]

    def total_cost(assign_list):
        used = set()
        total = 0.0
        for idx, k in enumerate(assign_list):
            used.add(k)
            val = float(cost_mat[k, idx])
            if not np.isfinite(val):
                return float("inf")
            total += val
        for k in used:
            total += box[k]
        return total

    assign = [0] * n
    used = set()

    for idx in range(n):
        best_k = 0
        best_val = float("inf")
        for k in range(K):
            val = float(cost_mat[k, idx])
            if not np.isfinite(val):
                continue
            inc = val + (0.0 if k in used else box[k])
            if inc < best_val - 1e-12 or (
                inc <= best_val + 1e-12 and best_k == 0 and k > 0
            ):
                best_val = inc
                best_k = k
        assign[idx] = best_k
        used.add(best_k)

    current = total_cost(assign)
    improved = True
    passes = 0

    while improved and passes < 25:
        improved = False
        passes += 1

        for idx in range(n):
            old_k = assign[idx]
            for k in range(K):
                if k == old_k:
                    continue
                new_assign = assign[:]
                new_assign[idx] = k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assign)
        for old_k in used_facs:
            idxs = [idx for idx in range(n) if assign[idx] == old_k]
            if not idxs:
                continue
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assign[:]
                for idx in idxs:
                    new_assign[idx] = new_k
                cand = total_cost(new_assign)
                if cand < current - 1e-12:
                    assign = new_assign
                    current = cand
                    improved = True
                    break
            if improved:
                break

    return {idx: assign[idx] for idx in range(n)}


def _solve_order_assignment(cost_mat, box):
    if cost_mat.shape[0] <= 12:
        return _exact_assign(cost_mat, box)
    return _greedy_assign(cost_mat, box)


def dispatch(q, j, S, rng, artifact, t, T):
    items = list(inst.order_types[q])
    if not items:
        return {}

    S_arr = np.asarray(S)
    K = S_arr.shape[0]
    I = S_arr.shape[1]
    n = len(items)

    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)

    remaining_periods = max(1, int(T) - int(t))

    data = artifact_data(artifact, default=None)

    pref = None
    shadow_cap = None

    if isinstance(data, dict):
        raw_rate = data.get("preferred_rate")
        raw_cap = data.get("shadow_cap")

        if raw_rate is not None:
            try:
                pref_arr = np.asarray(raw_rate, dtype=np.float64)
                if pref_arr.shape == (K, I):
                    pref = pref_arr
            except (TypeError, ValueError):
                pref = None

        if raw_cap is not None:
            try:
                shadow_cap = float(raw_cap)
            except (TypeError, ValueError):
                shadow_cap = None

    if shadow_cap is None or shadow_cap <= 0:
        if K > 1:
            max_var_gap = float(
                np.max(np.maximum(0.0, c[0] - np.min(c[1:], axis=0)))
            )
        else:
            max_var_gap = 0.0
        max_box = float(np.max(b)) if b.size else 0.0
        shadow_cap = max(max_var_gap + max_box, 1e-6)

    use_artifact = pref is not None

    cost_mat = np.full((K, n), np.inf, dtype=np.float64)

    for idx, item in enumerate(items):
        cost_mat[0, idx] = float(c[0, item, j])

        for k in range(1, K):
            if S_arr[k, item] <= 0:
                continue

            base_cost = float(c[k, item, j])

            if use_artifact:
                rate_val = float(pref[k, item])
                penalty = 0.0

                if np.isfinite(rate_val) and rate_val > 1e-12:
                    target_rem = rate_val * remaining_periods
                    if target_rem > 1e-12:
                        cover = float(S_arr[k, item]) / target_rem
                        if cover < 1.0:
                            shortage = min(1.0, max(0.0, 1.0 - cover))
                            penalty = shadow_cap * shortage

                cost_mat[k, idx] = base_cost + penalty
            else:
                cost_mat[k, idx] = base_cost

    box = [float(b[k, j]) for k in range(K)]

    assign_idx = _solve_order_assignment(cost_mat, box)

    return {item: int(assign_idx[idx]) for idx, item in enumerate(items)}