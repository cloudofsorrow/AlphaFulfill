# DISPATCH_STRATEGY: Convert the artifact's preferred_rate into per-unit scarcity
# penalties. A base penalty is obtained from the stock-coverage shortfall
#     raw = shadow_cap * max(0, 1 - stock / (preferred_rate * (T - t)))
# and then capped by the maximum of two economically meaningful upper bounds:
# (1) the fluid shadow price recovered from the presolve target, and
# (2) the immediate cost saving if the item were routed to fallback.
# This preserves the presolve calibration at t=0 but prevents the heuristic
# penalty from over-inflating later. The resulting augmented variable costs
# are used in an order-level assignment that includes per-order box fees.

def _artifact_rates(artifact, K, I):
    try:
        if artifact is None:
            return np.zeros((K, I), dtype=np.float64)
        data = artifact_data(artifact, default=None)
        if not isinstance(data, dict):
            return np.zeros((K, I), dtype=np.float64)
        arr = np.asarray(data.get("preferred_rate"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != K or arr.shape[1] != I:
            return np.zeros((K, I), dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return np.maximum(arr, 0.0)
    except Exception:
        return np.zeros((K, I), dtype=np.float64)


def _compute_shadow_and_lam(inst, rates):
    c = np.asarray(inst.c, dtype=np.float64)
    b = np.asarray(inst.b, dtype=np.float64)
    max_box = float(np.max(b)) if b.size else 0.0

    max_var_gap = 0.0
    if c.ndim == 3 and c.shape[0] > 1 and c.shape[1] > 0 and c.shape[2] > 0:
        real_c = c[1:, :, :]
        if real_c.size > 0:
            min_real = real_c.min(axis=0)
            gap = np.maximum(0.0, c[0] - min_real)
            max_var_gap = float(np.max(gap)) if gap.size else 0.0

    shadow_cap = max(max_var_gap + max_box, 1e-6)

    K, I = rates.shape
    lam = np.zeros((K, I), dtype=np.float64)

    if K > 1:
        S0 = np.asarray(inst.S, dtype=np.float64)
        total_target = rates * float(inst.T)

        real_lam = lam[1:, :]
        S_real = S0[1:, :]
        target_real = total_target[1:, :]

        zero_stock = S_real <= 1e-9
        real_lam[zero_stock] = shadow_cap

        scarce = (~zero_stock) & (target_real > S_real + 1e-12)
        if np.any(scarce):
            frac = np.clip(
                1.0 - S_real[scarce] / np.maximum(target_real[scarce], 1e-12),
                0.0,
                1.0,
            )
            real_lam[scarce] = shadow_cap * frac

    return shadow_cap, lam


def _build_augmented_costs(inst, S, items, j, rates, remaining, shadow_cap, lam):
    K = inst.n_facilities
    aug = {}

    for item in items:
        row = []
        c0 = float(inst.c[0, item, j])
        b0 = float(inst.b[0, j])

        for k in range(K):
            base = float(inst.c[k, item, j])

            if k == 0:
                row.append(base)
                continue

            stock = float(S[k, item])
            if stock <= 1e-12:
                row.append(float("inf"))
                continue

            target = float(rates[k, item]) * remaining
            if target <= 1e-12:
                penalty = 0.0
            else:
                coverage = stock / target
                raw = shadow_cap * max(0.0, 1.0 - coverage)

                bk = float(inst.b[k, j])
                imm_diff = max(0.0, c0 - base + max(0.0, b0 - bk))
                cap = min(shadow_cap, max(float(lam[k, item]), imm_diff))

                penalty = min(raw, cap)

            row.append(base + penalty)

        aug[item] = row

    return aug


def _exact_assignment(items, K, aug, box):
    limit = 1 << K

    box_sum = [0.0] * limit
    for mask in range(1, limit):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        box_sum[mask] = box_sum[mask ^ lsb] + box[k]

    item_costs = []
    for item in items:
        row_aug = aug[item]
        arr = [float("inf")] * limit
        for mask in range(1, limit):
            lsb = mask & -mask
            k = lsb.bit_length() - 1
            prev = mask ^ lsb
            val = row_aug[k]
            arr[mask] = val if val < arr[prev] else arr[prev]
        item_costs.append(arr)

    best_mask = 0
    best_cost = float("inf")

    for mask in range(1, limit):
        total = box_sum[mask]
        if total >= best_cost:
            continue

        feasible = True
        for arr in item_costs:
            val = arr[mask]
            if val >= float("inf"):
                feasible = False
                break
            total += val
            if total >= best_cost:
                feasible = False
                break

        if feasible and total < best_cost - 1e-12:
            best_cost = total
            best_mask = mask

    if best_mask == 0:
        return {item: 0 for item in items}

    assignment = {}
    for item in items:
        best_k = 0
        best_c = float("inf")
        m = best_mask

        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            val = aug[item][k]

            if val < float("inf") and (
                val < best_c - 1e-12
                or (val <= best_c + 1e-12 and k > 0 and best_k == 0)
            ):
                best_c = val
                best_k = k

            m ^= lsb

        if best_c >= float("inf"):
            best_k = 0

        assignment[item] = best_k

    return assignment


def _greedy_assignment(items, K, aug, box):
    def total_cost(assign):
        used = set(assign.values())
        total = sum(box[k] for k in used)
        for item in items:
            total += aug[item][assign[item]]
        return total

    assignment = {}
    used = set()

    for item in items:
        best_k = 0
        best_c = float("inf")
        for k in range(K):
            val = aug[item][k]
            if val >= float("inf"):
                continue
            cand = val + (0.0 if k in used else box[k])
            if cand < best_c - 1e-12 or (
                cand <= best_c + 1e-12 and k > 0 and best_k == 0
            ):
                best_c = cand
                best_k = k
        assignment[item] = best_k
        used.add(best_k)

    current = total_cost(assignment)
    improved = True
    passes = 0

    while improved and passes < 5:
        improved = False
        passes += 1

        for item in items:
            old = assignment[item]
            for k in range(K):
                if k == old:
                    continue
                if aug[item][k] >= float("inf"):
                    continue
                new_assign = assignment.copy()
                new_assign[item] = k
                new_cost = total_cost(new_assign)
                if new_cost < current - 1e-12:
                    assignment = new_assign
                    current = new_cost
                    improved = True
                    break
            if improved:
                break

        if improved:
            continue

        used_facs = set(assignment.values())
        best_merge_assign = None
        best_merge_cost = current

        for old_k in used_facs:
            for new_k in range(K):
                if new_k == old_k:
                    continue
                new_assign = assignment.copy()
                ok = True
                for item, k in assignment.items():
                    if k == old_k:
                        if aug[item][new_k] >= float("inf"):
                            ok = False
                            break
                        new_assign[item] = new_k
                if not ok:
                    continue
                new_cost = total_cost(new_assign)
                if new_cost < best_merge_cost - 1e-12:
                    best_merge_cost = new_cost
                    best_merge_assign = new_assign

        if best_merge_assign is not None:
            assignment = best_merge_assign
            current = best_merge_cost
            improved = True

    return assignment


def dispatch(q, j, S, rng, artifact, t, T):
    K = inst.n_facilities
    I = S.shape[1]
    items = list(inst.order_types[q])

    if not items:
        return {}

    rates = _artifact_rates(artifact, K, I)
    shadow_cap, lam = _compute_shadow_and_lam(inst, rates)

    remaining = max(1, T - t)

    aug = _build_augmented_costs(
        inst, S, items, j, rates, remaining, shadow_cap, lam
    )
    box = [float(inst.b[k, j]) for k in range(K)]

    if K <= 12:
        allocation = _exact_assignment(items, K, aug, box)
    else:
        allocation = _greedy_assignment(items, K, aug, box)

    return allocation